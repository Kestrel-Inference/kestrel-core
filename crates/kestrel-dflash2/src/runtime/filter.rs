// SPDX-License-Identifier: Apache-2.0

//! Host-side proposal distribution filtering for DFlash2 sampled selection.
//!
//! The selector kernel samples proposals from the softmax over its top-k
//! candidate lattice. Target sampling may further truncate the token
//! distribution (`top_k`, `top_p`); applying the same truncation to the draft
//! proposal distribution keeps `q` aligned with `p` and raises acceptance.
//! Exact Leviathan verification is preserved because the returned proposal is
//! resampled from the returned filtered `q` with the same uniforms.

use super::{DraftBlockProposal, DraftRuntimeError as ModelError};

const NEAR_ONE: f64 = 1.0 - f64::EPSILON;

/// Truncation applied to sampled DFlash2 proposal distributions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProposalFilter {
    /// Nucleus threshold in `(0, 1)`; `>= 1` or non-finite disables top-p.
    pub top_p: f32,
    /// Candidate cap; `0` disables the cap.
    pub top_k: usize,
}

impl Default for ProposalFilter {
    fn default() -> Self {
        Self {
            top_p: 1.0,
            top_k: 0,
        }
    }
}

impl ProposalFilter {
    /// Identity filter: proposals and `q_probs` stay untouched.
    pub const NONE: Self = Self {
        top_p: 1.0,
        top_k: 0,
    };

    pub const fn new(top_p: f32, top_k: usize) -> Self {
        Self { top_p, top_k }
    }

    /// Whether this filter can remove any candidate probability mass.
    pub fn is_active(&self) -> bool {
        self.top_p.is_finite() && self.top_p < 1.0 || self.top_k > 0
    }
}

struct Candidate {
    slot: usize,
    id: u32,
    weight: f64,
    kept: bool,
}

fn weight_order(left: &Candidate, right: &Candidate) -> std::cmp::Ordering {
    right
        .weight
        .total_cmp(&left.weight)
        .then_with(|| left.id.cmp(&right.id))
}

fn apply_rank_filter(candidates: &mut [Candidate], total: f64, filter: ProposalFilter) -> usize {
    if !(total > 0.0 && total.is_finite()) || candidates.is_empty() {
        return 0;
    }
    let mut cap = candidates.len();
    if filter.top_k > 0 && filter.top_k < cap {
        cap = filter.top_k;
    }
    let mut sorted: Vec<usize> = (0..candidates.len()).collect();
    sorted.sort_unstable_by(|&left, &right| weight_order(&candidates[left], &candidates[right]));
    let cap_total: f64 = sorted[..cap]
        .iter()
        .map(|&index| candidates[index].weight)
        .sum();
    if !(cap_total > 0.0 && cap_total.is_finite()) {
        return 0;
    }
    let mut keep_count = cap;
    if filter.top_p.is_finite() && filter.top_p < 1.0 {
        let threshold = f64::from(filter.top_p).clamp(0.0, NEAR_ONE);
        let mut cumulative = 0.0_f64;
        keep_count = cap;
        for (position, &index) in sorted[..cap].iter().enumerate() {
            cumulative += candidates[index].weight / cap_total;
            if cumulative >= threshold {
                keep_count = position + 1;
                break;
            }
        }
        let boundary = candidates[sorted[keep_count - 1]].weight;
        while keep_count < cap && candidates[sorted[keep_count]].weight >= boundary {
            keep_count += 1;
        }
    }
    for &index in &sorted[..keep_count] {
        candidates[index].kept = true;
    }
    keep_count
}

fn resample_row(
    proposal: &mut DraftBlockProposal,
    row: usize,
    candidates: &mut [Candidate],
    uniform: f32,
) {
    let start = row * proposal.top_k;
    let kept_sum: f64 = candidates
        .iter()
        .filter(|candidate| candidate.kept)
        .map(|candidate| candidate.weight)
        .sum();
    if !(kept_sum > 0.0 && kept_sum.is_finite()) {
        return;
    }
    let mut last_kept = None;
    let mut chosen = None;
    let mut cumulative = 0.0_f64;
    for candidate in candidates.iter() {
        let probability = if candidate.kept {
            candidate.weight / kept_sum
        } else {
            0.0
        };
        proposal.q_probs[start + candidate.slot] = probability as f32;
        if candidate.kept {
            last_kept = Some(candidate.slot);
            cumulative += probability;
            if chosen.is_none() && f64::from(uniform) < cumulative {
                chosen = Some(candidate.slot);
            }
        }
    }
    let Some(chosen) = chosen.or(last_kept) else {
        return;
    };
    proposal.proposals[row] = proposal.candidate_ids[start + chosen];
    for candidate in candidates.iter_mut() {
        candidate.kept = false;
    }
}

/// Applies `filter` to every sampled row and resamples its proposal token.
///
/// Rows whose weights are unusable are left unchanged so the caller's original
/// kernel proposal remains valid. `uniforms` must have one value per row.
pub(super) fn filter_proposals(
    proposal: &mut DraftBlockProposal,
    filter: ProposalFilter,
    uniforms: &[f32],
) -> Result<(), ModelError> {
    if !filter.is_active() {
        return Ok(());
    }
    let top_k = proposal.top_k;
    if top_k == 0 {
        return Err(ModelError::InvalidInput(
            "dflash2 proposal filter requires positive top_k".to_string(),
        ));
    }
    let rows = proposal.rows();
    if uniforms.len() != rows {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 proposal filter uniforms length {} must equal {rows}",
            uniforms.len()
        )));
    }
    let expected = rows
        .checked_mul(top_k)
        .ok_or_else(|| ModelError::InvalidInput("dflash2 proposal rows overflow".to_string()))?;
    if proposal.candidate_ids.len() < expected || proposal.q_probs.len() < expected {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 proposal candidate/q lengths {}/{} are smaller than {expected}",
            proposal.candidate_ids.len(),
            proposal.q_probs.len()
        )));
    }
    let mut candidates: Vec<Candidate> = Vec::with_capacity(top_k);
    for (row, &uniform) in uniforms.iter().enumerate() {
        if !uniform.is_finite() || !(0.0..1.0).contains(&uniform) {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 proposal uniform[{row}]={uniform} must be in [0, 1)"
            )));
        }
        let start = row * top_k;
        candidates.clear();
        let mut total = 0.0_f64;
        for slot in 0..top_k {
            let weight = proposal.q_probs[start + slot];
            if weight.is_finite() && weight > 0.0 {
                total += f64::from(weight);
                candidates.push(Candidate {
                    slot,
                    id: proposal.candidate_ids[start + slot],
                    weight: f64::from(weight),
                    kept: false,
                });
            }
        }
        if apply_rank_filter(&mut candidates, total, filter) == 0 {
            for candidate in candidates.iter_mut() {
                candidate.kept = false;
            }
            continue;
        }
        resample_row(proposal, row, &mut candidates, uniform);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ProposalFilter, filter_proposals};
    use crate::runtime::DraftBlockProposal;

    fn proposal(rows: usize, candidates: &[u32], q: &[f32]) -> DraftBlockProposal {
        let top_k = candidates.len() / rows;
        let proposals = (0..rows).map(|row| candidates[row * top_k]).collect();
        DraftBlockProposal {
            proposals,
            candidate_ids: candidates.to_vec(),
            q_probs: q.to_vec(),
            top_k,
        }
    }

    #[test]
    fn invalid_filter_is_identity() {
        let mut block = proposal(1, &[10, 11, 12], &[0.6, 0.3, 0.1]);
        let before = block.clone();
        filter_proposals(&mut block, ProposalFilter::NONE, &[0.2]).expect("identity");
        assert_eq!(block, before);
        filter_proposals(&mut block, ProposalFilter::new(f32::NAN, 0), &[0.2]).expect("nan");
        assert_eq!(block, before);
        filter_proposals(&mut block, ProposalFilter::new(1.5, 0), &[0.2]).expect(">1");
        assert_eq!(block, before);
    }

    #[test]
    fn top_p_truncates_tail_and_renormalizes_q() {
        let mut block = proposal(1, &[10, 11, 12], &[0.6, 0.3, 0.1]);
        // 0.6 + 0.3 >= 0.85 -> keep first two only.
        filter_proposals(&mut block, ProposalFilter::new(0.85, 0), &[0.2]).expect("filter");
        assert_eq!(block.q_probs, vec![0.6 / 0.9, 0.3 / 0.9, 0.0]);
        assert_eq!(block.proposals, vec![10]);
        // Uniform 0.19 lies in the kept cumulative 0.666, still token 10.
        let mut block = proposal(1, &[10, 11, 12], &[0.6, 0.3, 0.1]);
        filter_proposals(&mut block, ProposalFilter::new(0.85, 0), &[0.7]).expect("filter");
        assert_eq!(block.proposals, vec![11], "resampled from filtered q");
    }

    #[test]
    fn top_p_keeps_probability_ties_at_boundary() {
        let mut block = proposal(1, &[10, 11, 12, 13], &[0.5, 0.2, 0.2, 0.1]);
        filter_proposals(&mut block, ProposalFilter::new(0.7, 0), &[0.95]).expect("filter");
        assert_eq!(block.q_probs[3], 0.0);
        let kept: f32 = block.q_probs[..3].iter().sum();
        assert!((kept - 1.0).abs() < 1e-6);
        assert_eq!(block.proposals, vec![12]);
    }

    #[test]
    fn top_k_cap_applies_before_top_p() {
        let mut block = proposal(1, &[10, 11, 12], &[0.6, 0.3, 0.1]);
        // top_k=2 keeps 10/11; top_p=0.65 keeps 0.6/0.9 -> only 10.
        filter_proposals(&mut block, ProposalFilter::new(0.65, 2), &[0.5]).expect("filter");
        assert_eq!(block.q_probs, vec![1.0, 0.0, 0.0]);
        assert_eq!(block.proposals, vec![10]);
    }

    #[test]
    fn invalid_uniform_is_rejected() {
        let mut block = proposal(1, &[10, 11], &[0.5, 0.5]);
        assert!(filter_proposals(&mut block, ProposalFilter::new(0.9, 0), &[1.0]).is_err());
        assert!(filter_proposals(&mut block, ProposalFilter::new(0.9, 0), &[]).is_err());
    }
}
