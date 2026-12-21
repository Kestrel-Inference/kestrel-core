// SPDX-License-Identifier: Apache-2.0

//! Exact Leviathan stochastic speculative rejection sampling helpers.
//!
//! Model-neutral pure-Rust utilities shared by speculative decode loops:
//! canonical target filtering (temperature/min_p/top_k/top_p), proposal
//! normalization with duplicate-id aggregation, exact accept/reject,
//! residual correction and bonus sampling, deterministic domain-separated
//! draw streams, and host logits decoding.

use std::collections::BTreeMap;

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_weights::{decode_to_f32, dtype_size_bytes};

use crate::thinking::ThinkingState;
use crate::types::{EngineError, SamplingParams, ThinkingBudget};

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MUL_A: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MUL_B: u64 = 0x94D0_49BB_1331_11EB;
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;
const TWO_POW_24: f32 = 16_777_216.0;

const SEED_STEP_MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const PROPOSAL_DOMAIN: u64 = 0x5052_4F50_4F53_414C;
const ACCEPT_DOMAIN: u64 = 0xA55E_7710_9B3C_2F1D;
const RESIDUAL_DOMAIN: u64 = 0x52E5_A317_4D8F_9C2B;
const BONUS_DOMAIN: u64 = 0xB05A_5A1D_6E2F_43D7;

/// Deterministic SplitMix64 finalizer used for all speculative draws.
#[inline]
pub fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_MUL_A);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_MUL_B);
    value ^ (value >> 31)
}

#[inline]
fn uniform_from_bits(seed: u64) -> f64 {
    let bits = splitmix64(seed) >> 11;
    (bits as f64) * (1.0 / TWO_POW_53)
}

#[inline]
fn uniform_f32_from_bits(seed: u64) -> f32 {
    let bits = (splitmix64(seed) >> 40) as u32;
    (bits as f32) * (1.0 / TWO_POW_24)
}

/// Builds the domain-separated base seed for one `(round, row)` draw.
#[inline]
fn draw_seed(seed: u64, output_len: usize, row: usize, domain: u64) -> u64 {
    let base = seed
        .wrapping_add((output_len as u64).wrapping_mul(SEED_STEP_MIX))
        .wrapping_add(row as u64);
    base ^ domain
}

/// Uniform `[0, 1)` F32 draw for DFlash2 proposal selection at `row`.
#[inline]
pub fn proposal_uniform(seed: u64, output_len: usize, row: usize) -> f32 {
    uniform_f32_from_bits(draw_seed(seed, output_len, row, PROPOSAL_DOMAIN))
}

/// Fills `out` with deterministic `[0, 1)` proposal uniforms.
pub fn fill_proposal_uniforms(seed: u64, output_len: usize, count: usize, out: &mut Vec<f32>) {
    out.clear();
    out.extend((0..count).map(|row| proposal_uniform(seed, output_len, row)));
}

/// Uniform `[0, 1)` F64 draw for the accept decision at `row`.
#[inline]
pub fn accept_uniform(seed: u64, output_len: usize, row: usize) -> f64 {
    uniform_from_bits(draw_seed(seed, output_len, row, ACCEPT_DOMAIN))
}

/// Uniform `[0, 1)` F64 draw for residual correction sampling at `row`.
#[inline]
pub fn residual_uniform(seed: u64, output_len: usize, row: usize) -> f64 {
    uniform_from_bits(draw_seed(seed, output_len, row, RESIDUAL_DOMAIN))
}

/// Uniform `[0, 1)` F64 draw for bonus sampling at `row`.
#[inline]
pub fn bonus_uniform(seed: u64, output_len: usize, row: usize) -> f64 {
    uniform_from_bits(draw_seed(seed, output_len, row, BONUS_DOMAIN))
}

/// Discrete token distribution with `ids` sorted ascending and positive
/// normalized probabilities aligned with `ids`.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenDistribution {
    pub ids: Vec<u32>,
    pub probs: Vec<f64>,
}

impl TokenDistribution {
    pub fn delta(token: u32) -> Self {
        Self {
            ids: vec![token],
            probs: vec![1.0],
        }
    }

    pub fn empty() -> Self {
        Self {
            ids: Vec::new(),
            probs: Vec::new(),
        }
    }

    pub fn prob(&self, token: u32) -> f64 {
        match self.ids.binary_search(&token) {
            Ok(index) => self.probs.get(index).copied().unwrap_or(0.0),
            Err(_) => 0.0,
        }
    }

    pub fn total(&self) -> f64 {
        self.probs.iter().copied().sum()
    }

    /// Inverse-CDF sample over ascending token ids with strict `prefix > u * total`.
    pub fn sample(&self, uniform: f64) -> u32 {
        let Some(&first) = self.ids.first() else {
            return 0;
        };
        let total = self.total();
        let normalized = if uniform.is_finite() {
            uniform.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if !(total > 0.0 && total.is_finite()) {
            return first;
        }
        let threshold = normalized * total;
        let mut prefix = 0.0f64;
        for (&id, &prob) in self.ids.iter().zip(&self.probs) {
            prefix += prob;
            if prefix > threshold {
                return id;
            }
        }
        self.ids.last().copied().unwrap_or(first)
    }
}

/// Canonical greedy argmax: NaN logits are skipped, ties keep the lowest id.
pub fn argmax_token(logits: &[f32]) -> u32 {
    let mut best_index = 0u32;
    let mut best_value = f32::NEG_INFINITY;
    let mut found = false;
    for (index, &value) in (0..=u32::MAX).zip(logits) {
        if value.is_nan() {
            continue;
        }
        if !found || value > best_value {
            best_value = value;
            best_index = index;
            found = true;
        }
    }
    best_index
}

/// Exact target distribution matching the canonical sampler filter.
///
/// When `forced_token` is set the distribution is a point mass at that token.
/// Greedy (`temperature <= 0` or NaN) returns a point mass at the argmax.
/// Otherwise `min_p`, `top_k`, and `top_p` (with boundary probability ties
/// retained) are applied in canonical order, NaNs excluded, ties broken by
/// lowest id, and probabilities normalized over the kept support.
pub fn target_distribution(
    logits: &[f32],
    sampling: &SamplingParams,
    forced_token: Option<u32>,
) -> TokenDistribution {
    if let Some(token) = forced_token {
        return TokenDistribution::delta(token);
    }
    if sampling.temperature.is_nan() || sampling.temperature <= 0.0 {
        return TokenDistribution::delta(argmax_token(logits));
    }
    let vocab = logits.len();
    let mut max_logit = f64::NEG_INFINITY;
    let mut any_valid = false;
    for &logit in logits {
        if logit.is_nan() {
            continue;
        }
        any_valid = true;
        let value = logit as f64;
        if value > max_logit {
            max_logit = value;
        }
    }
    if !any_valid {
        return TokenDistribution::delta(0);
    }
    let temperature = sampling.temperature as f64;
    let min_p = sampling.min_p as f64;
    let mut indices = Vec::with_capacity(vocab);
    let mut probabilities = vec![0.0f64; vocab];
    let mut sum = 0.0f64;
    for (index, &logit) in (0..=u32::MAX).zip(logits) {
        if logit.is_nan() {
            continue;
        }
        let value = logit as f64;
        let is_max = value >= max_logit;
        let weight = if is_max {
            1.0
        } else if max_logit == f64::INFINITY {
            0.0
        } else {
            ((value - max_logit) / temperature).exp()
        };
        if is_max || weight >= min_p {
            probabilities[index as usize] = weight;
            sum += weight;
            indices.push(index);
        }
    }
    if indices.is_empty() || !(sum > 0.0 && sum.is_finite()) {
        return TokenDistribution::delta(0);
    }
    for &index in &indices {
        probabilities[index as usize] /= sum;
    }
    indices.sort_unstable_by(|&left, &right| {
        probabilities[right as usize]
            .total_cmp(&probabilities[left as usize])
            .then_with(|| left.cmp(&right))
    });
    truncate_distribution(indices, probabilities, sampling)
}

fn truncate_distribution(
    mut indices: Vec<u32>,
    probabilities: Vec<f64>,
    sampling: &SamplingParams,
) -> TokenDistribution {
    let limit = if sampling.top_k == 0 {
        indices.len()
    } else {
        (sampling.top_k as usize).min(indices.len())
    };
    indices.truncate(limit);
    let kept_sum: f64 = indices
        .iter()
        .map(|&index| probabilities[index as usize])
        .sum();
    if !kept_sum.is_finite() || kept_sum <= 0.0 {
        return TokenDistribution::delta(indices[0]);
    }
    let mut keep_count = indices.len();
    if sampling.top_p < 1.0 {
        let mut cumulative = 0.0f64;
        let mut boundary = None;
        for (position, &index) in indices.iter().enumerate() {
            cumulative += probabilities[index as usize] / kept_sum;
            if cumulative >= sampling.top_p as f64 {
                boundary = Some(probabilities[index as usize]);
                keep_count = position + 1;
                break;
            }
        }
        if let Some(boundary_probability) = boundary {
            while keep_count < indices.len()
                && probabilities[indices[keep_count] as usize] >= boundary_probability
            {
                keep_count += 1;
            }
        } else {
            keep_count = indices.len();
        }
    }
    let total_kept: f64 = indices[..keep_count]
        .iter()
        .map(|&index| probabilities[index as usize])
        .sum();
    if !total_kept.is_finite() || total_kept <= 0.0 {
        return TokenDistribution::delta(indices[0]);
    }
    let mut entries: Vec<(u32, f64)> = indices[..keep_count]
        .iter()
        .filter(|&&index| probabilities[index as usize] > 0.0)
        .map(|&index| (index, probabilities[index as usize] / total_kept))
        .collect();
    if entries.is_empty() {
        return TokenDistribution::delta(indices[0]);
    }
    entries.sort_unstable_by_key(|&(id, _)| id);
    TokenDistribution {
        ids: entries.iter().map(|&(id, _)| id).collect(),
        probs: entries.iter().map(|&(_, prob)| prob).collect(),
    }
}

/// Normalizes selector proposal probabilities and aggregates duplicate ids.
///
/// Non-finite and non-positive weights are ignored. A row with no positive
/// finite weight yields an empty distribution, which rejects every draft
/// token and falls back to sampling the exact target distribution.
pub fn proposal_distribution(
    candidate_ids: &[u32],
    q_probs: &[f32],
) -> Result<TokenDistribution, EngineError> {
    if candidate_ids.len() != q_probs.len() {
        return Err(EngineError::InvalidArgument(format!(
            "proposal candidate_ids length {} does not match q_probs length {}",
            candidate_ids.len(),
            q_probs.len()
        )));
    }
    let mut aggregated: BTreeMap<u32, f64> = BTreeMap::new();
    for (&id, &q) in candidate_ids.iter().zip(q_probs) {
        if q.is_finite() && q > 0.0 {
            *aggregated.entry(id).or_insert(0.0) += q as f64;
        }
    }
    let total: f64 = aggregated.values().copied().sum();
    if !(total > 0.0 && total.is_finite()) {
        return Ok(TokenDistribution::empty());
    }
    let mut ids = Vec::with_capacity(aggregated.len());
    let mut probs = Vec::with_capacity(aggregated.len());
    for (id, prob) in aggregated {
        let normalized = prob / total;
        if normalized > 0.0 {
            ids.push(id);
            probs.push(normalized);
        }
    }
    Ok(TokenDistribution { ids, probs })
}

/// Exact Leviathan accept decision for one draft token.
pub fn accept_proposal(
    target: &TokenDistribution,
    proposal: &TokenDistribution,
    draft_token: u32,
    accept_uniform: f64,
) -> bool {
    let p_d = target.prob(draft_token);
    let q_d = proposal.prob(draft_token);
    q_d > 0.0 && (p_d >= q_d || accept_uniform * q_d < p_d)
}

/// Residual distribution `norm(max(0, p - q))`, falling back to `p` when the
/// residual mass is non-positive.
pub fn residual_distribution(
    target: &TokenDistribution,
    proposal: &TokenDistribution,
) -> TokenDistribution {
    let mut ids = Vec::with_capacity(target.ids.len());
    let mut probs = Vec::with_capacity(target.ids.len());
    let mut mass = 0.0f64;
    for (&id, &p) in target.ids.iter().zip(&target.probs) {
        let diff = p - proposal.prob(id);
        if diff > 0.0 && diff.is_finite() {
            ids.push(id);
            probs.push(diff);
            mass += diff;
        }
    }
    if !(mass > 0.0 && mass.is_finite()) || ids.is_empty() {
        return target.clone();
    }
    for prob in &mut probs {
        *prob /= mass;
    }
    TokenDistribution { ids, probs }
}

/// Samples the correction token from `residual_distribution(target, proposal)`.
pub fn rejection_token(
    target: &TokenDistribution,
    proposal: &TokenDistribution,
    uniform: f64,
) -> u32 {
    residual_distribution(target, proposal).sample(uniform)
}

/// Reads `[rows, vocab]` logits into host F32, decoding F32/F16/BF16/FP8.
pub fn read_logits_rows(
    context: &Context,
    stream: &Stream,
    logits: &Buffer,
    dtype: u32,
    rows: usize,
    vocab: usize,
) -> Result<Vec<f32>, EngineError> {
    let elem_size = dtype_size_bytes(dtype)
        .ok_or_else(|| EngineError::InvalidArgument(format!("unsupported logits dtype {dtype}")))?;
    let count = rows.checked_mul(vocab).ok_or_else(|| {
        EngineError::InvalidArgument("logits element count overflows usize".to_string())
    })?;
    let bytes_len = count.checked_mul(elem_size).ok_or_else(|| {
        EngineError::InvalidArgument("logits byte length overflows usize".to_string())
    })?;
    let mut bytes = vec![0u8; bytes_len];
    context
        .copy_d2h(stream, logits, 0, &mut bytes)
        .map_err(|error| EngineError::Backend(error.to_string()))?;
    Ok(decode_to_f32(&bytes, dtype)?)
}

/// Result of exact rejection evaluation over one verify block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeVerifyOutcome {
    /// Accepted proposal count (`0..=proposal_count`).
    pub accepted: usize,
    /// Correction token when `accepted < proposal_count`, otherwise the bonus.
    pub output_token: u32,
}

/// Evaluates a speculative verify block with exact Leviathan rejection.
///
/// `logits_rows` holds `[verify_len, vocab]` F32 target logits; row `j` is the
/// target distribution after the token at verify position `j`. Rows before the
/// bonus row are checked against `proposals[j]` using the corresponding
/// `[candidate_ids, q_probs]` selector row. The thinking state probe advances
/// only along proposals that are actually accepted; forced-close rows use the
/// point-mass target at the close token. Returns the accepted proposal prefix
/// length and the correction/bonus token that follows it.
#[allow(
    clippy::too_many_arguments,
    reason = "Verification aligns target rows with draft candidates and per-request sampling state"
)]
pub fn verify_speculative_rows(
    logits_rows: &[f32],
    verify_len: usize,
    vocab: usize,
    sampling: &SamplingParams,
    thinking: &ThinkingState,
    thinking_budget: Option<ThinkingBudget>,
    seed: u64,
    output_len: usize,
    proposals: &[u32],
    candidate_ids: &[u32],
    q_probs: &[f32],
    top_k: usize,
) -> Result<SpeculativeVerifyOutcome, EngineError> {
    if verify_len == 0 {
        return Err(EngineError::InvalidArgument(
            "speculative verify length must be positive".to_string(),
        ));
    }
    if vocab == 0 {
        return Err(EngineError::InvalidArgument(
            "speculative verify vocab must be positive".to_string(),
        ));
    }
    let expected = verify_len.checked_mul(vocab).ok_or_else(|| {
        EngineError::InvalidArgument("verify logits length overflows usize".to_string())
    })?;
    if logits_rows.len() != expected {
        return Err(EngineError::InvalidArgument(format!(
            "verify logits length {} does not match {verify_len} rows * {vocab} vocab",
            logits_rows.len()
        )));
    }
    let proposal_count = verify_len - 1;
    if proposals.len() < proposal_count {
        return Err(EngineError::InvalidArgument(format!(
            "proposal block has {} rows for {proposal_count} required",
            proposals.len()
        )));
    }
    if proposal_count > 0 && top_k == 0 {
        return Err(EngineError::InvalidArgument(
            "proposal selector top_k must be positive".to_string(),
        ));
    }
    let required_q = proposal_count.checked_mul(top_k).ok_or_else(|| {
        EngineError::InvalidArgument("proposal q length overflows usize".to_string())
    })?;
    if candidate_ids.len() < required_q || q_probs.len() < required_q {
        return Err(EngineError::InvalidArgument(format!(
            "proposal candidate/q lengths {}/{} are smaller than {required_q}",
            candidate_ids.len(),
            q_probs.len()
        )));
    }
    let mut probe = *thinking;
    for (row, (&draft_token, row_logits)) in proposals
        .iter()
        .zip(logits_rows.chunks_exact(vocab))
        .take(proposal_count)
        .enumerate()
    {
        let forced = probe.forced_token(thinking_budget);
        let target = target_distribution(row_logits, sampling, forced);
        let q_start = row * top_k;
        let q_end = q_start + top_k;
        let proposal =
            proposal_distribution(&candidate_ids[q_start..q_end], &q_probs[q_start..q_end])?;
        let u_accept = accept_uniform(seed, output_len, row);
        if accept_proposal(&target, &proposal, draft_token, u_accept) {
            probe.observe(thinking_budget, draft_token);
            continue;
        }
        let u_res = residual_uniform(seed, output_len, row);
        let correction = rejection_token(&target, &proposal, u_res);
        return Ok(SpeculativeVerifyOutcome {
            accepted: row,
            output_token: correction,
        });
    }
    let bonus_logits = logits_rows
        .chunks_exact(vocab)
        .nth(proposal_count)
        .ok_or_else(|| EngineError::Backend("missing speculative bonus logits row".to_string()))?;
    let forced = probe.forced_token(thinking_budget);
    let target = target_distribution(bonus_logits, sampling, forced);
    let u_bonus = bonus_uniform(seed, output_len, proposal_count);
    Ok(SpeculativeVerifyOutcome {
        accepted: proposal_count,
        output_token: target.sample(u_bonus),
    })
}

#[cfg(test)]
#[path = "spec_sampling_tests.rs"]
mod tests;
