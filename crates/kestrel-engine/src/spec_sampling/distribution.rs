// SPDX-License-Identifier: Apache-2.0

//! Canonical target sampling distribution construction and canonical target
//! filtering (`temperature`/`min_p`/`top_k`/`top_p`).

use super::{TokenDistribution, argmax_token};
use crate::types::SamplingParams;
use std::cmp::Ordering;

#[derive(Clone, Copy)]
struct Candidate {
    id: u32,
    score: f64,
}

fn candidate_worse(left: &Candidate, right: &Candidate) -> bool {
    match left.score.total_cmp(&right.score) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Equal => left.id > right.id,
        std::cmp::Ordering::Greater => false,
    }
}

fn offer_candidate(heap: &mut Vec<Candidate>, candidate: Candidate, limit: usize) {
    if limit == 0 {
        return;
    }
    if heap.len() < limit {
        heap.push(candidate);
        let mut index = heap.len() - 1;
        while index > 0 {
            let parent = (index - 1) / 2;
            if candidate_worse(&heap[index], &heap[parent]) {
                heap.swap(index, parent);
                index = parent;
            } else {
                break;
            }
        }
        return;
    }
    if !candidate_worse(&heap[0], &candidate) {
        return;
    }
    heap[0] = candidate;
    let mut index = 0usize;
    loop {
        let left = 2 * index + 1;
        if left >= heap.len() {
            break;
        }
        let right = left + 1;
        let worst = if right < heap.len() && candidate_worse(&heap[right], &heap[left]) {
            right
        } else {
            left
        };
        if candidate_worse(&heap[worst], &heap[index]) {
            heap.swap(index, worst);
            index = worst;
        } else {
            break;
        }
    }
}

fn sparse_top_entries(logits: &[f32], limit: usize, temperature: f64) -> Option<Vec<(u32, f64)>> {
    let mut heap: Vec<Candidate> = Vec::with_capacity(limit);
    let mut threshold = f64::NEG_INFINITY;
    for (token, &logit) in (0..=u32::MAX).zip(logits) {
        if logit.is_nan() {
            continue;
        }
        let score = f64::from(logit);
        // Fast reject: only logits at or above the current heap worst can
        // enter. Exact ties stay eligible when their lower id improves the
        // deterministic tie break.
        if heap.len() == limit && score < threshold {
            continue;
        }
        if heap.len() == limit
            && score.partial_cmp(&threshold) == Some(Ordering::Equal)
            && token >= heap[0].id
        {
            continue;
        }
        offer_candidate(&mut heap, Candidate { id: token, score }, limit);
        if heap.len() == limit {
            threshold = heap[0].score;
        }
    }
    if heap.is_empty() {
        return Some(Vec::new());
    }
    let max_logit = heap
        .iter()
        .map(|candidate| candidate.score)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut entries: Vec<(u32, f64)> = heap
        .iter()
        .map(|candidate| {
            let weight = if max_logit == f64::INFINITY {
                if candidate.score == f64::INFINITY {
                    1.0
                } else {
                    0.0
                }
            } else if max_logit == f64::NEG_INFINITY {
                1.0
            } else if candidate.score == f64::NEG_INFINITY {
                0.0
            } else {
                ((candidate.score - max_logit) / temperature).exp()
            };
            (candidate.id, weight)
        })
        .collect();
    if logits.len() > limit
        && entries
            .iter()
            .any(|&(_, weight)| weight <= 0.0 || !weight.is_finite())
    {
        return None;
    }
    entries.sort_unstable_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    Some(entries)
}

fn truncate_sparse_entries(
    entries: Vec<(u32, f64)>,
    sampling: &SamplingParams,
) -> TokenDistribution {
    let kept_sum: f64 = entries.iter().map(|&(_, weight)| weight).sum();
    if !kept_sum.is_finite() || kept_sum <= 0.0 {
        return TokenDistribution::delta(entries.first().map_or(0, |entry| entry.0));
    }
    let keep_count = sparse_top_p_count(&entries, kept_sum, sampling.top_p);
    let total_kept: f64 = entries[..keep_count]
        .iter()
        .map(|&(_, weight)| weight)
        .sum();
    if !total_kept.is_finite() || total_kept <= 0.0 {
        return TokenDistribution::delta(entries.first().map_or(0, |entry| entry.0));
    }
    let mut kept: Vec<(u32, f64)> = entries[..keep_count]
        .iter()
        .filter(|&&(_, weight)| weight > 0.0)
        .map(|&(id, weight)| (id, weight / total_kept))
        .collect();
    if kept.is_empty() {
        return TokenDistribution::delta(entries.first().map_or(0, |entry| entry.0));
    }
    kept.sort_unstable_by_key(|&(id, _)| id);
    TokenDistribution {
        ids: kept.iter().map(|&(id, _)| id).collect(),
        probs: kept.iter().map(|&(_, prob)| prob).collect(),
    }
}

fn sparse_top_p_count(entries: &[(u32, f64)], kept_sum: f64, top_p: f32) -> usize {
    if top_p >= 1.0 {
        return entries.len();
    }
    let mut cumulative = 0.0f64;
    for (position, &(_, weight)) in entries.iter().enumerate() {
        cumulative += weight / kept_sum;
        if cumulative >= f64::from(top_p) {
            let mut keep_count = position + 1;
            while keep_count < entries.len() && entries[keep_count].1 >= weight {
                keep_count += 1;
            }
            return keep_count;
        }
    }
    entries.len()
}

/// Builds the exact target distribution without materializing or sorting the
/// full vocabulary when `top_k` bounds the support.
///
/// The scan keeps the best `top_k` logits (ties broken by lower token id) in
/// a bounded min-heap and evaluates `exp` only for those retained candidates.
/// `min_p > 0`, unbounded `top_k == 0`, non-finite temperatures, and weight
/// underflow cases fall back to the full reference path.
fn sparse_target_distribution(
    logits: &[f32],
    sampling: &SamplingParams,
) -> Option<TokenDistribution> {
    if sampling.min_p != 0.0 {
        return None;
    }
    let limit = usize::try_from(sampling.top_k).ok()?;
    if limit == 0 {
        return None;
    }
    let temperature = f64::from(sampling.temperature);
    if !(temperature > 0.0 && temperature.is_finite()) {
        return None;
    }
    let entries = sparse_top_entries(logits, limit, temperature)?;
    if entries.is_empty() {
        return Some(TokenDistribution::delta(0));
    }
    Some(truncate_sparse_entries(entries, sampling))
}

/// Builds the exact target distribution from a full-vocabulary top-k logit
/// list produced on device (for example by the backend `topk` op).
///
/// `candidate_ids` and `candidate_logits` must be the exact descending
/// `top_k` logits of the row with ties broken by lower token id. Returns
/// `None` when the entries cannot reconstruct the exact canonical
/// distribution (`min_p > 0`, unbounded/mismatched `top_k`, duplicate ids,
/// non-finite values, or weight underflow) so callers fall back to the full
/// logits path. When it returns `Some`, the result is bit-identical to
/// [`target_distribution`] on the full logits row.
pub fn target_distribution_from_topk(
    candidate_ids: &[u32],
    candidate_logits: &[f32],
    sampling: &SamplingParams,
) -> Option<TokenDistribution> {
    if candidate_ids.len() != candidate_logits.len() || candidate_ids.is_empty() {
        return None;
    }
    if sampling.min_p != 0.0 {
        return None;
    }
    let limit = usize::try_from(sampling.top_k).ok()?;
    if limit == 0 || limit != candidate_ids.len() {
        return None;
    }
    let temperature = f64::from(sampling.temperature);
    if !(temperature > 0.0 && temperature.is_finite()) {
        return None;
    }
    let mut ids = candidate_ids.to_vec();
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return None;
    }
    let mut max_logit = f64::NEG_INFINITY;
    for &logit in candidate_logits {
        if !logit.is_finite() {
            return None;
        }
        let value = f64::from(logit);
        if value > max_logit {
            max_logit = value;
        }
    }
    let mut entries: Vec<(u32, f64)> = Vec::with_capacity(limit);
    for (&id, &logit) in candidate_ids.iter().zip(candidate_logits) {
        let weight = ((f64::from(logit) - max_logit) / temperature).exp();
        if !(weight > 0.0 && weight.is_finite()) {
            return None;
        }
        entries.push((id, weight));
    }
    entries.sort_unstable_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    Some(truncate_sparse_entries(entries, sampling))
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
    if let Some(distribution) = sparse_target_distribution(logits, sampling) {
        return distribution;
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
