// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::spec_sampling::SparseProposalBlock;

fn reference_target_distribution(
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
        let value = f64::from(logit);
        if value > max_logit {
            max_logit = value;
        }
    }
    if !any_valid {
        return TokenDistribution::delta(0);
    }
    let temperature = f64::from(sampling.temperature);
    let min_p = f64::from(sampling.min_p);
    let mut indices = Vec::with_capacity(vocab);
    let mut probabilities = vec![0.0f64; vocab];
    let mut sum = 0.0f64;
    for (index, &logit) in (0..=u32::MAX).zip(logits) {
        if logit.is_nan() {
            continue;
        }
        let value = f64::from(logit);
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
            if cumulative >= f64::from(sampling.top_p) {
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

fn assert_distribution_close(
    actual: &TokenDistribution,
    expected: &TokenDistribution,
    label: &str,
) {
    assert_eq!(actual.ids, expected.ids, "{label}: ids");
    assert_eq!(actual.probs.len(), expected.probs.len(), "{label}: lengths");
    for (index, (&got, &want)) in actual.probs.iter().zip(&expected.probs).enumerate() {
        assert!(
            (got - want).abs() <= 1e-12,
            "{label}[{index}]: prob {got} vs {want}"
        );
    }
    if !actual.ids.is_empty() {
        assert!((actual.total() - 1.0).abs() < 1e-12, "{label}: total");
    }
}

#[test]
fn sparse_target_distribution_matches_reference_for_truncation_ties_nan_and_infinities() {
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next = move || {
        state = splitmix64(state);
        ((state >> 40) as f32) / 16_777_216.0
    };
    for len in [0usize, 1, 2, 3, 7, 33, 257] {
        let mut logits: Vec<f32> = (0..len).map(|_| (next() - 0.5) * 8.0).collect();
        if len >= 4 {
            logits[0] = f32::NAN;
            logits[1] = 2.0;
            logits[2] = 2.0;
            logits[3] = 1.75;
        }
        if len >= 8 {
            logits[len - 1] = f32::NEG_INFINITY;
            logits[0] = f32::NAN;
        }
        for (top_k, top_p, temperature, min_p) in [
            (0u32, 1.0f32, 1.0f32, 0.0f32),
            (20, 0.95, 0.6, 0.0),
            (5, 0.5, 0.6, 0.0),
            (1, 1.0, 0.6, 0.0),
            (3, 0.1, 1.0, 0.0),
            (20, 0.95, 0.6, 0.05),
            (0, 0.9, 0.6, 0.0),
        ] {
            let sampling = params(temperature, top_p, top_k, min_p, 7);
            let expected = reference_target_distribution(&logits, &sampling, None);
            let actual = target_distribution(&logits, &sampling, None);
            assert_distribution_close(
                &actual,
                &expected,
                &format!("len={len} top_k={top_k} top_p={top_p} t={temperature} min_p={min_p}"),
            );
        }
    }
    let ties = target_distribution(&[3.0, 3.0, 3.0, 2.0], &params(0.6, 0.9, 20, 0.0, 0), None);
    assert_eq!(ties.ids, vec![0, 1, 2]);
    let positive_inf = target_distribution(
        &[f32::INFINITY, 4.0, f32::INFINITY],
        &params(1.0, 1.0, 2, 0.0, 0),
        None,
    );
    assert_eq!(positive_inf.ids, vec![0, 2]);
    assert!((positive_inf.prob(0) - 0.5).abs() < 1e-12);
    let underflow = target_distribution(
        &[1000.0, -1000.0, -1001.0, -1002.0],
        &params(0.5, 1.0, 2, 0.0, 0),
        None,
    );
    let underflow_ref = reference_target_distribution(
        &[1000.0, -1000.0, -1001.0, -1002.0],
        &params(0.5, 1.0, 2, 0.0, 0),
        None,
    );
    assert_distribution_close(&underflow, &underflow_ref, "underflow");
}

#[test]
fn sparse_target_distribution_handles_large_vocab_equivalence_and_determinism() {
    let vocab = 16_384usize;
    let mut state = 0xCAFE_BABE_1234_5678u64;
    let logits: Vec<f32> = (0..vocab)
        .map(|index| {
            state = splitmix64(state ^ index as u64);
            let unit = ((state >> 11) as f64) / 9_007_199_254_740_992.0;
            (-10.0 + unit * 12.0) as f32
        })
        .collect();
    let sampling = params(0.6, 0.95, 20, 0.0, 0);
    let first = target_distribution(&logits, &sampling, None);
    let second = target_distribution(&logits, &sampling, None);
    assert_eq!(first, second);
    assert!(first.ids.len() <= 20);
    assert!((first.total() - 1.0).abs() < 1e-12);
    // Reference for this size is still cheap enough to pin exact semantics.
    let expected = reference_target_distribution(&logits, &sampling, None);
    assert_distribution_close(&first, &expected, "large vocab");
}

#[test]
fn deterministic_verify_rows_align_candidates_and_truncated_target_support() {
    let vocab = 8usize;
    let sampling = params(0.6, 1.0, 2, 0.0, 0x5EED);
    let thinking = ThinkingState::new(None);
    // Row 0: target support {2, 7}; proposal 7 matches target high mass.
    // Row 1: target support {4, 5}; candidate row contains proposal 3 with
    // high q but zero target support, forcing a residual correction.
    // Row 2: bonus row.
    let mut logits = vec![-20.0f32; 3 * vocab];
    logits[7] = 10.0;
    logits[2] = 6.0;
    logits[vocab + 4] = 10.0;
    logits[vocab + 5] = 6.0;
    logits[2 * vocab + 6] = 10.0;
    logits[2 * vocab + 1] = 6.0;
    let proposals = [7u32, 3u32];
    let candidate_ids = [
        7u32, 2, 0, 1, // row 0
        3, 4, 5, 6, // row 1
    ];
    let q_probs = [
        0.6f32, 0.25, 0.1, 0.05, // row 0: q(7)=0.6 <= p(7)
        0.9, 0.05, 0.03, 0.02, // row 1: q(3)=0.9 > p(3)=0
    ];
    let row0_target = target_distribution(&logits[..vocab], &sampling, None);
    let row0_q = proposal_distribution(&candidate_ids[..4], &q_probs[..4]).expect("q0");
    assert!(row0_target.prob(7) >= row0_q.prob(7), "row 0 must accept");
    let row1_target = target_distribution(&logits[vocab..2 * vocab], &sampling, None);
    let row1_q = proposal_distribution(&candidate_ids[4..8], &q_probs[4..8]).expect("q1");
    assert_eq!(row1_target.prob(3), 0.0);
    assert!(row1_q.prob(3) > 0.0, "row 1 must reject");
    let expected_residual =
        rejection_token(&row1_target, &row1_q, residual_uniform(sampling.seed, 0, 1));
    assert_eq!(expected_residual, 4);
    let expected_bonus = row2_bonus(&logits[2 * vocab..], &sampling, sampling.seed);
    let outcome = verify_speculative_rows(
        &logits,
        3,
        vocab,
        &sampling,
        &thinking,
        None,
        sampling.seed,
        0,
        &proposals,
        &candidate_ids,
        &q_probs,
        4,
    )
    .expect("verify");
    assert_eq!(outcome.accepted, 1);
    assert_eq!(outcome.output_token, expected_residual);
    // All accepted path reaches the bonus row.
    let mut accept_logits = logits.clone();
    accept_logits[vocab + 3] = 19.7; // give proposal 3 target mass above its q
    accept_logits[vocab + 4] = 20.0;
    let mut q_accept = q_probs;
    q_accept[4] = 0.01;
    q_accept[5] = 0.8;
    q_accept[6] = 0.09;
    q_accept[7] = 0.1;
    let outcome = verify_speculative_rows(
        &accept_logits,
        3,
        vocab,
        &sampling,
        &thinking,
        None,
        sampling.seed,
        0,
        &proposals,
        &candidate_ids,
        &q_accept,
        4,
    )
    .expect("verify all accepted");
    assert_eq!(outcome.accepted, 2);
    assert_eq!(outcome.output_token, expected_bonus);
}

fn row2_bonus(logits: &[f32], sampling: &SamplingParams, seed: u64) -> u32 {
    target_distribution(logits, sampling, None).sample(bonus_uniform(seed, 0, 2))
}

fn topk_entries(logits: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, value)| !value.is_nan())
        .map(|(index, &value)| (index as u32, value))
        .collect();
    pairs.sort_unstable_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    pairs.truncate(k);
    (
        pairs.iter().map(|&(id, _)| id).collect(),
        pairs.iter().map(|&(_, value)| value).collect(),
    )
}

#[test]
fn target_distribution_from_topk_is_identical_to_full_logits_path() {
    let mut state = 0xDEAD_BEEF_1234_5678u64;
    let mut next = move || {
        state = splitmix64(state);
        let unit = ((state >> 11) as f64) / 9_007_199_254_740_992.0;
        (-6.0 + unit * 12.0) as f32
    };
    for len in [1usize, 2, 3, 8, 37, 256] {
        let mut logits: Vec<f32> = (0..len).map(|_| next()).collect();
        if len >= 6 {
            logits[2] = logits[1];
            logits[4] = 3.25;
            logits[5] = 3.25;
        }
        for sampling in [
            params(0.6, 0.95, (len.min(20)) as u32, 0.0, 7),
            params(1.0, 1.0, len as u32, 0.0, 9),
            params(0.25, 0.5, 1, 0.0, 11),
            params(2.0, 0.8, (len.min(5)) as u32, 0.0, 13),
        ] {
            let k = sampling.top_k as usize;
            let (ids, values) = topk_entries(&logits, k);
            let expected = target_distribution(&logits, &sampling, None);
            let actual = target_distribution_from_topk(&ids, &values, &sampling)
                .expect("topk reconstruction must stay exact");
            assert_eq!(
                actual, expected,
                "len={len} k={k} t={} p={}",
                sampling.temperature, sampling.top_p
            );
        }
    }
}

#[test]
fn target_distribution_from_topk_rejects_non_exact_cases() {
    let sampling = params(1.0, 1.0, 2, 0.0, 0);
    assert!(target_distribution_from_topk(&[1, 2], &[2.0, 1.0], &sampling).is_some());
    // Duplicate ids, length mismatch, unbounded top_k, min_p, non-finite logits
    // and weight underflow all require the full-logits fallback.
    assert!(target_distribution_from_topk(&[1, 1], &[2.0, 1.0], &sampling).is_none());
    assert!(target_distribution_from_topk(&[1], &[2.0, 1.0], &sampling).is_none());
    assert!(
        target_distribution_from_topk(&[1, 2], &[2.0, 1.0], &params(1.0, 1.0, 0, 0.0, 0)).is_none()
    );
    assert!(
        target_distribution_from_topk(&[1, 2], &[2.0, 1.0], &params(1.0, 1.0, 2, 0.01, 0))
            .is_none()
    );
    assert!(target_distribution_from_topk(&[1, 2], &[f32::NAN, 1.0], &sampling).is_none());
    assert!(target_distribution_from_topk(&[1, 2], &[f32::INFINITY, 1.0], &sampling).is_none());
    assert!(
        target_distribution_from_topk(&[1, 2], &[1000.0, -1000.0], &params(0.5, 1.0, 2, 0.0, 0))
            .is_none()
    );
}

#[test]
fn verify_rows_with_targets_matches_full_logits_verification() {
    let vocab = 8usize;
    let proposal_top_k = 4usize;
    let sampling = params(0.6, 0.9, 4, 0.0, 0x5EED);
    let thinking = ThinkingState::new(None);
    for trial in 0..32u64 {
        let rows = 4usize;
        let mut logits = vec![0.0f32; rows * vocab];
        let mut state = trial.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for value in &mut logits {
            state = splitmix64(state);
            *value = ((state >> 40) as f32) / 16_777_216.0 * 8.0;
        }
        let mut candidate_ids = Vec::with_capacity(rows * proposal_top_k);
        let mut q_probs = Vec::with_capacity(rows * proposal_top_k);
        for row in 0..rows {
            let (ids, _) = topk_entries(&logits[row * vocab..(row + 1) * vocab], proposal_top_k);
            candidate_ids.extend_from_slice(&ids);
            let mut row_q = Vec::with_capacity(proposal_top_k);
            let mut total = 0.0f32;
            for _ in 0..proposal_top_k {
                state = splitmix64(state);
                let weight = 0.05 + ((state >> 40) as f32) / 16_777_216.0;
                row_q.push(weight);
                total += weight;
            }
            q_probs.extend(row_q.into_iter().map(|weight| weight / total));
        }
        let proposals: Vec<u32> = (0..rows - 1)
            .map(|row| {
                state = splitmix64(state);
                let slot = ((state >> 40) as usize) % proposal_top_k;
                candidate_ids[row * proposal_top_k + slot]
            })
            .collect();
        let full = verify_speculative_rows(
            &logits,
            rows,
            vocab,
            &sampling,
            &thinking,
            None,
            sampling.seed,
            trial as usize,
            &proposals,
            &candidate_ids,
            &q_probs,
            proposal_top_k,
        )
        .expect("full verify");
        let raw_targets: Vec<TokenDistribution> = (0..rows)
            .map(|row| {
                target_distribution(&logits[row * vocab..(row + 1) * vocab], &sampling, None)
            })
            .collect();
        let sparse = verify_speculative_rows_with_targets(
            &raw_targets,
            &thinking,
            None,
            sampling.seed,
            trial as usize,
            &SparseProposalBlock {
                proposals: &proposals,
                candidate_ids: &candidate_ids,
                q_probs: &q_probs,
                top_k: proposal_top_k,
            },
        )
        .expect("target verify");
        assert_eq!(full, sparse, "trial {trial}");
        let topk_targets: Vec<TokenDistribution> = (0..rows)
            .map(|row| {
                let (ids, values) = topk_entries(
                    &logits[row * vocab..(row + 1) * vocab],
                    sampling.top_k as usize,
                );
                target_distribution_from_topk(&ids, &values, &sampling).expect("topk target")
            })
            .collect();
        let from_topk = verify_speculative_rows_with_targets(
            &topk_targets,
            &thinking,
            None,
            sampling.seed,
            trial as usize,
            &SparseProposalBlock {
                proposals: &proposals,
                candidate_ids: &candidate_ids,
                q_probs: &q_probs,
                top_k: proposal_top_k,
            },
        )
        .expect("topk target verify");
        assert_eq!(full, from_topk, "topk trial {trial}");
    }
}
