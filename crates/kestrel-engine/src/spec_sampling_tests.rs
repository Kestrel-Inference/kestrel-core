// SPDX-License-Identifier: Apache-2.0

use super::{
    TokenDistribution, accept_proposal, accept_uniform, argmax_token, bonus_uniform,
    fill_proposal_uniforms, proposal_distribution, proposal_uniform, rejection_token,
    residual_distribution, residual_uniform, splitmix64, target_distribution,
    target_distribution_from_topk, verify_speculative_rows, verify_speculative_rows_with_targets,
};
use crate::thinking::ThinkingState;
use crate::types::{EngineError, SamplingParams, ThinkingBudget};

fn params(temperature: f32, top_p: f32, top_k: u32, min_p: f32, seed: u64) -> SamplingParams {
    SamplingParams {
        temperature,
        top_p,
        top_k,
        min_p,
        seed,
    }
}

fn sampled(seed: u64) -> SamplingParams {
    params(1.0, 1.0, 0, 0.0, seed)
}

#[test]
fn proposal_uniforms_are_deterministic_and_domain_separated() {
    let seed = 0x1234_5678_9ABC_DEF0u64;
    let mut first = Vec::new();
    fill_proposal_uniforms(seed, 3, 5, &mut first);
    let mut second = Vec::new();
    fill_proposal_uniforms(seed, 3, 5, &mut second);
    assert_eq!(first, second);
    for (row, &value) in first.iter().enumerate() {
        assert_eq!(value, proposal_uniform(seed, 3, row));
        assert!((0.0..1.0).contains(&value));
    }
    assert_ne!(first[0], first[1]);
    assert_ne!(proposal_uniform(seed, 3, 0), proposal_uniform(seed, 4, 0));

    let a = accept_uniform(seed, 3, 0);
    let r = residual_uniform(seed, 3, 0);
    let b = bonus_uniform(seed, 3, 0);
    assert!((0.0..1.0).contains(&a));
    assert!((0.0..1.0).contains(&r));
    assert!((0.0..1.0).contains(&b));
    assert_ne!(a, r);
    assert_ne!(a, b);
    assert_ne!(r, b);
    assert_eq!(a, accept_uniform(seed, 3, 0));
    assert_ne!(a, accept_uniform(seed, 3, 1));
    assert_eq!(splitmix64(0), splitmix64(0));
}

#[test]
fn accept_boundary_q_zero_and_residual_semantics() {
    let target = TokenDistribution {
        ids: vec![0, 1, 2],
        probs: vec![0.5, 0.3, 0.2],
    };
    // Equal support probabilities always accept.
    let proposal = TokenDistribution {
        ids: vec![0, 1, 2],
        probs: vec![0.5, 0.3, 0.2],
    };
    assert!(accept_proposal(&target, &proposal, 0, 0.999_999));
    assert!(accept_proposal(&target, &proposal, 1, 0.0));
    // p_d = 0.2, q_d = 0.4: accept iff u * 0.4 < 0.2.
    let proposal = TokenDistribution {
        ids: vec![2],
        probs: vec![0.4],
    };
    assert!(!accept_proposal(&target, &proposal, 2, 0.5));
    assert!(accept_proposal(&target, &proposal, 2, 0.499_999));
    // q_d == 0 rejects even when target mass is large.
    assert!(!accept_proposal(
        &target,
        &TokenDistribution::empty(),
        0,
        0.0
    ));
    assert!(!accept_proposal(&target, &proposal, 0, 0.0));

    // Residual norm(max(0, p - q)).
    let residual = residual_distribution(&target, &proposal);
    assert_eq!(residual.ids, vec![0, 1]);
    assert!((residual.probs[0] - 0.5 / 0.8).abs() < 1e-12);
    assert!((residual.probs[1] - 0.3 / 0.8).abs() < 1e-12);
    // When p <= q everywhere the residual mass is zero and falls back to p.
    let dominant = TokenDistribution {
        ids: vec![0, 1, 2],
        probs: vec![0.9, 0.9, 0.9],
    };
    let fallback = residual_distribution(&target, &dominant);
    assert_eq!(fallback, target);
    // Degenerate q=0 residual is p.
    assert_eq!(
        residual_distribution(&target, &TokenDistribution::empty()),
        target
    );
}

#[test]
fn proposal_distribution_normalizes_and_aggregates_duplicates() {
    let q = proposal_distribution(&[3, 1, 3, 2], &[0.2, 0.1, 0.3, 0.4]).expect("q");
    assert_eq!(q.ids, vec![1, 2, 3]);
    assert!((q.prob(3) - 0.5).abs() < 1e-6);
    assert!((q.prob(2) - 0.4).abs() < 1e-6);
    assert!((q.prob(1) - 0.1).abs() < 1e-6);
    assert!((q.total() - 1.0).abs() < 1e-6);

    // Non-finite/non-positive weights are ignored; all-invalid is empty.
    let filtered = proposal_distribution(&[4, 5, 6, 7], &[f32::NAN, -1.0, 0.0, 2.0]).expect("q");
    assert_eq!(filtered.ids, vec![7]);
    assert_eq!(filtered.probs, vec![1.0]);
    let empty = proposal_distribution(&[1, 2], &[0.0, f32::INFINITY]).expect("q");
    assert!(empty.ids.is_empty());
    assert_eq!(empty.sample(0.5), 0);
    assert!(matches!(
        proposal_distribution(&[1, 2], &[0.5]),
        Err(EngineError::InvalidArgument(_))
    ));
}

#[test]
fn target_filter_matches_canonical_min_p_top_k_top_p_and_ties() {
    let p = sampled(0);
    // Equal logits: top_p keeps all boundary-probability ties.
    let equal = target_distribution(&[0.0, 0.0, 0.0], &params(1.0, 0.1, 0, 0.0, 0), None);
    assert_eq!(equal.ids, vec![0, 1, 2]);
    for prob in &equal.probs {
        assert!((prob - 1.0 / 3.0).abs() < 1e-12);
    }
    // top_k=2 with equal logits keeps lowest ids.
    let top2 = target_distribution(&[0.0, 0.0, 0.0], &params(1.0, 1.0, 2, 0.0, 0), None);
    assert_eq!(top2.ids, vec![0, 1]);
    assert!((top2.prob(0) - 0.5).abs() < 1e-12);
    assert_eq!(top2.prob(2), 0.0);
    // top_p boundary cuts after the second token and excludes smaller tail.
    let cut = target_distribution(&[2.0, 1.0, 0.0], &params(1.0, 0.7, 0, 0.0, 0), None);
    assert_eq!(cut.ids, vec![0, 1]);
    assert!((cut.total() - 1.0).abs() < 1e-12);
    // min_p keeps the max and tokens whose relative weight >= min_p.
    let min_p = target_distribution(
        &[4.0_f32.ln(), 0.0, 0.0],
        &params(1.0, 1.0, 0, 0.2, 0),
        None,
    );
    assert_eq!(min_p.ids, vec![0, 1, 2]);
    let min_p = target_distribution(
        &[4.0_f32.ln(), 0.0, 0.0],
        &params(1.0, 1.0, 0, 0.5, 0),
        None,
    );
    assert_eq!(min_p.ids, vec![0]);
    assert_eq!(min_p.probs, vec![1.0]);
    // Temperature scales weights.
    let cold = target_distribution(&[1.0, 0.5], &params(0.5, 1.0, 0, 0.0, 0), None);
    let hot = target_distribution(&[1.0, 0.5], &params(2.0, 1.0, 0, 0.0, 0), None);
    assert!(cold.prob(1) < hot.prob(1));
    assert!(cold.prob(0) > hot.prob(0));
    assert_eq!(target_distribution(&[1.0, 2.0], &p, None).ids, vec![0, 1]);
}

#[test]
fn target_filter_excludes_nan_and_handles_infinities_and_greedy_ties() {
    let p = sampled(0);
    let nan = target_distribution(&[f32::NAN, 1.0, f32::NAN], &p, None);
    assert_eq!(nan.ids, vec![1]);
    assert_eq!(nan.probs, vec![1.0]);
    let all_nan = target_distribution(&[f32::NAN, f32::NAN], &p, None);
    assert_eq!(all_nan.ids, vec![0]);
    assert_eq!(all_nan.probs, vec![1.0]);
    let pos_inf = target_distribution(&[f32::INFINITY, 1.0, f32::NEG_INFINITY], &p, None);
    assert_eq!(pos_inf.ids, vec![0]);
    assert_eq!(pos_inf.probs, vec![1.0]);
    let neg_inf = target_distribution(&[f32::NEG_INFINITY, f32::NEG_INFINITY], &p, None);
    assert_eq!(neg_inf.ids, vec![0, 1]);
    assert!((neg_inf.prob(0) - 0.5).abs() < 1e-12);

    assert_eq!(argmax_token(&[1.0, 3.0, 3.0, 2.0]), 1);
    assert_eq!(argmax_token(&[f32::NAN, 2.0, 2.0]), 1);
    assert_eq!(argmax_token(&[f32::NAN, f32::NAN]), 0);
    assert_eq!(argmax_token(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
    let greedy = target_distribution(&[1.0, 3.0, 3.0, 2.0], &params(0.0, 1.0, 0, 0.0, 0), None);
    assert_eq!(greedy.ids, vec![1]);
    assert_eq!(greedy.probs, vec![1.0]);
}

#[test]
fn forced_thinking_close_is_a_point_mass() {
    let logits = [5.0, 4.0, 3.0];
    let p = target_distribution(&logits, &sampled(0), Some(2));
    assert_eq!(p.ids, vec![2]);
    assert_eq!(p.probs, vec![1.0]);
    assert_eq!(p.prob(2), 1.0);
    assert_eq!(p.prob(0), 0.0);

    // Verify loop: forced close overrides the proposal and correction path.
    let proposal = proposal_distribution(&[0], &[1.0]).expect("q");
    assert!(!accept_proposal(&p, &proposal, 0, 0.0));
    assert_eq!(rejection_token(&p, &proposal, 0.99), 2);
    let budget = ThinkingBudget {
        max_tokens: 0,
        close_token: 2,
    };
    let thinking = ThinkingState::new(Some(budget));
    let logits_rows = [5.0, 4.0, 3.0, 5.0, 4.0, 3.0];
    let out = verify_speculative_rows(
        &logits_rows,
        2,
        3,
        &sampled(7),
        &thinking,
        Some(budget),
        7,
        0,
        &[0],
        &[0],
        &[1.0],
        1,
    )
    .expect("verify");
    assert_eq!(out.accepted, 0);
    assert_eq!(out.output_token, 2);
}

#[test]
fn residual_sampling_and_bonus_sampling_are_deterministic() {
    let target = TokenDistribution {
        ids: vec![0, 1],
        probs: vec![0.6, 0.4],
    };
    let proposal = TokenDistribution {
        ids: vec![0],
        probs: vec![1.0],
    };
    // Residual is point mass on 1.
    for step in 0..16 {
        let u = (step as f64 + 0.5) / 16.0;
        assert_eq!(rejection_token(&target, &proposal, u), 1);
    }
    let sample0 = target.sample(0.59);
    let sample1 = target.sample(0.61);
    assert_eq!(sample0, 0);
    assert_eq!(sample1, 1);
    assert_eq!(target.sample(0.0), 0);
    assert_eq!(target.sample(0.999_999), 1);
    assert_eq!(TokenDistribution::empty().sample(0.5), 0);
}

fn empirical_histogram(outcomes: &[u32], vocab: usize) -> Vec<f64> {
    let total = outcomes.len() as f64;
    let mut counts = vec![0.0; vocab];
    for &token in outcomes {
        counts[token as usize] += 1.0;
    }
    counts.into_iter().map(|count| count / total).collect()
}

#[test]
fn rejection_sampler_marginal_matches_exact_target_and_acceptance_rate() {
    let vocab = 6usize;
    let logits = [1.2, 0.2, 0.7, -0.3, 0.9, 0.0];
    let p = sampled(0xDEAD_BEEF);
    let target = target_distribution(&logits, &p, None);
    let proposal =
        proposal_distribution(&[0, 1, 2, 3, 4, 5], &[0.35, 0.25, 0.15, 0.10, 0.10, 0.05])
            .expect("q");
    let trials = 40_000usize;
    let mut outcomes = Vec::with_capacity(trials);
    let mut accepted = 0usize;
    for trial in 0..trials {
        let seed = splitmix64(trial as u64 ^ 0x5EED_1234);
        let draft = proposal.sample(((seed >> 11) as f64) / 9_007_199_254_740_992.0);
        let accept_u = ((splitmix64(seed.wrapping_add(1)) >> 11) as f64) / 9_007_199_254_740_992.0;
        let residual_u =
            ((splitmix64(seed.wrapping_add(2)) >> 11) as f64) / 9_007_199_254_740_992.0;
        if accept_proposal(&target, &proposal, draft, accept_u) {
            accepted += 1;
            outcomes.push(draft);
        } else {
            outcomes.push(rejection_token(&target, &proposal, residual_u));
        }
    }
    let empirical = empirical_histogram(&outcomes, vocab);
    let tv: f64 = 0.5
        * empirical
            .iter()
            .enumerate()
            .map(|(token, &observed)| (observed - target.prob(token as u32)).abs())
            .sum::<f64>();
    assert!(
        tv < 0.03,
        "TV distance {tv} too large; empirical={empirical:?}"
    );
    let expected_accept: f64 = (0..vocab)
        .map(|token| target.prob(token as u32).min(proposal.prob(token as u32)))
        .sum();
    let observed_accept = accepted as f64 / trials as f64;
    assert!(
        (observed_accept - expected_accept).abs() < 0.025,
        "acceptance rate {observed_accept} vs {expected_accept}"
    );
}

#[test]
fn verify_rows_first_token_marginal_matches_target_and_counts() {
    let vocab = 5usize;
    let row_logits = [0.9, 0.1, 0.6, -0.4, 0.3, 0.8, 0.0, 0.5, 0.2, 0.4];
    let p = params(1.0, 1.0, 0, 0.0, 0xCAFE);
    let target_row0 = target_distribution(&row_logits[..vocab], &p, None);
    let candidate_ids = [0u32, 2, 3, 4];
    let q_probs = [0.4f32, 0.2, 0.2, 0.2];
    let q_row = proposal_distribution(&candidate_ids, &q_probs).expect("q");
    let trials = 30_000usize;
    let mut first_tokens = Vec::with_capacity(trials);
    for trial in 0..trials {
        let seed = 0x1000 + trial as u64 * 17;
        let draft = q_row.sample(proposal_uniform(seed, 0, 0) as f64);
        let proposal_tokens = [draft];
        let thinking = ThinkingState::new(None);
        let outcome = verify_speculative_rows(
            &row_logits,
            2,
            vocab,
            &p,
            &thinking,
            None,
            seed,
            0,
            &proposal_tokens,
            &candidate_ids,
            &q_probs,
            4,
        )
        .expect("verify");
        assert!(outcome.accepted <= 1);
        let first = if outcome.accepted == 1 {
            proposal_tokens[0]
        } else {
            outcome.output_token
        };
        first_tokens.push(first);
    }
    let empirical = empirical_histogram(&first_tokens, vocab);
    let tv: f64 = 0.5
        * empirical
            .iter()
            .enumerate()
            .map(|(token, &observed)| (observed - target_row0.prob(token as u32)).abs())
            .sum::<f64>();
    assert!(
        tv < 0.03,
        "verify first-token TV {tv} empirical={empirical:?}"
    );
}

#[test]
fn verify_rows_reports_accept_count_correction_and_bonus() {
    let p = sampled(11);
    // Row 0 strongly prefers token 0; row 1 rules out token 1.
    let logits = [10.0, 0.0, 0.0, 0.0, 10.0, f32::NEG_INFINITY, 0.0, 0.0];
    let thinking = ThinkingState::new(None);
    // Proposal 0 accepted; proposal 1 rejected -> correction path.
    let out = verify_speculative_rows(
        &logits,
        2,
        4,
        &p,
        &thinking,
        None,
        11,
        0,
        &[0, 1],
        &[0, 1, 0, 1],
        &[0.5, 0.5, 0.5, 0.5],
        2,
    )
    .expect("verify");
    assert_eq!(out.accepted, 1);
    assert_eq!(out.output_token, 0);

    let rejected = verify_speculative_rows(
        &[
            10.0,
            0.0,
            0.0,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            10.0,
            0.0,
            10.0,
            0.0,
            0.0,
        ],
        3,
        4,
        &p,
        &thinking,
        None,
        11,
        0,
        &[0, 1],
        &[0, 1, 0, 1],
        &[0.5, 0.5, 0.5, 0.5],
        2,
    )
    .expect("verify");
    assert_eq!(rejected.accepted, 1);
    assert_eq!(rejected.output_token, 3);

    // All accepted -> bonus from last row (row 2 prefers token 1).
    let logits_all = [
        10.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0,
    ];
    let out = verify_speculative_rows(
        &logits_all,
        3,
        4,
        &p,
        &thinking,
        None,
        11,
        0,
        &[0, 1],
        &[0, 1, 0, 1],
        &[0.5, 0.5, 0.5, 0.5],
        2,
    )
    .expect("verify");
    assert_eq!(out.accepted, 2);
    assert_eq!(out.output_token, 1);
}

#[test]
fn verify_rows_validates_shapes() {
    let p = sampled(0);
    let thinking = ThinkingState::new(None);
    let err = verify_speculative_rows(
        &[0.0; 8],
        3,
        4,
        &p,
        &thinking,
        None,
        0,
        0,
        &[0, 1],
        &[0, 1],
        &[0.5, 0.5],
        4,
    );
    assert!(matches!(err, Err(EngineError::InvalidArgument(_))));
    let err = verify_speculative_rows(
        &[0.0; 12],
        3,
        4,
        &p,
        &thinking,
        None,
        0,
        0,
        &[0, 1],
        &[0, 1],
        &[0.5, 0.5],
        2,
    );
    assert!(matches!(err, Err(EngineError::InvalidArgument(_))));
}

#[path = "spec_sampling_tests_distribution.rs"]
mod distribution;
