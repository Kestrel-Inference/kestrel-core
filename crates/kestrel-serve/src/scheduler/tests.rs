// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::time::{Duration, Instant};

fn entry<'a>(prompt: &'a [u32], enqueued_at: Instant, wait_steps: usize) -> SchedulerEntry<'a> {
    SchedulerEntry {
        prompt,
        enqueued_at,
        wait_steps,
        session_id: 0,
        bypassed_by_long: false,
    }
}

fn base_spec<'a>(
    policy: SchedulePolicy,
    capacity: Option<KvCapacity>,
    resident: &'a [usize],
    recent: &'a [Vec<u32>],
    now: Instant,
) -> SelectionSpec<'a> {
    SelectionSpec {
        policy,
        watermark: AdmissionWatermark::new(1.0),
        lpm_max_wait_steps: DEFAULT_LPM_MAX_WAIT_STEPS,
        max_batch: 8,
        max_sequences: None,
        capacity,
        resident_prefix_tokens: resident,
        recent_prefixes: recent,
        now,
    }
}

#[test]
fn schedule_policy_parses_aliases_and_renders_canonical_names() {
    assert_eq!(SchedulePolicy::default(), SchedulePolicy::Lpm);
    assert_eq!(SchedulePolicy::Lpm.as_str(), "lpm");
    assert_eq!(SchedulePolicy::Fcfs.as_str(), "fcfs");
    for (raw, expected) in [
        ("lpm", SchedulePolicy::Lpm),
        ("LPM", SchedulePolicy::Lpm),
        ("longest_prefix_match", SchedulePolicy::Lpm),
        ("fcfs", SchedulePolicy::Fcfs),
        ("FIFO", SchedulePolicy::Fcfs),
        (" fcfs ", SchedulePolicy::Fcfs),
    ] {
        assert_eq!(
            SchedulePolicy::parse_str(raw).expect("parse policy"),
            expected
        );
    }
    let error = SchedulePolicy::parse_str("bogus").expect_err("unknown policy must fail");
    assert!(
        error.to_string().contains("unsupported schedule policy"),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("bogus"));
}

#[test]
fn admission_watermark_clamps_and_reserves_like_upstream() {
    assert_eq!(AdmissionWatermark::default().conservativeness(), 1.0);
    assert_eq!(AdmissionWatermark::new(f32::NAN).conservativeness(), 1.0);
    assert_eq!(
        AdmissionWatermark::new(f32::INFINITY).conservativeness(),
        1.0
    );
    assert_eq!(AdmissionWatermark::new(-1.0).conservativeness(), 0.0);
    assert_eq!(AdmissionWatermark::new(5.0).conservativeness(), 4.0);

    let mut watermark = AdmissionWatermark::new(1.0);
    watermark.set_conservativeness(f32::NAN);
    assert_eq!(watermark.conservativeness(), 1.0);
    watermark.set_conservativeness(-3.0);
    assert_eq!(watermark.conservativeness(), 0.0);
    watermark.set_conservativeness(9.0);
    assert_eq!(watermark.conservativeness(), 4.0);

    let conservative = AdmissionWatermark::new(2.0);
    assert_eq!(conservative.reserved_blocks(0, 64), 0);
    assert_eq!(conservative.reserved_blocks(1, 31), 0);
    assert_eq!(conservative.reserved_blocks(1, 0), 0);
    assert_eq!(conservative.reserved_blocks(1, 64), 4);

    let default = AdmissionWatermark::new(1.0);
    assert_eq!(default.reserved_blocks(0, 64), 0);
    assert_eq!(default.reserved_blocks(1, 64), 2);
    assert_eq!(default.reserved_blocks(2, 64), 4);
    assert_eq!(default.reserved_blocks(3, 64), 6);
    assert_eq!(default.reserved_blocks(5, 64), 8);
    assert_eq!(default.reserved_blocks(1, 32), 2);
    assert_eq!(default.reserved_blocks(3, 32), 4);
    assert_eq!(default.reserved_blocks(1, 31), 0);

    let fractional = AdmissionWatermark::new(1.25);
    assert_eq!(fractional.reserved_blocks(1, 64), 3);
    assert_eq!(AdmissionWatermark::new(0.0).reserved_blocks(100, 64), 0);
}

#[test]
fn scheduler_policy_config_defaults_and_validates_conservativeness() {
    let default = SchedulerPolicyConfig::default();
    assert_eq!(default.policy, SchedulePolicy::Lpm);
    assert_eq!(default.conservativeness, 1.0);
    assert_eq!(default.lpm_max_wait_steps, DEFAULT_LPM_MAX_WAIT_STEPS);

    let config = SchedulerPolicyConfig::new(SchedulePolicy::Fcfs, 2.5).expect("valid config");
    assert_eq!(config.policy, SchedulePolicy::Fcfs);
    assert_eq!(config.conservativeness, 2.5);
    assert_eq!(config.lpm_max_wait_steps, 16);
    assert_eq!(config.watermark().conservativeness(), 2.5);

    for valid in [0.0, 4.0] {
        assert!(SchedulerPolicyConfig::validate_conservativeness(valid).is_ok());
    }
    for invalid in [f32::NAN, f32::INFINITY, -0.1, 4.1] {
        let error = SchedulerPolicyConfig::validate_conservativeness(invalid)
            .expect_err("invalid conservativeness must fail");
        assert!(
            error.contains("conservativeness"),
            "unexpected error: {error}"
        );
    }
}

#[test]
fn common_prefix_len_counts_matching_tokens() {
    assert_eq!(common_prefix_len(&[], &[1, 2]), 0);
    assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 4]), 2);
    assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 3]), 3);
    assert_eq!(common_prefix_len(&[1, 2], &[9, 2]), 0);
}

#[test]
fn fcfs_selects_oldest_arrivals_and_increments_skipped_wait_steps() {
    let base = Instant::now();
    let p0 = [1u32];
    let p1 = [2u32];
    let p2 = [3u32];
    let mut entries = [
        entry(&p0, base + Duration::from_secs(2), 4),
        entry(&p1, base, 0),
        entry(&p2, base + Duration::from_secs(1), 0),
    ];
    let resident = [0usize; 3];
    let recent: Vec<Vec<u32>> = Vec::new();
    let mut spec = base_spec(
        SchedulePolicy::Fcfs,
        None,
        &resident,
        &recent,
        base + Duration::from_secs(3),
    );
    spec.max_batch = 2;
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![1, 2]);
    assert_eq!(outcome.deferred, 1);
    assert_eq!(entries[0].wait_steps, 5);
    assert_eq!(entries[1].wait_steps, 0);
    assert_eq!(entries[2].wait_steps, 0);
}

#[test]
fn lpm_prefers_resident_prefix_then_shared_prefix_then_fifo() {
    let base = Instant::now();
    let now = base + Duration::from_secs(2);

    let cold = [9u32, 9, 9, 9];
    let warm = [1u32, 2, 3, 4];
    let mut entries = [
        entry(&cold, base, 0),
        entry(&warm, base + Duration::from_secs(1), 0),
    ];
    let resident = [0usize, 8];
    let recent: Vec<Vec<u32>> = Vec::new();
    let mut spec = base_spec(SchedulePolicy::Lpm, None, &resident, &recent, now);
    spec.max_batch = 1;
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![1]);
    assert_eq!(entries[0].wait_steps, 1);
    assert_eq!(entries[1].wait_steps, 0);

    let shared_a = [1u32, 2, 3, 4];
    let unrelated = [8u32, 8, 8];
    let shared_b = [1u32, 2, 3, 5];
    let mut entries = [
        entry(&shared_a, base, 0),
        entry(&unrelated, base + Duration::from_secs(1), 0),
        entry(&shared_b, base + Duration::from_secs(2), 0),
    ];
    let resident = [0usize; 3];
    let mut spec = base_spec(SchedulePolicy::Lpm, None, &resident, &recent, now);
    spec.now = base + Duration::from_secs(2);
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![0, 2, 1]);

    let cold = [7u32, 7, 7, 1];
    let recent_match = [1u32, 2, 3, 4];
    let mut entries = [
        entry(&cold, base, 0),
        entry(&recent_match, base + Duration::from_secs(1), 0),
    ];
    let resident = [0usize; 2];
    let recent = vec![vec![1u32, 2, 3, 9]];
    let mut spec = base_spec(SchedulePolicy::Lpm, None, &resident, &recent, now);
    spec.max_batch = 1;
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![1]);
}

#[test]
fn lpm_anti_starvation_prefers_oldest_starved_candidates() {
    let base = Instant::now();
    let cold = [9u32, 9, 9];
    let warm = [1u32, 2, 3];
    let resident = [0usize, 100];
    let recent: Vec<Vec<u32>> = Vec::new();

    let mut entries = [
        entry(&cold, base, DEFAULT_LPM_MAX_WAIT_STEPS),
        entry(&warm, base + Duration::from_secs(1), 0),
    ];
    let mut spec = base_spec(
        SchedulePolicy::Lpm,
        None,
        &resident,
        &recent,
        base + Duration::from_secs(1),
    );
    spec.max_batch = 1;
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![0]);

    let mut entries = [
        entry(&cold, base, 0),
        entry(&warm, base + Duration::from_secs(30), 0),
    ];
    let mut spec = base_spec(
        SchedulePolicy::Lpm,
        None,
        &resident,
        &recent,
        base + Duration::from_secs(31),
    );
    spec.max_batch = 1;
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![0]);

    let older = [8u32];
    let newer = [9u32];
    let mut entries = [
        entry(&newer, base + Duration::from_secs(2), 20),
        entry(&older, base + Duration::from_secs(1), 16),
    ];
    let resident = [0usize; 2];
    let spec = base_spec(
        SchedulePolicy::Lpm,
        None,
        &resident,
        &recent,
        base + Duration::from_secs(2),
    );
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![1, 0]);

    let resident = [0usize, 100];
    let long_cold = vec![9u32; SJF_SHORT_PROMPT_TOKENS + 1];
    let mut entries = [
        entry(&long_cold, base, 15),
        entry(&warm, base + Duration::from_secs(1), 0),
    ];
    let mut spec = base_spec(
        SchedulePolicy::Lpm,
        None,
        &resident,
        &recent,
        base + Duration::from_secs(2),
    );
    spec.max_batch = 1;
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![1]);
}

#[test]
fn watermark_admission_defers_entries_exceeding_free_headroom() {
    let base = Instant::now();
    let small_a = [1u32];
    let large = vec![2u32; 135];
    let small_b = [3u32];
    let small_c = [4u32];
    let small_d = [5u32];
    let mut entries = [
        entry(&small_a, base, 0),
        entry(&large, base + Duration::from_secs(1), 0),
        entry(&small_b, base + Duration::from_secs(2), 0),
        entry(&small_c, base + Duration::from_secs(3), 0),
        entry(&small_d, base + Duration::from_secs(4), 0),
    ];
    let resident = [0usize; 5];
    let recent: Vec<Vec<u32>> = Vec::new();
    let capacity = KvCapacity {
        free_blocks: 10,
        total_blocks: 64,
        block_size: 16,
    };
    let spec = base_spec(
        SchedulePolicy::Fcfs,
        Some(capacity),
        &resident,
        &recent,
        base + Duration::from_secs(5),
    );
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![0, 2, 3]);
    assert_eq!(outcome.deferred, 2);
    assert_eq!(entries[1].wait_steps, 1);
    assert_eq!(entries[4].wait_steps, 1);
    assert_eq!(entries[0].wait_steps, 0);
    assert_eq!(entries[2].wait_steps, 0);
    assert_eq!(entries[3].wait_steps, 0);
}

#[test]
fn watermark_holds_back_second_request_only_when_conservative() {
    let base = Instant::now();
    let one_block = [1u32];
    let six_blocks = vec![2u32; 96];
    let resident = [0usize; 2];
    let recent: Vec<Vec<u32>> = Vec::new();
    let capacity = KvCapacity {
        free_blocks: 8,
        total_blocks: 64,
        block_size: 16,
    };
    for (conservativeness, expected_selected) in [(0.0f32, vec![0, 1]), (2.0f32, vec![0])] {
        let mut entries = [
            entry(&one_block, base, 0),
            entry(&six_blocks, base + Duration::from_secs(1), 0),
        ];
        let mut spec = base_spec(
            SchedulePolicy::Fcfs,
            Some(capacity),
            &resident,
            &recent,
            base + Duration::from_secs(2),
        );
        spec.watermark = AdmissionWatermark::new(conservativeness);
        let outcome = select_batch(&mut entries, &spec);
        assert_eq!(
            outcome.selected, expected_selected,
            "conservativeness {conservativeness} admission mismatch"
        );
    }
}

#[test]
fn watermark_admits_first_candidate_even_when_oversized() {
    let base = Instant::now();
    let huge = vec![1u32; 1000];
    let small = [2u32];
    let mut entries = [entry(&huge, base, 0), entry(&small, base, 0)];
    let resident = [0usize; 2];
    let recent: Vec<Vec<u32>> = Vec::new();
    let capacity = KvCapacity {
        free_blocks: 1,
        total_blocks: 64,
        block_size: 16,
    };
    let spec = base_spec(
        SchedulePolicy::Fcfs,
        Some(capacity),
        &resident,
        &recent,
        base + Duration::from_secs(1),
    );
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![0]);
    assert_eq!(outcome.deferred, 1);
    assert_eq!(entries[1].wait_steps, 1);
}

#[test]
fn effective_limit_respects_max_batch_and_max_sequences() {
    let base = Instant::now();
    let prompts = [[1u32], [2u32], [3u32], [4u32]];
    let resident = [0usize; 4];
    let recent: Vec<Vec<u32>> = Vec::new();

    let mut entries: Vec<SchedulerEntry<'_>> = prompts
        .iter()
        .enumerate()
        .map(|(index, prompt)| entry(prompt, base + Duration::from_secs(index as u64), 0))
        .collect();
    let mut spec = base_spec(
        SchedulePolicy::Fcfs,
        None,
        &resident,
        &recent,
        base + Duration::from_secs(10),
    );
    spec.max_batch = 8;
    spec.max_sequences = Some(2);
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![0, 1]);
    assert_eq!(outcome.deferred, 2);

    let mut entries: Vec<SchedulerEntry<'_>> = prompts
        .iter()
        .enumerate()
        .map(|(index, prompt)| entry(prompt, base + Duration::from_secs(index as u64), 0))
        .collect();
    spec.max_batch = 1;
    spec.max_sequences = Some(4);
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![0]);
    assert_eq!(outcome.deferred, 3);

    let mut entries: Vec<SchedulerEntry<'_>> = vec![entry(&prompts[0], base, 0)];
    spec.max_batch = 0;
    spec.max_sequences = None;
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![0]);
    assert_eq!(outcome.deferred, 0);
}

#[test]
fn lpm_short_prompt_fast_lane_and_uncached_tie_break() {
    let base = Instant::now();
    let now = base + Duration::from_secs(1);
    let long = vec![1u32; SJF_SHORT_PROMPT_TOKENS + 44];
    let short = vec![2u32; 16];
    let recent: Vec<Vec<u32>> = Vec::new();

    // A cold short prompt does not jump ahead of a warmer long prompt on its first wait.
    let mut entries = [entry(&long, base, 0), entry(&short, base, 0)];
    let resident = [200usize, 0];
    let mut spec = base_spec(SchedulePolicy::Lpm, None, &resident, &recent, now);
    spec.max_batch = 1;
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![0]);
    assert_eq!(entries[1].wait_steps, 1);
    assert!(entries[1].bypassed_by_long);

    // Being bypassed by a long prompt promotes the short prompt on the next round.
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![1]);

    // Reaching the fast-lane wait threshold also promotes a short prompt.
    let mut entries = [
        entry(&long, base, 0),
        entry(&short, base, SJF_FAST_LANE_WAIT_STEPS),
    ];
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![1]);

    // Equal LPM score prefers fewer uncached tokens before FIFO arrival order.
    let older = vec![3u32; 40];
    let newer = vec![4u32; 12];
    let mut entries = [
        entry(&older, base, 0),
        entry(&newer, base + Duration::from_secs(1), 0),
    ];
    let resident = [10usize, 10];
    let spec = base_spec(
        SchedulePolicy::Lpm,
        None,
        &resident,
        &recent,
        base + Duration::from_secs(2),
    );
    let outcome = select_batch(&mut entries, &spec);
    assert_eq!(outcome.selected, vec![1, 0]);
}

#[test]
fn score_lpm_combines_resident_tokens_with_shared_prefixes() {
    let base = Instant::now();
    let p0 = [1u32, 2, 3];
    let p1 = [1u32, 2, 4];
    let p2 = [5u32];
    let entries = [
        entry(&p0, base, 0),
        entry(&p1, base, 0),
        entry(&p2, base, 0),
    ];
    let resident = [4usize, 0, 10];
    let recent = vec![vec![1u32, 2, 3, 9]];
    let scores = score_lpm(&entries, &resident, &recent);
    assert_eq!(
        scores,
        vec![
            LpmScore {
                resident_tokens: 4,
                lcp_tokens: 3,
            },
            LpmScore {
                resident_tokens: 0,
                lcp_tokens: 2,
            },
            LpmScore {
                resident_tokens: 10,
                lcp_tokens: 0,
            },
        ]
    );
    assert_eq!(scores[0].total(), 7);
    assert_eq!(scores[1].total(), 2);
    assert_eq!(scores[2].total(), 10);
}

#[test]
fn empty_pending_queue_selects_nothing() {
    let base = Instant::now();
    let resident: [usize; 0] = [];
    let recent: Vec<Vec<u32>> = Vec::new();
    let spec = base_spec(SchedulePolicy::Lpm, None, &resident, &recent, base);
    let outcome = select_batch(&mut [], &spec);
    assert!(outcome.selected.is_empty());
    assert_eq!(outcome.deferred, 0);
}
