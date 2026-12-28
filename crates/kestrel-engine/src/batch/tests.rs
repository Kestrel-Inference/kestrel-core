// SPDX-License-Identifier: Apache-2.0

use super::{
    ActiveSequence, PrefillInputs, append_prefill_sequence, build_block_table, checked_u32,
    prefix_suffix_len, prompt_to_i32, register_active_requests, validate_requests,
};
use crate::thinking::ThinkingState;
use crate::types::{EngineError, FinishReason, GenerateRequest, SamplingParams, ThinkingBudget};
use kestrel_kv::PagedKvPool;
use kestrel_plan::ExecutionPlan;

fn plan(max_context: usize, max_sequences: usize) -> ExecutionPlan {
    ExecutionPlan {
        stages: Vec::new(),
        block_size: 4,
        max_context,
        max_sequences,
    }
}

fn request(prompt: Vec<u32>, max_new_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt,
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }
}

#[test]
fn validate_accepts_zero_new_tokens_but_rejects_empty_prompt() {
    let plan = plan(8, 2);
    assert!(validate_requests(&[request(vec![1], 0)], &plan).is_ok());
    let error =
        validate_requests(&[request(Vec::new(), 0)], &plan).expect_err("empty prompt must fail");
    assert!(matches!(error, EngineError::InvalidArgument(_)));
}

#[test]
fn validate_rejects_context_overflow_without_arithmetic_overflow() {
    let plan = plan(4, 2);
    assert!(validate_requests(&[request(vec![1, 2, 3, 4], 0)], &plan).is_ok());
    assert!(validate_requests(&[request(vec![1, 2, 3, 4], 1)], &plan).is_err());
    assert!(validate_requests(&[request(vec![1, 2, 3, 4, 5], 0)], &plan).is_err());
    assert!(validate_requests(&[request(vec![1], usize::MAX)], &plan).is_err());
}

#[test]
fn validate_rejects_too_many_requests() {
    let plan = plan(8, 1);
    let requests = [request(vec![1], 1), request(vec![2], 1)];
    let error = validate_requests(&requests, &plan).expect_err("two requests exceed limit");
    assert!(matches!(error, EngineError::InvalidArgument(_)));
}

#[test]
fn validate_rejects_invalid_min_p() {
    let plan = plan(8, 2);
    for invalid in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
        let mut bad = request(vec![1], 1);
        bad.sampling.min_p = invalid;
        assert!(matches!(
            validate_requests(&[bad], &plan),
            Err(EngineError::InvalidArgument(_))
        ));
    }
}

#[test]
fn prompt_to_i32_rejects_tokens_beyond_i32_range() {
    assert_eq!(prompt_to_i32(&[1, 2]).expect("valid tokens"), vec![1, 2]);
    assert!(prompt_to_i32(&[u32::MAX]).is_err());
}

#[test]
fn checked_u32_rejects_overflow() {
    assert_eq!(checked_u32(7, "value").expect("fits"), 7);
    let oversized = (u32::MAX as usize).saturating_add(1);
    if usize::BITS > 32 {
        assert!(checked_u32(oversized, "value").is_err());
    }
}

#[test]
fn build_block_table_pads_rows_with_zero() {
    let mut pool = PagedKvPool::new(8, 4, false);
    pool.register_sequence(1, &[1, 2, 3], false)
        .expect("register first sequence");
    pool.append_slots(1, 3).expect("allocate first sequence");
    pool.register_sequence(2, &[4, 5, 6, 7, 8], false)
        .expect("register second sequence");
    pool.append_slots(2, 5).expect("allocate second sequence");

    let table = build_block_table(&pool, &[1, 2], 3).expect("build table");
    assert_eq!(table, vec![0, 0, 0, 1, 2, 0]);

    assert!(build_block_table(&pool, &[99], 3).is_err());
    assert!(build_block_table(&pool, &[2], 1).is_err());
}

#[test]
fn register_active_requests_builds_prefill_inputs() {
    let mut pool = PagedKvPool::new(16, 4, false);
    let requests = [request(vec![1, 2, 3], 2), request(vec![4, 5], 0)];
    let mut finish_reasons = vec![None; requests.len()];
    let mut cached_prompt_tokens = vec![0; requests.len()];
    let (active, prefill) = register_active_requests(
        &mut pool,
        &requests,
        &mut finish_reasons,
        &mut cached_prompt_tokens,
    )
    .expect("register requests");
    assert_eq!(active.len(), 1);
    assert_eq!(finish_reasons, vec![None, Some(FinishReason::Length)]);
    assert_eq!(cached_prompt_tokens, vec![0, 0]);
    assert_eq!(prefill.token_ids, vec![1, 2, 3]);
    assert_eq!(prefill.positions, vec![0, 1, 2]);
    assert_eq!(prefill.slot_mapping, vec![0, 1, 2]);
    assert_eq!(prefill.seq_lens, vec![3]);
    assert_eq!(prefill.query_lens, vec![3]);
    assert_eq!(prefill.logit_token_indices, vec![2]);
}

#[test]
fn prefix_suffix_len_validates_cached_tokens() {
    assert_eq!(prefix_suffix_len(0, 5, 4).expect("cold prompt"), 5);
    assert_eq!(prefix_suffix_len(4, 5, 4).expect("one cached block"), 1);
    assert_eq!(prefix_suffix_len(4, 10, 4).expect("aligned prefix"), 6);
    assert!(matches!(
        prefix_suffix_len(4, 4, 4),
        Err(EngineError::Kv(_))
    ));
    assert!(matches!(
        prefix_suffix_len(5, 4, 4),
        Err(EngineError::Kv(_))
    ));
    assert!(matches!(
        prefix_suffix_len(2, 5, 4),
        Err(EngineError::Kv(_))
    ));
}

#[test]
fn append_prefill_sequence_with_cached_prefix_updates_inputs() {
    let mut prefill = PrefillInputs::default();
    append_prefill_sequence(&mut prefill, &[1, 2, 3, 4, 5], 4, &[10])
        .expect("first prefix-cached sequence");
    append_prefill_sequence(&mut prefill, &[6, 7, 8, 9, 10, 11], 4, &[20, 21])
        .expect("second prefix-cached sequence");
    assert_eq!(prefill.token_ids, vec![5, 10, 11]);
    assert_eq!(prefill.positions, vec![4, 4, 5]);
    assert_eq!(prefill.slot_mapping, vec![10, 20, 21]);
    assert_eq!(prefill.seq_lens, vec![5, 6]);
    assert_eq!(prefill.query_lens, vec![1, 2]);
    assert_eq!(prefill.logit_token_indices, vec![0, 2]);
}

#[test]
fn append_prefill_sequence_rejects_invalid_suffix_or_slots() {
    let mut prefill = PrefillInputs::default();
    assert!(matches!(
        append_prefill_sequence(&mut prefill, &[1, 2, 3], 2, &[1, 2]),
        Err(EngineError::Kv(_))
    ));
    assert!(matches!(
        append_prefill_sequence(&mut prefill, &[1, 2, 3], 3, &[]),
        Err(EngineError::Kv(_))
    ));
    assert!(matches!(
        append_prefill_sequence(&mut prefill, &[1, 2], 5, &[]),
        Err(EngineError::Kv(_))
    ));
    assert!(prefill.token_ids.is_empty());
    assert!(prefill.slot_mapping.is_empty());
}

#[test]
fn register_active_requests_reuses_committed_prefix() {
    let mut pool = PagedKvPool::new(16, 4, true);
    let warm_tokens = [1i32, 2, 3, 4, 5];
    pool.register_sequence(90, &warm_tokens, true)
        .expect("register warm sequence");
    pool.append_slots(90, warm_tokens.len())
        .expect("allocate warm sequence");
    pool.commit_prefix_blocks(90, &warm_tokens);
    pool.free_sequence(90);

    let requests = [request(vec![1, 2, 3, 4, 5, 6], 1)];
    let mut finish_reasons = vec![None; requests.len()];
    let mut cached_prompt_tokens = vec![0; requests.len()];
    let (active, prefill) = register_active_requests(
        &mut pool,
        &requests,
        &mut finish_reasons,
        &mut cached_prompt_tokens,
    )
    .expect("register cached-prefix request");
    assert_eq!(active.len(), 1);
    assert_eq!(cached_prompt_tokens, vec![4]);
    assert_eq!(active[0].kv_tokens, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(prefill.token_ids, vec![5, 6]);
    assert_eq!(prefill.positions, vec![4, 5]);
    assert_eq!(prefill.slot_mapping.len(), 2);
    assert_eq!(prefill.seq_lens, vec![6]);
    assert_eq!(prefill.query_lens, vec![2]);
    assert_eq!(prefill.logit_token_indices, vec![1]);
    assert_eq!(finish_reasons, vec![None]);
}

#[test]
fn register_active_requests_frees_sequences_on_error() {
    let mut pool = PagedKvPool::new(2, 4, true);
    let requests = [
        request(vec![1, 2, 3, 4, 5], 1),
        request(vec![6, 7, 8, 9, 10], 1),
    ];
    let mut finish_reasons = vec![None; requests.len()];
    let mut cached_prompt_tokens = vec![0; requests.len()];
    let result = register_active_requests(
        &mut pool,
        &requests,
        &mut finish_reasons,
        &mut cached_prompt_tokens,
    );
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("second request exceeds block capacity"),
    };
    assert!(matches!(error, EngineError::Kv(_)));
    assert_eq!(pool.used_blocks(), 0);
}

fn active_sequence(max_new_tokens: usize, stop_tokens: Vec<u32>) -> ActiveSequence {
    ActiveSequence {
        request_index: 0,
        seq_id: 1,
        kv_len: 3,
        kv_tokens: Vec::new(),
        pending_token: None,
        output: Vec::new(),
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens,
        thinking_budget: None,
        thinking_state: ThinkingState::default(),
    }
}

#[test]
fn record_token_continues_until_length_limit() {
    let mut sequence = active_sequence(2, Vec::new());
    assert_eq!(sequence.record_token(7), None);
    assert_eq!(sequence.pending_token, Some(7));
    assert_eq!(sequence.output, vec![7]);
    assert_eq!(sequence.record_token(9), Some(FinishReason::Length));
    assert_eq!(sequence.output, vec![7, 9]);
}

#[test]
fn record_token_stop_takes_precedence_over_length() {
    let mut sequence = active_sequence(1, vec![5]);
    assert_eq!(sequence.record_token(5), Some(FinishReason::StopToken));
    assert_eq!(sequence.output, vec![5]);
    assert_eq!(sequence.pending_token, None);
}

#[test]
fn active_sequence_enforces_thinking_budget_before_emitting() {
    let budget = ThinkingBudget {
        max_tokens: 2,
        close_token: 9,
    };
    let mut sequence = active_sequence(4, Vec::new());
    sequence.thinking_budget = Some(budget);
    sequence.thinking_state = ThinkingState::new(Some(budget));
    let token = sequence.constrain_token(7);
    assert_eq!(token, 7);
    assert_eq!(sequence.record_token(token), None);
    let token = sequence.constrain_token(8);
    assert_eq!(token, 8);
    assert_eq!(sequence.record_token(token), None);
    let token = sequence.constrain_token(5);
    assert_eq!(token, 9);
    assert_eq!(sequence.record_token(token), None);
    assert!(!sequence.thinking_state.active);
    assert_eq!(sequence.constrain_token(6), 6);
    assert_eq!(sequence.record_token(6), Some(FinishReason::Length));
    assert_eq!(sequence.output, vec![7, 8, 9, 6]);
}
