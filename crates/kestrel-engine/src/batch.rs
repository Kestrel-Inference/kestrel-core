// SPDX-License-Identifier: Apache-2.0
use crate::thinking::ThinkingState;
use crate::types::{
    EngineError, FinishReason, GenerateOutput, GenerateRequest, SamplingParams, ThinkingBudget,
    validate_request_media,
};
use kestrel_kv::PagedKvPool;
use kestrel_plan::ExecutionPlan;
pub struct ActiveSequence {
    pub request_index: usize,
    pub seq_id: u64,
    pub kv_len: usize,
    pub kv_tokens: Vec<i32>,
    pub pending_token: Option<u32>,
    pub output: Vec<u32>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_tokens: Vec<u32>,
    pub thinking_budget: Option<ThinkingBudget>,
    pub thinking_state: ThinkingState,
}

impl ActiveSequence {
    pub fn constrain_token(&self, sampled: u32) -> u32 {
        self.thinking_state
            .constrain_next(self.thinking_budget, sampled)
    }

    pub fn record_token(&mut self, token: u32) -> Option<FinishReason> {
        self.thinking_state.observe(self.thinking_budget, token);
        self.output.push(token);
        if self.stop_tokens.contains(&token) {
            return Some(FinishReason::StopToken);
        }
        if self.output.len() >= self.max_new_tokens {
            return Some(FinishReason::Length);
        }
        self.pending_token = Some(token);
        None
    }
}

pub struct BatchState {
    pub active: Vec<ActiveSequence>,
    pub generated: Vec<Vec<u32>>,
    pub finish_reasons: Vec<Option<FinishReason>>,
    pub compute_dtype: u32,
    pub max_blocks_per_seq: usize,
}

impl BatchState {
    pub fn new(compute_dtype: u32, max_blocks_per_seq: usize, request_count: usize) -> Self {
        Self {
            active: Vec::new(),
            generated: vec![Vec::new(); request_count],
            finish_reasons: vec![None; request_count],
            compute_dtype,
            max_blocks_per_seq,
        }
    }
}

#[derive(Default)]
pub struct PrefillInputs {
    pub token_ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub slot_mapping: Vec<i32>,
    pub seq_lens: Vec<u32>,
    pub query_lens: Vec<u32>,
    pub logit_token_indices: Vec<u32>,
}

pub struct MultiStagePrefill {
    pub token_ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub seq_lens: Vec<u32>,
    pub query_lens: Vec<u32>,
    pub logit_token_indices: Vec<u32>,
    pub stage_slot_mappings: Vec<Vec<i32>>,
}

impl MultiStagePrefill {
    pub fn new(stage_count: usize) -> Self {
        Self {
            token_ids: Vec::new(),
            positions: Vec::new(),
            seq_lens: Vec::new(),
            query_lens: Vec::new(),
            logit_token_indices: Vec::new(),
            stage_slot_mappings: (0..stage_count).map(|_| Vec::new()).collect(),
        }
    }
}

pub fn validate_requests(
    requests: &[GenerateRequest],
    plan: &ExecutionPlan,
) -> Result<(), EngineError> {
    if requests.len() > plan.max_sequences {
        return Err(EngineError::InvalidArgument(format!(
            "request count {} exceeds max_sequences {}",
            requests.len(),
            plan.max_sequences
        )));
    }
    for (index, request) in requests.iter().enumerate() {
        validate_request_media(request, index)?;
        if request.prompt.is_empty() {
            return Err(EngineError::InvalidArgument(format!(
                "request {index} has an empty prompt"
            )));
        }
        request.sampling.validate_min_p(index)?;
        let max_context = plan.max_context;
        if request.prompt.len() > max_context
            || request.max_new_tokens > max_context - request.prompt.len()
        {
            return Err(EngineError::InvalidArgument(format!(
                "request {index} requires prompt {} + max_new_tokens {}, exceeding max_context {max_context}",
                request.prompt.len(),
                request.max_new_tokens
            )));
        }
    }
    Ok(())
}

pub fn prompt_to_i32(prompt: &[u32]) -> Result<Vec<i32>, EngineError> {
    let mut tokens = Vec::with_capacity(prompt.len());
    for &token in prompt {
        let value = i32::try_from(token).map_err(|_| {
            EngineError::InvalidArgument(format!(
                "prompt token {token} exceeds i32 range for KV bookkeeping"
            ))
        })?;
        tokens.push(value);
    }
    Ok(tokens)
}

pub fn checked_u32(value: usize, what: &str) -> Result<u32, EngineError> {
    u32::try_from(value)
        .map_err(|_| EngineError::InvalidArgument(format!("{what} {value} exceeds u32 range")))
}

pub fn checked_u64(value: usize, what: &str) -> Result<u64, EngineError> {
    u64::try_from(value)
        .map_err(|_| EngineError::InvalidArgument(format!("{what} {value} exceeds u64 range")))
}

fn prefix_suffix_len(
    cached_tokens: usize,
    prompt_len: usize,
    block_size: usize,
) -> Result<usize, EngineError> {
    if cached_tokens >= prompt_len {
        return Err(EngineError::Kv(format!(
            "prefix cache matched {cached_tokens} tokens for prompt length {prompt_len}"
        )));
    }
    if block_size == 0 || !cached_tokens.is_multiple_of(block_size) {
        return Err(EngineError::Kv(format!(
            "prefix cache matched {cached_tokens} tokens not aligned to block size {block_size}"
        )));
    }
    Ok(prompt_len - cached_tokens)
}

#[allow(clippy::too_many_arguments)]
fn append_prefill_token_fields(
    token_ids: &mut Vec<u32>,
    positions: &mut Vec<u32>,
    seq_lens: &mut Vec<u32>,
    query_lens: &mut Vec<u32>,
    logit_token_indices: &mut Vec<u32>,
    prompt: &[u32],
    cached_tokens: usize,
    suffix_len: usize,
) -> Result<(), EngineError> {
    let cached_u32 = checked_u32(cached_tokens, "cached token offset")?;
    let prompt_len_u32 = checked_u32(prompt.len(), "prompt length")?;
    let suffix_u32 = checked_u32(suffix_len, "uncached prompt length")?;
    let token_start = checked_u32(token_ids.len(), "prefill token offset")?;
    let last_index = token_start
        .checked_add(suffix_u32)
        .and_then(|value| value.checked_sub(1))
        .ok_or_else(|| {
            EngineError::InvalidArgument("prefill token index overflows u32".to_string())
        })?;
    token_ids.extend_from_slice(&prompt[cached_tokens..]);
    positions.extend(cached_u32..prompt_len_u32);
    seq_lens.push(prompt_len_u32);
    query_lens.push(suffix_u32);
    logit_token_indices.push(last_index);
    Ok(())
}

fn append_prefill_sequence(
    prefill: &mut PrefillInputs,
    prompt: &[u32],
    cached_tokens: usize,
    slots: &[i32],
) -> Result<(), EngineError> {
    let suffix_len = prompt.len().checked_sub(cached_tokens).ok_or_else(|| {
        EngineError::Kv(format!(
            "prefix cache matched {cached_tokens} tokens beyond prompt length {}",
            prompt.len()
        ))
    })?;
    if suffix_len == 0 {
        return Err(EngineError::Kv(format!(
            "prefix cache left no uncached tokens for prompt length {}",
            prompt.len()
        )));
    }
    if slots.len() != suffix_len {
        return Err(EngineError::Kv(format!(
            "sequence allocated {} slots for {suffix_len} uncached prompt tokens",
            slots.len()
        )));
    }
    append_prefill_token_fields(
        &mut prefill.token_ids,
        &mut prefill.positions,
        &mut prefill.seq_lens,
        &mut prefill.query_lens,
        &mut prefill.logit_token_indices,
        prompt,
        cached_tokens,
        suffix_len,
    )?;
    prefill.slot_mapping.extend_from_slice(slots);
    Ok(())
}

fn append_stage_prefill(
    prefill: &mut MultiStagePrefill,
    prompt: &[u32],
    cached_tokens: usize,
    stage_slots: &[Vec<i32>],
) -> Result<(), EngineError> {
    if stage_slots.len() != prefill.stage_slot_mappings.len() {
        return Err(EngineError::Kv(format!(
            "slot mapping count {} does not match stage count {}",
            stage_slots.len(),
            prefill.stage_slot_mappings.len()
        )));
    }
    let suffix_len = prompt.len().checked_sub(cached_tokens).ok_or_else(|| {
        EngineError::Kv(format!(
            "prefix cache matched {cached_tokens} tokens beyond prompt length {}",
            prompt.len()
        ))
    })?;
    if suffix_len == 0 {
        return Err(EngineError::Kv(format!(
            "prefix cache left no uncached tokens for prompt length {}",
            prompt.len()
        )));
    }
    for (stage_index, slots) in stage_slots.iter().enumerate() {
        if slots.len() != suffix_len {
            return Err(EngineError::Kv(format!(
                "stage {stage_index} allocated {} slots for {suffix_len} uncached prompt tokens",
                slots.len()
            )));
        }
    }
    append_prefill_token_fields(
        &mut prefill.token_ids,
        &mut prefill.positions,
        &mut prefill.seq_lens,
        &mut prefill.query_lens,
        &mut prefill.logit_token_indices,
        prompt,
        cached_tokens,
        suffix_len,
    )?;
    for (mapping, slots) in prefill.stage_slot_mappings.iter_mut().zip(stage_slots) {
        mapping.extend_from_slice(slots);
    }
    Ok(())
}

fn register_request(
    pool: &mut PagedKvPool,
    request_index: usize,
    request: &GenerateRequest,
    prefill: &mut PrefillInputs,
) -> Result<ActiveSequence, EngineError> {
    let prompt_len = request.prompt.len();
    let prompt_i32 = prompt_to_i32(&request.prompt)?;
    let seq_id = checked_u64(request_index + 1, "sequence id")?;
    let prefix = pool
        .register_sequence(seq_id, &prompt_i32, true)
        .map_err(kv_error)?;
    let suffix_len = match prefix_suffix_len(prefix.cached_tokens, prompt_len, pool.block_size()) {
        Ok(suffix_len) => suffix_len,
        Err(error) => {
            pool.free_sequence(seq_id);
            return Err(error);
        }
    };
    let slots = match pool.append_slots(seq_id, suffix_len) {
        Ok(slots) => slots,
        Err(error) => {
            pool.free_sequence(seq_id);
            return Err(kv_error(error));
        }
    };
    if let Err(error) =
        append_prefill_sequence(prefill, &request.prompt, prefix.cached_tokens, &slots)
    {
        pool.free_sequence(seq_id);
        return Err(error);
    }
    Ok(ActiveSequence {
        request_index,
        seq_id,
        kv_len: prompt_len,
        kv_tokens: prompt_i32,
        pending_token: None,
        output: Vec::new(),
        max_new_tokens: request.max_new_tokens,
        sampling: request.sampling.clone(),
        stop_tokens: request.stop_tokens.clone(),
        thinking_budget: request.thinking_budget,
        thinking_state: ThinkingState::new(request.thinking_budget),
    })
}

pub fn register_active_requests(
    pool: &mut PagedKvPool,
    requests: &[GenerateRequest],
    finish_reasons: &mut [Option<FinishReason>],
) -> Result<(Vec<ActiveSequence>, PrefillInputs), EngineError> {
    let mut active = Vec::new();
    let mut prefill = PrefillInputs::default();
    for (request_index, request) in requests.iter().enumerate() {
        if request.max_new_tokens == 0 {
            finish_reasons[request_index] = Some(FinishReason::Length);
            continue;
        }
        match register_request(pool, request_index, request, &mut prefill) {
            Ok(sequence) => active.push(sequence),
            Err(error) => {
                for sequence in &active {
                    pool.free_sequence(sequence.seq_id);
                }
                return Err(error);
            }
        }
    }
    Ok((active, prefill))
}

fn free_sequence_from_all(pools: &mut [&mut PagedKvPool], seq_id: u64) {
    for pool in pools.iter_mut() {
        pool.free_sequence(seq_id);
    }
}

pub fn free_active_sequences(pools: &mut [&mut PagedKvPool], active: &[ActiveSequence]) {
    for pool in pools.iter_mut() {
        for sequence in active {
            pool.free_sequence(sequence.seq_id);
        }
    }
}

fn register_request_multi(
    pools: &mut [&mut PagedKvPool],
    request_index: usize,
    request: &GenerateRequest,
    prefill: &mut MultiStagePrefill,
) -> Result<ActiveSequence, EngineError> {
    let prompt_len = request.prompt.len();
    let prompt_i32 = prompt_to_i32(&request.prompt)?;
    let seq_id = checked_u64(request_index + 1, "sequence id")?;
    let block_size = pools[0].block_size();
    let cached_tokens = match pools[0].register_sequence(seq_id, &prompt_i32, true) {
        Ok(prefix) => prefix.cached_tokens,
        Err(error) => return Err(kv_error(error)),
    };
    for stage_index in 1..pools.len() {
        let prefix = match pools[stage_index].register_sequence(seq_id, &prompt_i32, true) {
            Ok(prefix) => prefix,
            Err(error) => {
                free_sequence_from_all(pools, seq_id);
                return Err(kv_error(error));
            }
        };
        if prefix.cached_tokens != cached_tokens {
            let actual = prefix.cached_tokens;
            free_sequence_from_all(pools, seq_id);
            return Err(EngineError::Kv(format!(
                "stage {stage_index} prefix cache matched {actual} tokens for sequence {seq_id}, expected {cached_tokens}"
            )));
        }
    }
    let suffix_len = match prefix_suffix_len(cached_tokens, prompt_len, block_size) {
        Ok(suffix_len) => suffix_len,
        Err(error) => {
            free_sequence_from_all(pools, seq_id);
            return Err(error);
        }
    };
    let mut stage_slots = Vec::with_capacity(pools.len());
    for stage_index in 0..pools.len() {
        match pools[stage_index].append_slots(seq_id, suffix_len) {
            Ok(slots) => stage_slots.push(slots),
            Err(error) => {
                free_sequence_from_all(pools, seq_id);
                return Err(kv_error(error));
            }
        }
    }
    if let Err(error) = append_stage_prefill(prefill, &request.prompt, cached_tokens, &stage_slots)
    {
        free_sequence_from_all(pools, seq_id);
        return Err(error);
    }
    Ok(ActiveSequence {
        request_index,
        seq_id,
        kv_len: prompt_len,
        kv_tokens: prompt_i32,
        pending_token: None,
        output: Vec::new(),
        max_new_tokens: request.max_new_tokens,
        sampling: request.sampling.clone(),
        stop_tokens: request.stop_tokens.clone(),
        thinking_budget: request.thinking_budget,
        thinking_state: ThinkingState::new(request.thinking_budget),
    })
}

pub fn register_active_requests_multi(
    pools: &mut [&mut PagedKvPool],
    requests: &[GenerateRequest],
    finish_reasons: &mut [Option<FinishReason>],
) -> Result<(Vec<ActiveSequence>, MultiStagePrefill), EngineError> {
    if pools.is_empty() {
        return Err(EngineError::InvalidArgument(
            "at least one stage KV pool is required".to_string(),
        ));
    }
    let mut active = Vec::new();
    let mut prefill = MultiStagePrefill::new(pools.len());
    for (request_index, request) in requests.iter().enumerate() {
        if request.max_new_tokens == 0 {
            finish_reasons[request_index] = Some(FinishReason::Length);
            continue;
        }
        match register_request_multi(pools, request_index, request, &mut prefill) {
            Ok(sequence) => active.push(sequence),
            Err(error) => {
                free_active_sequences(pools, &active);
                return Err(error);
            }
        }
    }
    Ok((active, prefill))
}

pub fn build_block_table(
    pool: &PagedKvPool,
    seq_ids: &[u64],
    max_blocks_per_seq: usize,
) -> Result<Vec<i32>, EngineError> {
    let total = seq_ids
        .len()
        .checked_mul(max_blocks_per_seq)
        .ok_or_else(|| {
            EngineError::InvalidArgument("block table element count overflows usize".to_string())
        })?;
    let mut table = vec![0i32; total];
    for (row, &seq_id) in seq_ids.iter().enumerate() {
        let blocks = pool.block_table(seq_id).ok_or_else(|| {
            EngineError::Kv(format!("sequence {seq_id} is not registered in KV pool"))
        })?;
        if blocks.len() > max_blocks_per_seq {
            return Err(EngineError::Kv(format!(
                "sequence {seq_id} block table length {} exceeds capacity {max_blocks_per_seq}",
                blocks.len()
            )));
        }
        let start = row.checked_mul(max_blocks_per_seq).ok_or_else(|| {
            EngineError::InvalidArgument("block table row offset overflows usize".to_string())
        })?;
        let end = start.checked_add(blocks.len()).ok_or_else(|| {
            EngineError::InvalidArgument("block table row end overflows usize".to_string())
        })?;
        let destination = table.get_mut(start..end).ok_or_else(|| {
            EngineError::Kv(format!(
                "block table row {row} range {start}..{end} exceeds table length {total}"
            ))
        })?;
        destination.copy_from_slice(blocks);
    }
    Ok(table)
}

pub fn assemble_outputs(
    finish_reasons: Vec<Option<FinishReason>>,
    generated: Vec<Vec<u32>>,
) -> Result<Vec<GenerateOutput>, EngineError> {
    let mut outputs = Vec::with_capacity(finish_reasons.len());
    for (index, (reason, tokens)) in finish_reasons.into_iter().zip(generated).enumerate() {
        let reason = reason.ok_or_else(|| {
            EngineError::Backend(format!("request {index} completed without a finish reason"))
        })?;
        outputs.push(GenerateOutput {
            tokens,
            finish_reason: reason,
        });
    }
    Ok(outputs)
}

pub fn kv_error(error: impl std::fmt::Display) -> EngineError {
    EngineError::Kv(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::{
        ActiveSequence, PrefillInputs, append_prefill_sequence, build_block_table, checked_u32,
        prefix_suffix_len, prompt_to_i32, register_active_requests, validate_requests,
    };
    use crate::thinking::ThinkingState;
    use crate::types::{
        EngineError, FinishReason, GenerateRequest, SamplingParams, ThinkingBudget,
    };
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
        let error = validate_requests(&[request(Vec::new(), 0)], &plan)
            .expect_err("empty prompt must fail");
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
        let (active, prefill) = register_active_requests(&mut pool, &requests, &mut finish_reasons)
            .expect("register requests");
        assert_eq!(active.len(), 1);
        assert_eq!(finish_reasons, vec![None, Some(FinishReason::Length)]);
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
        let (active, prefill) = register_active_requests(&mut pool, &requests, &mut finish_reasons)
            .expect("register cached-prefix request");
        assert_eq!(active.len(), 1);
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
        let result = register_active_requests(&mut pool, &requests, &mut finish_reasons);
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
}
