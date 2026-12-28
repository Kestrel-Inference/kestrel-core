// SPDX-License-Identifier: Apache-2.0

//! Request struct parsing and output writing for the engine ABI callbacks.

use kestrel_engine::{
    FinishReason, GenerateOutput, GenerateRequest, SamplingParams, ThinkingBudget,
};
use kestrel_model_abi::{
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_MODEL_BATCH_ARGS_SIZE,
    KESTREL_MODEL_CREATE_ARGS_SIZE, KESTREL_MODEL_FINISH_LENGTH, KESTREL_MODEL_FINISH_STOP_TOKEN,
    KESTREL_MODEL_REQUEST_SIZE, KestrelModelBatchArgs, KestrelModelCreateArgs, KestrelModelOutput,
    KestrelModelRequest, KestrelStatus, empty_model_batch_args, empty_model_create_args,
};

use crate::buffers::copy_tokens;
use crate::media::copy_media_items;

pub(crate) fn read_create_args(
    args: *const KestrelModelCreateArgs,
) -> Result<KestrelModelCreateArgs, KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: args is non-null and its first field is the ABI-mandated struct_size.
    let struct_size = unsafe { std::ptr::read_unaligned(args.cast::<u32>()) };
    if usize::try_from(struct_size).unwrap_or(usize::MAX) < KESTREL_MODEL_CREATE_ARGS_SIZE as usize
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut local = empty_model_create_args();
    // SAFETY: caller guarantees args covers struct_size >= KESTREL_MODEL_CREATE_ARGS_SIZE
    // bytes; copy the full current struct.
    unsafe {
        std::ptr::copy_nonoverlapping(
            args.cast::<u8>(),
            (&mut local as *mut KestrelModelCreateArgs).cast::<u8>(),
            std::mem::size_of::<KestrelModelCreateArgs>(),
        );
    }
    Ok(local)
}

pub(crate) fn options_bytes(args: &KestrelModelCreateArgs) -> Result<&[u8], KestrelStatus> {
    if args.options_json.length == 0 {
        return Ok(&[]);
    }
    if args.options_json.data.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let len = usize::try_from(args.options_json.length).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if len > isize::MAX as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: caller guarantees data points to length bytes valid for this call.
    Ok(unsafe { std::slice::from_raw_parts(args.options_json.data, len) })
}

pub(crate) fn read_model_batch_args(
    args: *const KestrelModelBatchArgs,
) -> Result<KestrelModelBatchArgs, KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: args is non-null and its first field is the ABI-mandated struct_size.
    let struct_size = unsafe { std::ptr::read_unaligned(args.cast::<u32>()) };
    if usize::try_from(struct_size).unwrap_or(usize::MAX) < KESTREL_MODEL_BATCH_ARGS_SIZE as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut local = empty_model_batch_args();
    // SAFETY: caller guarantees args covers struct_size >= KESTREL_MODEL_BATCH_ARGS_SIZE
    // bytes; copy the full current struct.
    unsafe {
        std::ptr::copy_nonoverlapping(
            args.cast::<u8>(),
            (&mut local as *mut KestrelModelBatchArgs).cast::<u8>(),
            std::mem::size_of::<KestrelModelBatchArgs>(),
        );
    }
    Ok(local)
}

pub(crate) fn parse_request(
    raw: &KestrelModelRequest,
    session_id: u64,
    thinking_budget: Option<ThinkingBudget>,
) -> Result<GenerateRequest, KestrelStatus> {
    if (raw.struct_size as usize) < KESTREL_MODEL_REQUEST_SIZE as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if raw.flags != 0 || raw.max_new_tokens == 0 || raw.max_new_tokens > i32::MAX as u32 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !raw.min_p.is_finite() || !(0.0..=1.0).contains(&raw.min_p) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let prompt = copy_tokens(raw.prompt, raw.prompt_len)?;
    let stop_tokens = copy_tokens(raw.stop_tokens, raw.stop_len)?;
    let media = copy_media_items(raw.media, raw.media_count, prompt.len())
        .map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    Ok(GenerateRequest {
        prompt,
        max_new_tokens: raw.max_new_tokens as usize,
        sampling: SamplingParams {
            temperature: raw.temperature,
            top_p: raw.top_p,
            top_k: raw.top_k,
            min_p: raw.min_p,
            seed: raw.seed,
        },
        stop_tokens,
        session_id,
        thinking_budget,
        media,
    })
}

/// # Safety
/// The caller provides `num_requests` entries for each non-null input array.
pub(crate) unsafe fn parse_batch(
    raw_args: &KestrelModelBatchArgs,
) -> Result<Vec<GenerateRequest>, KestrelStatus> {
    let count = raw_args.num_requests as usize;
    let session_ids = if !raw_args.session_ids.is_null() {
        // SAFETY: trailing array contains num_requests u64 entries for this call.
        Some(unsafe { std::slice::from_raw_parts(raw_args.session_ids, count) })
    } else {
        None
    };
    let thinking_budget_max = if !raw_args.thinking_budget_max.is_null() {
        // SAFETY: trailing array contains num_requests u32 entries for this call.
        Some(unsafe { std::slice::from_raw_parts(raw_args.thinking_budget_max, count) })
    } else {
        None
    };
    let thinking_close_tokens = if !raw_args.thinking_close_tokens.is_null() {
        // SAFETY: trailing array contains num_requests u32 entries for this call.
        Some(unsafe { std::slice::from_raw_parts(raw_args.thinking_close_tokens, count) })
    } else {
        None
    };
    if let Some(maxes) = thinking_budget_max
        && maxes.iter().any(|&max_tokens| max_tokens > 0)
        && thinking_close_tokens.is_none()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut requests = Vec::with_capacity(count);
    for index in 0..count {
        // SAFETY: requests array has num_requests entries.
        let raw = unsafe { &*raw_args.requests.add(index) };
        let session_id = session_ids.map_or(0, |ids| ids[index]);
        let thinking_budget = match thinking_budget_max {
            Some(maxes) if maxes[index] > 0 => {
                let close_token = thinking_close_tokens.ok_or(KESTREL_ERR_INVALID_ARG)?[index];
                let max_tokens =
                    usize::try_from(maxes[index]).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
                Some(ThinkingBudget {
                    max_tokens,
                    close_token,
                })
            }
            _ => None,
        };
        requests.push(parse_request(raw, session_id, thinking_budget)?);
    }
    Ok(requests)
}

/// # Safety
/// The output and its token buffer must remain writable for this call.
pub(crate) unsafe fn write_output(
    ptr: *mut KestrelModelOutput,
    output: &GenerateOutput,
    limit: usize,
) -> Result<(), KestrelStatus> {
    if output.tokens.len() > limit {
        return Err(KESTREL_ERR_INTERNAL);
    }
    // SAFETY: the caller validated the output pointer and token buffer.
    let raw_output = unsafe { &mut *ptr };
    let Ok(tokens_len) = u32::try_from(output.tokens.len()) else {
        return Err(KESTREL_ERR_INTERNAL);
    };
    if tokens_len > raw_output.tokens_capacity {
        return Err(KESTREL_ERR_INTERNAL);
    }
    for (slot, &token) in output.tokens.iter().enumerate() {
        // SAFETY: write within caller allocation bounded above.
        unsafe { raw_output.tokens.add(slot).write(token) };
    }
    raw_output.tokens_len = tokens_len;
    raw_output.finish_reason = match output.finish_reason {
        FinishReason::Length => KESTREL_MODEL_FINISH_LENGTH,
        FinishReason::StopToken => KESTREL_MODEL_FINISH_STOP_TOKEN,
    };
    let Ok(cached_prompt_tokens) = u32::try_from(output.cached_prompt_tokens) else {
        return Err(KESTREL_ERR_INTERNAL);
    };
    raw_output.reserved0 = cached_prompt_tokens;
    Ok(())
}
