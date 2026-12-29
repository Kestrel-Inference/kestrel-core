// SPDX-License-Identifier: Apache-2.0

use std::ffi::{CString, c_void};
use std::fmt;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::Arc;

use kestrel_model_abi::{
    KESTREL_MODEL_CREATE_ARGS_SIZE, KESTREL_MODEL_FINISH_LENGTH, KESTREL_MODEL_FINISH_STOP_TOKEN,
    KESTREL_MODEL_STATS_SIZE, KestrelModelBytes, KestrelModelEngine, KestrelModelMediaItem,
    KestrelModelStats, KestrelModelTokenCallback, KestrelModelTokenSpan, empty_model_batch_args,
    empty_model_create_args, empty_model_output, empty_model_request, empty_model_stats,
};

use crate::error::BackendError;
use crate::ffi::check_status;
use crate::model::package::{ModelPackage, ModelPackageInner, require_model_fn};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCreateConfig {
    pub model_dir: PathBuf,
    pub backend_plugin_path: PathBuf,
    pub device_index: u32,
    pub compute_dtype: Option<u32>,
    pub max_context: usize,
    pub max_sequences: usize,
    pub block_size: usize,
    pub kv_blocks: Option<usize>,
    pub options: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelThinkingBudget {
    pub max_tokens: u32,
    pub close_token: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelMediaItem {
    pub media_index: u32,
    pub kind: u32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub content_hash: u64,
    pub grid_t: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub token_offset: u32,
    pub token_count: u32,
    pub pixels: Vec<u8>,
    pub visual_token_positions: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelGenerateRequest {
    pub prompt: Vec<u32>,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u64,
    pub stop_tokens: Vec<u32>,
    pub session_id: u64,
    pub thinking_budget: Option<ModelThinkingBudget>,
    pub media: Vec<ModelMediaItem>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelStats {
    pub draft_rounds: u64,
    pub draft_proposed: u64,
    pub draft_accepted: u64,
    pub verified_tokens: u64,
    pub delivered_tokens: u64,
    pub trimmed_tokens: u64,
    pub prefix_cache_available: bool,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub prefix_cached_blocks: u64,
    pub prefix_matched_tokens: u64,
    pub prefix_slot_capacity: u64,
    pub prefix_free_slots: u64,
    pub prefix_endpoint_count: u64,
    pub prefix_fork_count: u64,
    pub prefix_periodic_count: u64,
    pub prefix_superseded_count: u64,
    pub prefix_periodic_reserve: u64,
    pub prefix_evictions: u64,
    pub expert_offload_available: bool,
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub expert_uploads: u64,
    pub expert_evictions: u64,
    pub expert_upload_bytes: u64,
    pub expert_cpu_fallbacks: u64,
    pub expert_resident_slots: u64,
    pub expert_max_slots: u64,
    pub kv_tier_available: bool,
    pub kv_page_reads: u64,
    pub kv_page_writes: u64,
    pub kv_cache_hits: u64,
    pub kv_cache_misses: u64,
    pub kv_evictions: u64,
    pub kv_staged_tokens: u64,
    pub kv_attention_calls: u64,
    pub kv_quant_mode: u64,
}

impl ModelStats {
    fn from_raw(raw: &KestrelModelStats) -> Self {
        Self {
            draft_rounds: raw.draft_rounds,
            draft_proposed: raw.draft_proposed,
            draft_accepted: raw.draft_accepted,
            verified_tokens: raw.verified_tokens,
            delivered_tokens: raw.delivered_tokens,
            trimmed_tokens: raw.trimmed_tokens,
            prefix_cache_available: raw.prefix_cache_available != 0,
            prefix_hits: raw.prefix_hits,
            prefix_misses: raw.prefix_misses,
            prefix_cached_blocks: raw.prefix_cached_blocks,
            prefix_matched_tokens: raw.prefix_matched_tokens,
            prefix_slot_capacity: raw.prefix_slot_capacity,
            prefix_free_slots: raw.prefix_free_slots,
            prefix_endpoint_count: raw.prefix_endpoint_count,
            prefix_fork_count: raw.prefix_fork_count,
            prefix_periodic_count: raw.prefix_periodic_count,
            prefix_superseded_count: raw.prefix_superseded_count,
            prefix_periodic_reserve: raw.prefix_periodic_reserve,
            prefix_evictions: raw.prefix_evictions,
            expert_offload_available: raw.expert_offload_available != 0,
            expert_hits: raw.expert_hits,
            expert_misses: raw.expert_misses,
            expert_uploads: raw.expert_uploads,
            expert_evictions: raw.expert_evictions,
            expert_upload_bytes: raw.expert_upload_bytes,
            expert_cpu_fallbacks: raw.expert_cpu_fallbacks,
            expert_resident_slots: raw.expert_resident_slots,
            expert_max_slots: raw.expert_max_slots,
            kv_tier_available: raw.kv_tier_available != 0,
            kv_page_reads: raw.kv_page_reads,
            kv_page_writes: raw.kv_page_writes,
            kv_cache_hits: raw.kv_cache_hits,
            kv_cache_misses: raw.kv_cache_misses,
            kv_evictions: raw.kv_evictions,
            kv_staged_tokens: raw.kv_staged_tokens,
            kv_attention_calls: raw.kv_attention_calls,
            kv_quant_mode: raw.kv_quant_mode,
        }
    }
}

impl Default for ModelCreateConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            backend_plugin_path: PathBuf::new(),
            device_index: 0,
            compute_dtype: None,
            max_context: 2048,
            max_sequences: 1,
            block_size: 16,
            kv_blocks: None,
            options: serde_json::Map::new(),
        }
    }
}

impl Default for ModelGenerateRequest {
    fn default() -> Self {
        Self {
            prompt: Vec::new(),
            max_new_tokens: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
            stop_tokens: Vec::new(),
            session_id: 0,
            thinking_budget: None,
            media: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFinishReason {
    Length,
    StopToken,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelGenerateOutput {
    pub tokens: Vec<u32>,
    pub finish_reason: ModelFinishReason,
    /// Prompt tokens served from the package's prefix cache (ABI output `reserved0`).
    pub cached_prompt_tokens: usize,
}

pub struct ModelEngine {
    pub(super) inner: Arc<ModelPackageInner>,
    pub(super) raw: *mut KestrelModelEngine,
}

impl fmt::Debug for ModelEngine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelEngine")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl Drop for ModelEngine {
    fn drop(&mut self) {
        if let Some(destroy) = self.inner.api().engine_destroy
            && !self.raw.is_null()
        {
            // SAFETY: raw was returned by engine_create on this package and is destroyed once
            // while the retained Arc keeps the package and its library alive.
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

impl ModelEngine {
    pub(super) fn new(inner: Arc<ModelPackageInner>, raw: *mut KestrelModelEngine) -> Self {
        Self { inner, raw }
    }

    pub fn generate(
        &mut self,
        requests: &[ModelGenerateRequest],
    ) -> Result<Vec<ModelGenerateOutput>, BackendError> {
        self.generate_with(requests, None, null_mut())
    }

    pub fn generate_streaming<F: FnMut(usize, u32)>(
        &mut self,
        requests: &[ModelGenerateRequest],
        mut on_token: F,
    ) -> Result<Vec<ModelGenerateOutput>, BackendError> {
        let mut context = CallbackContext {
            on_token: &mut on_token,
            panicked: false,
        };
        let context_ptr = (&mut context as *mut CallbackContext<'_>).cast::<c_void>();
        let result = self.generate_with(requests, Some(token_trampoline), context_ptr);
        if context.panicked {
            return Err(BackendError::abi("model token callback panicked"));
        }
        result
    }

    fn generate_with(
        &mut self,
        requests: &[ModelGenerateRequest],
        on_token: Option<KestrelModelTokenCallback>,
        user_data: *mut c_void,
    ) -> Result<Vec<ModelGenerateOutput>, BackendError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let call = require_model_fn(self.inner.api().engine_generate, "engine_generate")?;
        let num_requests = u32::try_from(requests.len()).map_err(|_| {
            BackendError::invalid_argument(format!(
                "request count {} does not fit in u32",
                requests.len()
            ))
        })?;

        // Keep the backing arrays alive for the entire synchronous ABI call.
        let raw_media_arrays = Self::encode_media(requests)?;
        let raw_requests = Self::encode_requests(requests, &raw_media_arrays)?;
        let pass_session_ids = requests.iter().any(|r| r.session_id != 0);
        let session_ids: Vec<u64> = if pass_session_ids {
            requests.iter().map(|request| request.session_id).collect()
        } else {
            Vec::new()
        };
        let pass_thinking_budget = requests.iter().any(|r| r.thinking_budget.is_some());
        let thinking_budget_max: Vec<u32> = if pass_thinking_budget {
            requests
                .iter()
                .map(|request| {
                    request
                        .thinking_budget
                        .map_or(0, |budget| budget.max_tokens)
                })
                .collect()
        } else {
            Vec::new()
        };
        let thinking_close_tokens: Vec<u32> = if pass_thinking_budget {
            requests
                .iter()
                .map(|request| {
                    request
                        .thinking_budget
                        .map_or(0, |budget| budget.close_token)
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut token_buffers = Vec::with_capacity(requests.len());
        for request in requests {
            let capacity = request.max_new_tokens.max(1);
            token_buffers.push(vec![0u32; capacity]);
        }
        let mut raw_outputs = Vec::with_capacity(token_buffers.len());
        for buffer in &mut token_buffers {
            let capacity = u32_from_usize(buffer.len(), "output capacity")?;
            let mut raw = empty_model_output();
            raw.tokens = buffer.as_mut_ptr();
            raw.tokens_capacity = capacity;
            raw_outputs.push(raw);
        }

        let mut batch = empty_model_batch_args();
        batch.num_requests = num_requests;
        batch.requests = raw_requests.as_ptr();
        batch.outputs = raw_outputs.as_mut_ptr();
        batch.on_token = on_token;
        batch.user_data = user_data;
        if pass_session_ids {
            batch.session_ids = session_ids.as_ptr();
        }
        if pass_thinking_budget {
            batch.thinking_budget_max = thinking_budget_max.as_ptr();
            batch.thinking_close_tokens = thinking_close_tokens.as_ptr();
        }
        // SAFETY: the engine handle is live for &mut self; request arrays, batch arrays and
        // token buffers stay alive and unmoved for the duration of the call; callback state
        // lives in the caller frame for the duration of the call.
        let status = unsafe { call(self.raw, &batch) };
        check_status("engine_generate", status)?;

        let mut outputs = Vec::with_capacity(token_buffers.len());
        for (index, raw_output) in raw_outputs.iter().enumerate() {
            let buffer = &mut token_buffers[index];
            let capacity = buffer.len();
            let tokens_len = usize::try_from(raw_output.tokens_len).map_err(|_| {
                BackendError::abi(format!(
                    "model output {index} tokens_len {} is invalid",
                    raw_output.tokens_len
                ))
            })?;
            if tokens_len > capacity {
                return Err(BackendError::abi(format!(
                    "model output {index} tokens_len {tokens_len} exceeds capacity {capacity}"
                )));
            }
            let finish_reason = decode_finish_reason(raw_output.finish_reason)?;
            let cached_prompt_tokens = usize::try_from(raw_output.reserved0).map_err(|_| {
                BackendError::abi(format!(
                    "model output {index} cached token count {} is invalid",
                    raw_output.reserved0
                ))
            })?;
            let mut tokens = std::mem::take(buffer);
            tokens.truncate(tokens_len);
            outputs.push(ModelGenerateOutput {
                tokens,
                finish_reason,
                cached_prompt_tokens,
            });
        }
        Ok(outputs)
    }

    pub(super) fn encode_media(
        requests: &[ModelGenerateRequest],
    ) -> Result<Vec<Vec<KestrelModelMediaItem>>, BackendError> {
        let mut raw_media_arrays: Vec<Vec<KestrelModelMediaItem>> =
            Vec::with_capacity(requests.len());
        for (index, request) in requests.iter().enumerate() {
            validate_model_media(request, index)?;
            let mut raw_items = Vec::with_capacity(request.media.len());
            for media in &request.media {
                let visual_token_count =
                    u32_from_usize(media.visual_token_positions.len(), "visual_token_count")?;
                raw_items.push(KestrelModelMediaItem {
                    struct_size: kestrel_backend_abi::abi_size::<KestrelModelMediaItem>(),
                    flags: 0,
                    media_index: media.media_index,
                    kind: media.kind,
                    width: media.width,
                    height: media.height,
                    frame_count: media.frame_count,
                    grid_t: media.grid_t,
                    grid_h: media.grid_h,
                    grid_w: media.grid_w,
                    token_offset: media.token_offset,
                    token_count: media.token_count,
                    visual_token_count,
                    reserved0: 0,
                    content_hash: media.content_hash,
                    pixels: KestrelModelBytes {
                        data: if media.pixels.is_empty() {
                            null()
                        } else {
                            media.pixels.as_ptr()
                        },
                        length: media.pixels.len() as u64,
                    },
                    visual_token_positions: KestrelModelTokenSpan {
                        data: if media.visual_token_positions.is_empty() {
                            null()
                        } else {
                            media.visual_token_positions.as_ptr()
                        },
                        length: media.visual_token_positions.len() as u64,
                    },
                });
            }
            raw_media_arrays.push(raw_items);
        }

        Ok(raw_media_arrays)
    }

    pub(super) fn encode_requests(
        requests: &[ModelGenerateRequest],
        raw_media_arrays: &[Vec<KestrelModelMediaItem>],
    ) -> Result<Vec<kestrel_model_abi::KestrelModelRequest>, BackendError> {
        let mut raw_requests = Vec::with_capacity(requests.len());
        for (index, request) in requests.iter().enumerate() {
            let max_new_tokens = u32_from_usize(request.max_new_tokens, "max_new_tokens")?;
            if max_new_tokens == 0 {
                return Err(BackendError::invalid_argument(format!(
                    "request {index} max_new_tokens must be at least 1"
                )));
            }
            if let Some(budget) = request.thinking_budget {
                usize::try_from(budget.max_tokens).map_err(|_| {
                    BackendError::invalid_argument(format!(
                        "request {index} thinking_budget max_tokens {} does not fit in usize",
                        budget.max_tokens
                    ))
                })?;
            }
            if !request.min_p.is_finite() || !(0.0..=1.0).contains(&request.min_p) {
                return Err(BackendError::invalid_argument(format!(
                    "request {index} min_p {} must be finite in [0, 1]",
                    request.min_p
                )));
            }
            let prompt_len = u32_from_usize(request.prompt.len(), "prompt_len")?;
            let stop_len = u32_from_usize(request.stop_tokens.len(), "stop_len")?;
            let mut raw = empty_model_request();
            raw.prompt = if request.prompt.is_empty() {
                null()
            } else {
                request.prompt.as_ptr()
            };
            raw.prompt_len = prompt_len;
            raw.max_new_tokens = max_new_tokens;
            raw.temperature = request.temperature;
            raw.top_p = request.top_p;
            raw.top_k = request.top_k;
            raw.min_p = request.min_p;
            raw.seed = request.seed;
            raw.stop_tokens = if request.stop_tokens.is_empty() {
                null()
            } else {
                request.stop_tokens.as_ptr()
            };
            raw.stop_len = stop_len;
            raw.media = if raw_media_arrays[index].is_empty() {
                null()
            } else {
                raw_media_arrays[index].as_ptr()
            };
            raw.media_count = u32_from_usize(raw_media_arrays[index].len(), "media_count")?;
            raw_requests.push(raw);
        }

        Ok(raw_requests)
    }

    pub fn stats(&self) -> Result<ModelStats, BackendError> {
        let engine_stats = require_model_fn(self.inner.api().engine_stats, "engine_stats")?;
        let mut raw = empty_model_stats();
        // SAFETY: the engine handle is live for &self; raw is a valid, zero-initialized
        // out-struct with struct_size set to the compiled v1.0 size.
        let status = unsafe { engine_stats(self.raw, &mut raw) };
        check_status("engine_stats", status)?;
        if (raw.struct_size as usize) < size_of::<KestrelModelStats>() {
            return Err(BackendError::abi(format!(
                "engine_stats returned struct_size {} smaller than v1.0 size {}",
                raw.struct_size, KESTREL_MODEL_STATS_SIZE
            )));
        }
        if raw.flags != 0 {
            return Err(BackendError::abi(format!(
                "engine_stats returned non-zero flags {}",
                raw.flags
            )));
        }
        Ok(ModelStats::from_raw(&raw))
    }
}

impl ModelPackage {
    pub fn create_engine(&self, config: &ModelCreateConfig) -> Result<ModelEngine, BackendError> {
        let engine_create = require_model_fn(self.inner().api().engine_create, "engine_create")?;
        let model_dir = cstring_from_path(&config.model_dir, "model_dir")?;
        let backend_plugin_path =
            cstring_from_path(&config.backend_plugin_path, "backend_plugin_path")?;
        let options_json = serde_json::to_vec(&config.options).map_err(|error| {
            BackendError::invalid_argument(format!(
                "engine options are not serializable as JSON: {error}"
            ))
        })?;
        let mut args = empty_model_create_args();
        args.struct_size = KESTREL_MODEL_CREATE_ARGS_SIZE;
        args.model_dir = model_dir.as_ptr();
        args.backend_plugin_path = backend_plugin_path.as_ptr();
        args.device_index = config.device_index;
        args.compute_dtype = config.compute_dtype.unwrap_or(0);
        args.max_context = u32_from_usize(config.max_context, "max_context")?;
        args.max_sequences = u32_from_usize(config.max_sequences, "max_sequences")?;
        args.block_size = u32_from_usize(config.block_size, "block_size")?;
        args.kv_blocks = match config.kv_blocks {
            Some(blocks) => u32_from_usize(blocks, "kv_blocks")?,
            None => 0,
        };
        args.options_json = KestrelModelBytes {
            data: options_json.as_ptr(),
            length: options_json.len() as u64,
        };
        let mut raw: *mut KestrelModelEngine = null_mut();
        // SAFETY: the package is live, args and its CString paths are valid for this call,
        // and raw is a valid out pointer.
        let status = unsafe { engine_create(self.inner().plugin_ptr(), &args, &mut raw) };
        check_status("engine_create", status)?;
        if raw.is_null() {
            return Err(BackendError::abi("engine_create returned a null engine"));
        }
        Ok(ModelEngine::new(Arc::clone(self.inner()), raw))
    }
}

struct CallbackContext<'a> {
    on_token: &'a mut dyn FnMut(usize, u32),
    panicked: bool,
}

unsafe extern "C" fn token_trampoline(user_data: *mut c_void, request_index: u32, token: u32) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: user_data points to a CallbackContext valid for the synchronous generate call.
    let context = unsafe { &mut *user_data.cast::<CallbackContext<'_>>() };
    if context.panicked {
        return;
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (context.on_token)(request_index as usize, token);
    }));
    if let Err(payload) = result {
        context.panicked = true;
        std::mem::forget(payload);
    }
}

fn decode_finish_reason(raw: u32) -> Result<ModelFinishReason, BackendError> {
    match raw {
        KESTREL_MODEL_FINISH_LENGTH => Ok(ModelFinishReason::Length),
        KESTREL_MODEL_FINISH_STOP_TOKEN => Ok(ModelFinishReason::StopToken),
        other => Err(BackendError::abi(format!(
            "model output finish_reason {other} is invalid"
        ))),
    }
}

pub(super) fn cstring_from_path(path: &Path, field: &str) -> Result<CString, BackendError> {
    let text = path.to_str().ok_or_else(|| {
        BackendError::invalid_argument(format!("{field} path is not valid UTF-8"))
    })?;
    CString::new(text).map_err(|error| {
        BackendError::invalid_argument(format!(
            "{field} path contains an interior NUL byte: {error}"
        ))
    })
}

fn u32_from_usize(value: usize, field: &'static str) -> Result<u32, BackendError> {
    u32::try_from(value)
        .map_err(|_| BackendError::invalid_argument(format!("{field} {value} does not fit in u32")))
}

fn validate_model_media(
    request: &ModelGenerateRequest,
    request_index: usize,
) -> Result<(), BackendError> {
    let mut seen = std::collections::HashSet::with_capacity(request.media.len());
    for media in &request.media {
        if !seen.insert(media.media_index) {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} has duplicate media_index {}",
                media.media_index
            )));
        }
        if media.kind > 2 {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} media {} has invalid kind {}",
                media.media_index, media.kind
            )));
        }
        if media.width == 0 || media.height == 0 {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} media {} width and height must be positive",
                media.media_index
            )));
        }
        if media.frame_count == 0 {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} media {} frame_count must be at least 1",
                media.media_index
            )));
        }
        let expected = u64::from(media.frame_count)
            .checked_mul(u64::from(media.width))
            .and_then(|value| value.checked_mul(u64::from(media.height)))
            .and_then(|value| value.checked_mul(3))
            .ok_or_else(|| {
                BackendError::invalid_argument(format!(
                    "request {request_index} media {} pixel byte size overflow",
                    media.media_index
                ))
            })?;
        if media.pixels.len() as u64 != expected {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} media {} pixels length {} does not match {expected}",
                media.media_index,
                media.pixels.len()
            )));
        }
        if media.token_count == 0 {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} media {} token_count must be positive",
                media.media_index
            )));
        }
        let end = u64::from(media.token_offset)
            .checked_add(u64::from(media.token_count))
            .ok_or_else(|| {
                BackendError::invalid_argument(format!(
                    "request {request_index} media {} token span overflow",
                    media.media_index
                ))
            })?;
        if end > request.prompt.len() as u64 {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} media {} token span {end} exceeds prompt length {}",
                media.media_index,
                request.prompt.len()
            )));
        }
        if let Some(&position) = media
            .visual_token_positions
            .iter()
            .find(|&&position| position as usize >= request.prompt.len())
        {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} media {} visual token position {position} exceeds prompt length {}",
                media.media_index,
                request.prompt.len()
            )));
        }
        if (media.grid_h == 0) != (media.grid_w == 0) {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} media {} grid_h and grid_w must both be zero or positive",
                media.media_index
            )));
        }
        if media.grid_t != 0 && (media.grid_h == 0 || media.grid_w == 0) {
            return Err(BackendError::invalid_argument(format!(
                "request {request_index} media {} grid_t requires positive grid_h and grid_w",
                media.media_index
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_media;
#[cfg(test)]
mod tests_round;
