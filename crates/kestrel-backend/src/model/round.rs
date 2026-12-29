// SPDX-License-Identifier: Apache-2.0

//! Host side of the ABI minor 1 round-admission call (`engine_generate_round`).
//!
//! The host passes a fixed `capacity` of entry slots. Entries
//! `0..requests.len()` start the batch; the package admits further entries
//! through `admit_requests` at round boundaries while the batch runs, and
//! each entry completes through `on_finish` with its final output.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::null;

use kestrel_model_abi::{
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_MODEL_FINISH_LENGTH,
    KESTREL_MODEL_FINISH_STOP_TOKEN, KESTREL_MODEL_OUTPUT_SIZE, KESTREL_MODEL_ROUND_ADMIT_SIZE,
    KESTREL_MODEL_ROUND_ARGS_SIZE, KESTREL_OK, KestrelModelMediaItem, KestrelModelOutput,
    KestrelModelRequest, KestrelModelRoundAdmit, KestrelModelRoundBatchArgs, KestrelStatus,
};

use crate::error::BackendError;
use crate::ffi::check_status;
use crate::model::engine::{
    ModelEngine, ModelFinishReason, ModelGenerateOutput, ModelGenerateRequest,
};

/// One admission window the package offers to the host: a contiguous run of
/// free entry indices in the batch arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelRoundWindow {
    pub index: usize,
    pub max_count: usize,
}

/// Host callback that fills an admission window with new requests.
pub type RoundAdmitFn<'a> =
    &'a mut dyn FnMut(ModelRoundWindow, &mut Vec<ModelGenerateRequest>) -> Result<(), BackendError>;
/// Host callback that receives streamed tokens.
pub type RoundTokenFn<'a> = &'a mut dyn FnMut(usize, u32);
/// Host callback that receives each entry's final output once.
pub type RoundFinishFn<'a> = &'a mut dyn FnMut(usize, ModelGenerateOutput);

/// Host callbacks invoked by a round batch, one per token / final output, and
/// the one that fills admission windows.
pub struct RoundHandlers<'a> {
    pub admit: RoundAdmitFn<'a>,
    pub on_token: RoundTokenFn<'a>,
    pub on_finish: RoundFinishFn<'a>,
}

/// Per-call state shared by the raw ABI callbacks. All entry arrays are sized
/// `capacity` up front and only mutated in place, so their addresses stay
/// valid for the whole synchronous call.
struct RoundState<'a> {
    capacity: usize,
    handlers: RoundHandlers<'a>,
    requests: Vec<KestrelModelRequest>,
    outputs: Vec<KestrelModelOutput>,
    buffers: Vec<Vec<u32>>,
    media: Vec<Vec<KestrelModelMediaItem>>,
    /// Per-entry request kept alive so its prompt/stop buffers (which the raw
    /// request record points into) stay put while the entry is active. An
    /// entry is released when its output is reported, so a long-lived batch
    /// that admits new requests into freed entries does not grow this.
    keep: Vec<Option<ModelGenerateRequest>>,
    session_ids: Vec<u64>,
    budget_max: Vec<u32>,
    close_tokens: Vec<u32>,
    /// Entries already filled (initial batch or an admission window); a
    /// package may not reuse an active entry index.
    filled: Vec<bool>,
    /// First callback error message, reported by `generate_round` when the
    /// raw call returns.
    last_error: Option<String>,
    failed: bool,
}

impl<'a> RoundState<'a> {
    fn new(capacity: usize, handlers: RoundHandlers<'a>) -> Self {
        Self {
            capacity,
            handlers,
            requests: vec![kestrel_model_abi::empty_model_request(); capacity],
            outputs: vec![kestrel_model_abi::empty_model_output(); capacity],
            buffers: (0..capacity).map(|_| Vec::new()).collect(),
            media: (0..capacity).map(|_| Vec::new()).collect(),
            keep: (0..capacity).map(|_| None).collect(),
            session_ids: vec![0; capacity],
            budget_max: vec![0; capacity],
            close_tokens: vec![0; capacity],
            filled: vec![false; capacity],
            last_error: None,
            failed: false,
        }
    }

    /// Encodes `request` into entry `entry`: raw request, token buffer and
    /// output record. Keeps the request and its media alive in this state.
    fn fill_entry(
        &mut self,
        entry: usize,
        request: ModelGenerateRequest,
    ) -> Result<(), BackendError> {
        if entry >= self.capacity {
            return Err(BackendError::invalid_argument(format!(
                "round entry {entry} exceeds capacity {}",
                self.capacity
            )));
        }
        if self.filled[entry] {
            return Err(BackendError::invalid_argument(format!(
                "round entry {entry} is already active"
            )));
        }
        let raw_media = ModelEngine::encode_media(std::slice::from_ref(&request))?;
        let media = raw_media.into_iter().next().unwrap_or_default();
        let raw_requests = ModelEngine::encode_requests(
            std::slice::from_ref(&request),
            std::slice::from_ref(&media),
        )?;
        let mut raw = raw_requests.into_iter().next().ok_or_else(|| {
            BackendError::abi("round request encoding produced no entry".to_string())
        })?;
        self.buffers[entry] = vec![0u32; request.max_new_tokens.max(1)];
        self.media[entry] = media;
        raw.media = if self.media[entry].is_empty() {
            null()
        } else {
            self.media[entry].as_ptr()
        };
        self.session_ids[entry] = request.session_id;
        let (max_tokens, close_token) = request
            .thinking_budget
            .map_or((0, 0), |budget| (budget.max_tokens, budget.close_token));
        self.budget_max[entry] = max_tokens;
        self.close_tokens[entry] = close_token;
        // Moving the request into its slot keeps its heap buffers (prompt,
        // stop tokens) in place, so the raw request record written above
        // keeps pointing at valid memory for as long as the entry is active.
        self.keep[entry] = Some(request);
        self.requests[entry] = raw;
        let tokens_capacity = u32::try_from(self.buffers[entry].len()).map_err(|_| {
            BackendError::invalid_argument("round token buffer exceeds u32".to_string())
        })?;
        let mut output = kestrel_model_abi::empty_model_output();
        output.struct_size = KESTREL_MODEL_OUTPUT_SIZE;
        output.tokens = self.buffers[entry].as_mut_ptr();
        output.tokens_capacity = tokens_capacity;
        self.outputs[entry] = output;
        self.filled[entry] = true;
        Ok(())
    }

    /// Host admission callback: hands the package's window to the host, then
    /// fills entries `index..index+count` from what it returned.
    fn admit(&mut self, window: &mut KestrelModelRoundAdmit) -> KestrelStatus {
        if (window.struct_size as usize) < KESTREL_MODEL_ROUND_ADMIT_SIZE as usize {
            self.fail(format!(
                "round admit window struct_size {} is too small",
                window.struct_size
            ));
            return KESTREL_ERR_INVALID_ARG;
        }
        let index = window.index as usize;
        let max_count = window.max_count as usize;
        let Some(end) = index.checked_add(max_count) else {
            self.fail("round admit window overflows".to_string());
            return KESTREL_ERR_INVALID_ARG;
        };
        if end > self.capacity {
            self.fail(format!(
                "round admit window {index}..{end} exceeds capacity {}",
                self.capacity
            ));
            return KESTREL_ERR_INVALID_ARG;
        }
        window.count = 0;
        if max_count == 0 {
            return KESTREL_OK;
        }
        let mut admitted: Vec<ModelGenerateRequest> = Vec::new();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            (self.handlers.admit)(ModelRoundWindow { index, max_count }, &mut admitted)
        }));
        let admitted = match outcome {
            Ok(Ok(())) => admitted,
            Ok(Err(error)) => {
                self.fail(error.to_string());
                return KESTREL_ERR_INTERNAL;
            }
            Err(_) => {
                self.fail("round admit callback panicked".to_string());
                return KESTREL_ERR_INTERNAL;
            }
        };
        if admitted.len() > max_count {
            self.fail(format!(
                "round admit callback returned {} requests for a window of {max_count}",
                admitted.len()
            ));
            return KESTREL_ERR_INVALID_ARG;
        }
        let count = admitted.len();
        for (offset, request) in admitted.into_iter().enumerate() {
            if let Err(error) = self.fill_entry(index + offset, request) {
                self.fail(error.to_string());
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        window.count = u32::try_from(count).unwrap_or(0);
        KESTREL_OK
    }

    /// Records the first callback failure message for `generate_round`.
    fn fail(&mut self, message: String) {
        self.failed = true;
        if self.last_error.is_none() {
            self.last_error = Some(message);
        }
    }

    /// Reads the finished output record of `entry` from the raw arrays.
    fn finished_output(&self, entry: usize, finish_reason: u32) -> Option<ModelGenerateOutput> {
        let reason = match finish_reason {
            KESTREL_MODEL_FINISH_LENGTH => ModelFinishReason::Length,
            KESTREL_MODEL_FINISH_STOP_TOKEN => ModelFinishReason::StopToken,
            _ => return None,
        };
        let raw = self.outputs.get(entry)?;
        let tokens_len = usize::try_from(raw.tokens_len).ok()?;
        let buffer = self.buffers.get(entry)?;
        if tokens_len > buffer.len() {
            return None;
        }
        let cached_prompt_tokens = usize::try_from(raw.reserved0).ok()?;
        Some(ModelGenerateOutput {
            tokens: buffer[..tokens_len].to_vec(),
            finish_reason: reason,
            cached_prompt_tokens,
        })
    }
}

/// # Safety
/// `user_data` must point to the live `RoundState` supplied in the batch args.
unsafe extern "C" fn token_trampoline(user_data: *mut c_void, entry: u32, token: u32) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: user_data is the RoundState pointer passed by `generate_round`.
    let state = unsafe { &mut *user_data.cast::<RoundState<'_>>() };
    if state.failed || entry as usize >= state.capacity {
        state.fail(format!("round token callback for invalid entry {entry}"));
        return;
    }
    let ok = catch_unwind(AssertUnwindSafe(|| {
        (state.handlers.on_token)(entry as usize, token)
    }))
    .is_ok();
    if !ok {
        state.fail("round token callback panicked".to_string());
    }
}

/// # Safety
/// `user_data` must point to the live `RoundState` supplied in the batch args.
unsafe extern "C" fn finish_trampoline(user_data: *mut c_void, entry: u32, finish_reason: u32) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: user_data is the RoundState pointer passed by `generate_round`.
    let state = unsafe { &mut *user_data.cast::<RoundState<'_>>() };
    let entry = entry as usize;
    let Some(output) = state.finished_output(entry, finish_reason) else {
        state.fail(format!(
            "round finish callback for entry {entry} has an invalid output record"
        ));
        return;
    };
    // The entry is no longer active once its output is reported: release its
    // request and let the package admit a new one into the same index. The raw
    // request record is cleared too so no stale pointer survives the release.
    state.filled[entry] = false;
    state.keep[entry] = None;
    state.media[entry].clear();
    state.requests[entry] = kestrel_model_abi::empty_model_request();
    let ok = catch_unwind(AssertUnwindSafe(|| {
        (state.handlers.on_finish)(entry, output)
    }))
    .is_ok();
    if !ok {
        state.fail("round finish callback panicked".to_string());
    }
}

/// # Safety
/// `user_data` must point to the live `RoundState` supplied in the batch args.
unsafe extern "C" fn admit_trampoline(
    user_data: *mut c_void,
    window: *mut KestrelModelRoundAdmit,
) -> KestrelStatus {
    if user_data.is_null() || window.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: user_data is the RoundState pointer passed by `generate_round`.
    let state = unsafe { &mut *user_data.cast::<RoundState<'_>>() };
    // SAFETY: window is the package's non-null admission window for this call.
    let window = unsafe { &mut *window };
    state.admit(window)
}

impl ModelEngine {
    /// True when the loaded package implements the ABI minor 1 round entry.
    pub fn round_capable(&self) -> bool {
        self.inner.api().abi_minor >= 1 && self.inner.api().engine_generate_round.is_some()
    }

    /// Runs a round-admission batch over `capacity` entry slots.
    ///
    /// `requests` occupy entries `0..requests.len()`. While the batch runs the
    /// package may admit further entries through `handlers.admit`; each entry
    /// streams tokens through `handlers.on_token` and reports its final output
    /// through `handlers.on_finish` exactly once. Packages without the round
    /// entry fall back to one streaming batch and one `on_finish` per entry.
    pub fn generate_round(
        &mut self,
        capacity: usize,
        requests: &[ModelGenerateRequest],
        handlers: RoundHandlers<'_>,
    ) -> Result<(), BackendError> {
        if requests.is_empty() {
            return Ok(());
        }
        if requests.len() > capacity {
            return Err(BackendError::invalid_argument(format!(
                "round batch has {} requests for capacity {capacity}",
                requests.len()
            )));
        }
        if !self.round_capable() {
            return self.generate_round_fallback(requests, handlers);
        }
        let call =
            self.inner.api().engine_generate_round.ok_or_else(|| {
                BackendError::abi("model vtable is missing `engine_generate_round`")
            })?;
        let mut state = RoundState::new(capacity, handlers);
        for (entry, request) in requests.iter().enumerate() {
            state.fill_entry(entry, request.clone())?;
        }
        let state_ptr = (&mut state as *mut RoundState<'_>).cast::<c_void>();
        let args = KestrelModelRoundBatchArgs {
            struct_size: KESTREL_MODEL_ROUND_ARGS_SIZE,
            flags: 0,
            capacity: u32::try_from(capacity)
                .map_err(|_| BackendError::invalid_argument("round capacity exceeds u32"))?,
            num_requests: u32::try_from(requests.len())
                .map_err(|_| BackendError::invalid_argument("request count exceeds u32"))?,
            requests: state.requests.as_ptr(),
            outputs: state.outputs.as_mut_ptr(),
            on_token: Some(token_trampoline),
            user_data: state_ptr,
            on_finish: Some(finish_trampoline),
            session_ids: state.session_ids.as_ptr(),
            thinking_budget_max: state.budget_max.as_ptr(),
            thinking_close_tokens: state.close_tokens.as_ptr(),
            admit_requests: Some(admit_trampoline),
            admit_user_data: state_ptr,
        };
        // SAFETY: the engine handle is live for &mut self; every array and
        // buffer referenced by `args` lives in `state` for this synchronous
        // call, and `state` outlives the call.
        let status = unsafe { call(self.raw, &args) };
        let failed = state.failed;
        let last_error = state.last_error.take();
        check_status("engine_generate_round", status)?;
        if failed {
            return Err(BackendError::abi(format!(
                "round batch callback failed: {}",
                last_error.unwrap_or_else(|| "unknown callback error".to_string())
            )));
        }
        Ok(())
    }

    /// Old-package path: one streaming batch, then `on_finish` per output.
    fn generate_round_fallback(
        &mut self,
        requests: &[ModelGenerateRequest],
        handlers: RoundHandlers<'_>,
    ) -> Result<(), BackendError> {
        let RoundHandlers {
            on_token,
            on_finish,
            ..
        } = handlers;
        let outputs = self.generate_streaming(requests, &mut *on_token)?;
        for (entry, output) in outputs.into_iter().enumerate() {
            on_finish(entry, output);
        }
        Ok(())
    }
}
