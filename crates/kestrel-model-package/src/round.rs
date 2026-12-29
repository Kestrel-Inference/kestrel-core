// SPDX-License-Identifier: Apache-2.0

//! Round-admission ABI glue (ABI minor 1): `engine_generate_round` and the
//! host callbacks that let a package admit requests at round boundaries.
//!
//! A package implements [`PackageEngine::generate_batch_round`]; this module
//! validates the raw arguments, turns the package's admission windows into
//! host callbacks that fill entry arrays in place, writes each entry's final
//! output, and converts every callback panic or error status back across the
//! C ABI boundary.

use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};

use kestrel_engine::{EngineError, GenerateOutput, GenerateRequest, ThinkingBudget};
use kestrel_model_abi::{
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_MODEL_OUTPUT_SIZE,
    KESTREL_MODEL_ROUND_ADMIT_SIZE, KESTREL_MODEL_ROUND_ARGS_SIZE, KESTREL_OK, KestrelModelEngine,
    KestrelModelOutput, KestrelModelRoundAdmit, KestrelModelRoundBatchArgs, KestrelStatus,
    status_is_ok,
};

use crate::buffers::{map_engine_error, usize_to_u64};
use crate::engine::{EngineHandle, RoundAdmitWindow};
use crate::request::{parse_request, write_output};

/// Per-entry bookkeeping shared by the callbacks of one `engine_generate_round`.
struct RoundEntries {
    /// `max_new_tokens` of each active entry; 0 marks an entry that is free
    /// (never filled, or finished through `on_finish`).
    max_new_tokens: Vec<usize>,
}

/// Shared callback state for one round-admission call.
struct RoundCallbacks<'a> {
    raw: &'a KestrelModelRoundBatchArgs,
    capacity: usize,
    entries: RefCell<RoundEntries>,
    panicked: Cell<bool>,
    abort_status: Cell<Option<KestrelStatus>>,
}

impl<'a> RoundCallbacks<'a> {
    fn new(raw: &'a KestrelModelRoundBatchArgs, capacity: usize) -> Self {
        Self {
            raw,
            capacity,
            entries: RefCell::new(RoundEntries {
                max_new_tokens: vec![0; capacity],
            }),
            panicked: Cell::new(false),
            abort_status: Cell::new(None),
        }
    }

    /// Parses one entry's request record from the raw arrays.
    fn entry_request(&self, index: usize) -> Result<GenerateRequest, KestrelStatus> {
        if self.raw.requests.is_null() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        // SAFETY: the host guarantees `requests` holds `capacity` entries and
        // `index < capacity` is checked by the caller.
        let request = unsafe { &*self.raw.requests.add(index) };
        let session_id = if self.raw.session_ids.is_null() {
            0
        } else {
            // SAFETY: session_ids holds `capacity` entries when non-null.
            unsafe { *self.raw.session_ids.add(index) }
        };
        let budget = unsafe { entry_budget(self.raw, index)? };
        parse_request(request, session_id, budget)
    }

    /// Validates the output buffer of entry `index`.
    fn output_ptr(
        &self,
        index: usize,
        max_new_tokens: usize,
    ) -> Result<*mut KestrelModelOutput, KestrelStatus> {
        if self.raw.outputs.is_null() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        // SAFETY: the host guarantees `outputs` holds `capacity` entries and
        // `index < capacity` is checked by the caller.
        let ptr = unsafe { self.raw.outputs.add(index) };
        // SAFETY: ptr is a live caller-owned output entry.
        let output = unsafe { &*ptr };
        if usize::try_from(output.struct_size).unwrap_or(usize::MAX)
            < KESTREL_MODEL_OUTPUT_SIZE as usize
            || output.tokens.is_null()
            || u64::from(output.tokens_capacity) < usize_to_u64(max_new_tokens)
        {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        Ok(ptr)
    }

    /// Invokes the host admission callback for `window` and parses the
    /// entries the host filled into `out`.
    fn admit(
        &self,
        window: RoundAdmitWindow,
        out: &mut Vec<GenerateRequest>,
    ) -> Result<(), EngineError> {
        let end = window.index.checked_add(window.max_count).ok_or_else(|| {
            EngineError::InvalidArgument("round admit window overflows".to_string())
        })?;
        if end > self.capacity {
            return Err(EngineError::InvalidArgument(format!(
                "round admit window {}..{end} exceeds capacity {}",
                window.index, self.capacity
            )));
        }
        let callback = self.raw.admit_requests.ok_or_else(|| {
            EngineError::Unsupported("round batch was opened without an admit callback".to_string())
        })?;
        let mut raw_window = KestrelModelRoundAdmit {
            struct_size: KESTREL_MODEL_ROUND_ADMIT_SIZE,
            flags: 0,
            index: u32::try_from(window.index).map_err(|_| {
                EngineError::InvalidArgument("round admit index does not fit in u32".to_string())
            })?,
            max_count: u32::try_from(window.max_count).map_err(|_| {
                EngineError::InvalidArgument(
                    "round admit max_count does not fit in u32".to_string(),
                )
            })?,
            count: 0,
            reserved0: 0,
        };
        let call_ok = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: the host keeps its admit callback and user data live for
            // the duration of the batch call.
            unsafe { callback(self.raw.admit_user_data, &mut raw_window) }
        }));
        let status = match call_ok {
            Ok(status) => status,
            Err(_) => {
                self.panicked.set(true);
                return Err(EngineError::InvalidArgument(
                    "round admit callback panicked".to_string(),
                ));
            }
        };
        if !status_is_ok(status) {
            self.abort_status.set(Some(status));
            return Err(EngineError::InvalidArgument(format!(
                "round admit callback returned status {status}"
            )));
        }
        let count = raw_window.count as usize;
        if count > window.max_count {
            return Err(EngineError::InvalidArgument(format!(
                "round admit callback filled {count} entries for a window of {}",
                window.max_count
            )));
        }
        for offset in 0..count {
            let index = window.index + offset;
            // An admission window must only name free entries: reusing an
            // active index would overwrite that entry's output record.
            if self.entries.borrow().max_new_tokens[index] != 0 {
                return Err(EngineError::InvalidArgument(format!(
                    "round admit entry {index} is already active"
                )));
            }
            let request = self.entry_request(index).map_err(status_error)?;
            self.output_ptr(index, request.max_new_tokens)
                .map_err(status_error)?;
            self.entries.borrow_mut().max_new_tokens[index] = request.max_new_tokens;
            out.push(request);
        }
        Ok(())
    }

    /// Streams one token to the host `on_token` callback.
    fn on_token(&self, entry: usize, token: u32) {
        if self.panicked.get() || entry >= self.capacity {
            return;
        }
        let Some(callback) = self.raw.on_token else {
            return;
        };
        // `entry < capacity` was checked above and the ABI limits capacity to
        // u32, so the conversion cannot fail; `u32::MAX` is only a fallback.
        let entry = u32::try_from(entry).unwrap_or(u32::MAX);
        let ok = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: the host keeps its token callback and user data live for
            // the duration of the batch call.
            unsafe { callback(self.raw.user_data, entry, token) }
        }))
        .is_ok();
        if !ok {
            self.panicked.set(true);
        }
    }

    /// Writes one entry's final output and notifies the host `on_finish`.
    fn on_finish(&self, entry: usize, output: GenerateOutput) {
        if self.panicked.get() || entry >= self.capacity {
            self.panicked.set(true);
            return;
        }
        let max_new_tokens = self.entries.borrow().max_new_tokens[entry];
        if max_new_tokens == 0 {
            self.panicked.set(true);
            return;
        }
        let ptr = match self.output_ptr(entry, max_new_tokens) {
            Ok(ptr) => ptr,
            Err(_) => {
                self.panicked.set(true);
                return;
            }
        };
        // SAFETY: ptr is a validated output entry and max_new_tokens matches its buffer.
        if unsafe { write_output(ptr, &output, max_new_tokens) }.is_err() {
            self.panicked.set(true);
            return;
        }
        // The entry is free again once its output is written, so the package
        // may admit a new request into the same index on a later round.
        self.entries.borrow_mut().max_new_tokens[entry] = 0;
        let finish_reason = finish_reason_raw(output.finish_reason);
        if let Some(callback) = self.raw.on_finish {
            // `entry < capacity` was checked above and the ABI limits capacity
            // to u32, so the conversion cannot fail; `u32::MAX` is only a fallback.
            let entry = u32::try_from(entry).unwrap_or(u32::MAX);
            let ok = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: the host keeps its finish callback and user data live
                // for the duration of the batch call.
                unsafe { callback(self.raw.user_data, entry, finish_reason) }
            }))
            .is_ok();
            if !ok {
                self.panicked.set(true);
            }
        }
    }
}

fn status_error(status: KestrelStatus) -> EngineError {
    EngineError::InvalidArgument(format!("round batch entry rejected with status {status}"))
}

fn finish_reason_raw(reason: kestrel_engine::FinishReason) -> u32 {
    match reason {
        kestrel_engine::FinishReason::Length => kestrel_model_abi::KESTREL_MODEL_FINISH_LENGTH,
        kestrel_engine::FinishReason::StopToken => {
            kestrel_model_abi::KESTREL_MODEL_FINISH_STOP_TOKEN
        }
    }
}

/// # Safety
/// `raw` must be a valid round batch args struct and `index < capacity`.
unsafe fn entry_budget(
    raw: &KestrelModelRoundBatchArgs,
    index: usize,
) -> Result<Option<ThinkingBudget>, KestrelStatus> {
    if raw.thinking_budget_max.is_null() {
        return Ok(None);
    }
    // SAFETY: thinking_budget_max holds `capacity` entries when non-null.
    let max_tokens = unsafe { *raw.thinking_budget_max.add(index) };
    if max_tokens == 0 {
        return Ok(None);
    }
    if raw.thinking_close_tokens.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: thinking_close_tokens holds `capacity` entries when non-null.
    let close_token = unsafe { *raw.thinking_close_tokens.add(index) };
    Ok(Some(ThinkingBudget {
        max_tokens: usize::try_from(max_tokens).map_err(|_| KESTREL_ERR_INVALID_ARG)?,
        close_token,
    }))
}

/// Reads and validates a round batch args struct.
fn read_round_args(
    args: *const KestrelModelRoundBatchArgs,
) -> Result<KestrelModelRoundBatchArgs, KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: args is non-null and its first field is the ABI struct_size.
    let struct_size = unsafe { std::ptr::read_unaligned(args.cast::<u32>()) };
    if usize::try_from(struct_size).unwrap_or(usize::MAX) < KESTREL_MODEL_ROUND_ARGS_SIZE as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: args covers struct_size >= size_of::<KestrelModelRoundBatchArgs>() bytes.
    let raw = unsafe { std::ptr::read_unaligned(args) };
    if raw.flags != 0 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    Ok(raw)
}

/// # Safety
///
/// `engine` must be a live engine handle, `args` a valid round batch args
/// pointer, and the entry arrays valid and writable as described by the ABI.
pub unsafe extern "C" fn engine_generate_round(
    engine: *mut KestrelModelEngine,
    args: *const KestrelModelRoundBatchArgs,
) -> KestrelStatus {
    if engine.is_null() || args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let raw = match read_round_args(args) {
        Ok(raw) => raw,
        Err(status) => return status,
    };
    let capacity = raw.capacity as usize;
    let initial = raw.num_requests as usize;
    if initial > capacity {
        return KESTREL_ERR_INVALID_ARG;
    }
    if initial == 0 {
        return KESTREL_OK;
    }
    if raw.requests.is_null() || raw.outputs.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let callbacks = RoundCallbacks::new(&raw, capacity);
    let mut requests = Vec::with_capacity(initial);
    for index in 0..initial {
        let request = match callbacks.entry_request(index) {
            Ok(request) => request,
            Err(status) => return status,
        };
        if let Err(status) = callbacks.output_ptr(index, request.max_new_tokens) {
            return status;
        }
        callbacks.entries.borrow_mut().max_new_tokens[index] = request.max_new_tokens;
        requests.push(request);
    }
    // SAFETY: engine came from engine_create and stays live for this call.
    let handle = unsafe { &mut *engine.cast::<EngineHandle>() };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut admit =
            |window: RoundAdmitWindow, out: &mut Vec<GenerateRequest>| callbacks.admit(window, out);
        let mut on_token = |entry: usize, token: u32| callbacks.on_token(entry, token);
        let mut on_finish =
            |entry: usize, output: GenerateOutput| callbacks.on_finish(entry, output);
        handle.engine.generate_batch_round(
            capacity,
            &requests,
            &mut admit,
            &mut on_token,
            &mut on_finish,
        )
    }));
    if let Some(status) = callbacks.abort_status.get() {
        return status;
    }
    if callbacks.panicked.get() {
        return KESTREL_ERR_INTERNAL;
    }
    match result {
        Ok(Ok(())) => KESTREL_OK,
        Ok(Err(error)) => map_engine_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}
