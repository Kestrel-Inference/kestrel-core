// SPDX-License-Identifier: Apache-2.0

//! Engine ABI callbacks shared by all model packages.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr::null_mut;

use kestrel_engine::{EngineError, GenerateOutput, GenerateRequest};
use kestrel_model_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_ERR_INTERNAL,
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_OUTPUT_SIZE,
    KESTREL_MODEL_STATS_SIZE, KESTREL_OK, KestrelModelBatchArgs, KestrelModelCreateArgs,
    KestrelModelEngine, KestrelModelOutput, KestrelModelPlugin, KestrelModelStats,
    KestrelModelTokenCallback, KestrelStatus,
};

use crate::buffers::{c_path, map_engine_error, usize_to_u64};
use crate::plugin::Package;
use crate::request::{
    options_bytes, parse_batch, read_create_args, read_model_batch_args, write_output,
};

/// Validated `engine_create` inputs passed to [`Package::load_engine`].
pub struct EngineCreateParams<'a> {
    pub model_dir: &'a Path,
    pub backend_plugin_path: &'a Path,
    pub device_index: u32,
    pub compute_dtype: Option<u32>,
    pub max_context: usize,
    pub max_sequences: usize,
    pub block_size: usize,
    pub kv_blocks_override: Option<usize>,
    pub options_json: &'a [u8],
}

/// Window of contiguous free entry indices a round-admission package offers
/// to the host at a round boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundAdmitWindow {
    /// First entry index the package has free (start of a contiguous run).
    pub index: usize,
    /// Maximum number of contiguous free entries starting at `index`.
    pub max_count: usize,
}

/// Host callback that fills an admission window with new requests.
pub type RoundAdmitFn<'a> =
    &'a mut dyn FnMut(RoundAdmitWindow, &mut Vec<GenerateRequest>) -> Result<(), EngineError>;
/// Host callback that receives streamed tokens.
pub type RoundTokenFn<'a> = &'a mut dyn FnMut(usize, u32);
/// Host callback that receives each entry's final output once.
pub type RoundFinishFn<'a> = &'a mut dyn FnMut(usize, GenerateOutput);

/// Model engine operations required by the Model Package ABI v1.1.
pub trait PackageEngine {
    fn generate_batch(
        &mut self,
        requests: &[GenerateRequest],
    ) -> Result<Vec<GenerateOutput>, EngineError>;

    fn generate_batch_streaming(
        &mut self,
        requests: &[GenerateRequest],
        on_token: &mut dyn FnMut(usize, u32),
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        let _ = on_token;
        self.generate_batch(requests)
    }

    /// Round-admission batch (ABI minor 1, optional capability).
    ///
    /// `capacity` is the number of entry slots (`<= max_sequences`); entry
    /// indices are the `request_index` values passed to `on_token` and
    /// `on_finish`. `requests` are the initial entries `0..requests.len()`.
    /// The package calls `admit(window, out)` at round boundaries (after the
    /// initial prefill, then after each decode round's emissions) while active
    /// entries are below capacity: it sets `window` to a contiguous run of
    /// free entries and the host pushes `0..=max_count` requests into `out`,
    /// entry `k` mapping to `window.index + k`. `on_finish` is called exactly
    /// once per entry after its output is final.
    ///
    /// The default falls back to a single streaming batch over the initial
    /// requests, so packages without the capability keep working.
    fn generate_batch_round(
        &mut self,
        _capacity: usize,
        requests: &[GenerateRequest],
        _admit: RoundAdmitFn<'_>,
        on_token: RoundTokenFn<'_>,
        on_finish: RoundFinishFn<'_>,
    ) -> Result<(), EngineError> {
        // The default batch admits nothing after it starts; packages that
        // support round admission override this method.
        let outputs = self.generate_batch_streaming(requests, on_token)?;
        for (index, output) in outputs.into_iter().enumerate() {
            on_finish(index, output);
        }
        Ok(())
    }

    fn stats(&self) -> KestrelModelStats;
}

#[repr(C)]
pub(crate) struct EngineHandle {
    pub(crate) engine: Box<dyn PackageEngine>,
}

struct CallbackState {
    callback: KestrelModelTokenCallback,
    user_data: *mut c_void,
    failed: bool,
}

impl CallbackState {
    fn emit(&mut self, index: usize, token: u32, count: usize) {
        if self.failed {
            return;
        }
        let Some(index) = u32::try_from(index).ok().filter(|&i| (i as usize) < count) else {
            self.failed = true;
            return;
        };
        self.failed = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: the caller keeps the callback and its data live for this batch.
            unsafe { (self.callback)(self.user_data, index, token) };
        }))
        .is_err();
    }
}

/// # Safety
///
/// `args` must be a valid `KestrelModelCreateArgs` pointer (or null) and
/// `engine_out` a valid writable out-pointer (or null).
pub unsafe extern "C" fn engine_create<M: Package>(
    _plugin: *mut KestrelModelPlugin,
    args: *const KestrelModelCreateArgs,
    engine_out: *mut *mut KestrelModelEngine,
) -> KestrelStatus {
    if args.is_null() || engine_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: engine_out is a non-null writable out pointer.
    unsafe { *engine_out = null_mut() };
    let raw = match read_create_args(args) {
        Ok(raw) => raw,
        Err(status) => return status,
    };
    if raw.flags != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let Some(model_dir) = c_path(raw.model_dir) else {
        return KESTREL_ERR_INVALID_ARG;
    };
    let Some(backend_plugin_path) = c_path(raw.backend_plugin_path) else {
        return KESTREL_ERR_INVALID_ARG;
    };
    let compute_dtype = match raw.compute_dtype {
        0 => None,
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Some(raw.compute_dtype),
        _ => return KESTREL_ERR_UNSUPPORTED,
    };
    if raw.max_context == 0 || raw.max_sequences == 0 || raw.block_size == 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let kv_blocks_override = if raw.kv_blocks == 0 {
        None
    } else {
        Some(usize::try_from(raw.kv_blocks).unwrap_or(usize::MAX))
    };
    let options_json = match options_bytes(&raw) {
        Ok(bytes) => bytes,
        Err(status) => return status,
    };
    let params = EngineCreateParams {
        model_dir: model_dir.as_path(),
        backend_plugin_path: backend_plugin_path.as_path(),
        device_index: raw.device_index,
        compute_dtype,
        max_context: raw.max_context as usize,
        max_sequences: raw.max_sequences as usize,
        block_size: raw.block_size as usize,
        kv_blocks_override,
        options_json,
    };
    let result = catch_unwind(AssertUnwindSafe(|| M::load_engine(params)));
    match result {
        Ok(Ok(engine)) => {
            let handle = Box::new(EngineHandle {
                engine: Box::new(engine),
            });
            // SAFETY: engine_out is non-null; handle ownership moves to caller.
            unsafe { *engine_out = Box::into_raw(handle).cast::<KestrelModelEngine>() };
            KESTREL_OK
        }
        Ok(Err(error)) => map_engine_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

/// # Safety
///
/// `engine` must be a handle returned by `engine_create` and not yet destroyed.
pub unsafe extern "C" fn engine_destroy(engine: *mut KestrelModelEngine) -> KestrelStatus {
    if engine.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: engine was produced by Box::into_raw in engine_create and destroyed once.
    unsafe {
        drop(Box::from_raw(engine.cast::<EngineHandle>()));
    }
    KESTREL_OK
}

/// # Safety
///
/// `engine` must be a live engine handle and `out` a writable stats out-pointer
/// of at least `KESTREL_MODEL_STATS_SIZE` bytes.
pub unsafe extern "C" fn engine_stats(
    engine: *mut KestrelModelEngine,
    out: *mut KestrelModelStats,
) -> KestrelStatus {
    if engine.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is non-null; read struct_size before writing within caller capacity.
    let caller_size = unsafe { (*out).struct_size };
    if usize::try_from(caller_size).unwrap_or(usize::MAX) < KESTREL_MODEL_STATS_SIZE as usize {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: engine pointer came from engine_create and remains valid for this call.
    let handle = unsafe { &*engine.cast::<EngineHandle>() };
    let stats = handle.engine.stats();
    // SAFETY: caller validated struct_size >= KESTREL_MODEL_STATS_SIZE;
    // copy the full current struct.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&stats as *const KestrelModelStats).cast::<u8>(),
            out.cast::<u8>(),
            std::mem::size_of::<KestrelModelStats>(),
        )
    };
    KESTREL_OK
}

/// # Safety
/// The caller provides `num_requests` entries for each non-null input array.
unsafe fn validate_output_buffers(
    raw_args: &KestrelModelBatchArgs,
    requests: &[GenerateRequest],
) -> Result<Vec<*mut KestrelModelOutput>, KestrelStatus> {
    let mut output_ptrs = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        // SAFETY: outputs array has num_requests entries.
        let ptr = unsafe { raw_args.outputs.add(index) };
        // SAFETY: ptr is valid; validate output buffer before calling engine.
        let output = unsafe { &*ptr };
        if usize::try_from(output.struct_size).unwrap_or(usize::MAX)
            < KESTREL_MODEL_OUTPUT_SIZE as usize
            || output.tokens.is_null()
            || u64::from(output.tokens_capacity) < usize_to_u64(request.max_new_tokens)
        {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        output_ptrs.push(ptr);
    }
    Ok(output_ptrs)
}

/// # Safety
///
/// `engine` must be a live engine handle, `args` a valid batch args pointer,
/// and output buffers writable for the requested token counts.
pub unsafe extern "C" fn engine_generate(
    engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    if engine.is_null() || args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let raw_args = match read_model_batch_args(args) {
        Ok(args) => args,
        Err(status) => return status,
    };
    if raw_args.num_requests == 0 {
        return KESTREL_OK;
    }
    if raw_args.requests.is_null() || raw_args.outputs.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let count = raw_args.num_requests as usize;
    // SAFETY: the request array is non-null and all inputs are live for the batch.
    let requests = match unsafe { parse_batch(&raw_args) } {
        Ok(requests) => requests,
        Err(status) => return status,
    };
    // SAFETY: outputs array has num_requests entries.
    let output_ptrs = match unsafe { validate_output_buffers(&raw_args, &requests) } {
        Ok(pointers) => pointers,
        Err(status) => return status,
    };
    let mut callback_state = raw_args.on_token.map(|callback| CallbackState {
        callback,
        user_data: raw_args.user_data,
        failed: false,
    });
    // SAFETY: engine pointer came from engine_create; keep the boxed handle alive.
    let handle = unsafe { &mut *engine.cast::<EngineHandle>() };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut on_token = |index: usize, token: u32| {
            if let Some(state) = callback_state.as_mut() {
                state.emit(index, token, count);
            }
        };
        if raw_args.on_token.is_some() {
            handle
                .engine
                .generate_batch_streaming(&requests, &mut on_token)
        } else {
            handle.engine.generate_batch(&requests)
        }
    }));
    if callback_state.as_ref().is_some_and(|state| state.failed) {
        return KESTREL_ERR_INTERNAL;
    }
    match result {
        Ok(Ok(outputs)) if outputs.len() == count => {
            for (index, (output, ptr)) in outputs.iter().zip(output_ptrs).enumerate() {
                // SAFETY: this batch's output slots and token buffers were validated before generation.
                if let Err(status) =
                    unsafe { write_output(ptr, output, requests[index].max_new_tokens) }
                {
                    return status;
                }
            }
            KESTREL_OK
        }
        Ok(Ok(_)) => KESTREL_ERR_INTERNAL,
        Ok(Err(error)) => map_engine_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}
