// SPDX-License-Identifier: Apache-2.0

//! Model Package ABI v1.0 protocol callbacks shared by all model packages.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::null_mut;

use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_OK,
    KestrelModelBuffer, KestrelModelDetokenizeArgs, KestrelModelOutputParser,
    KestrelModelParserArgs, KestrelModelParserOutput, KestrelModelParserPushArgs,
    KestrelModelPlugin, KestrelModelProtocol, KestrelModelProtocolCreateArgs,
    KestrelModelTokenBuffer, KestrelModelTokenizeArgs, KestrelStatus,
};
use kestrel_model_protocol::{ModelProtocol, OutputParser, OutputParserOptions, ProtocolError};

use crate::buffers::{
    borrowed_bytes, borrowed_tokens, c_path, map_protocol_error, output_struct_size_fits,
    read_struct, validate_protocol_options, write_byte_buffer, write_optional_error_text,
    write_token_buffer,
};
use crate::plugin::Package;

#[repr(C)]
pub(crate) struct ProtocolHandle {
    pub(crate) protocol: Box<dyn ModelProtocol>,
}

#[repr(C)]
struct ParserHandle {
    parser: Box<dyn OutputParser>,
    pending: Option<PendingPush>,
}

/// Cached result of a push that did not fit the caller's event buffer.
///
/// The host retries `output_parser_push` with the same tokens after
/// `KESTREL_ERR_BUFFER_TOO_SMALL`; the tokens must not be consumed twice, so
/// the serialized events are kept until a matching retry succeeds.
struct PendingPush {
    tokens: Vec<u32>,
    final_flush: bool,
    events_json: Vec<u8>,
    flags: u32,
}

/// # Safety
///
/// `protocol_out` must be a writable out-pointer (or null) and `args` a valid
/// `KestrelModelProtocolCreateArgs` pointer (or null).
pub unsafe extern "C" fn protocol_create<M: Package>(
    _plugin: *mut KestrelModelPlugin,
    args: *const KestrelModelProtocolCreateArgs,
    protocol_out: *mut *mut KestrelModelProtocol,
) -> KestrelStatus {
    if protocol_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: protocol_out is a non-null writable out pointer.
    unsafe { *protocol_out = null_mut() };
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => return status,
    };
    if args.flags != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let Some(model_dir) = c_path(args.model_dir) else {
        return KESTREL_ERR_INVALID_ARG;
    };
    if let Err(status) = validate_protocol_options(&args.options_json) {
        return status;
    }
    let loaded = catch_unwind(AssertUnwindSafe(|| M::create_protocol(&model_dir)));
    match loaded {
        Ok(Ok(protocol)) => {
            let handle = Box::new(ProtocolHandle { protocol });
            // SAFETY: protocol_out is non-null; handle ownership moves to caller.
            unsafe { *protocol_out = Box::into_raw(handle).cast::<KestrelModelProtocol>() };
            KESTREL_OK
        }
        Ok(Err(error)) => map_protocol_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

/// # Safety
///
/// `protocol` must be a handle produced by `protocol_create` and not yet destroyed.
pub unsafe extern "C" fn protocol_destroy(protocol: *mut KestrelModelProtocol) -> KestrelStatus {
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: protocol was produced by Box::into_raw in protocol_create
        // and is destroyed once.
        unsafe { drop(Box::from_raw(protocol.cast::<ProtocolHandle>())) };
    }));
    match result {
        Ok(()) => KESTREL_OK,
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

/// # Safety
///
/// `protocol` must be a live protocol handle and `out` a writable byte buffer
/// struct (or null).
pub unsafe extern "C" fn protocol_model_info(
    protocol: *mut KestrelModelProtocol,
    out: *mut KestrelModelBuffer,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is a non-null writable buffer struct.
    unsafe { (*out).length = 0 };
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: protocol handle is live for this call.
    let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
    // SAFETY: out is non-null and valid.
    let out = unsafe { &mut *out };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let info = handle.protocol.info()?;
        serde_json::to_vec(&info).map_err(|error| {
            ProtocolError::internal(format!("failed to serialize model info: {error}"))
        })
    }));
    match result {
        Ok(Ok(bytes)) => write_byte_buffer(out, &bytes),
        Ok(Err(error)) => map_protocol_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

/// # Safety
///
/// `protocol` must be a live protocol handle, `args` a valid tokenize args
/// pointer, and `out` a writable token buffer struct.
pub unsafe extern "C" fn protocol_tokenize(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelTokenizeArgs,
    out: *mut KestrelModelTokenBuffer,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is a non-null writable token buffer struct.
    unsafe { (*out).length = 0 };
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => return status,
    };
    if args.flags & !1 != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let text = match borrowed_bytes(&args.text) {
        Ok(bytes) => match std::str::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => return KESTREL_ERR_INVALID_ARG,
        },
        Err(status) => return status,
    };
    let add_special = args.flags & 1 != 0;
    // SAFETY: protocol handle is live for this call.
    let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
    let result = catch_unwind(AssertUnwindSafe(|| {
        handle.protocol.tokenize(text, add_special)
    }));
    // SAFETY: out is non-null and valid.
    let out = unsafe { &mut *out };
    match result {
        Ok(Ok(tokens)) => write_token_buffer(out, &tokens),
        Ok(Err(error)) => map_protocol_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

/// # Safety
///
/// `protocol` must be a live protocol handle, `args` a valid detokenize args
/// pointer, and `out` a writable byte buffer struct.
pub unsafe extern "C" fn protocol_detokenize(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelDetokenizeArgs,
    out: *mut KestrelModelBuffer,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is a non-null writable byte buffer struct.
    unsafe { (*out).length = 0 };
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => return status,
    };
    if args.flags & !1 != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let tokens = match borrowed_tokens(&args.tokens) {
        Ok(tokens) => tokens,
        Err(status) => return status,
    };
    let skip_special = args.flags & 1 != 0;
    // SAFETY: protocol handle is live for this call.
    let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
    let result = catch_unwind(AssertUnwindSafe(|| {
        handle.protocol.detokenize(tokens, skip_special)
    }));
    // SAFETY: out is non-null and valid.
    let out = unsafe { &mut *out };
    match result {
        Ok(Ok(text)) => write_byte_buffer(out, text.as_bytes()),
        Ok(Err(error)) => map_protocol_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

fn parse_parser_options(
    args: &KestrelModelParserArgs,
    error_text: *mut KestrelModelBuffer,
) -> Result<OutputParserOptions, KestrelStatus> {
    if args.flags != 0 {
        // SAFETY: error_text may be null; helper handles it.
        unsafe { write_optional_error_text(error_text, "parser flags must be 0") };
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let options_bytes = match borrowed_bytes(&args.options_json) {
        Ok(bytes) => bytes,
        Err(status) => {
            // SAFETY: error_text may be null; helper handles it.
            unsafe { write_optional_error_text(error_text, "options_json buffer is invalid") };
            return Err(status);
        }
    };
    if options_bytes.is_empty() {
        // SAFETY: error_text may be null; helper handles it.
        unsafe { write_optional_error_text(error_text, "options_json must not be empty") };
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    match serde_json::from_slice::<OutputParserOptions>(options_bytes) {
        Ok(options) => Ok(options),
        Err(error) => {
            let message = format!("invalid output parser options JSON: {error}");
            // SAFETY: error_text may be null; helper handles it.
            unsafe { write_optional_error_text(error_text, &message) };
            Err(KESTREL_ERR_INVALID_ARG)
        }
    }
}

/// # Safety
///
/// `protocol` must be a live protocol handle, `parser_out` a writable out-pointer,
/// `args` a valid parser args pointer, and `error_text` a writable buffer or null.
pub unsafe extern "C" fn protocol_output_parser_create(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelParserArgs,
    parser_out: *mut *mut KestrelModelOutputParser,
    error_text: *mut KestrelModelBuffer,
) -> KestrelStatus {
    if parser_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: parser_out is a non-null writable out pointer.
    unsafe { *parser_out = null_mut() };
    if protocol.is_null() || args.is_null() {
        // SAFETY: error_text may be null; helper handles it.
        unsafe { write_optional_error_text(error_text, "null protocol or parser args") };
        return KESTREL_ERR_INVALID_ARG;
    }
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => {
            // SAFETY: error_text may be null; helper handles it.
            unsafe { write_optional_error_text(error_text, "invalid parser args") };
            return status;
        }
    };
    let options = match parse_parser_options(&args, error_text) {
        Ok(options) => options,
        Err(status) => return status,
    };
    // SAFETY: protocol handle is live for this call.
    let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
    let created = catch_unwind(AssertUnwindSafe(|| {
        handle.protocol.create_output_parser(&options)
    }));
    match created {
        Ok(Ok(parser)) => {
            let handle = Box::new(ParserHandle {
                parser,
                pending: None,
            });
            // SAFETY: parser_out is a non-null writable out pointer.
            unsafe { *parser_out = Box::into_raw(handle).cast::<KestrelModelOutputParser>() };
            // SAFETY: error_text may be null; set length only when non-null.
            unsafe {
                if !error_text.is_null() {
                    (*error_text).length = 0;
                }
            }
            KESTREL_OK
        }
        Ok(Err(error)) => {
            // SAFETY: error_text may be null; helper handles it.
            unsafe { write_optional_error_text(error_text, &error.message) };
            map_protocol_error(&error)
        }
        Err(_) => {
            // SAFETY: error_text may be null; helper handles it.
            unsafe {
                write_optional_error_text(
                    error_text,
                    "internal panic in protocol_output_parser_create",
                )
            };
            KESTREL_ERR_INTERNAL
        }
    }
}

/// # Safety
///
/// `parser` must be a handle produced by `protocol_output_parser_create` and not
/// yet destroyed.
pub unsafe extern "C" fn output_parser_destroy(
    parser: *mut KestrelModelOutputParser,
) -> KestrelStatus {
    if parser.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: parser was produced by Box::into_raw in
        // protocol_output_parser_create and is destroyed once.
        unsafe { drop(Box::from_raw(parser.cast::<ParserHandle>())) };
    }));
    match result {
        Ok(()) => KESTREL_OK,
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

/// # Safety
///
/// `parser` must be a live parser handle, `args` a valid push args pointer and
/// `out` a writable parser output struct.
pub unsafe extern "C" fn output_parser_push(
    parser: *mut KestrelModelOutputParser,
    args: *const KestrelModelParserPushArgs,
    out: *mut KestrelModelParserOutput,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    if !output_struct_size_fits(out) {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is non-null and covers at least KestrelModelParserOutput.
    let output = unsafe { &mut *out };
    output.events_json.length = 0;
    output.error_text.length = 0;
    if parser.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => {
            // SAFETY: output.error_text is a valid caller-provided buffer.
            unsafe {
                write_optional_error_text(&mut output.error_text, "invalid parser push args")
            };
            return status;
        }
    };
    if args.flags & !1 != 0 {
        // SAFETY: output.error_text is a valid caller-provided buffer.
        unsafe {
            write_optional_error_text(
                &mut output.error_text,
                "parser push flags must contain only the final flush bit",
            )
        };
        return KESTREL_ERR_INVALID_ARG;
    }
    let tokens = match borrowed_tokens(&args.tokens) {
        Ok(tokens) => tokens,
        Err(status) => {
            // SAFETY: output.error_text is a valid caller-provided buffer.
            unsafe { write_optional_error_text(&mut output.error_text, "token span is invalid") };
            return status;
        }
    };
    let final_flush = args.flags & 1 != 0;
    // SAFETY: parser handle is live and exclusively borrowed by the host.
    let handle = unsafe { &mut *parser.cast::<ParserHandle>() };
    let pending = handle.pending.as_ref().filter(|pending| {
        pending.final_flush == final_flush && pending.tokens.as_slice() == tokens
    });
    let retry = pending.is_some();
    let (events_bytes, flags) = if let Some(pending) = pending {
        (pending.events_json.clone(), pending.flags)
    } else {
        handle.pending = None;
        let pushed = match push_parser(handle, tokens, final_flush, &mut output.error_text) {
            Ok(pushed) => pushed,
            Err(status) => return status,
        };
        let events_bytes = match serde_json::to_vec(&pushed.events) {
            Ok(bytes) => bytes,
            Err(error) => {
                let message = format!("failed to serialize output events: {error}");
                // SAFETY: output.error_text is a valid caller-provided buffer.
                unsafe { write_optional_error_text(&mut output.error_text, &message) };
                return KESTREL_ERR_INTERNAL;
            }
        };
        let flags = u32::from(pushed.stopped) | (u32::from(pushed.has_tool_calls) << 1);
        (events_bytes, flags)
    };
    let status = write_byte_buffer(&mut output.events_json, &events_bytes);
    if status == KESTREL_ERR_BUFFER_TOO_SMALL {
        if !retry {
            handle.pending = Some(PendingPush {
                tokens: tokens.to_vec(),
                final_flush,
                events_json: events_bytes,
                flags,
            });
        }
        return status;
    }
    if status != KESTREL_OK {
        return status;
    }
    handle.pending = None;
    output.flags = flags;
    output.error_text.length = 0;
    KESTREL_OK
}

fn push_parser(
    handle: &mut ParserHandle,
    tokens: &[u32],
    final_flush: bool,
    error_text: &mut KestrelModelBuffer,
) -> Result<kestrel_model_protocol::ParserOutput, KestrelStatus> {
    let pushed = catch_unwind(AssertUnwindSafe(|| handle.parser.push(tokens, final_flush)));
    match pushed {
        Ok(Ok(pushed)) => Ok(pushed),
        Ok(Err(error)) => {
            // SAFETY: error_text is a valid caller-provided buffer.
            unsafe { write_optional_error_text(error_text, &error.message) };
            Err(map_protocol_error(&error))
        }
        Err(_) => {
            // SAFETY: error_text is a valid caller-provided buffer.
            unsafe {
                write_optional_error_text(error_text, "internal panic in output_parser_push")
            };
            Err(KESTREL_ERR_INTERNAL)
        }
    }
}
