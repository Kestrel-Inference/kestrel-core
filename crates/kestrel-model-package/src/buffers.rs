// SPDX-License-Identifier: Apache-2.0

//! FFI buffer, pointer and status helpers shared by model package callbacks.

use std::ffi::{CStr, c_char};
use std::path::PathBuf;

use kestrel_engine::EngineError;
use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG,
    KESTREL_ERR_UNSUPPORTED, KESTREL_OK, KestrelModelBuffer, KestrelModelBytes,
    KestrelModelTokenBuffer, KestrelModelTokenSpan, KestrelStatus,
};
use kestrel_model_protocol::{ProtocolError, ProtocolErrorKind};

pub fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub fn copy_fixed(dest: &mut [u8], source: &[u8]) {
    if dest.is_empty() {
        return;
    }
    let max = dest.len() - 1;
    let len = source.len().min(max);
    dest[..len].copy_from_slice(&source[..len]);
    dest[len] = 0;
}

pub(crate) fn c_path(ptr: *const c_char) -> Option<PathBuf> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: NUL-terminated string owned by the caller for this call.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let text = cstr.to_str().ok()?;
    Some(PathBuf::from(text))
}

pub(crate) fn copy_tokens(ptr: *const u32, len: u32) -> Result<Vec<u32>, KestrelStatus> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let count = usize::try_from(len).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    // SAFETY: caller guarantees ptr points to len u32 values for this call.
    let slice = unsafe { std::slice::from_raw_parts(ptr, count) };
    Ok(slice.to_vec())
}

pub fn map_engine_error(error: &EngineError) -> KestrelStatus {
    match error {
        EngineError::InvalidArgument(_) => KESTREL_ERR_INVALID_ARG,
        EngineError::Unsupported(_) => KESTREL_ERR_UNSUPPORTED,
        _ => KESTREL_ERR_INTERNAL,
    }
}

pub fn map_protocol_error(error: &ProtocolError) -> KestrelStatus {
    match error.kind {
        ProtocolErrorKind::InvalidArgument => KESTREL_ERR_INVALID_ARG,
        ProtocolErrorKind::Unsupported => KESTREL_ERR_UNSUPPORTED,
        ProtocolErrorKind::Internal | ProtocolErrorKind::Abi => KESTREL_ERR_INTERNAL,
    }
}

/// Best-effort write of a UTF-8 error message into a caller-provided buffer.
/// Truncates to `capacity`; sets `length` to the number of bytes written.
pub fn write_error_text(buffer: &mut KestrelModelBuffer, message: &str) {
    if buffer.data.is_null() || buffer.capacity == 0 {
        buffer.length = 0;
        return;
    }
    let capacity = usize::try_from(buffer.capacity).unwrap_or(usize::MAX);
    let bytes = message.as_bytes();
    let len = bytes.len().min(capacity);
    // SAFETY: caller guarantees data covers capacity bytes and capacity > 0.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.data, len);
    }
    buffer.length = usize_to_u64(len);
}

pub(crate) fn read_struct<T: Copy>(args: *const T) -> Result<T, KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: every ABI in-struct starts with a readable u32 struct_size.
    let struct_size = unsafe { std::ptr::read_unaligned(args.cast::<u32>()) };
    if usize::try_from(struct_size).unwrap_or(usize::MAX) < std::mem::size_of::<T>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: caller guarantees args covers struct_size >= size_of::<T>() bytes.
    Ok(unsafe { std::ptr::read_unaligned(args) })
}

pub(crate) fn output_struct_size_fits<T>(out: *const T) -> bool {
    // SAFETY: out was validated non-null by the caller and out-structs start
    // with a readable u32 struct_size.
    let struct_size = unsafe { std::ptr::read_unaligned(out.cast::<u32>()) };
    usize::try_from(struct_size).unwrap_or(usize::MAX) >= std::mem::size_of::<T>()
}

pub(crate) fn borrowed_bytes(bytes: &KestrelModelBytes) -> Result<&[u8], KestrelStatus> {
    if bytes.length == 0 {
        return Ok(&[]);
    }
    if bytes.data.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let len = usize::try_from(bytes.length).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if len > isize::MAX as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: caller guarantees data points to length valid bytes for this call.
    Ok(unsafe { std::slice::from_raw_parts(bytes.data, len) })
}

pub(crate) fn borrowed_tokens(span: &KestrelModelTokenSpan) -> Result<&[u32], KestrelStatus> {
    if span.length == 0 {
        return Ok(&[]);
    }
    if span.data.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let len = usize::try_from(span.length).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if len > isize::MAX as usize / std::mem::size_of::<u32>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: caller guarantees data points to length u32 tokens for this call.
    Ok(unsafe { std::slice::from_raw_parts(span.data, len) })
}

pub(crate) fn write_byte_buffer(out: &mut KestrelModelBuffer, bytes: &[u8]) -> KestrelStatus {
    let required = usize_to_u64(bytes.len());
    if out.data.is_null() || out.capacity < required {
        out.length = required;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    if !bytes.is_empty() {
        // SAFETY: caller guarantees data covers capacity >= required bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.data, bytes.len()) };
    }
    out.length = required;
    KESTREL_OK
}

pub(crate) fn write_token_buffer(
    out: &mut KestrelModelTokenBuffer,
    tokens: &[u32],
) -> KestrelStatus {
    let required = usize_to_u64(tokens.len());
    if out.data.is_null() || out.capacity < required {
        out.length = required;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    if !tokens.is_empty() {
        // SAFETY: caller guarantees data covers capacity >= required tokens.
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), out.data, tokens.len()) };
    }
    out.length = required;
    KESTREL_OK
}

pub(crate) unsafe fn write_optional_error_text(buffer: *mut KestrelModelBuffer, message: &str) {
    if buffer.is_null() {
        return;
    }
    // SAFETY: caller provides a writable error buffer (or null, checked above).
    unsafe { write_error_text(&mut *buffer, message) };
}

pub(crate) fn validate_protocol_options(bytes: &KestrelModelBytes) -> Result<(), KestrelStatus> {
    let slice = borrowed_bytes(bytes)?;
    if slice.is_empty() {
        return Ok(());
    }
    let value: serde_json::Value =
        serde_json::from_slice(slice).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if value.is_object() || value.is_null() {
        Ok(())
    } else {
        Err(KESTREL_ERR_INVALID_ARG)
    }
}
