// SPDX-License-Identifier: Apache-2.0

use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED,
    KestrelModelBuffer, KestrelModelBytes, KestrelModelMediaInfo, KestrelModelOutputParser,
    KestrelModelProtocol, KestrelModelTokenBuffer, KestrelModelTokenSpan, KestrelStatus,
    empty_model_chat_args, empty_model_chat_output, empty_model_detokenize_args,
    empty_model_parser_args, empty_model_parser_output, empty_model_parser_push_args,
    empty_model_protocol_create_args, empty_model_tokenize_args, status_is_ok,
};
use kestrel_model_protocol::{
    ChatMediaInfo, ChatRenderMetadata, ChatRenderResult, ModelInfo, ModelProtocol, OutputEvent,
    OutputParser, OutputParserOptions, ParserOutput, ProtocolError, ProtocolErrorKind,
    validate_chat_media_info, validate_chat_media_plans,
};

use crate::error::BackendError;
use crate::ffi::check_status;
use crate::model::engine::cstring_from_path;
use crate::model::package::{ModelPackage, ModelPackageInner, require_model_fn};

const MAX_BUFFER_BYTES: usize = 64 * 1024 * 1024;
const MAX_BUFFER_TOKENS: usize = MAX_BUFFER_BYTES / size_of::<u32>();
const MAX_BUFFER_ATTEMPTS: usize = 16;
const ERROR_TEXT_CAPACITY: usize = 8192;

/// Safe handle to a model package's protocol object (tokenizer, chat renderer
/// and output parser factory) loaded over Model Package ABI v1.0.
pub struct PackageProtocol {
    inner: Arc<ModelPackageInner>,
    raw: usize,
    call_lock: Mutex<()>,
}

// SAFETY: every FFI call to the plugin-owned protocol handle is serialized by
// call_lock; the raw pointer is stored as usize, and the Arc keeps the
// package/plugin/library alive until after Drop destroys the protocol handle.
unsafe impl Send for PackageProtocol {}
unsafe impl Sync for PackageProtocol {}

impl fmt::Debug for PackageProtocol {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PackageProtocol")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl Drop for PackageProtocol {
    fn drop(&mut self) {
        if let Some(destroy) = self.inner.api().protocol_destroy {
            // SAFETY: raw was returned by protocol_create on this package and is destroyed
            // once while the retained Arc keeps the package and library alive.
            let _ = unsafe { destroy(self.raw_ptr()) };
        }
    }
}

impl PackageProtocol {
    fn raw_ptr(&self) -> *mut KestrelModelProtocol {
        self.raw as *mut KestrelModelProtocol
    }

    fn lock_calls(&self) -> MutexGuard<'_, ()> {
        self.call_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Safe handle to an output parser created by a [`PackageProtocol`].
pub struct PackageOutputParser {
    inner: Arc<ModelPackageInner>,
    raw: usize,
}

// SAFETY: the parser uniquely owns its plugin-owned handle, push takes &mut
// self (no concurrent calls on one parser), and the Arc keeps the package
// alive until after Drop destroys the parser handle.
unsafe impl Send for PackageOutputParser {}

impl fmt::Debug for PackageOutputParser {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PackageOutputParser")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl Drop for PackageOutputParser {
    fn drop(&mut self) {
        if let Some(destroy) = self.inner.api().output_parser_destroy {
            // SAFETY: raw was returned by protocol_output_parser_create on this package
            // and is destroyed once while the retained Arc keeps the package alive.
            let _ = unsafe { destroy(self.raw_ptr()) };
        }
    }
}

impl PackageOutputParser {
    fn raw_ptr(&self) -> *mut KestrelModelOutputParser {
        self.raw as *mut KestrelModelOutputParser
    }
}

impl ModelPackage {
    /// Creates a model protocol handle for `model_dir`.
    ///
    /// `options` is serialized to UTF-8 JSON and passed in
    /// `KestrelModelProtocolCreateArgs.options_json`; `None` passes an empty
    /// buffer. The returned handle retains the package and its library.
    pub fn create_protocol(
        &self,
        model_dir: &Path,
        options: Option<&serde_json::Value>,
    ) -> Result<PackageProtocol, BackendError> {
        let protocol_create =
            require_model_fn(self.inner().api().protocol_create, "protocol_create")?;
        let model_dir = cstring_from_path(model_dir, "model_dir")?;
        let options_json = match options {
            Some(value) => serde_json::to_vec(value).map_err(|error| {
                BackendError::invalid_argument(format!(
                    "protocol options are not serializable as JSON: {error}"
                ))
            })?,
            None => Vec::new(),
        };
        let mut args = empty_model_protocol_create_args();
        args.model_dir = model_dir.as_ptr();
        args.options_json = KestrelModelBytes {
            data: if options_json.is_empty() {
                null()
            } else {
                options_json.as_ptr()
            },
            length: options_json.len() as u64,
        };
        let mut raw: *mut KestrelModelProtocol = null_mut();
        // SAFETY: the package is live, args/options/model_dir stay alive for this call,
        // and raw is a valid out pointer.
        let status = unsafe { protocol_create(self.inner().plugin_ptr(), &args, &mut raw) };
        check_status("protocol_create", status)?;
        if raw.is_null() {
            return Err(BackendError::abi(
                "protocol_create returned a null protocol handle",
            ));
        }
        Ok(PackageProtocol {
            inner: Arc::clone(self.inner()),
            raw: raw as usize,
            call_lock: Mutex::new(()),
        })
    }
}

impl ModelProtocol for PackageProtocol {
    fn info(&self) -> Result<ModelInfo, ProtocolError> {
        let _guard = self.lock_calls();
        let function =
            require_protocol_fn(self.inner.api().protocol_model_info, "protocol_model_info")?;
        let protocol = self.raw_ptr();
        let bytes = call_byte_buffer("protocol_model_info", |out| {
            // SAFETY: protocol is live and serialized by call_lock; out is a host buffer.
            unsafe { function(protocol, out) }
        })
        .map_err(|error| map_backend_error(&error, ""))?;
        serde_json::from_slice(&bytes).map_err(|error| {
            ProtocolError::abi(format!(
                "protocol_model_info returned invalid JSON: {error}"
            ))
        })
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, ProtocolError> {
        let _guard = self.lock_calls();
        let function =
            require_protocol_fn(self.inner.api().protocol_tokenize, "protocol_tokenize")?;
        let mut args = empty_model_tokenize_args();
        if add_special {
            args.flags = 1;
        }
        args.text = KestrelModelBytes {
            data: if text.is_empty() {
                null()
            } else {
                text.as_ptr()
            },
            length: text.len() as u64,
        };
        let protocol = self.raw_ptr();
        call_token_buffer("protocol_tokenize", |out| {
            // SAFETY: protocol is live and serialized by call_lock; text and args are
            // valid for this call; out is a host token buffer.
            unsafe { function(protocol, &args, out) }
        })
        .map_err(|error| map_backend_error(&error, ""))
    }

    fn detokenize(&self, tokens: &[u32], skip_special: bool) -> Result<String, ProtocolError> {
        let _guard = self.lock_calls();
        let function =
            require_protocol_fn(self.inner.api().protocol_detokenize, "protocol_detokenize")?;
        let mut args = empty_model_detokenize_args();
        if skip_special {
            args.flags = 1;
        }
        args.tokens = KestrelModelTokenSpan {
            data: if tokens.is_empty() {
                null()
            } else {
                tokens.as_ptr()
            },
            length: tokens.len() as u64,
        };
        let protocol = self.raw_ptr();
        let bytes = call_byte_buffer("protocol_detokenize", |out| {
            // SAFETY: protocol is live and serialized by call_lock; tokens and args are
            // valid for this call; out is a host buffer.
            unsafe { function(protocol, &args, out) }
        })
        .map_err(|error| map_backend_error(&error, ""))?;
        String::from_utf8(bytes).map_err(|error| {
            ProtocolError::abi(format!(
                "protocol_detokenize returned invalid UTF-8: {error}"
            ))
        })
    }

    fn chat_render(
        &self,
        request: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<ChatRenderResult, ProtocolError> {
        self.chat_render_with_media(request, &[])
    }

    fn chat_render_with_media(
        &self,
        request: &serde_json::Map<String, serde_json::Value>,
        media: &[ChatMediaInfo],
    ) -> Result<ChatRenderResult, ProtocolError> {
        let _guard = self.lock_calls();
        validate_chat_media_info(media)?;
        let function = require_protocol_fn(
            self.inner.api().protocol_chat_render,
            "protocol_chat_render",
        )?;
        let request_json = serde_json::to_vec(request).map_err(|error| {
            ProtocolError::invalid_argument(format!(
                "chat request is not serializable as JSON: {error}"
            ))
        })?;
        let raw_media: Vec<KestrelModelMediaInfo> = media
            .iter()
            .map(|info| KestrelModelMediaInfo {
                struct_size: kestrel_backend_abi::abi_size::<KestrelModelMediaInfo>(),
                flags: 0,
                media_index: info.media_index,
                kind: info.kind,
                width: info.width,
                height: info.height,
                frame_count: info.frame_count,
                reserved0: 0,
                content_hash: info.content_hash,
                reserved1: 0,
            })
            .collect();
        let media_count = u32::try_from(raw_media.len()).map_err(|_| {
            ProtocolError::invalid_argument(format!(
                "media count {} does not fit in u32",
                raw_media.len()
            ))
        })?;
        let mut args = empty_model_chat_args();
        args.request_json = KestrelModelBytes {
            data: if request_json.is_empty() {
                null()
            } else {
                request_json.as_ptr()
            },
            length: request_json.len() as u64,
        };
        args.media = if raw_media.is_empty() {
            null()
        } else {
            raw_media.as_ptr()
        };
        args.media_count = media_count;
        let protocol = self.raw_ptr();
        let mut token_state = TokenBufferState::new();
        let mut metadata_state = ByteBufferState::new();
        let mut error_buf = vec![0u8; ERROR_TEXT_CAPACITY];
        for _ in 0..MAX_BUFFER_ATTEMPTS {
            let mut output = empty_model_chat_output();
            output.tokens = token_state.as_output();
            output.metadata_json = metadata_state.as_output();
            output.error_text = KestrelModelBuffer {
                data: error_buf.as_mut_ptr(),
                capacity: error_buf.len() as u64,
                length: 0,
            };
            // SAFETY: protocol is live and serialized by call_lock; request_json, raw_media
            // and args stay alive for the call; output buffers are valid host allocations.
            let status = unsafe { function(protocol, &args, &mut output) };
            if status_is_ok(status) {
                let tokens = token_state
                    .finish(output.tokens.length, "protocol_chat_render")
                    .map_err(|error| map_backend_error(&error, ""))?;
                let metadata_bytes = metadata_state
                    .finish(output.metadata_json.length, "protocol_chat_render")
                    .map_err(|error| map_backend_error(&error, ""))?;
                let metadata: ChatRenderMetadata = if metadata_bytes.is_empty() {
                    ChatRenderMetadata::default()
                } else {
                    serde_json::from_slice(&metadata_bytes).map_err(|error| {
                        ProtocolError::abi(format!(
                            "protocol_chat_render returned invalid metadata JSON: {error}"
                        ))
                    })?
                };
                validate_chat_media_plans(media, &metadata.media, tokens.len())?;
                let (thinking_budget_max, thinking_close_token_id) =
                    if output.thinking_budget_max == 0 {
                        (None, None)
                    } else {
                        (
                            Some(output.thinking_budget_max),
                            Some(output.thinking_close_token_id),
                        )
                    };
                return Ok(ChatRenderResult {
                    tokens,
                    open_thinking: output.flags & 1 != 0,
                    thinking_budget_max,
                    thinking_close_token_id,
                    stop_token_ids: metadata.stop_token_ids,
                    stop_strings: metadata.stop_strings,
                    media: metadata.media,
                });
            }
            if status == KESTREL_ERR_BUFFER_TOO_SMALL {
                token_state
                    .grow(output.tokens.length, "protocol_chat_render")
                    .map_err(|error| map_backend_error(&error, ""))?;
                metadata_state
                    .grow(output.metadata_json.length, "protocol_chat_render")
                    .map_err(|error| map_backend_error(&error, ""))?;
                continue;
            }
            let error_text = read_error_text(&error_buf, output.error_text.length);
            let error = BackendError::status("protocol_chat_render", status);
            return Err(map_backend_error(&error, &error_text));
        }
        Err(ProtocolError::abi(format!(
            "protocol_chat_render did not produce fitting buffers within {MAX_BUFFER_ATTEMPTS} attempts"
        )))
    }

    fn create_output_parser(
        &self,
        options: &OutputParserOptions,
    ) -> Result<Box<dyn OutputParser>, ProtocolError> {
        let _guard = self.lock_calls();
        let function = require_protocol_fn(
            self.inner.api().protocol_output_parser_create,
            "protocol_output_parser_create",
        )?;
        let options_json = serde_json::to_vec(options).map_err(|error| {
            ProtocolError::invalid_argument(format!(
                "output parser options are not serializable as JSON: {error}"
            ))
        })?;
        let mut args = empty_model_parser_args();
        args.options_json = KestrelModelBytes {
            data: if options_json.is_empty() {
                null()
            } else {
                options_json.as_ptr()
            },
            length: options_json.len() as u64,
        };
        let mut error_buf = vec![0u8; ERROR_TEXT_CAPACITY];
        let mut error_text = KestrelModelBuffer {
            data: error_buf.as_mut_ptr(),
            capacity: error_buf.len() as u64,
            length: 0,
        };
        let mut raw: *mut KestrelModelOutputParser = null_mut();
        // SAFETY: protocol is live and serialized by call_lock; options_json and args stay
        // alive for the call; raw and error_text are valid out pointers.
        let status = unsafe { function(self.raw_ptr(), &args, &mut raw, &mut error_text) };
        if !status_is_ok(status) {
            let text = read_error_text(&error_buf, error_text.length);
            let error = BackendError::status("protocol_output_parser_create", status);
            return Err(map_backend_error(&error, &text));
        }
        if raw.is_null() {
            let text = read_error_text(&error_buf, error_text.length);
            let message = if text.is_empty() {
                "protocol_output_parser_create returned a null parser".to_owned()
            } else {
                format!("protocol_output_parser_create returned a null parser: {text}")
            };
            return Err(ProtocolError::abi(message));
        }
        Ok(Box::new(PackageOutputParser {
            inner: Arc::clone(&self.inner),
            raw: raw as usize,
        }))
    }
}

impl OutputParser for PackageOutputParser {
    fn push(&mut self, tokens: &[u32], final_flush: bool) -> Result<ParserOutput, ProtocolError> {
        let function =
            require_protocol_fn(self.inner.api().output_parser_push, "output_parser_push")?;
        let mut args = empty_model_parser_push_args();
        if final_flush {
            args.flags = 1;
        }
        args.tokens = KestrelModelTokenSpan {
            data: if tokens.is_empty() {
                null()
            } else {
                tokens.as_ptr()
            },
            length: tokens.len() as u64,
        };
        let parser = self.raw_ptr();
        let mut events_state = ByteBufferState::new();
        let mut error_buf = vec![0u8; ERROR_TEXT_CAPACITY];
        for _ in 0..MAX_BUFFER_ATTEMPTS {
            let mut output = empty_model_parser_output();
            output.events_json = events_state.as_output();
            output.error_text = KestrelModelBuffer {
                data: error_buf.as_mut_ptr(),
                capacity: error_buf.len() as u64,
                length: 0,
            };
            // SAFETY: parser is live and exclusively borrowed; tokens and args stay alive
            // for the call; output buffers are valid host allocations.
            let status = unsafe { function(parser, &args, &mut output) };
            if status_is_ok(status) {
                let events_bytes = events_state
                    .finish(output.events_json.length, "output_parser_push")
                    .map_err(|error| map_backend_error(&error, ""))?;
                let events: Vec<OutputEvent> = if events_bytes.is_empty() {
                    Vec::new()
                } else {
                    serde_json::from_slice(&events_bytes).map_err(|error| {
                        ProtocolError::abi(format!(
                            "output_parser_push returned invalid events JSON: {error}"
                        ))
                    })?
                };
                return Ok(ParserOutput {
                    events,
                    stopped: output.flags & 1 != 0,
                    has_tool_calls: output.flags & 2 != 0,
                });
            }
            if status == KESTREL_ERR_BUFFER_TOO_SMALL {
                events_state
                    .grow(output.events_json.length, "output_parser_push")
                    .map_err(|error| map_backend_error(&error, ""))?;
                continue;
            }
            let error_text = read_error_text(&error_buf, output.error_text.length);
            let error = BackendError::status("output_parser_push", status);
            return Err(map_backend_error(&error, &error_text));
        }
        Err(ProtocolError::abi(format!(
            "output_parser_push did not produce fitting buffers within {MAX_BUFFER_ATTEMPTS} attempts"
        )))
    }
}

fn require_protocol_fn<T: Copy>(
    function: Option<T>,
    field: &'static str,
) -> Result<T, ProtocolError> {
    function.ok_or_else(|| {
        ProtocolError::abi(format!(
            "model vtable is missing required function pointer `{field}`"
        ))
    })
}

fn map_backend_error(error: &BackendError, error_text: &str) -> ProtocolError {
    let kind = match error {
        BackendError::InvalidArgument { .. } => ProtocolErrorKind::InvalidArgument,
        BackendError::Status { code, .. } => match *code {
            KESTREL_ERR_INVALID_ARG => ProtocolErrorKind::InvalidArgument,
            KESTREL_ERR_UNSUPPORTED => ProtocolErrorKind::Unsupported,
            KESTREL_ERR_BUFFER_TOO_SMALL => ProtocolErrorKind::Abi,
            _ => ProtocolErrorKind::Internal,
        },
        BackendError::Abi { .. } => ProtocolErrorKind::Abi,
        BackendError::Manifest { .. }
        | BackendError::ManifestInvalid { .. }
        | BackendError::Library { .. }
        | BackendError::Symbol { .. }
        | BackendError::NotFound { .. } => ProtocolErrorKind::Internal,
    };
    let message = if error_text.is_empty() {
        error.to_string()
    } else {
        format!("{error}: {error_text}")
    };
    ProtocolError::new(kind, message)
}

fn read_error_text(buffer: &[u8], length: u64) -> String {
    let len = usize::try_from(length)
        .unwrap_or(buffer.len())
        .min(buffer.len());
    String::from_utf8_lossy(&buffer[..len])
        .trim_matches('\0')
        .trim()
        .to_owned()
}

fn next_capacity(
    required: u64,
    current: usize,
    max: usize,
    operation: &'static str,
) -> Result<usize, BackendError> {
    let required = usize::try_from(required).map_err(|_| {
        BackendError::abi(format!(
            "{operation} requested a buffer length that does not fit in host memory"
        ))
    })?;
    if required > max {
        return Err(BackendError::abi(format!(
            "{operation} requested {required} buffer units, exceeding host limit {max}"
        )));
    }
    if required > current {
        Ok(required)
    } else if current < max {
        Ok(current.saturating_add(1).min(max))
    } else {
        Err(BackendError::abi(format!(
            "{operation} buffer of {current} units is still too small"
        )))
    }
}

struct ByteBufferState {
    capacity: usize,
    data: Vec<u8>,
}

impl ByteBufferState {
    fn new() -> Self {
        Self {
            capacity: 0,
            data: Vec::new(),
        }
    }

    fn as_output(&mut self) -> KestrelModelBuffer {
        KestrelModelBuffer {
            data: if self.capacity == 0 {
                null_mut()
            } else {
                self.data.as_mut_ptr()
            },
            capacity: self.capacity as u64,
            length: 0,
        }
    }

    fn grow(&mut self, required: u64, operation: &'static str) -> Result<(), BackendError> {
        let next = next_capacity(required, self.capacity, MAX_BUFFER_BYTES, operation)?;
        self.data.resize(next, 0);
        self.capacity = next;
        Ok(())
    }

    fn finish(mut self, length: u64, operation: &'static str) -> Result<Vec<u8>, BackendError> {
        let len = usize::try_from(length).map_err(|_| {
            BackendError::abi(format!(
                "{operation} returned an output length that does not fit in host memory"
            ))
        })?;
        if len > self.capacity {
            return Err(BackendError::abi(format!(
                "{operation} returned length {len} exceeding capacity {}",
                self.capacity
            )));
        }
        self.data.truncate(len);
        Ok(self.data)
    }
}

struct TokenBufferState {
    capacity: usize,
    data: Vec<u32>,
}

impl TokenBufferState {
    fn new() -> Self {
        Self {
            capacity: 0,
            data: Vec::new(),
        }
    }

    fn as_output(&mut self) -> KestrelModelTokenBuffer {
        KestrelModelTokenBuffer {
            data: if self.capacity == 0 {
                null_mut()
            } else {
                self.data.as_mut_ptr()
            },
            capacity: self.capacity as u64,
            length: 0,
        }
    }

    fn grow(&mut self, required: u64, operation: &'static str) -> Result<(), BackendError> {
        let next = next_capacity(required, self.capacity, MAX_BUFFER_TOKENS, operation)?;
        self.data.resize(next, 0);
        self.capacity = next;
        Ok(())
    }

    fn finish(mut self, length: u64, operation: &'static str) -> Result<Vec<u32>, BackendError> {
        let len = usize::try_from(length).map_err(|_| {
            BackendError::abi(format!(
                "{operation} returned an output length that does not fit in host memory"
            ))
        })?;
        if len > self.capacity {
            return Err(BackendError::abi(format!(
                "{operation} returned length {len} exceeding capacity {}",
                self.capacity
            )));
        }
        self.data.truncate(len);
        Ok(self.data)
    }
}

fn call_byte_buffer<F>(operation: &'static str, mut call: F) -> Result<Vec<u8>, BackendError>
where
    F: FnMut(&mut KestrelModelBuffer) -> KestrelStatus,
{
    let mut state = ByteBufferState::new();
    for _ in 0..MAX_BUFFER_ATTEMPTS {
        let mut out = state.as_output();
        let status = call(&mut out);
        if status_is_ok(status) {
            return state.finish(out.length, operation);
        }
        if status == KESTREL_ERR_BUFFER_TOO_SMALL {
            state.grow(out.length, operation)?;
            continue;
        }
        return Err(BackendError::status(operation, status));
    }
    Err(BackendError::abi(format!(
        "{operation} did not produce a fitting buffer within {MAX_BUFFER_ATTEMPTS} attempts"
    )))
}

fn call_token_buffer<F>(operation: &'static str, mut call: F) -> Result<Vec<u32>, BackendError>
where
    F: FnMut(&mut KestrelModelTokenBuffer) -> KestrelStatus,
{
    let mut state = TokenBufferState::new();
    for _ in 0..MAX_BUFFER_ATTEMPTS {
        let mut out = state.as_output();
        let status = call(&mut out);
        if status_is_ok(status) {
            return state.finish(out.length, operation);
        }
        if status == KESTREL_ERR_BUFFER_TOO_SMALL {
            state.grow(out.length, operation)?;
            continue;
        }
        return Err(BackendError::status(operation, status));
    }
    Err(BackendError::abi(format!(
        "{operation} did not produce a fitting buffer within {MAX_BUFFER_ATTEMPTS} attempts"
    )))
}

#[cfg(test)]
mod tests;
