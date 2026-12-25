// SPDX-License-Identifier: Apache-2.0

//! Parse the request, render it, then publish both ABI buffers as a unit.

use std::panic::{AssertUnwindSafe, catch_unwind};

use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INVALID_ARG, KESTREL_OK, KestrelModelBytes,
    KestrelModelChatArgs, KestrelModelChatOutput, KestrelModelProtocol, KestrelStatus,
};
use kestrel_model_protocol::{ChatRenderMetadata, ChatRenderResult, ModelProtocol, ProtocolError};
use serde_json::Value;

use crate::buffers::{
    borrowed_bytes, map_protocol_error, output_struct_size_fits, read_struct, usize_to_u64,
    write_byte_buffer, write_error_text, write_token_buffer,
};
use crate::media::collect_chat_media;
use crate::protocol::ProtocolHandle;

fn parse_request_json(bytes: &KestrelModelBytes) -> Result<serde_json::Map<String, Value>, String> {
    let slice = borrowed_bytes(bytes).map_err(|_| "request_json buffer is invalid".to_string())?;
    if slice.is_empty() {
        return Err("request_json must be a JSON object".to_string());
    }
    let text = std::str::from_utf8(slice)
        .map_err(|error| format!("request_json is not valid UTF-8: {error}"))?;
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("request_json is not valid JSON: {error}"))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err("request_json must be a JSON object".to_string()),
    }
}

fn render_chat(
    protocol: &dyn ModelProtocol,
    args: *const KestrelModelChatArgs,
) -> Result<ChatRenderResult, ProtocolError> {
    let args =
        read_struct(args).map_err(|_| ProtocolError::invalid_argument("invalid chat args"))?;
    if args.flags != 0 {
        return Err(ProtocolError::invalid_argument("chat flags must be 0"));
    }
    let media = collect_chat_media(args.media, args.media_count)
        .map_err(ProtocolError::invalid_argument)?;
    let request =
        parse_request_json(&args.request_json).map_err(ProtocolError::invalid_argument)?;
    protocol.chat_render_with_media(&request, &media)
}

fn render_metadata(
    stop_token_ids: Vec<u32>,
    stop_strings: Vec<String>,
    media: Vec<kestrel_model_protocol::ChatMediaPlan>,
) -> Result<Vec<u8>, ProtocolError> {
    if stop_token_ids.is_empty() && stop_strings.is_empty() && media.is_empty() {
        return Ok(Vec::new());
    }
    serde_json::to_vec(&ChatRenderMetadata {
        stop_token_ids,
        stop_strings,
        media,
    })
    .map_err(|error| ProtocolError::internal(format!("failed to serialize chat metadata: {error}")))
}

fn write_chat(
    output: &mut KestrelModelChatOutput,
    rendered: ChatRenderResult,
) -> Result<KestrelStatus, ProtocolError> {
    let ChatRenderResult {
        tokens,
        open_thinking,
        thinking_budget_max,
        thinking_close_token_id,
        stop_token_ids,
        stop_strings,
        media,
    } = rendered;
    let metadata = render_metadata(stop_token_ids, stop_strings, media)?;
    // Publish both required sizes on retry without touching either payload.
    let tokens_len = usize_to_u64(tokens.len());
    let metadata_len = usize_to_u64(metadata.len());
    let tokens_fit = !output.tokens.data.is_null() && output.tokens.capacity >= tokens_len;
    let metadata_fit =
        !output.metadata_json.data.is_null() && output.metadata_json.capacity >= metadata_len;
    if !tokens_fit || !metadata_fit {
        output.tokens.length = tokens_len;
        output.metadata_json.length = metadata_len;
        return Ok(KESTREL_ERR_BUFFER_TOO_SMALL);
    }
    let status = write_token_buffer(&mut output.tokens, &tokens);
    if status != KESTREL_OK {
        return Ok(status);
    }
    let status = write_byte_buffer(&mut output.metadata_json, &metadata);
    if status != KESTREL_OK {
        return Ok(status);
    }
    output.flags = u32::from(open_thinking);
    match (thinking_budget_max, thinking_close_token_id) {
        (Some(max_tokens), Some(close_token)) => {
            output.thinking_budget_max = max_tokens;
            output.thinking_close_token_id = close_token;
        }
        _ => {
            output.thinking_budget_max = 0;
            output.thinking_close_token_id = 0;
        }
    }
    Ok(KESTREL_OK)
}

/// # Safety
///
/// `protocol` must be a live protocol handle, `args` a valid chat args pointer
/// and `out` a writable chat output struct.
pub unsafe extern "C" fn protocol_chat_render(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelChatArgs,
    out: *mut KestrelModelChatOutput,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    if !output_struct_size_fits(out) {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is non-null and covers at least KestrelModelChatOutput.
    let output = unsafe { &mut *out };
    output.tokens.length = 0;
    output.metadata_json.length = 0;
    output.error_text.length = 0;
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the caller keeps this non-null protocol handle live for the call.
        let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
        write_chat(output, render_chat(handle.protocol.as_ref(), args)?)
    }))
    .unwrap_or_else(|_| {
        Err(ProtocolError::internal(
            "internal panic in protocol_chat_render",
        ))
    });
    match result {
        Ok(status) => status,
        Err(error) => {
            write_error_text(&mut output.error_text, &error.message);
            map_protocol_error(&error)
        }
    }
}
