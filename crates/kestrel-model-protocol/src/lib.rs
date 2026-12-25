// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Shared host/package model protocol DTOs and traits for Model Package ABI v1.0.
//!
//! The package-side implementation exposes tokenization, chat rendering and
//! output parsing over JSON payloads carried by the C ABI. Host and package
//! crates share these serde types so both sides agree on the wire schema:
//! camelCase object keys, `events` as a tagged JSON array, and token arrays as
//! arrays of u32 token ids.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

mod parser;
pub use parser::parser_tools;

/// Default generation parameters advertised by a model package.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerationDefaultsDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
}

/// Static model description returned by `protocol_model_info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    pub model_family: String,
    pub architecture: String,
    pub vocab_size: u64,
    pub context_length: u64,
    #[serde(default)]
    pub defaults: GenerationDefaultsDto,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default)]
    pub stop_strings: Vec<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
}

/// Shared serde media descriptor passed to `chat_render_with_media`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatMediaInfo {
    pub media_index: u32,
    pub kind: u32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub content_hash: u64,
}

/// Prompt media placeholder plan returned by a model package's chat renderer.
///
/// JSON fields are camelCase (`mediaIndex`, `kind`, `tokenOffset`, `tokenCount`,
/// `gridT`, `gridH`, `gridW`, `visualTokenPositions`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatMediaPlan {
    pub media_index: u32,
    pub kind: u32,
    pub token_offset: u32,
    pub token_count: u32,
    #[serde(default)]
    pub grid_t: u32,
    #[serde(default)]
    pub grid_h: u32,
    #[serde(default)]
    pub grid_w: u32,
    #[serde(default)]
    pub visual_token_positions: Vec<u32>,
}

/// Rendered chat prompt plus generation hints returned by `protocol_chat_render`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatRenderResult {
    pub tokens: Vec<u32>,
    #[serde(default)]
    pub open_thinking: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget_max: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_close_token_id: Option<u32>,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default)]
    pub stop_strings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<ChatMediaPlan>,
}

/// Optional per-request stop metadata returned alongside rendered tokens.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatRenderMetadata {
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default)]
    pub stop_strings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<ChatMediaPlan>,
}

/// FNV-1a 64-bit hash of canonical RGB8 image content.
///
/// Hashes little-endian `width` and `height` as `u64`, then the tight RGB8
/// pixel bytes. This matches `kestrel_vision::fnv1a_64_image`.
pub fn fnv1a_64_rgb_image(width: u32, height: u32, pixels: &[u8]) -> u64 {
    const OFFSET: u64 = 14695981039346656037;
    const PRIME: u64 = 1099511628211;
    let mut hash = OFFSET;
    for byte in u64::from(width)
        .to_le_bytes()
        .into_iter()
        .chain(u64::from(height).to_le_bytes())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    for &byte in pixels {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Validates media descriptors supplied to `chat_render_with_media`.
pub fn validate_chat_media_info(media: &[ChatMediaInfo]) -> Result<(), ProtocolError> {
    let mut seen = std::collections::HashSet::with_capacity(media.len());
    for (index, info) in media.iter().enumerate() {
        if !seen.insert(info.media_index) {
            return Err(ProtocolError::invalid_argument(format!(
                "media[{index}] duplicate media_index {}",
                info.media_index
            )));
        }
        if info.kind > 2 {
            return Err(ProtocolError::invalid_argument(format!(
                "media[{index}] unsupported kind {}",
                info.kind
            )));
        }
        if info.frame_count == 0 {
            return Err(ProtocolError::invalid_argument(format!(
                "media[{index}] frame_count must be at least 1"
            )));
        }
        if info.kind != 2 && (info.width == 0 || info.height == 0) {
            return Err(ProtocolError::invalid_argument(format!(
                "media[{index}] width and height must be positive"
            )));
        }
    }
    Ok(())
}

/// Validates media plans returned by a model protocol against the supplied
/// media descriptors and rendered prompt token length.
pub fn validate_chat_media_plans(
    media: &[ChatMediaInfo],
    plans: &[ChatMediaPlan],
    prompt_tokens: usize,
) -> Result<(), ProtocolError> {
    if plans.len() != media.len() {
        return Err(ProtocolError::abi(format!(
            "chat renderer returned {} media plans for {} media items",
            plans.len(),
            media.len()
        )));
    }
    let prompt_tokens = prompt_tokens as u64;
    let mut seen = std::collections::HashSet::with_capacity(plans.len());
    let mut previous_end: Option<u64> = None;
    for plan in plans {
        let info = media
            .iter()
            .find(|info| info.media_index == plan.media_index)
            .ok_or_else(|| {
                ProtocolError::abi(format!(
                    "media plan references unknown media_index {}",
                    plan.media_index
                ))
            })?;
        if !seen.insert(plan.media_index) {
            return Err(ProtocolError::abi(format!(
                "duplicate media plan for media_index {}",
                plan.media_index
            )));
        }
        if plan.kind != info.kind {
            return Err(ProtocolError::abi(format!(
                "media plan {} kind {} does not match media kind {}",
                plan.media_index, plan.kind, info.kind
            )));
        }
        if plan.token_count == 0 {
            return Err(ProtocolError::abi(format!(
                "media plan {} token_count must be positive",
                plan.media_index
            )));
        }
        let start = u64::from(plan.token_offset);
        let end = start
            .checked_add(u64::from(plan.token_count))
            .ok_or_else(|| ProtocolError::abi("media plan token span overflow"))?;
        if end > prompt_tokens {
            return Err(ProtocolError::abi(format!(
                "media plan {} span {start}..{end} exceeds prompt length {prompt_tokens}",
                plan.media_index
            )));
        }
        if let Some(previous) = previous_end
            && start < previous
        {
            return Err(ProtocolError::abi(format!(
                "media plan {} span starts at {start}, before previous span end {previous}",
                plan.media_index
            )));
        }
        previous_end = Some(end);
        for &position in &plan.visual_token_positions {
            if u64::from(position) >= prompt_tokens {
                return Err(ProtocolError::abi(format!(
                    "media plan {} visual token position {position} exceeds prompt length {prompt_tokens}",
                    plan.media_index
                )));
            }
        }
        if (plan.grid_h == 0) != (plan.grid_w == 0) {
            return Err(ProtocolError::abi(format!(
                "media plan {} grid_h and grid_w must both be zero or positive",
                plan.media_index
            )));
        }
        if plan.grid_t != 0 && (plan.grid_h == 0 || plan.grid_w == 0) {
            return Err(ProtocolError::abi(format!(
                "media plan {} grid_t requires positive grid_h and grid_w",
                plan.media_index
            )));
        }
    }
    Ok(())
}

/// Output parser mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ParserMode {
    Chat,
    Completion,
}

/// Input for `protocol_output_parser_create`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OutputParserOptions {
    pub mode: ParserMode,
    #[serde(default)]
    pub open_thinking: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<Map<String, Value>>,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default)]
    pub stop_strings: Vec<String>,
}

/// Incremental tool-call delta emitted by the output parser.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallDelta {
    pub index: u32,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Ordered output event emitted by the output parser.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum OutputEvent {
    Reasoning { text: String },
    Content { text: String },
    ToolCalls { calls: Vec<ToolCallDelta> },
}

/// Result of one output-parser push.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParserOutput {
    pub events: Vec<OutputEvent>,
    #[serde(default)]
    pub stopped: bool,
    #[serde(default)]
    pub has_tool_calls: bool,
}

/// Error category for the shared model protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolErrorKind {
    InvalidArgument,
    Unsupported,
    Internal,
    Abi,
}

impl std::fmt::Display for ProtocolErrorKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::InvalidArgument => "invalid argument",
            Self::Unsupported => "unsupported",
            Self::Internal => "internal",
            Self::Abi => "abi",
        })
    }
}

/// Error returned by model protocol operations and output parsers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{kind}: {message}")]
pub struct ProtocolError {
    pub kind: ProtocolErrorKind,
    pub message: String,
}

impl ProtocolError {
    pub fn new(kind: ProtocolErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::new(ProtocolErrorKind::InvalidArgument, message)
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(ProtocolErrorKind::Unsupported, message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(ProtocolErrorKind::Internal, message)
    }

    pub fn abi(message: impl Into<String>) -> Self {
        Self::new(ProtocolErrorKind::Abi, message)
    }
}

/// Model-owned tokenizer, chat renderer and output parser factory.
pub trait ModelProtocol: Send + Sync {
    fn info(&self) -> Result<ModelInfo, ProtocolError>;
    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, ProtocolError>;
    fn detokenize(&self, tokens: &[u32], skip_special: bool) -> Result<String, ProtocolError>;
    fn chat_render(&self, request: &Map<String, Value>) -> Result<ChatRenderResult, ProtocolError>;

    /// Renders a chat request that may reference media descriptors. Protocols
    /// without media support reject non-empty media with `Unsupported`; empty
    /// media delegates to [`ModelProtocol::chat_render`] unchanged.
    fn chat_render_with_media(
        &self,
        request: &Map<String, Value>,
        media: &[ChatMediaInfo],
    ) -> Result<ChatRenderResult, ProtocolError> {
        if !media.is_empty() {
            return Err(ProtocolError::unsupported(
                "model protocol does not support media",
            ));
        }
        self.chat_render(request)
    }

    fn create_output_parser(
        &self,
        options: &OutputParserOptions,
    ) -> Result<Box<dyn OutputParser>, ProtocolError>;
}

/// Incremental parser for generated tokens.
pub trait OutputParser: Send {
    fn push(&mut self, tokens: &[u32], final_flush: bool) -> Result<ParserOutput, ProtocolError>;
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn model_info_wire_shape_is_camel_case() {
        let info = ModelInfo {
            model_family: "qwen4".to_owned(),
            architecture: "qwen4".to_owned(),
            vocab_size: 151_936,
            context_length: 1_048_576,
            defaults: GenerationDefaultsDto {
                temperature: Some(0.5),
                top_p: Some(0.75),
                top_k: Some(20),
                min_p: Some(0.25),
            },
            stop_token_ids: vec![151_643, 151_645],
            stop_strings: vec!["<|im_end|>".to_owned()],
            capabilities: vec!["tokenizer".to_owned(), "chat".to_owned()],
        };
        let value = serde_json::to_value(&info).expect("serialize model info");
        assert_eq!(
            value,
            json!({
                "modelFamily": "qwen4",
                "architecture": "qwen4",
                "vocabSize": 151936,
                "contextLength": 1048576,
                "defaults": {
                    "temperature": 0.5,
                    "topP": 0.75,
                    "topK": 20,
                    "minP": 0.25,
                },
                "stopTokenIds": [151643, 151645],
                "stopStrings": ["<|im_end|>"],
                "capabilities": ["tokenizer", "chat"],
            })
        );
        let parsed: ModelInfo =
            serde_json::from_value(value).expect("deserialize model info roundtrip");
        assert_eq!(parsed, info);
    }

    #[test]
    fn model_info_accepts_omitted_optionals_and_nulls() {
        let minimal: ModelInfo = serde_json::from_value(json!({
            "modelFamily": "mini",
            "architecture": "dense",
            "vocabSize": 256,
            "contextLength": 2048,
            "defaults": {},
        }))
        .expect("minimal model info");
        assert_eq!(minimal.defaults, GenerationDefaultsDto::default());
        assert!(minimal.stop_token_ids.is_empty());
        assert!(minimal.stop_strings.is_empty());

        let with_nulls: ModelInfo = serde_json::from_value(json!({
            "modelFamily": "mini",
            "architecture": "dense",
            "vocabSize": 256,
            "contextLength": 2048,
            "defaults": {
                "temperature": null,
                "topP": null,
                "topK": null,
                "minP": null,
            },
            "stopTokenIds": [],
            "stopStrings": [],
            "capabilities": [],
        }))
        .expect("null defaults");
        assert_eq!(with_nulls.defaults, GenerationDefaultsDto::default());

        let serialized = serde_json::to_value(GenerationDefaultsDto::default())
            .expect("serialize empty defaults");
        assert_eq!(serialized, json!({}));

        let min_only = GenerationDefaultsDto {
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: Some(0.5),
        };
        let min_json = serde_json::to_value(&min_only).expect("serialize minP defaults");
        assert_eq!(min_json, json!({"minP": 0.5}));
        let min_roundtrip: GenerationDefaultsDto =
            serde_json::from_value(min_json).expect("deserialize minP defaults");
        assert_eq!(min_roundtrip, min_only);
    }

    #[test]
    fn chat_render_result_and_metadata_wire_shapes() {
        let metadata = ChatRenderMetadata {
            stop_token_ids: vec![2, 3],
            stop_strings: vec!["</s>".to_owned()],
            media: Vec::new(),
        };
        assert_eq!(
            serde_json::to_value(&metadata).expect("serialize metadata"),
            json!({"stopTokenIds": [2, 3], "stopStrings": ["</s>"]})
        );
        let parsed: ChatRenderMetadata = serde_json::from_value(json!({
            "stopTokenIds": [2, 3],
            "stopStrings": ["</s>"],
        }))
        .expect("parse metadata");
        assert_eq!(parsed, metadata);

        let empty_metadata: ChatRenderMetadata =
            serde_json::from_value(json!({})).expect("empty metadata");
        assert_eq!(empty_metadata, ChatRenderMetadata::default());

        let result = ChatRenderResult {
            tokens: vec![1, 2, 3],
            open_thinking: true,
            thinking_budget_max: Some(128),
            thinking_close_token_id: Some(151_643),
            stop_token_ids: vec![151_645],
            stop_strings: vec!["<|im_end|>".to_owned()],
            media: Vec::new(),
        };
        let value = serde_json::to_value(&result).expect("serialize render result");
        assert_eq!(
            value,
            json!({
                "tokens": [1, 2, 3],
                "openThinking": true,
                "thinkingBudgetMax": 128,
                "thinkingCloseTokenId": 151643,
                "stopTokenIds": [151645],
                "stopStrings": ["<|im_end|>"],
            })
        );
        let roundtrip: ChatRenderResult =
            serde_json::from_value(value).expect("roundtrip render result");
        assert_eq!(roundtrip, result);
    }

    #[test]
    fn parser_mode_and_options_wire_shape() {
        assert_eq!(
            serde_json::to_value(ParserMode::Chat).expect("chat mode"),
            json!("chat")
        );
        assert_eq!(
            serde_json::to_value(ParserMode::Completion).expect("completion mode"),
            json!("completion")
        );
        assert_eq!(
            serde_json::from_value::<ParserMode>(json!("chat")).expect("parse chat"),
            ParserMode::Chat
        );
        assert!(serde_json::from_value::<ParserMode>(json!("Chat")).is_err());

        let mut request = Map::new();
        request.insert("model".to_owned(), json!("qwen4"));
        let options = OutputParserOptions {
            mode: ParserMode::Chat,
            open_thinking: true,
            request: Some(request),
            stop_token_ids: vec![9],
            stop_strings: vec!["stop".to_owned()],
        };
        let value = serde_json::to_value(&options).expect("serialize options");
        assert_eq!(
            value,
            json!({
                "mode": "chat",
                "openThinking": true,
                "request": {"model": "qwen4"},
                "stopTokenIds": [9],
                "stopStrings": ["stop"],
            })
        );
        let roundtrip: OutputParserOptions = serde_json::from_value(value).expect("parse options");
        assert_eq!(roundtrip, options);

        let completion = OutputParserOptions {
            mode: ParserMode::Completion,
            open_thinking: false,
            request: None,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
        };
        assert_eq!(
            serde_json::to_value(&completion).expect("completion options"),
            json!({
                "mode": "completion",
                "openThinking": false,
                "stopTokenIds": [],
                "stopStrings": [],
            })
        );
    }

    #[test]
    fn output_events_are_tagged_and_ordered() {
        let events = vec![
            OutputEvent::Reasoning {
                text: "think".to_owned(),
            },
            OutputEvent::Content {
                text: "hello".to_owned(),
            },
            OutputEvent::ToolCalls {
                calls: vec![ToolCallDelta {
                    index: 0,
                    id: "call_1".to_owned(),
                    name: "get_weather".to_owned(),
                    arguments: "{\"city\":\"Paris\"}".to_owned(),
                }],
            },
        ];
        let value = serde_json::to_value(&events).expect("serialize events");
        assert_eq!(
            value,
            json!([
                {"type": "reasoning", "text": "think"},
                {"type": "content", "text": "hello"},
                {
                    "type": "toolCalls",
                    "calls": [{
                        "index": 0,
                        "id": "call_1",
                        "name": "get_weather",
                        "arguments": "{\"city\":\"Paris\"}"
                    }]
                }
            ])
        );
        let roundtrip: Vec<OutputEvent> = serde_json::from_value(value).expect("parse events");
        assert_eq!(roundtrip, events);

        let serialized = serde_json::to_string(&events).expect("events string");
        assert_eq!(
            serialized,
            r#"[{"type":"reasoning","text":"think"},{"type":"content","text":"hello"},{"type":"toolCalls","calls":[{"index":0,"id":"call_1","name":"get_weather","arguments":"{\"city\":\"Paris\"}"}]}]"#
        );
    }

    #[test]
    fn parser_output_wire_shape_and_defaults() {
        let output = ParserOutput {
            events: vec![OutputEvent::Content {
                text: "hi".to_owned(),
            }],
            stopped: true,
            has_tool_calls: false,
        };
        let value = serde_json::to_value(&output).expect("serialize parser output");
        assert_eq!(
            value,
            json!({
                "events": [{"type": "content", "text": "hi"}],
                "stopped": true,
                "hasToolCalls": false,
            })
        );
        assert_eq!(
            serde_json::from_value::<ParserOutput>(json!({"events": []})).expect("defaults"),
            ParserOutput::default()
        );
    }

    #[test]
    fn media_wire_shapes_and_plan_validation() {
        let plan = ChatMediaPlan {
            media_index: 0,
            kind: 0,
            token_offset: 2,
            token_count: 4,
            grid_t: 1,
            grid_h: 2,
            grid_w: 3,
            visual_token_positions: vec![3, 4],
        };
        assert_eq!(
            serde_json::to_value(&plan).expect("serialize plan"),
            json!({
                "mediaIndex": 0,
                "kind": 0,
                "tokenOffset": 2,
                "tokenCount": 4,
                "gridT": 1,
                "gridH": 2,
                "gridW": 3,
                "visualTokenPositions": [3, 4],
            })
        );
        let metadata = ChatRenderMetadata {
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            media: vec![plan.clone()],
        };
        assert_eq!(
            serde_json::to_value(&metadata).expect("serialize metadata"),
            json!({"stopTokenIds": [], "stopStrings": [], "media": [{
                "mediaIndex": 0,
                "kind": 0,
                "tokenOffset": 2,
                "tokenCount": 4,
                "gridT": 1,
                "gridH": 2,
                "gridW": 3,
                "visualTokenPositions": [3, 4],
            }]})
        );

        let info = ChatMediaInfo {
            media_index: 0,
            kind: 0,
            width: 4,
            height: 4,
            frame_count: 1,
            content_hash: fnv1a_64_rgb_image(4, 4, &[7u8; 48]),
        };
        validate_chat_media_info(std::slice::from_ref(&info)).expect("valid media info");
        validate_chat_media_plans(std::slice::from_ref(&info), std::slice::from_ref(&plan), 8)
            .expect("valid plan");

        let bad_kind = ChatMediaInfo { kind: 9, ..info };
        assert!(validate_chat_media_info(&[bad_kind]).is_err());
        let zero_frames = ChatMediaInfo {
            frame_count: 0,
            ..info
        };
        assert!(validate_chat_media_info(&[zero_frames]).is_err());
        let duplicate = [info, info];
        assert!(validate_chat_media_info(&duplicate).is_err());

        let overflow_plan = ChatMediaPlan {
            token_count: 7,
            ..plan.clone()
        };
        assert!(
            validate_chat_media_plans(std::slice::from_ref(&info), &[overflow_plan], 8).is_err()
        );
        let bad_position = ChatMediaPlan {
            visual_token_positions: vec![8],
            ..plan.clone()
        };
        assert!(
            validate_chat_media_plans(std::slice::from_ref(&info), &[bad_position], 8).is_err()
        );
        let bad_grid = ChatMediaPlan {
            grid_h: 2,
            grid_w: 0,
            ..plan
        };
        assert!(validate_chat_media_plans(std::slice::from_ref(&info), &[bad_grid], 8).is_err());

        let expected = reference_fnv1a_image(4, 4, &[7u8; 48]);
        assert_eq!(fnv1a_64_rgb_image(4, 4, &[7u8; 48]), expected);
    }

    fn reference_fnv1a_image(width: u32, height: u32, pixels: &[u8]) -> u64 {
        let mut hash = 14695981039346656037u64;
        for byte in (width as u64)
            .to_le_bytes()
            .into_iter()
            .chain((height as u64).to_le_bytes())
            .chain(pixels.iter().copied())
        {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(1099511628211);
        }
        hash
    }

    #[test]
    fn protocol_error_constructors_and_display() {
        let error = ProtocolError::invalid_argument("bad request");
        assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
        assert_eq!(error.message, "bad request");
        assert!(error.to_string().contains("invalid argument"));
        assert!(error.to_string().contains("bad request"));

        assert_eq!(
            ProtocolError::unsupported("no").kind,
            ProtocolErrorKind::Unsupported
        );
        assert_eq!(
            ProtocolError::internal("boom").kind,
            ProtocolErrorKind::Internal
        );
        assert_eq!(ProtocolError::abi("oops").kind, ProtocolErrorKind::Abi);
        assert_eq!(
            ProtocolError::new(ProtocolErrorKind::Abi, "x").kind,
            ProtocolErrorKind::Abi
        );
        let boxed: Box<dyn std::error::Error + Send + Sync> = Box::new(error);
        assert!(boxed.to_string().contains("bad request"));
    }
}
