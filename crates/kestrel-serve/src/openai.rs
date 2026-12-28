// SPDX-License-Identifier: Apache-2.0

use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use kestrel_engine::{FinishReason, SamplingParams};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::chat::ChatMessage;

const DEFAULT_TEMPERATURE: f32 = 0.0;
const DEFAULT_TOP_P: f32 = 1.0;
const DEFAULT_TOP_K: u32 = 0;
const DEFAULT_MIN_P: f32 = 0.0;
const MAX_TOP_P: f32 = 1.0;
const MAX_MIN_P: f32 = 1.0;
const FNV_OFFSET_BASIS_64: u64 = 0xcbf29ce484222325;
const FNV_PRIME_64: u64 = 0x00000100000001b3;

pub(crate) const FINISH_REASON_STOP: &str = "stop";
pub(crate) const FINISH_REASON_LENGTH: &str = "length";
pub(crate) const FINISH_REASON_TOOL_CALLS: &str = "tool_calls";
pub(crate) const OBJECT_TEXT_COMPLETION: &str = "text_completion";
pub(crate) const OBJECT_CHAT_COMPLETION: &str = "chat.completion";
pub(crate) const OBJECT_LIST: &str = "list";
pub(crate) const OBJECT_MODEL: &str = "model";
pub(crate) const OBJECT_OWNED_BY: &str = "kestrel";
pub(crate) const HEALTH_STATUS_OK: &str = "ok";

#[derive(Debug, Serialize)]
pub(crate) struct ErrorBody {
    pub error: ErrorDetail,
}

#[derive(Debug, Serialize)]
pub(crate) struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: &'static str,
    pub code: &'static str,
}

#[derive(Debug)]
pub(crate) struct ApiError {
    pub status: StatusCode,
    pub error_type: &'static str,
    pub code: &'static str,
    pub message: String,
}

impl ApiError {
    pub(crate) fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "invalid_request",
            message: message.into(),
        }
    }

    pub(crate) fn unauthorized() -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            error_type: "authentication_error",
            code: "invalid_api_key",
            message: "Invalid or missing API key".to_string(),
        }
    }

    pub(crate) fn model_not_found() -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            error_type: "invalid_request_error",
            code: "model_not_found",
            message: "model not found".to_string(),
        }
    }

    pub(crate) fn not_found() -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            error_type: "invalid_request_error",
            code: "not_found",
            message: "route not found".to_string(),
        }
    }

    pub(crate) fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            error_type: "server_error",
            code: "internal_error",
            message: message.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = ErrorBody {
            error: ErrorDetail {
                message: self.message,
                error_type: self.error_type,
                code: self.code,
            },
        };
        (self.status, Json(body)).into_response()
    }
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub(crate) enum PromptInput {
    Text(String),
    Tokens(Vec<u32>),
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub(crate) enum StopInput {
    One(String),
    Many(Vec<String>),
}

impl StopInput {
    pub(crate) fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(stop) => vec![stop],
            Self::Many(stops) => stops,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub(crate) enum SessionKey {
    Text(String),
    Number(u64),
}

impl SessionKey {
    fn hash(&self) -> u64 {
        match self {
            Self::Text(text) => fnv1a_64(text.as_bytes()),
            Self::Number(number) => fnv1a_64(&number.to_le_bytes()),
        }
    }
}

pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS_64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME_64);
    }
    hash
}

pub(crate) fn nonzero_session_hash(hash: u64) -> u64 {
    if hash == 0 { 1 } else { hash }
}

pub(crate) fn resolve_session_id(
    session_id: Option<&SessionKey>,
    user: Option<&SessionKey>,
) -> u64 {
    session_id
        .or(user)
        .map(SessionKey::hash)
        .map(nonzero_session_hash)
        .unwrap_or(0)
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct CommonRequestFields {
    pub model: Option<String>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<StopInput>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub session_id: Option<SessionKey>,
    pub user: Option<SessionKey>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct CompletionRequest {
    #[serde(flatten)]
    pub common: CommonRequestFields,
    pub prompt: PromptInput,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatCompletionRequest {
    #[serde(flatten)]
    pub common: CommonRequestFields,
    #[serde(flatten)]
    pub protocol: Map<String, Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct TokenizeRequest {
    pub model: Option<String>,
    pub prompt: Option<String>,
    #[serde(default)]
    pub return_token_strs: Option<bool>,
    #[serde(flatten)]
    pub protocol: Map<String, Value>,
}

#[derive(Debug, Serialize)]
pub(crate) struct TokenizeResponse {
    pub count: usize,
    pub max_model_len: usize,
    pub tokens: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_strs: Option<Vec<String>>,
}

#[derive(Debug)]
pub(crate) struct ValidatedGeneration {
    pub max_tokens: Option<usize>,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub include_usage: bool,
    pub session_id: u64,
}

impl CommonRequestFields {
    pub(crate) fn validate(self, served_model: &str) -> Result<ValidatedGeneration, ApiError> {
        if let Some(model) = self.model.as_deref()
            && model != served_model
        {
            return Err(ApiError::model_not_found());
        }
        if self.stream_options.is_some() && self.stream != Some(true) {
            return Err(ApiError::bad_request(
                "stream_options is only supported when stream is true",
            ));
        }
        if self.max_tokens.is_some() && self.max_completion_tokens.is_some() {
            return Err(ApiError::bad_request(
                "max_tokens and max_completion_tokens must not both be set",
            ));
        }
        let include_usage = self
            .stream_options
            .as_ref()
            .is_some_and(|options| options.include_usage);
        let max_tokens = self.max_tokens.or(self.max_completion_tokens);
        let temperature = self.temperature.unwrap_or(DEFAULT_TEMPERATURE);
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(ApiError::bad_request(
                "temperature must be finite and greater than or equal to 0",
            ));
        }
        let top_p = self.top_p.unwrap_or(DEFAULT_TOP_P);
        if !top_p.is_finite() || top_p <= 0.0 || top_p > MAX_TOP_P {
            return Err(ApiError::bad_request("top_p must be finite and in (0, 1]"));
        }
        let min_p = self.min_p.unwrap_or(DEFAULT_MIN_P);
        if !min_p.is_finite() || !(0.0..=MAX_MIN_P).contains(&min_p) {
            return Err(ApiError::bad_request("min_p must be finite and in [0, 1]"));
        }
        let stop = match self.stop {
            Some(stop) => stop.into_vec(),
            None => Vec::new(),
        };
        if stop.iter().any(String::is_empty) {
            return Err(ApiError::bad_request("stop strings must not be empty"));
        }
        let session_id = resolve_session_id(self.session_id.as_ref(), self.user.as_ref());
        Ok(ValidatedGeneration {
            max_tokens,
            sampling: SamplingParams {
                temperature,
                top_p,
                top_k: self.top_k.unwrap_or(DEFAULT_TOP_K),
                min_p,
                seed: self.seed.unwrap_or_else(random_seed),
            },
            stop,
            include_usage,
            session_id,
        })
    }
}

fn random_seed() -> u64 {
    let uuid = Uuid::new_v4();
    let bytes = uuid.as_bytes();
    let seed = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    if seed == 0 { 1 } else { seed }
}

#[derive(Debug, Serialize)]
pub(crate) struct Usage {
    pub prompt_tokens: usize,
    /// Raw engine-generated token count, including a trailing stop token removed from text.
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptTokensDetails,
}

#[derive(Debug, Serialize)]
pub(crate) struct PromptTokensDetails {
    /// Prompt tokens served from the prefix cache for this request.
    pub cached_tokens: usize,
}

#[derive(Debug, Serialize)]
pub(crate) struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub(crate) struct CompletionChoice {
    pub text: String,
    pub index: usize,
    pub logprobs: Option<()>,
    pub finish_reason: &'static str,
}

#[derive(Debug, Serialize)]
pub(crate) struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub(crate) struct ChatCompletionChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: &'static str,
}

#[derive(Debug, Serialize)]
pub(crate) struct HealthResponse {
    pub status: &'static str,
    pub model: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct ModelListResponse {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

pub(crate) fn completion_id(counter: u64) -> String {
    format!("cmpl-{counter}")
}

pub(crate) fn chat_completion_id(counter: u64) -> String {
    format!("chatcmpl-{counter}")
}

pub(crate) fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

pub(crate) fn validate_context(
    prompt_tokens: usize,
    max_tokens: usize,
    max_context: usize,
) -> Result<(), ApiError> {
    let required = prompt_tokens
        .checked_add(max_tokens)
        .ok_or_else(|| ApiError::bad_request("prompt length overflow"))?;
    if required > max_context {
        return Err(ApiError::bad_request(format!(
            "prompt length {prompt_tokens} plus max_tokens {max_tokens} exceeds max_context {max_context}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_prompt(
    prompt_ids: &[u32],
    generation: &ValidatedGeneration,
    max_context: usize,
) -> Result<(usize, usize), ApiError> {
    if prompt_ids.is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }
    let prompt_tokens = prompt_ids.len();
    let max_tokens = generation
        .max_tokens
        .unwrap_or_else(|| max_context.saturating_sub(prompt_tokens));
    validate_context(prompt_tokens, max_tokens, max_context)?;
    Ok((prompt_tokens, max_tokens))
}

pub(crate) fn build_usage(
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
) -> Result<Usage, ApiError> {
    let total_tokens = prompt_tokens
        .checked_add(completion_tokens)
        .ok_or_else(|| ApiError::internal("token count overflow"))?;
    Ok(Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens,
        prompt_tokens_details: PromptTokensDetails {
            cached_tokens: cached_prompt_tokens.min(prompt_tokens),
        },
    })
}

pub(crate) fn map_finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => FINISH_REASON_LENGTH,
        FinishReason::StopToken => FINISH_REASON_STOP,
    }
}

#[cfg(test)]
mod tests;
