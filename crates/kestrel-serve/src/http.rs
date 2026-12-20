// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use kestrel_chat::chat::{ChatMessage, ROLE_ASSISTANT, ToolCall, ToolCallFunction};
use kestrel_chat::output_decoder::{AggregatedOutput, aggregate_events};
use kestrel_engine::{GenerateOutput, GenerateRequest, RequestMedia, ThinkingBudget};
use kestrel_model_protocol::{
    ChatRenderResult, ModelInfo, ModelProtocol, OutputParser, OutputParserOptions, ParserMode,
    ProtocolError, ProtocolErrorKind, ToolCallDelta, validate_chat_media_plans,
};
use tokio::sync::oneshot;

use crate::metrics::MetricsState;
use crate::openai::{
    ApiError, ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse,
    CommonRequestFields, CompletionChoice, CompletionRequest, CompletionResponse,
    FINISH_REASON_STOP, FINISH_REASON_TOOL_CALLS, HEALTH_STATUS_OK, HealthResponse,
    ModelListResponse, ModelObject, OBJECT_CHAT_COMPLETION, OBJECT_LIST, OBJECT_MODEL,
    OBJECT_OWNED_BY, OBJECT_TEXT_COMPLETION, PromptInput, TokenizeRequest, TokenizeResponse, Usage,
    ValidatedGeneration, build_usage, chat_completion_id, completion_id, map_finish_reason,
    unix_timestamp, validate_prompt,
};
use crate::worker::{Job, JobSender};

const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";
const PROMPT_TOKENIZE_ERROR_PREFIX: &str = "failed to tokenize prompt";
const THINK_CLOSE_TOKEN_ERROR: &str =
    "tokenizer lacks a closing think token required for thinking_token_budget";
const THINKING_BUDGET_RANGE_ERROR: &str = "thinking budget exceeds host range";

#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) service: JobSender,
    pub(crate) protocol: Arc<dyn ModelProtocol>,
    pub(crate) model_info: ModelInfo,
    pub(crate) model_name: Arc<str>,
    pub(crate) max_context: usize,
    pub(crate) metrics: MetricsState,
    pub(crate) counter: Arc<AtomicU64>,
    pub(crate) api_key: Option<Arc<str>>,
}

const X_API_KEY: HeaderName = HeaderName::from_static("x-api-key");

pub(crate) fn build_router_with_state(state: AppState) -> Router {
    let auth_state = state.clone();
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/completions", post(create_completion))
        .route("/v1/chat/completions", post(create_chat_completion))
        .route("/tokenize", post(tokenize))
        .fallback(not_found)
        .with_state(state)
        .layer(middleware::from_fn_with_state(auth_state, api_key_auth))
}

async fn api_key_auth(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let path = request.uri().path();
    let exempt = matches!(path, "/health" | "/ready" | "/metrics");
    if !exempt
        && let Some(expected) = state.api_key.as_deref()
        && !validate_api_key_headers(request.headers(), expected)
    {
        let mut response = ApiError::unauthorized().into_response();
        response
            .headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        return response;
    }
    next.run(request).await
}

pub(crate) fn validate_api_key_headers(headers: &HeaderMap, expected: &str) -> bool {
    if let Some(auth_val) = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    {
        let trimmed = auth_val.trim();
        if let Some((scheme, token)) = trimmed.split_once(' ')
            && scheme.eq_ignore_ascii_case("bearer")
            && constant_time_eq(token.trim().as_bytes(), expected.as_bytes())
        {
            return true;
        }
    }
    headers
        .get(&X_API_KEY)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|key| constant_time_eq(key.trim().as_bytes(), expected.as_bytes()))
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter()
        .zip(right)
        .fold(0u8, |acc, (&a, &b)| acc | (a ^ b))
        == 0
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: HEALTH_STATUS_OK,
        model: state.model_name.to_string(),
    })
}

async fn metrics(State(state): State<AppState>) -> Response {
    let body = state.metrics.render_prometheus(state.model_name.as_ref());
    let mut response = body.into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
    );
    response
}

async fn tokenize(
    State(state): State<AppState>,
    payload: Result<Json<TokenizeRequest>, JsonRejection>,
) -> Result<Json<TokenizeResponse>, ApiError> {
    let Json(request) = payload.map_err(json_rejection)?;
    if let Some(model) = request.model.as_deref()
        && model != state.model_name.as_ref()
    {
        return Err(ApiError::model_not_found());
    }
    let has_messages = request
        .protocol
        .get("messages")
        .is_some_and(|messages| !messages.is_null());
    let tokens = match (request.prompt.as_deref(), has_messages) {
        (Some(prompt), false) => tokenize_prompt(&state, prompt)?,
        (None, true) => {
            let rendered = state
                .protocol
                .chat_render(&request.protocol)
                .map_err(protocol_error)?;
            rendered.tokens
        }
        _ => {
            return Err(ApiError::bad_request(
                "provide exactly one of `prompt` or `messages`",
            ));
        }
    };
    let token_strs = if request.return_token_strs.unwrap_or(false) {
        Some(
            tokens
                .iter()
                .map(|&token| {
                    state
                        .protocol
                        .detokenize(&[token], false)
                        .unwrap_or_default()
                })
                .collect(),
        )
    } else {
        None
    };
    Ok(Json(TokenizeResponse {
        count: tokens.len(),
        max_model_len: state.max_context,
        tokens,
        token_strs,
    }))
}

async fn list_models(State(state): State<AppState>) -> Json<ModelListResponse> {
    Json(ModelListResponse {
        object: OBJECT_LIST,
        data: vec![ModelObject {
            id: state.model_name.to_string(),
            object: OBJECT_MODEL,
            created: 0,
            owned_by: OBJECT_OWNED_BY,
        }],
    })
}

async fn create_completion(
    State(state): State<AppState>,
    payload: Result<Json<CompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = payload.map_err(json_rejection)?;
    let CompletionRequest { common, prompt } = request;
    let streaming = common.stream == Some(true);
    let generation = validate_generation(&state, common)?;
    let prompt_ids = match prompt {
        PromptInput::Text(text) => {
            if text.is_empty() {
                return Err(ApiError::bad_request("prompt must not be empty"));
            }
            tokenize_prompt(&state, &text)?
        }
        PromptInput::Tokens(tokens) => tokens,
    };
    let stop_tokens = merge_stop_tokens(&state.model_info.stop_token_ids, &[]);
    let stop_strings = merge_stop_strings(&state.model_info.stop_strings, &[], &generation.stop);
    let options = OutputParserOptions {
        mode: ParserMode::Completion,
        open_thinking: false,
        request: None,
        stop_token_ids: stop_tokens.clone(),
        stop_strings,
    };
    let parser = state
        .protocol
        .create_output_parser(&options)
        .map_err(protocol_error)?;
    if streaming {
        return crate::sse::completion_stream(&state, prompt_ids, &generation, stop_tokens, parser)
            .await;
    }
    let generated = generate(
        &state,
        prompt_ids,
        &generation,
        stop_tokens,
        None,
        Vec::new(),
        parser,
    )
    .await?;
    let counter = state.counter.fetch_add(1, Ordering::Relaxed);
    Ok(Json(CompletionResponse {
        id: completion_id(counter),
        object: OBJECT_TEXT_COMPLETION,
        created: unix_timestamp(),
        model: state.model_name.to_string(),
        choices: vec![CompletionChoice {
            text: generated.aggregated.content,
            index: 0,
            logprobs: None,
            finish_reason: generated.finish_reason,
        }],
        usage: generated.usage,
    })
    .into_response())
}

async fn create_chat_completion(
    State(state): State<AppState>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = payload.map_err(json_rejection)?;
    let ChatCompletionRequest { common, protocol } = request;
    let streaming = common.stream == Some(true);
    let generation = validate_generation(&state, common)?;
    let parsed_media =
        crate::media_parse::parse_chat_media(&protocol).map_err(ApiError::bad_request)?;
    let (rendered, media) = if parsed_media.images.is_empty() {
        let rendered = state
            .protocol
            .chat_render(&protocol)
            .map_err(protocol_error)?;
        (rendered, Vec::new())
    } else {
        if !supports_vision(&state.model_info) {
            return Err(ApiError::bad_request(
                "model does not support vision image inputs",
            ));
        }
        let decoded = crate::media_decode::decode_parsed_images(&parsed_media.images)
            .await
            .map_err(ApiError::bad_request)?;
        let infos = crate::media_decode::media_infos(&decoded);
        let rendered = state
            .protocol
            .chat_render_with_media(&parsed_media.request, &infos)
            .map_err(protocol_error)?;
        validate_chat_media_plans(&infos, &rendered.media, rendered.tokens.len())
            .map_err(protocol_error)?;
        let media = crate::media_decode::build_request_media(&rendered.media, decoded)
            .map_err(ApiError::internal)?;
        (rendered, media)
    };
    let thinking_budget = rendered_thinking_budget(&rendered)?;
    let prompt_ids = rendered.tokens;
    let stop_tokens = merge_stop_tokens(&state.model_info.stop_token_ids, &rendered.stop_token_ids);
    let stop_strings = merge_stop_strings(
        &state.model_info.stop_strings,
        &rendered.stop_strings,
        &generation.stop,
    );
    // The output parser receives the original protocol map (preserving raw
    // request fields such as tools and image blocks); only chat rendering uses
    // the sanitized placeholder request.
    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: rendered.open_thinking,
        request: Some(protocol),
        stop_token_ids: stop_tokens.clone(),
        stop_strings,
    };
    let parser = state
        .protocol
        .create_output_parser(&options)
        .map_err(protocol_error)?;
    if streaming {
        return crate::sse::chat_completion_stream(
            &state,
            prompt_ids,
            &generation,
            stop_tokens,
            thinking_budget,
            media,
            parser,
        )
        .await;
    }
    let generated = generate(
        &state,
        prompt_ids,
        &generation,
        stop_tokens,
        thinking_budget,
        media,
        parser,
    )
    .await?;
    let tool_calls = convert_tool_calls(&generated.aggregated.tool_calls);
    let finish_reason = if !tool_calls.is_empty() && generated.finish_reason == FINISH_REASON_STOP {
        FINISH_REASON_TOOL_CALLS
    } else {
        generated.finish_reason
    };
    let counter = state.counter.fetch_add(1, Ordering::Relaxed);
    Ok(Json(ChatCompletionResponse {
        id: chat_completion_id(counter),
        object: OBJECT_CHAT_COMPLETION,
        created: unix_timestamp(),
        model: state.model_name.to_string(),
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatMessage {
                role: ROLE_ASSISTANT.to_string(),
                content: generated.aggregated.content,
                reasoning_content: generated.aggregated.reasoning_content,
                tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            },
            finish_reason,
        }],
        usage: generated.usage,
    })
    .into_response())
}

async fn not_found() -> ApiError {
    ApiError::not_found()
}

struct ParsedGeneration {
    aggregated: AggregatedOutput,
    finish_reason: &'static str,
    usage: Usage,
}

async fn generate(
    state: &AppState,
    prompt_ids: Vec<u32>,
    generation: &ValidatedGeneration,
    stop_tokens: Vec<u32>,
    thinking_budget: Option<ThinkingBudget>,
    media: Vec<RequestMedia>,
    mut parser: Box<dyn OutputParser>,
) -> Result<ParsedGeneration, ApiError> {
    let prompt_tokens = validate_prompt(&prompt_ids, generation, state.max_context)?;
    let output = run_engine(
        state,
        prompt_ids,
        generation,
        stop_tokens,
        thinking_budget,
        media,
    )
    .await?;
    let completion_tokens = output.tokens.len();
    let parser_output = parser.push(&output.tokens, true).map_err(protocol_error)?;
    let aggregated = aggregate_events(&parser_output.events);
    let finish_reason = if parser_output.stopped {
        FINISH_REASON_STOP
    } else {
        map_finish_reason(output.finish_reason)
    };
    let usage = build_usage(prompt_tokens, completion_tokens)?;
    Ok(ParsedGeneration {
        aggregated,
        finish_reason,
        usage,
    })
}

async fn run_engine(
    state: &AppState,
    prompt: Vec<u32>,
    generation: &ValidatedGeneration,
    stop_tokens: Vec<u32>,
    thinking_budget: Option<ThinkingBudget>,
    media: Vec<RequestMedia>,
) -> Result<GenerateOutput, ApiError> {
    let request = GenerateRequest {
        prompt,
        max_new_tokens: generation.max_tokens,
        sampling: generation.sampling.clone(),
        stop_tokens,
        session_id: generation.session_id,
        thinking_budget,
        media,
    };
    let (reply_sender, reply_receiver) = oneshot::channel();
    state
        .service
        .send(Job {
            request,
            token_tx: None,
            reply: reply_sender,
            enqueued_at: Instant::now(),
        })
        .map_err(|_| ApiError::internal("engine worker is unavailable"))?;
    match reply_receiver.await {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(message)) => Err(ApiError::bad_request(message)),
        Err(_) => Err(ApiError::internal("engine worker stopped before replying")),
    }
}

fn validate_generation(
    state: &AppState,
    mut common: CommonRequestFields,
) -> Result<ValidatedGeneration, ApiError> {
    let defaults = &state.model_info.defaults;
    if common.temperature.is_none() {
        common.temperature = defaults.temperature;
    }
    if common.top_p.is_none() {
        common.top_p = defaults.top_p;
    }
    if common.top_k.is_none() {
        common.top_k = defaults.top_k;
    }
    if common.min_p.is_none() {
        common.min_p = defaults.min_p;
    }
    common.validate(state.model_name.as_ref())
}

fn tokenize_prompt(state: &AppState, text: &str) -> Result<Vec<u32>, ApiError> {
    state
        .protocol
        .tokenize(text, false)
        .map_err(|error| ApiError::bad_request(format!("{PROMPT_TOKENIZE_ERROR_PREFIX}: {error}")))
}

fn supports_vision(info: &ModelInfo) -> bool {
    info.capabilities
        .iter()
        .any(|capability| capability.eq_ignore_ascii_case("vision"))
}

fn rendered_thinking_budget(
    rendered: &ChatRenderResult,
) -> Result<Option<ThinkingBudget>, ApiError> {
    if !rendered.open_thinking {
        return Ok(None);
    }
    let Some(max_tokens) = rendered.thinking_budget_max.filter(|&max| max > 0) else {
        return Ok(None);
    };
    let Some(close_token) = rendered.thinking_close_token_id else {
        return Err(ApiError::bad_request(THINK_CLOSE_TOKEN_ERROR));
    };
    let max_tokens = usize::try_from(max_tokens)
        .map_err(|_| ApiError::bad_request(THINKING_BUDGET_RANGE_ERROR))?;
    Ok(Some(ThinkingBudget {
        max_tokens,
        close_token,
    }))
}

fn merge_stop_tokens(base: &[u32], extra: &[u32]) -> Vec<u32> {
    let mut merged = Vec::with_capacity(base.len() + extra.len());
    for &token in base.iter().chain(extra) {
        if !merged.contains(&token) {
            merged.push(token);
        }
    }
    merged
}

fn merge_stop_strings(base: &[String], extra: &[String], request: &[String]) -> Vec<String> {
    let mut merged = Vec::with_capacity(base.len() + extra.len() + request.len());
    for stop in base.iter().chain(extra).chain(request) {
        if stop.is_empty() || merged.contains(stop) {
            continue;
        }
        merged.push(stop.clone());
    }
    merged
}

fn convert_tool_calls(deltas: &[ToolCallDelta]) -> Vec<ToolCall> {
    deltas
        .iter()
        .map(|delta| ToolCall {
            id: delta.id.clone(),
            kind: "function".to_string(),
            function: ToolCallFunction {
                name: delta.name.clone(),
                arguments: delta.arguments.clone(),
            },
        })
        .collect()
}

fn protocol_error(error: ProtocolError) -> ApiError {
    match error.kind {
        ProtocolErrorKind::InvalidArgument => ApiError::bad_request(error.message),
        _ => ApiError::internal(error.message),
    }
}

fn json_rejection(rejection: JsonRejection) -> ApiError {
    ApiError::bad_request(format!("invalid request body: {}", rejection.body_text()))
}

#[cfg(test)]
pub(crate) mod tests;
