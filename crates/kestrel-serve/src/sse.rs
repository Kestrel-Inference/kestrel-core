// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::http::{StatusCode, header};
use axum::response::Response;
use futures::stream;
use kestrel_chat::chat::ROLE_ASSISTANT;
use kestrel_engine::{GenerateRequest, ThinkingBudget};
use kestrel_model_protocol::{
    OutputEvent, OutputParser, ParserOutput, ProtocolError, ToolCallDelta,
};
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};

use crate::http::AppState;
use crate::openai::{
    ApiError, FINISH_REASON_STOP, FINISH_REASON_TOOL_CALLS, OBJECT_TEXT_COMPLETION, Usage,
    ValidatedGeneration, build_usage, chat_completion_id, completion_id, map_finish_reason,
    unix_timestamp, validate_prompt,
};
use crate::worker::{Job, JobResult};

const SSE_CONTENT_TYPE: &str = "text/event-stream";
const SSE_CACHE_CONTROL: &str = "no-cache";
const SSE_DONE_FRAME: &str = "data: [DONE]\n\n";
const SSE_ENCODING_ERROR_FRAME: &str = "data: {\"error\":{\"message\":\"failed to encode stream chunk\",\"type\":\"server_error\",\"code\":null}}\n\n";
const OBJECT_CHAT_COMPLETION_CHUNK: &str = "chat.completion.chunk";
const ERROR_TYPE_SERVER: &str = "server_error";
const TOOL_CALL_KIND_FUNCTION: &str = "function";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamKind {
    Completion,
    Chat,
}

struct StreamIdentity {
    id: String,
    created: u64,
    model: String,
}

#[derive(Serialize)]
struct CompletionStreamChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<CompletionStreamChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<&'a Usage>,
}

#[derive(Serialize)]
struct CompletionStreamChoice<'a> {
    text: &'a str,
    index: usize,
    logprobs: Option<()>,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct ChatStreamChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<ChatStreamChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<&'a Usage>,
}

#[derive(Serialize)]
struct ChatStreamChoice<'a> {
    index: usize,
    delta: ChatDelta<'a>,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct ChatDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<StreamToolCallDelta>>,
}

#[derive(Serialize)]
struct StreamToolCallDelta {
    index: usize,
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ToolCallFunctionDelta,
}

#[derive(Serialize)]
struct ToolCallFunctionDelta {
    name: String,
    arguments: String,
}

#[derive(Serialize)]
struct StreamErrorBody<'a> {
    error: StreamErrorDetail<'a>,
}

#[derive(Serialize)]
struct StreamErrorDetail<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    error_type: &'static str,
    code: Option<()>,
}

pub(crate) async fn completion_stream(
    state: &AppState,
    prompt_ids: Vec<u32>,
    generation: &ValidatedGeneration,
    stop_tokens: Vec<u32>,
    parser: Box<dyn OutputParser>,
) -> Result<Response, ApiError> {
    start_stream(
        state,
        StreamKind::Completion,
        prompt_ids,
        generation,
        stop_tokens,
        None,
        Vec::new(),
        parser,
    )
    .await
}

pub(crate) async fn chat_completion_stream(
    state: &AppState,
    prompt_ids: Vec<u32>,
    generation: &ValidatedGeneration,
    stop_tokens: Vec<u32>,
    thinking_budget: Option<ThinkingBudget>,
    media: Vec<kestrel_engine::RequestMedia>,
    parser: Box<dyn OutputParser>,
) -> Result<Response, ApiError> {
    start_stream(
        state,
        StreamKind::Chat,
        prompt_ids,
        generation,
        stop_tokens,
        thinking_budget,
        media,
        parser,
    )
    .await
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
async fn start_stream(
    state: &AppState,
    kind: StreamKind,
    prompt_ids: Vec<u32>,
    generation: &ValidatedGeneration,
    stop_tokens: Vec<u32>,
    thinking_budget: Option<ThinkingBudget>,
    media: Vec<kestrel_engine::RequestMedia>,
    parser: Box<dyn OutputParser>,
) -> Result<Response, ApiError> {
    let prompt_tokens = validate_prompt(&prompt_ids, generation, state.max_context)?;
    let request = GenerateRequest {
        prompt: prompt_ids,
        max_new_tokens: generation.max_tokens,
        sampling: generation.sampling.clone(),
        stop_tokens,
        session_id: generation.session_id,
        thinking_budget,
        media,
    };
    let (token_tx, token_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = oneshot::channel();
    state
        .service
        .send(Job {
            request,
            token_tx: Some(token_tx),
            reply: reply_tx,
            enqueued_at: Instant::now(),
        })
        .map_err(|_| ApiError::internal("engine worker is unavailable"))?;
    let counter = state.counter.fetch_add(1, Ordering::Relaxed);
    let identity = StreamIdentity {
        id: match kind {
            StreamKind::Completion => completion_id(counter),
            StreamKind::Chat => chat_completion_id(counter),
        },
        created: unix_timestamp(),
        model: state.model_name.to_string(),
    };
    let stream_state = StreamState::new(
        kind,
        identity,
        parser,
        prompt_tokens,
        generation.include_usage,
        token_rx,
        reply_rx,
    );
    let body_stream = stream::unfold(stream_state, |mut state| async move {
        let frame = state.next_frame().await?;
        Some((Ok::<Bytes, std::io::Error>(Bytes::from(frame)), state))
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, SSE_CONTENT_TYPE)
        .header(header::CACHE_CONTROL, SSE_CACHE_CONTROL)
        .body(Body::from_stream(body_stream))
        .map_err(|error| ApiError::internal(format!("failed to build streaming response: {error}")))
}

struct StreamState {
    kind: StreamKind,
    identity: StreamIdentity,
    parser: Box<dyn OutputParser>,
    tool_calls_emitted: bool,
    prompt_tokens: usize,
    include_usage: bool,
    token_rx: mpsc::UnboundedReceiver<u32>,
    reply_rx: Option<oneshot::Receiver<JobResult>>,
    frames: VecDeque<String>,
    sent_role: bool,
    awaiting_usage: bool,
    finished: bool,
    stopped: bool,
}

impl StreamState {
    fn new(
        kind: StreamKind,
        identity: StreamIdentity,
        parser: Box<dyn OutputParser>,
        prompt_tokens: usize,
        include_usage: bool,
        token_rx: mpsc::UnboundedReceiver<u32>,
        reply_rx: oneshot::Receiver<JobResult>,
    ) -> Self {
        Self {
            kind,
            identity,
            parser,
            tool_calls_emitted: false,
            prompt_tokens,
            include_usage,
            token_rx,
            reply_rx: Some(reply_rx),
            frames: VecDeque::new(),
            sent_role: false,
            awaiting_usage: false,
            finished: false,
            stopped: false,
        }
    }

    async fn next_frame(&mut self) -> Option<String> {
        loop {
            if let Some(frame) = self.frames.pop_front() {
                return Some(frame);
            }
            if self.finished {
                return None;
            }
            if self.awaiting_usage {
                self.awaiting_usage = false;
                self.finish_pending_usage().await;
                continue;
            }
            if self.kind == StreamKind::Chat && !self.sent_role {
                self.sent_role = true;
                self.push_chat_role_frame();
                continue;
            }
            match self.token_rx.recv().await {
                Some(token) => self.handle_token(token),
                None => self.handle_completion().await,
            }
        }
    }

    fn handle_token(&mut self, token: u32) {
        if self.stopped || self.finished {
            return;
        }
        let output = match self.parser.push(&[token], false) {
            Ok(output) => output,
            Err(error) => {
                self.abort_with_error(protocol_error_message(error));
                return;
            }
        };
        let stopped = output.stopped;
        let has_tool_calls = output.has_tool_calls;
        self.emit_parser_output(output);
        if has_tool_calls && self.kind == StreamKind::Chat {
            self.tool_calls_emitted = true;
        }
        if stopped {
            self.stopped = true;
            let finish_reason = self.effective_finish_reason(FINISH_REASON_STOP);
            self.push_final_frame(finish_reason);
            if self.include_usage {
                self.awaiting_usage = true;
            } else {
                self.finish_stream();
            }
        }
    }

    fn emit_parser_output(&mut self, output: ParserOutput) {
        for event in output.events {
            match event {
                OutputEvent::Reasoning { text } => {
                    if text.is_empty() {
                        continue;
                    }
                    match self.kind {
                        StreamKind::Chat => self.push_reasoning_frame(&text),
                        StreamKind::Completion => self.push_content_frame(&text),
                    }
                }
                OutputEvent::Content { text } => {
                    if !text.is_empty() {
                        self.push_content_frame(&text);
                    }
                }
                OutputEvent::ToolCalls { calls } => {
                    if calls.is_empty() || self.kind != StreamKind::Chat {
                        continue;
                    }
                    self.tool_calls_emitted = true;
                    let deltas = calls.into_iter().map(stream_tool_call_delta).collect();
                    self.push_tool_calls_frame(deltas);
                }
            }
        }
    }

    fn effective_finish_reason(&self, finish_reason: &'static str) -> &'static str {
        if self.tool_calls_emitted && finish_reason == FINISH_REASON_STOP {
            FINISH_REASON_TOOL_CALLS
        } else {
            finish_reason
        }
    }

    async fn handle_completion(&mut self) {
        let Some(reply_rx) = self.reply_rx.take() else {
            self.abort_with_error("engine worker stopped before replying".to_string());
            return;
        };
        match reply_rx.await {
            Ok(Ok(output)) => self.finish_with_output(&output),
            Ok(Err(message)) => self.abort_with_error(message),
            Err(_) => self.abort_with_error("engine worker stopped before replying".to_string()),
        }
    }

    async fn finish_pending_usage(&mut self) {
        let Some(reply_rx) = self.reply_rx.take() else {
            self.abort_with_error("engine worker stopped before replying".to_string());
            return;
        };
        match reply_rx.await {
            Ok(Ok(output)) => self.finish_with_usage_tokens(output.tokens.len()),
            Ok(Err(message)) => self.abort_with_error(message),
            Err(_) => self.abort_with_error("engine worker stopped before replying".to_string()),
        }
    }

    fn finish_with_output(&mut self, output: &kestrel_engine::GenerateOutput) {
        let final_output = match self.parser.push(&[], true) {
            Ok(final_output) => final_output,
            Err(error) => {
                self.abort_with_error(protocol_error_message(error));
                return;
            }
        };
        let stopped = self.stopped || final_output.stopped;
        let has_tool_calls = final_output.has_tool_calls;
        self.emit_parser_output(final_output);
        if has_tool_calls && self.kind == StreamKind::Chat {
            self.tool_calls_emitted = true;
        }
        if stopped {
            self.stopped = true;
        }
        let finish_reason = if stopped {
            FINISH_REASON_STOP
        } else {
            map_finish_reason(output.finish_reason)
        };
        let finish_reason = self.effective_finish_reason(finish_reason);
        self.push_final_frame(finish_reason);
        self.finish_with_usage_tokens(output.tokens.len());
    }

    fn finish_with_usage_tokens(&mut self, completion_tokens: usize) {
        if self.include_usage
            && let Err(error) = self.push_usage_frame(completion_tokens)
        {
            self.abort_with_error(error.message);
            return;
        }
        self.finish_stream();
    }

    fn abort_with_error(&mut self, message: String) {
        self.push_error_frame(&message);
        self.finish_stream();
    }

    fn finish_stream(&mut self) {
        self.frames.push_back(SSE_DONE_FRAME.to_string());
        self.finished = true;
    }

    fn push_chat_role_frame(&mut self) {
        let chunk = ChatStreamChunk {
            id: &self.identity.id,
            object: OBJECT_CHAT_COMPLETION_CHUNK,
            created: self.identity.created,
            model: &self.identity.model,
            choices: vec![ChatStreamChoice {
                index: 0,
                delta: ChatDelta {
                    role: Some(ROLE_ASSISTANT),
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };
        self.frames.push_back(encode_sse_frame(&chunk));
    }

    fn push_content_frame(&mut self, delta: &str) {
        let frame = match self.kind {
            StreamKind::Completion => {
                let chunk = CompletionStreamChunk {
                    id: &self.identity.id,
                    object: OBJECT_TEXT_COMPLETION,
                    created: self.identity.created,
                    model: &self.identity.model,
                    choices: vec![CompletionStreamChoice {
                        text: delta,
                        index: 0,
                        logprobs: None,
                        finish_reason: None,
                    }],
                    usage: None,
                };
                encode_sse_frame(&chunk)
            }
            StreamKind::Chat => {
                let chunk = ChatStreamChunk {
                    id: &self.identity.id,
                    object: OBJECT_CHAT_COMPLETION_CHUNK,
                    created: self.identity.created,
                    model: &self.identity.model,
                    choices: vec![ChatStreamChoice {
                        index: 0,
                        delta: ChatDelta {
                            role: None,
                            content: Some(delta),
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                encode_sse_frame(&chunk)
            }
        };
        self.frames.push_back(frame);
    }

    fn push_final_frame(&mut self, finish_reason: &'static str) {
        let frame = match self.kind {
            StreamKind::Completion => {
                let chunk = CompletionStreamChunk {
                    id: &self.identity.id,
                    object: OBJECT_TEXT_COMPLETION,
                    created: self.identity.created,
                    model: &self.identity.model,
                    choices: vec![CompletionStreamChoice {
                        text: "",
                        index: 0,
                        logprobs: None,
                        finish_reason: Some(finish_reason),
                    }],
                    usage: None,
                };
                encode_sse_frame(&chunk)
            }
            StreamKind::Chat => {
                let chunk = ChatStreamChunk {
                    id: &self.identity.id,
                    object: OBJECT_CHAT_COMPLETION_CHUNK,
                    created: self.identity.created,
                    model: &self.identity.model,
                    choices: vec![ChatStreamChoice {
                        index: 0,
                        delta: ChatDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: Some(finish_reason),
                    }],
                    usage: None,
                };
                encode_sse_frame(&chunk)
            }
        };
        self.frames.push_back(frame);
    }

    fn push_reasoning_frame(&mut self, delta: &str) {
        let chunk = ChatStreamChunk {
            id: &self.identity.id,
            object: OBJECT_CHAT_COMPLETION_CHUNK,
            created: self.identity.created,
            model: &self.identity.model,
            choices: vec![ChatStreamChoice {
                index: 0,
                delta: ChatDelta {
                    role: None,
                    content: None,
                    reasoning_content: Some(delta),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };
        self.frames.push_back(encode_sse_frame(&chunk));
    }

    fn push_tool_calls_frame(&mut self, tool_calls: Vec<StreamToolCallDelta>) {
        let chunk = ChatStreamChunk {
            id: &self.identity.id,
            object: OBJECT_CHAT_COMPLETION_CHUNK,
            created: self.identity.created,
            model: &self.identity.model,
            choices: vec![ChatStreamChoice {
                index: 0,
                delta: ChatDelta {
                    role: None,
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(tool_calls),
                },
                finish_reason: None,
            }],
            usage: None,
        };
        self.frames.push_back(encode_sse_frame(&chunk));
    }

    fn push_usage_frame(&mut self, completion_tokens: usize) -> Result<(), ApiError> {
        let usage = build_usage(self.prompt_tokens, completion_tokens)?;
        let frame = match self.kind {
            StreamKind::Completion => {
                let chunk = CompletionStreamChunk {
                    id: &self.identity.id,
                    object: OBJECT_TEXT_COMPLETION,
                    created: self.identity.created,
                    model: &self.identity.model,
                    choices: Vec::new(),
                    usage: Some(&usage),
                };
                encode_sse_frame(&chunk)
            }
            StreamKind::Chat => {
                let chunk = ChatStreamChunk {
                    id: &self.identity.id,
                    object: OBJECT_CHAT_COMPLETION_CHUNK,
                    created: self.identity.created,
                    model: &self.identity.model,
                    choices: Vec::new(),
                    usage: Some(&usage),
                };
                encode_sse_frame(&chunk)
            }
        };
        self.frames.push_back(frame);
        Ok(())
    }

    fn push_error_frame(&mut self, message: &str) {
        let body = StreamErrorBody {
            error: StreamErrorDetail {
                message,
                error_type: ERROR_TYPE_SERVER,
                code: None,
            },
        };
        self.frames.push_back(encode_sse_frame(&body));
    }
}

fn stream_tool_call_delta(delta: ToolCallDelta) -> StreamToolCallDelta {
    StreamToolCallDelta {
        index: usize::try_from(delta.index).unwrap_or(usize::MAX),
        id: delta.id,
        kind: TOOL_CALL_KIND_FUNCTION,
        function: ToolCallFunctionDelta {
            name: delta.name,
            arguments: delta.arguments,
        },
    }
}

fn protocol_error_message(error: ProtocolError) -> String {
    error.message
}

fn encode_sse_frame<T: Serialize>(value: &T) -> String {
    match serde_json::to_string(value) {
        Ok(json) => format!("data: {json}\n\n"),
        Err(error) => {
            tracing::error!(%error, "failed to encode SSE frame");
            SSE_ENCODING_ERROR_FRAME.to_string()
        }
    }
}

#[cfg(test)]
mod protocol_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod usage_tests;
