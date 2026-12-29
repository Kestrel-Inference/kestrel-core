// SPDX-License-Identifier: Apache-2.0

use std::time::Instant;

use kestrel_chat::output_decoder::{AggregatedOutput, aggregate_events};
use kestrel_engine::{GenerateRequest, RequestMedia, ThinkingBudget};
use kestrel_model_protocol::{OutputParser, OutputParserOptions, ParserMode};
use tokio::sync::{mpsc, oneshot};

use super::{AppState, protocol_error};
use crate::metrics::PreparingRequestGuard;
use crate::openai::{
    ApiError, FINISH_REASON_STOP, Usage, ValidatedGeneration, build_usage, map_finish_reason,
    validate_prompt,
};
use crate::worker::{Job, JobResult};

pub(crate) struct PreparedGeneration {
    request: GenerateRequest,
    parser: Box<dyn OutputParser>,
    pub(crate) mode: ParserMode,
    pub(crate) include_usage: bool,
    pub(crate) prompt_tokens: usize,
    /// Held until the job is handed to the worker, so the worker's coalesce
    /// window only waits for a companion that is genuinely still preparing.
    preparing: Option<PreparingRequestGuard>,
}

pub(super) struct ParsedGeneration {
    pub(super) aggregated: AggregatedOutput,
    pub(super) finish_reason: &'static str,
    pub(super) usage: Usage,
}

impl PreparedGeneration {
    pub(super) fn new(
        state: &AppState,
        prompt: Vec<u32>,
        generation: ValidatedGeneration,
        options: OutputParserOptions,
        thinking_budget: Option<ThinkingBudget>,
        media: Vec<RequestMedia>,
    ) -> Result<Self, ApiError> {
        let parser = state
            .protocol
            .create_output_parser(&options)
            .map_err(protocol_error)?;
        let (prompt_tokens, max_new_tokens) =
            validate_prompt(&prompt, &generation, state.max_context)?;
        let request = GenerateRequest {
            prompt,
            max_new_tokens,
            sampling: generation.sampling,
            stop_tokens: options.stop_token_ids,
            session_id: generation.session_id,
            thinking_budget,
            media,
        };
        Ok(Self {
            request,
            parser,
            mode: options.mode,
            include_usage: generation.include_usage,
            prompt_tokens,
            preparing: None,
        })
    }

    /// Attaches the handler's "request is preparing" marker so the worker can
    /// tell this request apart from one that has not arrived yet.
    pub(crate) fn with_preparing(mut self, guard: PreparingRequestGuard) -> Self {
        self.preparing = Some(guard);
        self
    }

    pub(crate) fn enqueue(
        self,
        state: &AppState,
        token_tx: Option<mpsc::UnboundedSender<u32>>,
    ) -> Result<PendingGeneration, ApiError> {
        let Self {
            request,
            parser,
            preparing,
            ..
        } = self;
        let (reply, receiver) = oneshot::channel();
        // Drop the "preparing" marker before the job becomes visible to the
        // worker, so the worker's coalesce window only counts *other* requests
        // that have not reached the queue yet.
        drop(preparing);
        state
            .service
            .send(Job {
                request,
                token_tx,
                reply,
                enqueued_at: Instant::now(),
            })
            .map_err(|_| ApiError::internal("engine worker is unavailable"))?;
        Ok(PendingGeneration {
            parser,
            reply: receiver,
        })
    }

    pub(super) async fn generate(self, state: &AppState) -> Result<ParsedGeneration, ApiError> {
        let prompt_tokens = self.prompt_tokens;
        let PendingGeneration { mut parser, reply } = self.enqueue(state, None)?;
        let output = reply
            .await
            .map_err(|_| ApiError::internal("engine worker stopped before replying"))?
            .map_err(ApiError::bad_request)?;
        let completion_tokens = output.tokens.len();
        let parser_output = parser.push(&output.tokens, true).map_err(protocol_error)?;
        let aggregated = aggregate_events(&parser_output.events);
        let finish_reason = if parser_output.stopped {
            FINISH_REASON_STOP
        } else {
            map_finish_reason(output.finish_reason)
        };
        let usage = build_usage(
            prompt_tokens,
            completion_tokens,
            output.cached_prompt_tokens,
        )?;
        Ok(ParsedGeneration {
            aggregated,
            finish_reason,
            usage,
        })
    }
}

pub(crate) struct PendingGeneration {
    pub(crate) parser: Box<dyn OutputParser>,
    pub(crate) reply: oneshot::Receiver<JobResult>,
}
