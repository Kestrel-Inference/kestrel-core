// SPDX-License-Identifier: Apache-2.0

//! Generic incremental output decoding and chat output parsing.
//!
//! `OutputDecoder` mirrors the host streaming decoder: it decodes cumulative
//! generated tokens (keeping protocol tokens visible), skips stop token ids,
//! truncates at the earliest user stop string, and only confirms a safe UTF-8
//! prefix that cannot still grow into a stop string. `ChatOutputParser` layers
//! reasoning splitting and implements the shared `OutputParser` contract for
//! generic chat/completion responses.

use std::sync::Arc;

use kestrel_model_protocol::{
    OutputEvent, OutputParser, ParserMode, ParserOutput, ProtocolError, ToolCallDelta,
};

use crate::error::ChatError;
use crate::reasoning::{ReasoningStream, common_prefix_len};
use crate::tokenizer::TokenizerWrapper;

/// Incremental decoder for generated token streams.
pub struct OutputDecoder {
    tokenizer: Arc<TokenizerWrapper>,
    stop_tokens: Vec<u32>,
    stop_strings: Vec<String>,
    max_stop_bytes: usize,
    tokens: Vec<u32>,
    decoded: String,
    emitted: String,
    stopped: bool,
}

impl OutputDecoder {
    pub fn new(
        tokenizer: Arc<TokenizerWrapper>,
        stop_tokens: Vec<u32>,
        stop_strings: Vec<String>,
    ) -> Self {
        let max_stop_bytes = stop_strings.iter().map(String::len).max().unwrap_or(0);
        Self {
            tokenizer,
            stop_tokens,
            stop_strings,
            max_stop_bytes,
            tokens: Vec::new(),
            decoded: String::new(),
            emitted: String::new(),
            stopped: false,
        }
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }

    pub fn confirmed(&self) -> &str {
        &self.emitted
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Processes one generated token and returns the confirmed delta text.
    pub fn push_token(&mut self, token: u32) -> Result<Option<String>, ChatError> {
        if self.stopped || self.stop_tokens.contains(&token) {
            return Ok(None);
        }
        self.tokens.push(token);
        // Preserve protocol tokens even when tokenizers mark them special;
        // stop tokens were filtered before reaching this point.
        self.decoded = self.tokenizer.decode(&self.tokens, false)?;
        self.take_delta(false)
    }

    /// Processes tokens sequentially and optionally flushes the final text.
    ///
    /// Returns the delta relative to the previously confirmed text; when
    /// multiple tokens are pushed this is the net change from before the call.
    pub fn push_tokens(
        &mut self,
        tokens: &[u32],
        final_flush: bool,
    ) -> Result<Option<String>, ChatError> {
        let before = self.emitted.clone();
        for &token in tokens {
            if self.stopped {
                break;
            }
            if self.stop_tokens.contains(&token) {
                continue;
            }
            self.tokens.push(token);
            self.decoded = self.tokenizer.decode(&self.tokens, false)?;
            self.take_delta(false)?;
        }
        if final_flush && !self.stopped {
            self.take_delta(true)?;
        }
        let delta = delta_from_emitted(&before, &self.emitted);
        Ok((!delta.is_empty()).then_some(delta))
    }

    /// Flushes remaining held-back text after generation completes.
    pub fn finish(&mut self) -> Result<Option<String>, ChatError> {
        self.take_delta(true)
    }

    fn take_delta(&mut self, final_flush: bool) -> Result<Option<String>, ChatError> {
        if self.stopped {
            return Ok(None);
        }
        let desired_len = match earliest_stop_index(&self.decoded, &self.stop_strings) {
            Some(index) => {
                self.stopped = true;
                index
            }
            None if final_flush => self.decoded.len(),
            None => safe_prefix_boundary(&self.decoded, self.max_stop_bytes),
        };
        let desired = &self.decoded[..desired_len];
        let delta = delta_from_emitted(&self.emitted, desired);
        self.emitted = desired.to_string();
        Ok((!delta.is_empty()).then_some(delta))
    }
}

/// Generic output parser for chat/completion responses with no tool-call
/// protocol beyond plain text and reasoning splitting.
pub struct ChatOutputParser {
    decoder: OutputDecoder,
    reasoning: Option<ReasoningStream>,
    mode: ParserMode,
    open_thinking: bool,
    stopped: bool,
    finished: bool,
}

impl ChatOutputParser {
    pub fn new(
        tokenizer: Arc<TokenizerWrapper>,
        mode: ParserMode,
        open_thinking: bool,
        stop_token_ids: Vec<u32>,
        stop_strings: Vec<String>,
    ) -> Self {
        let reasoning =
            (mode == ParserMode::Chat).then(|| ReasoningStream::new(true, open_thinking));
        Self {
            decoder: OutputDecoder::new(tokenizer, stop_token_ids, stop_strings),
            reasoning,
            mode,
            open_thinking,
            stopped: false,
            finished: false,
        }
    }

    pub fn mode(&self) -> ParserMode {
        self.mode
    }

    pub fn open_thinking(&self) -> bool {
        self.open_thinking
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }

    pub fn decoder(&self) -> &OutputDecoder {
        &self.decoder
    }

    fn emit_update(
        &mut self,
        events: &mut Vec<OutputEvent>,
        delta: Option<String>,
        final_flush: bool,
    ) {
        let content_delta = if let Some(reasoning) = self.reasoning.as_mut() {
            let (reasoning_delta, content_delta) =
                reasoning.update(self.decoder.confirmed(), final_flush);
            if let Some(text) = reasoning_delta
                && !text.is_empty()
            {
                events.push(OutputEvent::Reasoning { text });
            }
            content_delta
        } else {
            delta
        };
        if let Some(text) = content_delta
            && !text.is_empty()
        {
            events.push(OutputEvent::Content { text });
        }
    }
}

impl OutputParser for ChatOutputParser {
    fn push(&mut self, tokens: &[u32], final_flush: bool) -> Result<ParserOutput, ProtocolError> {
        let mut events = Vec::new();
        if !self.stopped && !self.finished {
            for &token in tokens {
                let delta = self
                    .decoder
                    .push_token(token)
                    .map_err(ProtocolError::from)?;
                let flush = self.decoder.stopped();
                self.emit_update(&mut events, delta, flush);
                if self.decoder.stopped() {
                    self.stopped = true;
                    self.finished = true;
                    break;
                }
            }
            if final_flush && !self.stopped && !self.finished {
                let delta = self.decoder.finish().map_err(ProtocolError::from)?;
                self.emit_update(&mut events, delta, true);
                self.finished = true;
            }
        }
        Ok(ParserOutput {
            events,
            stopped: self.stopped,
            has_tool_calls: false,
        })
    }
}

/// Aggregated unary response components derived from ordered output events.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AggregatedOutput {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolCallDelta>,
}

impl AggregatedOutput {
    pub fn has_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty()
    }
}

/// Aggregates reasoning/content text and ordered tool-call deltas.
pub fn aggregate_events(events: &[OutputEvent]) -> AggregatedOutput {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ToolCallDelta> = Vec::new();
    for event in events {
        match event {
            OutputEvent::Reasoning { text } => reasoning.push_str(text),
            OutputEvent::Content { text } => content.push_str(text),
            OutputEvent::ToolCalls { calls } => {
                for delta in calls {
                    merge_tool_call_delta(&mut tool_calls, delta);
                }
            }
        }
    }
    AggregatedOutput {
        reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
        content,
        tool_calls,
    }
}

/// Appends one parser tool-call delta to the aggregated calls. Deltas sharing
/// an index merge (opening id/name plus argument fragments); a new index
/// starts a new call in first-seen order.
fn merge_tool_call_delta(calls: &mut Vec<ToolCallDelta>, delta: &ToolCallDelta) {
    if let Some(existing) = calls.iter_mut().find(|item| item.index == delta.index) {
        if existing.id.is_empty() && !delta.id.is_empty() {
            existing.id.clone_from(&delta.id);
        }
        if existing.name.is_empty() && !delta.name.is_empty() {
            existing.name.clone_from(&delta.name);
        }
        existing.arguments.push_str(&delta.arguments);
        return;
    }
    calls.push(delta.clone());
}

/// Earliest byte index of any stop string in `text`.
pub fn earliest_stop_index(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
}

/// Truncates at the earliest matching stop string, reporting whether it hit.
pub fn truncate_at_first_stop(text: String, stops: &[String]) -> (String, bool) {
    match earliest_stop_index(&text, stops) {
        Some(index) => {
            let mut truncated = text;
            truncated.truncate(index);
            (truncated, true)
        }
        None => (text, false),
    }
}

/// Removes trailing stop token ids from a token sequence.
pub fn strip_trailing_stop_tokens<'a>(tokens: &'a [u32], stop_tokens: &[u32]) -> &'a [u32] {
    let mut end = tokens.len();
    while end > 0 && stop_tokens.contains(&tokens[end - 1]) {
        end -= 1;
    }
    &tokens[..end]
}

/// Computes the safe confirmed prefix boundary, holding back up to
/// `max_stop_bytes - 1` bytes while staying on a UTF-8 char boundary.
pub fn safe_prefix_boundary(text: &str, max_stop_bytes: usize) -> usize {
    let hold = max_stop_bytes.saturating_sub(1);
    let mut boundary = text.len().saturating_sub(hold);
    while boundary > 0 && !text.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

/// Returns the delta that turns `emitted` into `desired`, using the shared
/// prefix when text was revised.
pub fn delta_from_emitted(emitted: &str, desired: &str) -> String {
    if let Some(remainder) = desired.strip_prefix(emitted) {
        remainder.to_string()
    } else {
        desired[common_prefix_len(emitted, desired)..].to_string()
    }
}

#[cfg(test)]
mod tests;
