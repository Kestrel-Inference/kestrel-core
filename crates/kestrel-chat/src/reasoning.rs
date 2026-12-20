// SPDX-License-Identifier: Apache-2.0

//! Split `<think>...</think>` reasoning from assistant content.
//!
//! The non-streaming and streaming paths share one confirmed-prefix splitter
//! so unary responses and SSE content deltas agree. Partial closing tags are
//! held back in streaming until resolved.

const OPEN_TAG: &str = "<think>";
const CLOSE_TAG: &str = "</think>";
const OPEN_TAG_PREFIX: &str = "<think>";
const CLOSE_BYTES: &[u8] = b"</think>";

/// Splits complete generated text into optional `reasoning_content` and
/// visible `content`. `open_thinking` reflects whether the rendered prompt
/// already opened a thinking block.
pub fn split_reasoning(text: &str, open_thinking: bool) -> (Option<String>, String) {
    let mut stream = ReasoningStream::new(true, open_thinking);
    let (reasoning, content) = stream.update(text, true);
    (
        reasoning.filter(|value| !value.is_empty()),
        content.unwrap_or_default(),
    )
}

pub struct ReasoningStream {
    enabled: bool,
    open_thinking: bool,
    emitted_reasoning: String,
    emitted_content: String,
}

impl ReasoningStream {
    pub fn new(enabled: bool, open_thinking: bool) -> Self {
        Self {
            enabled,
            open_thinking,
            emitted_reasoning: String::new(),
            emitted_content: String::new(),
        }
    }

    /// Processes cumulative decoded text (or a full final string when
    /// `final_flush` is true) and returns `(reasoning_delta, content_delta)`.
    pub fn update(&mut self, raw: &str, final_flush: bool) -> (Option<String>, Option<String>) {
        if self.enabled {
            let (reasoning, content) = confirmed_segments(raw, self.open_thinking, final_flush);
            let reasoning_delta = append_delta(&mut self.emitted_reasoning, reasoning);
            let content_delta = append_delta(&mut self.emitted_content, content);
            (reasoning_delta, content_delta)
        } else {
            let content_delta = append_delta(&mut self.emitted_content, raw);
            let reasoning_delta = None;
            (reasoning_delta, content_delta)
        }
    }
}

fn confirmed_segments(raw: &str, open_thinking: bool, final_flush: bool) -> (&str, &str) {
    if open_thinking {
        return split_open_prefix(raw, 0, false, final_flush);
    }
    if let Some(rest) = raw.strip_prefix(OPEN_TAG) {
        let reasoning_start = raw.len() - rest.len();
        return split_open_prefix(raw, reasoning_start, true, final_flush);
    }
    if !final_flush && !raw.is_empty() && OPEN_TAG_PREFIX.starts_with(raw) {
        return ("", "");
    }
    ("", raw)
}

fn split_open_prefix(
    raw: &str,
    reasoning_start: usize,
    trim_reasoning_start: bool,
    final_flush: bool,
) -> (&str, &str) {
    let mut start = reasoning_start;
    if trim_reasoning_start {
        start = skip_leading_newlines(raw, start);
    }
    let search = &raw[start..];
    if let Some(close_pos) = search.find(CLOSE_TAG) {
        let reason_end = start + close_pos;
        let after_close = reason_end + CLOSE_TAG.len();
        let content_start = skip_leading_newlines(raw, after_close);
        return (&raw[start..reason_end], &raw[content_start..]);
    }
    if final_flush {
        return (&raw[start..], "");
    }
    let hold = partial_tag_suffix_len(search);
    let end = raw.len().saturating_sub(hold).max(start);
    (&raw[start..end], "")
}

fn partial_tag_suffix_len(search: &str) -> usize {
    let bytes = search.as_bytes();
    let max = CLOSE_BYTES.len().saturating_sub(1).min(bytes.len());
    for length in (1..=max).rev() {
        if bytes[bytes.len() - length..] == CLOSE_BYTES[..length] {
            return length;
        }
    }
    0
}

fn skip_leading_newlines(raw: &str, mut index: usize) -> usize {
    let bytes = raw.as_bytes();
    while index < bytes.len() && matches!(bytes[index], b'\n' | b'\r') {
        index += 1;
    }
    index
}

fn append_delta(emitted: &mut String, desired: &str) -> Option<String> {
    if desired == emitted.as_str() {
        return None;
    }
    if let Some(rest) = desired.strip_prefix(emitted.as_str()) {
        let delta = rest.to_string();
        emitted.push_str(rest);
        return (!delta.is_empty()).then_some(delta);
    }
    let common = common_prefix_len(emitted, desired);
    let delta = desired[common..].to_string();
    emitted.truncate(common);
    emitted.push_str(&desired[common..]);
    (!delta.is_empty()).then_some(delta)
}

pub fn common_prefix_len(left: &str, right: &str) -> usize {
    left.chars()
        .zip(right.chars())
        .take_while(|(left_char, right_char)| left_char == right_char)
        .map(|(left_char, _)| left_char.len_utf8())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::{ReasoningStream, split_reasoning};

    #[test]
    fn splits_leading_think_block_and_strips_separator_newlines() {
        let (reasoning, content) = split_reasoning("<think>\nplan\n</think>\n\nanswer", false);
        assert_eq!(reasoning.as_deref(), Some("plan\n"));
        assert_eq!(content, "answer");
    }

    #[test]
    fn splits_open_thinking_output_without_open_tag() {
        let (reasoning, content) = split_reasoning("plan</think>\n\nanswer", true);
        assert_eq!(reasoning.as_deref(), Some("plan"));
        assert_eq!(content, "answer");
    }

    #[test]
    fn plain_answer_has_no_reasoning() {
        let (reasoning, content) = split_reasoning("hello", false);
        assert!(reasoning.is_none());
        assert_eq!(content, "hello");
    }

    #[test]
    fn unfinished_think_block_is_reasoning_only() {
        let (reasoning, content) = split_reasoning("still thinking", true);
        assert_eq!(reasoning.as_deref(), Some("still thinking"));
        assert!(content.is_empty());
    }

    #[test]
    fn streaming_open_thinking_holds_partial_close_tag_then_switches_to_content() {
        let mut stream = ReasoningStream::new(true, true);
        let first = stream.update("<pl", false);
        assert_eq!(first.0.as_deref(), Some("<pl"));
        assert!(first.1.is_none());
        let second = stream.update("<plan</th", false);
        assert_eq!(second.0.as_deref(), Some("an"));
        assert!(second.1.is_none());
        let third = stream.update("<plan</think>\n\nans", false);
        assert!(third.0.is_none());
        assert_eq!(third.1.as_deref(), Some("ans"));
        let fourth = stream.update("<plan</think>\n\nanswer", true);
        assert!(fourth.0.is_none());
        assert_eq!(fourth.1.as_deref(), Some("wer"));
    }

    #[test]
    fn streaming_deltas_agree_with_unary_split() {
        let chunks = ["plan", "</think>\n\nans", "wer"];
        let mut cumulative = String::new();
        let mut stream = ReasoningStream::new(true, true);
        let mut reasoning = String::new();
        let mut content = String::new();
        for (index, chunk) in chunks.iter().enumerate() {
            cumulative.push_str(chunk);
            let final_flush = index + 1 == chunks.len();
            let (reasoning_delta, content_delta) = stream.update(&cumulative, final_flush);
            if let Some(delta) = reasoning_delta {
                reasoning.push_str(&delta);
            }
            if let Some(delta) = content_delta {
                content.push_str(&delta);
            }
        }
        let (unary_reasoning, unary_content) = split_reasoning(&cumulative, true);
        assert_eq!(unary_reasoning.as_deref(), Some(reasoning.as_str()));
        assert_eq!(unary_content, content);
    }

    #[test]
    fn streaming_closed_mode_detects_emitted_open_tag_and_holds_prefix() {
        let mut stream = ReasoningStream::new(true, false);
        let first = stream.update("<thi", false);
        assert!(first.0.is_none());
        assert!(first.1.is_none());
        let second = stream.update("<think>plan", false);
        assert_eq!(second.0.as_deref(), Some("plan"));
        assert!(second.1.is_none());
        let third = stream.update("<think>plan</think>\n\nanswer", true);
        assert!(third.0.is_none());
        assert_eq!(third.1.as_deref(), Some("answer"));
    }

    #[test]
    fn disabled_stream_passes_raw_text_as_content() {
        let mut stream = ReasoningStream::new(false, false);
        let (reasoning, content) = stream.update("<think>x</think>y", true);
        assert!(reasoning.is_none());
        assert_eq!(content.as_deref(), Some("<think>x</think>y"));
    }
}
