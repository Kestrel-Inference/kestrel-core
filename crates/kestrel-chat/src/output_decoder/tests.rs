// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use kestrel_model_protocol::{OutputEvent, OutputParser, ParserMode, ToolCallDelta};
use serde_json::json;

use super::{
    ChatOutputParser, OutputDecoder, aggregate_events, delta_from_emitted, earliest_stop_index,
    safe_prefix_boundary, strip_trailing_stop_tokens, truncate_at_first_stop,
};
use crate::reasoning::common_prefix_len;
use crate::tokenizer::TokenizerWrapper;
use crate::tokenizer::test_fixture::{
    ANSWER_ID, DOUBLE_NEWLINE_ID, EOS_TOKEN_ID, HELLO_ID, PLAN_ID, THINK_CLOSE_ID, THINK_OPEN_ID,
    TestModelDir, WORLD_ID,
};

fn tokenizer_for(directory: &TestModelDir) -> Arc<TokenizerWrapper> {
    Arc::new(TokenizerWrapper::load(directory.path()).expect("load test tokenizer"))
}

fn plain_decoder(
    stop_strings: Vec<String>,
) -> (OutputDecoder, Arc<TokenizerWrapper>, TestModelDir) {
    let directory = TestModelDir::with_tokenizer();
    let tokenizer = tokenizer_for(&directory);
    let decoder = OutputDecoder::new(Arc::clone(&tokenizer), vec![EOS_TOKEN_ID], stop_strings);
    (decoder, tokenizer, directory)
}

#[test]
fn decoder_streams_incremental_text_and_skips_stop_tokens() {
    let (mut decoder, _tokenizer, _dir) = plain_decoder(Vec::new());
    assert_eq!(
        decoder.push_token(HELLO_ID).expect("first token"),
        Some("hello".to_string())
    );
    assert_eq!(decoder.push_token(EOS_TOKEN_ID).expect("stop token"), None);
    assert_eq!(
        decoder.push_token(WORLD_ID).expect("second token"),
        Some(" world".to_string())
    );
    assert_eq!(decoder.finish().expect("finish decoder"), None);
    assert_eq!(decoder.confirmed(), "hello world");
    assert!(!decoder.stopped());
    assert_eq!(decoder.tokens(), &[HELLO_ID, WORLD_ID]);
}

#[test]
fn decoder_preserves_protocol_special_tokens() {
    let directory = TestModelDir::with_tokenizer();
    let tokenizer = tokenizer_for(&directory);
    let mut decoder = OutputDecoder::new(tokenizer, vec![EOS_TOKEN_ID], Vec::new());
    let rendered = decoder
        .push_tokens(
            &[crate::tokenizer::test_fixture::IM_START_ID, HELLO_ID],
            true,
        )
        .expect("push with special token")
        .expect("delta");
    assert!(rendered.contains("<|im_start|>"));
    assert!(rendered.contains("hello"));
}

#[test]
fn decoder_push_tokens_accumulates_and_flushes() {
    let (mut decoder, _tokenizer, _dir) = plain_decoder(Vec::new());
    assert_eq!(
        decoder
            .push_tokens(&[HELLO_ID, WORLD_ID], false)
            .expect("push tokens"),
        Some("hello world".to_string())
    );
    assert_eq!(decoder.push_tokens(&[], true).expect("flush"), None);
    assert_eq!(decoder.confirmed(), "hello world");
    assert!(!decoder.stopped());
    assert_eq!(
        decoder
            .push_tokens(&[HELLO_ID], true)
            .expect("push after flush"),
        Some(" hello".to_string())
    );
    assert_eq!(decoder.confirmed(), "hello world hello");
}

#[test]
fn decoder_truncates_user_stop_string_across_tokens() {
    let (mut decoder, _tokenizer, _dir) = plain_decoder(vec!["lo w".to_string()]);
    assert_eq!(
        decoder.push_token(HELLO_ID).expect("first token"),
        Some("he".to_string())
    );
    assert_eq!(
        decoder.push_token(WORLD_ID).expect("second token"),
        Some("l".to_string())
    );
    assert!(decoder.stopped());
    assert_eq!(decoder.confirmed(), "hel");
    assert_eq!(decoder.push_token(WORLD_ID).expect("after stop"), None);
    assert_eq!(decoder.finish().expect("finish after stop"), None);
}

#[test]
fn decoder_final_flush_releases_held_text() {
    let (mut decoder, _tokenizer, _dir) = plain_decoder(vec![" world".to_string()]);
    assert_eq!(decoder.push_token(HELLO_ID).expect("first token"), None);
    assert!(!decoder.stopped());
    assert_eq!(
        decoder.finish().expect("final flush"),
        Some("hello".to_string())
    );
    assert!(!decoder.stopped());
    assert_eq!(decoder.confirmed(), "hello");
}

#[test]
fn decoder_holds_utf8_boundaries_across_multibyte_tokens() {
    let directory = TestModelDir::empty();
    directory.write_raw(
        "tokenizer.json",
        r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": {"type": "Fuse"},
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<unk>": 0,
      "<|im_start|>": 1,
      "<|im_end|>": 2,
      "<|endoftext|>": 3,
      "hello": 4,
      "é": 5,
      "😀": 6
    },
    "unk_token": "<unk>"
  }
}"#,
    );
    let tokenizer = tokenizer_for(&directory);
    let mut decoder = OutputDecoder::new(tokenizer, Vec::new(), vec!["éx".to_string()]);
    assert_eq!(decoder.push_token(5).expect("first multibyte"), None);
    assert_eq!(
        decoder.push_token(6).expect("second multibyte"),
        Some("é".to_string())
    );
    assert_eq!(
        decoder.finish().expect("flush unicode"),
        Some("😀".to_string())
    );
    assert_eq!(decoder.confirmed(), "é😀");
}

#[test]
fn delta_helpers_preserve_valid_utf8_and_common_prefix() {
    assert_eq!(delta_from_emitted("hello", "hello world"), " world");
    assert_eq!(delta_from_emitted("ab", "acd"), "cd");
    assert_eq!(common_prefix_len("héllo", "héx"), "hé".len());
    assert_eq!(delta_from_emitted("héllo", "héx"), "x");
    assert_eq!(safe_prefix_boundary("hello", 4), 2);
    assert_eq!(safe_prefix_boundary("hello", 0), 5);
    let boundary = safe_prefix_boundary("aé", 2);
    assert!("aé".is_char_boundary(boundary));
    let boundary = safe_prefix_boundary("é😀", 3);
    assert!("é😀".is_char_boundary(boundary));
    assert_eq!(safe_prefix_boundary("é😀", 3), 2);
}

#[test]
fn stop_and_truncation_helpers_use_earliest_match_and_utf8_safety() {
    let stops = vec!["later".to_string(), "lo w".to_string()];
    let (text, truncated) = truncate_at_first_stop("hello world later".to_string(), &stops);
    assert!(truncated);
    assert_eq!(text, "hel");

    let (text, truncated) =
        truncate_at_first_stop("hello world".to_string(), &["absent".to_string()]);
    assert!(!truncated);
    assert_eq!(text, "hello world");

    let (text, truncated) = truncate_at_first_stop("hello".to_string(), &[]);
    assert!(!truncated);
    assert_eq!(text, "hello");

    let text = "héllo😀wörld";
    let stop = "😀".to_string();
    assert_eq!(
        earliest_stop_index(text, std::slice::from_ref(&stop)),
        Some("héllo".len())
    );
    assert_eq!(earliest_stop_index(text, &["absent".to_string()]), None);
    let (truncated, matched) = truncate_at_first_stop(text.to_string(), &[stop]);
    assert!(matched);
    assert_eq!(truncated, "héllo");
    assert!(text.is_char_boundary("héllo".len()));

    assert_eq!(strip_trailing_stop_tokens(&[4, 5, 2], &[2]), &[4, 5]);
    assert_eq!(strip_trailing_stop_tokens(&[4, 2, 2], &[2, 3]), &[4]);
    assert_eq!(strip_trailing_stop_tokens(&[2, 2], &[2]), &[] as &[u32]);
    assert_eq!(strip_trailing_stop_tokens(&[4, 5], &[2]), &[4, 5]);
    assert_eq!(strip_trailing_stop_tokens(&[], &[2]), &[] as &[u32]);
}

#[test]
fn completion_parser_emits_content_deltas_and_stops_on_stop_string() {
    let directory = TestModelDir::with_tokenizer();
    let tokenizer = tokenizer_for(&directory);
    let mut parser = ChatOutputParser::new(
        tokenizer,
        ParserMode::Completion,
        false,
        vec![EOS_TOKEN_ID],
        vec!["lo w".to_string()],
    );
    let first = parser
        .push(&[HELLO_ID, WORLD_ID], false)
        .expect("push tokens");
    assert_eq!(
        first.events,
        vec![
            OutputEvent::Content {
                text: "he".to_string()
            },
            OutputEvent::Content {
                text: "l".to_string()
            },
        ]
    );
    assert!(first.stopped);
    assert!(!first.has_tool_calls);
    let aggregate = aggregate_events(&first.events);
    assert_eq!(aggregate.content, "hel");
    assert_eq!(aggregate.reasoning_content, None);
    assert!(aggregate.tool_calls.is_empty());
    assert!(!aggregate.has_tool_calls());

    let extra = parser.push(&[WORLD_ID], false).expect("push after stop");
    assert!(extra.events.is_empty());
    assert!(extra.stopped);
    assert!(!extra.has_tool_calls);
}

#[test]
fn completion_parser_skips_stop_tokens_and_flushes_final_text() {
    let directory = TestModelDir::with_tokenizer();
    let tokenizer = tokenizer_for(&directory);
    let mut parser = ChatOutputParser::new(
        tokenizer,
        ParserMode::Completion,
        false,
        vec![EOS_TOKEN_ID],
        Vec::new(),
    );
    let first = parser
        .push(&[HELLO_ID, EOS_TOKEN_ID, WORLD_ID], false)
        .expect("push tokens");
    assert_eq!(
        first.events,
        vec![
            OutputEvent::Content {
                text: "hello".to_string()
            },
            OutputEvent::Content {
                text: " world".to_string()
            },
        ]
    );
    assert!(!first.stopped);

    let flushed = parser.push(&[], true).expect("final flush");
    assert!(flushed.events.is_empty());
    assert!(!flushed.stopped);
    assert!(!flushed.has_tool_calls);
}

#[test]
fn chat_parser_splits_open_thinking_reasoning_and_content() {
    let directory = TestModelDir::with_thinking_tokenizer();
    let tokenizer = tokenizer_for(&directory);
    let mut parser = ChatOutputParser::new(
        tokenizer,
        ParserMode::Chat,
        true,
        vec![EOS_TOKEN_ID],
        Vec::new(),
    );
    let pushed = parser
        .push(
            &[PLAN_ID, THINK_CLOSE_ID, DOUBLE_NEWLINE_ID, ANSWER_ID],
            false,
        )
        .expect("push thinking tokens");
    assert_eq!(
        pushed.events,
        vec![
            OutputEvent::Reasoning {
                text: "plan".to_string()
            },
            OutputEvent::Content {
                text: "answer".to_string()
            },
        ]
    );
    assert!(!pushed.stopped);
    assert!(!pushed.has_tool_calls);

    let flushed = parser.push(&[], true).expect("final flush");
    assert!(flushed.events.is_empty());
    assert!(!flushed.stopped);

    let aggregate = aggregate_events(&pushed.events);
    assert_eq!(aggregate.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregate.content, "answer");
    assert!(aggregate.tool_calls.is_empty());
}

#[test]
fn chat_parser_detects_thinking_open_tag_when_prompt_closed() {
    let directory = TestModelDir::with_thinking_tokenizer();
    let tokenizer = tokenizer_for(&directory);
    let mut parser = ChatOutputParser::new(
        tokenizer,
        ParserMode::Chat,
        false,
        vec![EOS_TOKEN_ID],
        Vec::new(),
    );
    let pushed = parser
        .push(
            &[
                THINK_OPEN_ID,
                PLAN_ID,
                THINK_CLOSE_ID,
                DOUBLE_NEWLINE_ID,
                ANSWER_ID,
            ],
            true,
        )
        .expect("push tagged tokens");
    assert!(!pushed.stopped);
    let aggregate = aggregate_events(&pushed.events);
    assert_eq!(aggregate.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregate.content, "answer");
}

#[test]
fn chat_parser_streams_plain_answer_without_reasoning() {
    let directory = TestModelDir::with_thinking_tokenizer();
    let tokenizer = tokenizer_for(&directory);
    let mut parser = ChatOutputParser::new(
        tokenizer,
        ParserMode::Chat,
        false,
        vec![EOS_TOKEN_ID],
        Vec::new(),
    );
    let pushed = parser.push(&[ANSWER_ID], true).expect("push plain answer");
    assert_eq!(
        pushed.events,
        vec![OutputEvent::Content {
            text: "answer".to_string()
        }]
    );
    assert!(!pushed.stopped);
    let aggregate = aggregate_events(&pushed.events);
    assert_eq!(aggregate.reasoning_content, None);
    assert_eq!(aggregate.content, "answer");
}

#[test]
fn chat_parser_holds_reasoning_at_stop_string_hit() {
    let directory = TestModelDir::with_thinking_tokenizer();
    let tokenizer = tokenizer_for(&directory);
    let mut parser = ChatOutputParser::new(
        tokenizer,
        ParserMode::Chat,
        true,
        vec![EOS_TOKEN_ID],
        vec!["an".to_string()],
    );
    let pushed = parser
        .push(
            &[PLAN_ID, THINK_CLOSE_ID, DOUBLE_NEWLINE_ID, ANSWER_ID],
            false,
        )
        .expect("push with stop string");
    assert_eq!(
        pushed.events,
        vec![OutputEvent::Reasoning {
            text: "pl".to_string()
        }]
    );
    assert!(pushed.stopped);
    let aggregate = aggregate_events(&pushed.events);
    assert_eq!(aggregate.reasoning_content.as_deref(), Some("pl"));
    assert!(aggregate.content.is_empty());
}

#[test]
fn streaming_and_unary_reasoning_outputs_agree() {
    let directory = TestModelDir::with_thinking_tokenizer();
    let tokenizer = tokenizer_for(&directory);
    let tokens = [PLAN_ID, THINK_CLOSE_ID, DOUBLE_NEWLINE_ID, ANSWER_ID];

    let mut stream_parser = ChatOutputParser::new(
        Arc::clone(&tokenizer),
        ParserMode::Chat,
        true,
        vec![EOS_TOKEN_ID],
        Vec::new(),
    );
    let mut streaming_events = Vec::new();
    for &token in &tokens {
        let output = stream_parser.push(&[token], false).expect("streaming push");
        streaming_events.extend(output.events);
    }
    let final_output = stream_parser.push(&[], true).expect("stream final");
    streaming_events.extend(final_output.events);

    let mut unary_parser = ChatOutputParser::new(
        tokenizer,
        ParserMode::Chat,
        true,
        vec![EOS_TOKEN_ID],
        Vec::new(),
    );
    let unary_events = unary_parser.push(&tokens, true).expect("unary push").events;

    let streaming = aggregate_events(&streaming_events);
    let unary = aggregate_events(&unary_events);
    assert_eq!(streaming, unary);
    assert_eq!(streaming.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(streaming.content, "answer");
}

#[test]
fn aggregate_events_keeps_ordered_tool_call_deltas() {
    let events = vec![
        OutputEvent::Reasoning {
            text: "think".to_string(),
        },
        OutputEvent::Content {
            text: "hello".to_string(),
        },
        OutputEvent::ToolCalls {
            calls: vec![ToolCallDelta {
                index: 0,
                id: "call_1".to_string(),
                name: "lookup".to_string(),
                arguments: json!({"q": "x"}).to_string(),
            }],
        },
        OutputEvent::Content {
            text: " world".to_string(),
        },
        OutputEvent::ToolCalls {
            calls: vec![ToolCallDelta {
                index: 1,
                id: "call_2".to_string(),
                name: "other".to_string(),
                arguments: "{}".to_string(),
            }],
        },
    ];
    let aggregate = aggregate_events(&events);
    assert_eq!(aggregate.reasoning_content.as_deref(), Some("think"));
    assert_eq!(aggregate.content, "hello world");
    assert_eq!(aggregate.tool_calls.len(), 2);
    assert_eq!(aggregate.tool_calls[0].name, "lookup");
    assert_eq!(aggregate.tool_calls[1].index, 1);
    assert!(aggregate.has_tool_calls());

    let empty = aggregate_events(&[]);
    assert_eq!(empty, super::AggregatedOutput::default());
}
