// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::http::StatusCode;
use kestrel_engine::{FinishReason, GenerateOutput};
use kestrel_model_protocol::{ChatRenderResult, OutputEvent, ProtocolError, ToolCallDelta};
use serde_json::json;

use super::tests::{
    assert_sse_headers, concatenated_chat_content, parse_sse, send_stream,
    spawn_fake_streaming_worker,
};
use crate::http::build_router_with_state;
use crate::http::tests::fake::{FakeParserPlan, fake_info, state_with_fake};
use crate::http::tests::post_json;

fn chat_render(tokens: Vec<u32>, open_thinking: bool) -> ChatRenderResult {
    ChatRenderResult {
        tokens,
        open_thinking,
        thinking_budget_max: None,
        thinking_close_token_id: None,
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        media: Vec::new(),
    }
}

#[tokio::test]
async fn chat_stream_emits_protocol_tool_call_frames_exactly() {
    let arguments = r#"{"q": "x", "n": 2}"#;
    let plan = FakeParserPlan::new()
        .with_token_events(
            51,
            vec![
                OutputEvent::Reasoning {
                    text: "plan".to_string(),
                },
                OutputEvent::ToolCalls {
                    calls: vec![ToolCallDelta {
                        index: 0,
                        id: "call_0".to_string(),
                        name: "lookup".to_string(),
                        arguments: arguments.to_string(),
                    }],
                },
            ],
        )
        .with_has_tool_calls(true);
    let fake = crate::http::tests::fake::FakeProtocol::new(fake_info());
    let fake = fake
        .with_chat_render_result(chat_render(vec![51], true))
        .with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming token channel");
        sender.send(51).expect("send token");
        Ok(GenerateOutput {
            tokens: vec![51],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, headers, body) = send_stream(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "lookup x"}],
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
                "stream": true,
                "stream_options": {"include_usage": true},
                "max_tokens": 8
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 5, "frames: {frames:?}");
    for frame in &frames {
        assert_eq!(frame["id"], "chatcmpl-0");
        assert_eq!(frame["object"], "chat.completion.chunk");
        assert_eq!(frame["model"], "test-model");
        assert!(frame["created"].is_u64());
    }
    assert_eq!(
        frames[0]["choices"],
        json!([{
            "index": 0,
            "delta": {"role": "assistant"},
            "finish_reason": null
        }])
    );
    assert_eq!(
        frames[1]["choices"],
        json!([{
            "index": 0,
            "delta": {"reasoning_content": "plan"},
            "finish_reason": null
        }])
    );
    assert_eq!(
        frames[2]["choices"],
        json!([{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": arguments
                    }
                }]
            },
            "finish_reason": null
        }])
    );
    assert_eq!(
        frames[3]["choices"],
        json!([{
            "index": 0,
            "delta": {},
            "finish_reason": "tool_calls"
        }])
    );
    assert_eq!(frames[4]["choices"], json!([]));
    assert_eq!(
        frames[4]["usage"],
        json!({
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 0}
        })
    );
}

#[tokio::test]
async fn chat_stream_emits_incremental_tool_call_argument_frames() {
    let tool_call = |index: u32, id: &str, name: &str, arguments: &str| ToolCallDelta {
        index,
        id: id.to_string(),
        name: name.to_string(),
        arguments: arguments.to_string(),
    };
    let plan = FakeParserPlan::new()
        .with_token_events(
            52,
            vec![OutputEvent::ToolCalls {
                calls: vec![tool_call(0, "call_0", "lookup", r#"{"q": "#)],
            }],
        )
        .with_token_events(
            53,
            vec![OutputEvent::ToolCalls {
                calls: vec![tool_call(0, "", "", r#""x"}"#)],
            }],
        )
        .with_token_events(
            54,
            vec![OutputEvent::ToolCalls {
                calls: vec![tool_call(1, "call_1", "other", r#"{"x": "hello"}"#)],
            }],
        );
    let fake = crate::http::tests::fake::FakeProtocol::new(fake_info());
    let fake = fake
        .with_chat_render_result(chat_render(vec![52, 53, 54], false))
        .with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        if let Some(sender) = token_tx {
            for token in [52, 53, 54] {
                sender.send(token).expect("send token");
            }
        }
        Ok(GenerateOutput {
            tokens: vec![52, 53, 54],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let payload = json!({
        "messages": [{"role": "user", "content": "lookup x"}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 8
    });
    let (status, unary) =
        crate::http::tests::send_json(&router, post_json("/v1/chat/completions", &payload)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(unary["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        unary["choices"][0]["message"]["tool_calls"],
        json!([
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "lookup", "arguments": r#"{"q": "x"}"#}
            },
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "other", "arguments": r#"{"x": "hello"}"#}
            }
        ])
    );

    let mut stream_payload = payload;
    stream_payload["stream"] = json!(true);
    let (status, headers, body) =
        send_stream(&router, post_json("/v1/chat/completions", &stream_payload)).await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 5, "frames: {frames:?}");
    assert_eq!(
        frames[0]["choices"][0]["delta"],
        json!({"role": "assistant"})
    );
    assert_eq!(
        frames[1]["choices"][0]["delta"],
        json!({
            "tool_calls": [{
                "index": 0,
                "id": "call_0",
                "type": "function",
                "function": {"name": "lookup", "arguments": r#"{"q": "#}
            }]
        })
    );
    assert_eq!(
        frames[2]["choices"][0]["delta"],
        json!({
            "tool_calls": [{
                "index": 0,
                "function": {"arguments": r#""x"}"#}
            }]
        })
    );
    assert_eq!(
        frames[3]["choices"][0]["delta"],
        json!({
            "tool_calls": [{
                "index": 1,
                "id": "call_1",
                "type": "function",
                "function": {"name": "other", "arguments": r#"{"x": "hello"}"#}
            }]
        })
    );
    assert_eq!(
        frames[4]["choices"][0]["finish_reason"],
        json!("tool_calls")
    );
}

#[tokio::test]
async fn reasoning_content_and_content_agree_between_unary_and_stream() {
    let plan = FakeParserPlan::new()
        .with_token_events(
            61,
            vec![OutputEvent::Reasoning {
                text: "plan".to_string(),
            }],
        )
        .with_token_events(
            62,
            vec![OutputEvent::Content {
                text: "answer".to_string(),
            }],
        );
    let fake = crate::http::tests::fake::FakeProtocol::new(fake_info());
    let fake = fake
        .with_chat_render_result(chat_render(vec![61, 62], true))
        .with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let tokens = vec![61, 62];
    let worker_tokens = tokens.clone();
    let _worker = spawn_fake_streaming_worker(receiver, move |_request, token_tx| {
        if let Some(sender) = token_tx {
            for &token in &worker_tokens {
                sender.send(token).expect("send token");
            }
        }
        Ok(GenerateOutput {
            tokens: worker_tokens.clone(),
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);

    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });
    let (status, unary) =
        crate::http::tests::send_json(&router, post_json("/v1/chat/completions", &payload)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(unary["choices"][0]["message"]["reasoning_content"], "plan");
    assert_eq!(unary["choices"][0]["message"]["content"], "answer");
    assert_eq!(unary["choices"][0]["finish_reason"], "stop");

    let mut stream_payload = payload;
    stream_payload["stream"] = json!(true);
    stream_payload["stream_options"] = json!({"include_usage": true});
    let (status, headers, body) =
        send_stream(&router, post_json("/v1/chat/completions", &stream_payload)).await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(
        frames[0]["choices"][0]["delta"],
        json!({"role": "assistant"})
    );
    assert_eq!(
        frames[1]["choices"][0]["delta"],
        json!({"reasoning_content": "plan"})
    );
    assert_eq!(
        frames[2]["choices"][0]["delta"],
        json!({"content": "answer"})
    );
    assert_eq!(frames[3]["choices"][0]["finish_reason"], "stop");
    assert_eq!(frames[4]["usage"], unary["usage"]);
    let streamed_reasoning: String = frames[..4]
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!(streamed_reasoning, "plan");
    assert_eq!(
        concatenated_chat_content(&frames),
        unary["choices"][0]["message"]["content"]
            .as_str()
            .expect("unary content")
    );
}

#[tokio::test]
async fn chat_stream_emits_protocol_error_frame_and_aborts_without_usage() {
    let plan =
        FakeParserPlan::new().with_push_error(ProtocolError::internal("stream parser exploded"));
    let fake = crate::http::tests::fake::FakeProtocol::new(fake_info());
    let fake = fake
        .with_chat_render_result(chat_render(vec![70], false))
        .with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming token channel");
        sender.send(70).expect("send token");
        Ok(GenerateOutput {
            tokens: vec![70],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, headers, body) = send_stream(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": true,
                "stream_options": {"include_usage": true},
                "max_tokens": 8
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 2, "frames: {frames:?}");
    assert_eq!(
        frames[0]["choices"][0]["delta"],
        json!({"role": "assistant"})
    );
    assert_eq!(
        frames[1],
        json!({
            "error": {
                "message": "stream parser exploded",
                "type": "server_error",
                "code": null
            }
        })
    );
    assert!(frames.iter().all(|frame| frame.get("usage").is_none()));
}

#[tokio::test]
async fn chat_stream_forwards_thinking_budget_and_parser_options() {
    let fake = crate::http::tests::fake::FakeProtocol::new(fake_info());
    let capture = fake.capture();
    let fake = fake.with_chat_render_result(ChatRenderResult {
        tokens: vec![80],
        open_thinking: true,
        thinking_budget_max: Some(24),
        thinking_close_token_id: Some(5),
        stop_token_ids: vec![2],
        stop_strings: vec!["END".to_string()],
        media: Vec::new(),
    });
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 128);
    let captured_requests = Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured_for_worker = Arc::clone(&captured_requests);
    let _worker = spawn_fake_streaming_worker(receiver, move |request, _token_tx| {
        captured_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![80],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, headers, body) = send_stream(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "stop": "STOP",
                "stream": true,
                "max_tokens": 8
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(
        frames.last().expect("final frame")["choices"][0]["finish_reason"],
        "stop"
    );

    let requests = captured_requests.lock().expect("lock captured requests");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].prompt, vec![80]);
    assert_eq!(requests[0].stop_tokens, vec![2]);
    assert_eq!(
        requests[0].thinking_budget,
        Some(kestrel_engine::ThinkingBudget {
            max_tokens: 24,
            close_token: 5,
        })
    );
    let capture = capture.lock().expect("lock fake capture");
    assert_eq!(capture.parser_options.len(), 1);
    let options = &capture.parser_options[0];
    assert!(options.open_thinking);
    assert!(options.request.is_some());
    assert_eq!(options.stop_token_ids, vec![2]);
    assert_eq!(options.stop_strings, vec!["END", "STOP"]);
}

#[tokio::test]
async fn chat_stream_truncates_at_protocol_stop_and_emits_final_stop_frame() {
    let plan = FakeParserPlan::new()
        .with_token_events(
            90,
            vec![OutputEvent::Content {
                text: "par".to_string(),
            }],
        )
        .with_stop_on_token(91);
    let fake = crate::http::tests::fake::FakeProtocol::new(fake_info());
    let fake = fake
        .with_chat_render_result(chat_render(vec![90, 91], false))
        .with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming token channel");
        sender.send(90).expect("send token");
        sender.send(91).expect("send token");
        Ok(GenerateOutput {
            tokens: vec![90, 91],
            finish_reason: FinishReason::Length,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, headers, body) = send_stream(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "stop": "STOP",
                "stream": true,
                "max_tokens": 8
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(concatenated_chat_content(&frames), "par");
    assert_eq!(
        frames.last().expect("final frame")["choices"][0]["finish_reason"],
        "stop"
    );
}

#[tokio::test]
async fn parser_final_flush_events_are_emitted_in_unary_and_stream() {
    let plan = FakeParserPlan::new()
        .with_token_events(
            100,
            vec![OutputEvent::Content {
                text: "a".to_string(),
            }],
        )
        .with_final_events(vec![OutputEvent::Content {
            text: "z".to_string(),
        }]);
    let fake = crate::http::tests::fake::FakeProtocol::new(fake_info());
    let fake = fake
        .with_chat_render_result(chat_render(vec![100], false))
        .with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        if let Some(sender) = token_tx {
            sender.send(100).expect("send token");
        }
        Ok(GenerateOutput {
            tokens: vec![100],
            finish_reason: FinishReason::Length,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });
    let (status, unary) =
        crate::http::tests::send_json(&router, post_json("/v1/chat/completions", &payload)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(unary["choices"][0]["message"]["content"], "az");
    assert_eq!(unary["choices"][0]["finish_reason"], "length");

    let mut stream_payload = payload;
    stream_payload["stream"] = json!(true);
    let (status, headers, body) =
        send_stream(&router, post_json("/v1/chat/completions", &stream_payload)).await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(concatenated_chat_content(&frames), "az");
    assert_eq!(
        frames.last().expect("final frame")["choices"][0]["finish_reason"],
        "length"
    );
}
