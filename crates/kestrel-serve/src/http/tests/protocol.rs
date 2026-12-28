// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use kestrel_engine::{FinishReason, GenerateOutput, SamplingParams};
use kestrel_model_protocol::{
    ChatRenderResult, GenerationDefaultsDto, ModelInfo, OutputEvent, ParserMode, ProtocolError,
    ToolCallDelta,
};
use serde_json::json;

use super::fake::{FakeParserPlan, fake_info, state_with_fake};
use super::{post_json, send_json, spawn_fake_worker};
use crate::http::build_router_with_state;

fn info_with(
    defaults: GenerationDefaultsDto,
    stop_token_ids: Vec<u32>,
    stop_strings: Vec<String>,
) -> ModelInfo {
    ModelInfo {
        defaults,
        stop_token_ids,
        stop_strings,
        ..fake_info()
    }
}

#[tokio::test]
async fn chat_render_receives_raw_protocol_map_and_tokens_flow_to_engine() {
    let info = info_with(GenerationDefaultsDto::default(), Vec::new(), Vec::new());
    let fake = super::fake::FakeProtocol::new(info);
    let capture = fake.capture();
    let fake = fake.with_chat_render_result(ChatRenderResult {
        tokens: vec![31, 32, 33],
        open_thinking: false,
        thinking_budget_max: None,
        thinking_close_token_id: None,
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        media: Vec::new(),
    });
    let (state, mut receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_for_worker = Arc::clone(&captured);
    let _worker = tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            captured_for_worker
                .lock()
                .expect("lock captured requests")
                .push(job.request.clone());
            let _ = job.reply.send(Ok(GenerateOutput {
                tokens: vec![10],
                finish_reason: FinishReason::StopToken,
                cached_prompt_tokens: 0,
            }));
        }
    });
    let router = build_router_with_state(state);

    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
                "chat_template_kwargs": {"enable_thinking": true},
                "enable_thinking": true,
                "thinking_token_budget": 32,
                "reasoning_effort": "high",
                "max_tokens": 12
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["message"]["content"], "");

    {
        let capture = capture.lock().expect("lock fake capture");
        assert_eq!(capture.chat_requests.len(), 1);
        let protocol_request = &capture.chat_requests[0];
        assert!(protocol_request.contains_key("messages"));
        assert!(protocol_request.contains_key("tools"));
        assert!(protocol_request.contains_key("chat_template_kwargs"));
        assert_eq!(protocol_request["thinking_token_budget"], json!(32));
        assert_eq!(protocol_request["enable_thinking"], json!(true));
        assert_eq!(protocol_request["reasoning_effort"], json!("high"));
        assert!(!protocol_request.contains_key("max_tokens"));
        assert!(!protocol_request.contains_key("model"));
    }
    let requests = captured.lock().expect("lock captured requests");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].prompt, vec![31, 32, 33]);
    assert_eq!(requests[0].max_new_tokens, 12);
}

#[tokio::test]
async fn chat_completion_emits_reasoning_and_schema_typed_tool_calls() {
    let fake = super::fake::FakeProtocol::new(fake_info());
    let tool_arguments = r#"{"q": "x", "n": 2}"#;
    let plan = FakeParserPlan::new()
        .with_token_events(
            31,
            vec![
                OutputEvent::Reasoning {
                    text: "plan".to_string(),
                },
                OutputEvent::ToolCalls {
                    calls: vec![ToolCallDelta {
                        index: 0,
                        id: "call_0".to_string(),
                        name: "lookup".to_string(),
                        arguments: tool_arguments.to_string(),
                    }],
                },
            ],
        )
        .with_has_tool_calls(true);
    let fake = fake
        .with_chat_render_result(ChatRenderResult {
            tokens: vec![31],
            open_thinking: true,
            thinking_budget_max: None,
            thinking_close_token_id: None,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            media: Vec::new(),
        })
        .with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let _worker = spawn_fake_worker(receiver, |_| {
        Ok(GenerateOutput {
            tokens: vec![31],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "lookup x"}],
                "max_tokens": 8
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body["choices"][0]["message"],
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "plan",
            "tool_calls": [{
                "id": "call_0",
                "type": "function",
                "function": {
                    "name": "lookup",
                    "arguments": tool_arguments
                }
            }]
        })
    );
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        body["usage"],
        json!({
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 0}
        })
    );
}

#[tokio::test]
async fn chat_render_metadata_is_merged_into_engine_and_parser_options() {
    let info = info_with(
        GenerationDefaultsDto {
            temperature: Some(0.5),
            top_p: Some(0.8),
            top_k: Some(4),
            min_p: Some(0.05),
        },
        vec![2, 3],
        vec!["<|im_end|>".to_string(), String::new()],
    );
    let fake = super::fake::FakeProtocol::new(info);
    let capture = fake.capture();
    let fake = fake.with_chat_render_result(ChatRenderResult {
        tokens: vec![21],
        open_thinking: true,
        thinking_budget_max: Some(64),
        thinking_close_token_id: Some(5),
        stop_token_ids: vec![3, 4],
        stop_strings: vec!["STOP".to_string(), "<|im_end|>".to_string()],
        media: Vec::new(),
    });
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 128);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let requests_for_worker = Arc::clone(&requests);
    let _worker = spawn_fake_worker(receiver, move |request| {
        requests_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![21],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, _body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "stop": ["STOP", "an"],
                "session_id": "sess-a",
                "max_tokens": 16
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let requests = requests.lock().expect("lock captured requests");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].prompt, vec![21]);
    assert_eq!(requests[0].stop_tokens, vec![2, 3, 4]);
    assert_eq!(
        requests[0].thinking_budget,
        Some(kestrel_engine::ThinkingBudget {
            max_tokens: 64,
            close_token: 5,
        })
    );
    assert_eq!(requests[0].sampling.temperature, 0.5);
    assert_eq!(requests[0].sampling.top_p, 0.8);
    assert_eq!(requests[0].sampling.top_k, 4);
    assert_eq!(requests[0].sampling.min_p, 0.05);
    assert_ne!(requests[0].session_id, 0);

    let capture = capture.lock().expect("lock fake capture");
    assert_eq!(capture.parser_options.len(), 1);
    let options = &capture.parser_options[0];
    assert_eq!(options.mode, ParserMode::Chat);
    assert!(options.open_thinking);
    assert!(
        options
            .request
            .as_ref()
            .is_some_and(|map| map.contains_key("messages"))
    );
    assert_eq!(options.stop_token_ids, vec![2, 3, 4]);
    assert_eq!(options.stop_strings, vec!["<|im_end|>", "STOP", "an"]);
}

#[tokio::test]
async fn chat_render_error_kinds_map_to_http_statuses() {
    let fake = super::fake::FakeProtocol::new(fake_info())
        .with_chat_render_error(ProtocolError::invalid_argument("bad chat request"));
    let (state, _receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "Hi"}]}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["message"], "bad chat request");

    let fake = super::fake::FakeProtocol::new(fake_info())
        .with_chat_render_error(ProtocolError::internal("render exploded"));
    let (state, _receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "Hi"}]}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["code"], "internal_error");
    assert_eq!(body["error"]["message"], "render exploded");
}

#[tokio::test]
async fn chat_thinking_budget_requires_close_token_when_open() {
    let fake = super::fake::FakeProtocol::new(fake_info());
    let fake = fake.with_chat_render_result(ChatRenderResult {
        tokens: vec![21],
        open_thinking: true,
        thinking_budget_max: Some(16),
        thinking_close_token_id: None,
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        media: Vec::new(),
    });
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 128);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "Hi"}]}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("closing think token"),
        "message: {message}"
    );
    assert!(receiver.is_empty());
}

#[tokio::test]
async fn chat_thinking_budget_is_ignored_when_render_closed_thinking() {
    let fake = super::fake::FakeProtocol::new(fake_info());
    let fake = fake.with_chat_render_result(ChatRenderResult {
        tokens: vec![21],
        open_thinking: false,
        thinking_budget_max: Some(16),
        thinking_close_token_id: Some(5),
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        media: Vec::new(),
    });
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 128);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let requests_for_worker = Arc::clone(&requests);
    let _worker = spawn_fake_worker(receiver, move |request| {
        requests_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![21],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, _body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "Hi"}]}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        requests.lock().expect("lock captured requests")[0].thinking_budget,
        None
    );
}

#[tokio::test]
async fn parser_and_tokenize_errors_map_to_expected_http_statuses() {
    let fake = super::fake::FakeProtocol::new(fake_info())
        .with_parser_create_error(ProtocolError::invalid_argument("bad parser"));
    let (state, _receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json("/v1/completions", &json!({"prompt": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["message"], "bad parser");

    let fake = super::fake::FakeProtocol::new(fake_info())
        .with_parser_create_error(ProtocolError::internal("parser create exploded"));
    let (state, _receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json("/v1/completions", &json!({"prompt": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["message"], "parser create exploded");

    let plan = FakeParserPlan::new().with_push_error(ProtocolError::invalid_argument("bad push"));
    let fake = super::fake::FakeProtocol::new(fake_info()).with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let _worker = spawn_fake_worker(receiver, |_| {
        Ok(GenerateOutput {
            tokens: vec![1],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json("/v1/completions", &json!({"prompt": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["message"], "bad push");

    let plan = FakeParserPlan::new().with_push_error(ProtocolError::internal("push exploded"));
    let fake = super::fake::FakeProtocol::new(fake_info()).with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let _worker = spawn_fake_worker(receiver, |_| {
        Ok(GenerateOutput {
            tokens: vec![1],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json("/v1/completions", &json!({"prompt": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["message"], "push exploded");

    let fake = super::fake::FakeProtocol::new(fake_info())
        .with_tokenize_error(ProtocolError::invalid_argument("tokenize exploded"));
    let capture = fake.capture();
    let (state, _receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json("/v1/completions", &json!({"prompt": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("failed to tokenize prompt"),
        "message: {message}"
    );
    assert!(message.contains("tokenize exploded"), "message: {message}");
    assert_eq!(
        capture.lock().expect("lock fake capture").tokenize_calls,
        vec![("hello".to_string(), false)]
    );
}

#[tokio::test]
async fn completion_tokenizes_text_and_forwards_merged_stop_options() {
    let info = info_with(
        GenerationDefaultsDto::default(),
        vec![2],
        vec!["END".to_string()],
    );
    let fake = super::fake::FakeProtocol::new(info);
    let capture = fake.capture();
    let plan = FakeParserPlan::new().with_token_events(
        9,
        vec![OutputEvent::Content {
            text: "hi".to_string(),
        }],
    );
    let fake = fake
        .with_tokenize_result(vec![9, 10])
        .with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let requests_for_worker = Arc::clone(&requests);
    let _worker = spawn_fake_worker(receiver, move |request| {
        requests_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![9],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/completions",
            &json!({"prompt": "hello world", "stop": "STOP", "max_tokens": 4}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["text"], "hi");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        body["usage"],
        json!({
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "total_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 0}
        })
    );
    let requests = requests.lock().expect("lock captured requests");
    assert_eq!(requests[0].prompt, vec![9, 10]);
    assert_eq!(requests[0].stop_tokens, vec![2]);
    assert!(requests[0].thinking_budget.is_none());

    let capture = capture.lock().expect("lock fake capture");
    assert_eq!(
        capture.tokenize_calls,
        vec![("hello world".to_string(), false)]
    );
    assert_eq!(capture.parser_options.len(), 1);
    let options = &capture.parser_options[0];
    assert_eq!(options.mode, ParserMode::Completion);
    assert!(!options.open_thinking);
    assert!(options.request.is_none());
    assert_eq!(options.stop_token_ids, vec![2]);
    assert_eq!(options.stop_strings, vec!["END", "STOP"]);
}

#[tokio::test]
async fn chat_prompt_context_validation_rejects_before_engine_submission() {
    let fake = super::fake::FakeProtocol::new(fake_info());
    let fake = fake.with_chat_render_result(ChatRenderResult {
        tokens: vec![1, 2, 3, 4, 5],
        open_thinking: false,
        thinking_budget_max: None,
        thinking_close_token_id: None,
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        media: Vec::new(),
    });
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 6);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("exceeds max_context"),
        "message: {message}"
    );
    assert!(receiver.is_empty());
}

#[tokio::test]
async fn stop_on_token_truncates_unary_and_sets_stop_finish_reason() {
    let fake = super::fake::FakeProtocol::new(fake_info());
    let plan = FakeParserPlan::new()
        .with_token_events(
            41,
            vec![OutputEvent::Content {
                text: "hello".to_string(),
            }],
        )
        .with_token_events(
            42,
            vec![OutputEvent::Content {
                text: " world".to_string(),
            }],
        )
        .with_stop_on_token(42);
    let fake = fake
        .with_tokenize_result(vec![41, 42])
        .with_parser_plan(plan);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let _worker = spawn_fake_worker(receiver, |_| {
        Ok(GenerateOutput {
            tokens: vec![41, 42],
            finish_reason: FinishReason::Length,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json("/v1/completions", &json!({"prompt": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["text"], "hello world");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn fake_protocol_defaults_apply_to_completion_sampling() {
    let info = info_with(
        GenerationDefaultsDto {
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(30),
            min_p: Some(0.05),
        },
        Vec::new(),
        Vec::new(),
    );
    let fake = super::fake::FakeProtocol::new(info);
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let requests_for_worker = Arc::clone(&requests);
    let _worker = spawn_fake_worker(receiver, move |request| {
        requests_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![1],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, _body) = send_json(
        &router,
        post_json("/v1/completions", &json!({"prompt": "hello", "seed": 42})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        requests.lock().expect("lock captured requests")[0].sampling,
        SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 30,
            min_p: 0.05,
            seed: 42,
        }
    );
}
