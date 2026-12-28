// SPDX-License-Identifier: Apache-2.0

use axum::http::StatusCode;
use axum::response::IntoResponse;
use kestrel_engine::FinishReason;
use serde_json::json;

use super::{
    ApiError, ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse,
    CommonRequestFields, CompletionChoice, CompletionRequest, CompletionResponse,
    FINISH_REASON_LENGTH, FINISH_REASON_STOP, HealthResponse, ModelListResponse, ModelObject,
    OBJECT_CHAT_COMPLETION, OBJECT_LIST, OBJECT_MODEL, OBJECT_OWNED_BY, OBJECT_TEXT_COMPLETION,
    PromptInput, PromptTokensDetails, StopInput, StreamOptions, Usage, build_usage,
    chat_completion_id, completion_id, fnv1a_64, map_finish_reason, nonzero_session_hash,
    resolve_session_id, validate_context,
};
use crate::chat::ChatMessage;
use crate::openai::SessionKey;

fn sample_usage() -> Usage {
    Usage {
        prompt_tokens: 1,
        completion_tokens: 2,
        total_tokens: 3,
        prompt_tokens_details: PromptTokensDetails { cached_tokens: 1 },
    }
}

#[test]
fn completion_response_serializes_openai_snake_case_fields() {
    let response = CompletionResponse {
        id: completion_id(7),
        object: OBJECT_TEXT_COMPLETION,
        created: 123,
        model: "test-model".to_string(),
        choices: vec![CompletionChoice {
            text: "world".to_string(),
            index: 0,
            logprobs: None,
            finish_reason: FINISH_REASON_STOP,
        }],
        usage: sample_usage(),
    };
    let value = serde_json::to_value(&response).expect("serialize completion response");
    assert_eq!(
        value,
        json!({
            "id": "cmpl-7",
            "object": "text_completion",
            "created": 123,
            "model": "test-model",
            "choices": [{
                "text": "world",
                "index": 0,
                "logprobs": null,
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "total_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 1}
            }
        })
    );
    let encoded = serde_json::to_string(&response).expect("serialize completion string");
    assert!(!encoded.contains("finishReason"));
    assert!(!encoded.contains("promptTokens"));
}

#[test]
fn chat_completion_response_serializes_openai_snake_case_fields() {
    let response = ChatCompletionResponse {
        id: chat_completion_id(4),
        object: OBJECT_CHAT_COMPLETION,
        created: 456,
        model: "test-model".to_string(),
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatMessage::assistant_content("hello".to_string()),
            finish_reason: FINISH_REASON_LENGTH,
        }],
        usage: sample_usage(),
    };
    assert_eq!(
        serde_json::to_value(&response).expect("serialize chat response"),
        json!({
            "id": "chatcmpl-4",
            "object": "chat.completion",
            "created": 456,
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "length"
            }],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "total_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 1}
            }
        })
    );
}

#[test]
fn health_and_model_list_serialize_expected_fields() {
    let health = HealthResponse {
        status: "ok",
        model: "test-model".to_string(),
    };
    assert_eq!(
        serde_json::to_value(&health).expect("serialize health"),
        json!({"status": "ok", "model": "test-model"})
    );
    let models = ModelListResponse {
        object: OBJECT_LIST,
        data: vec![ModelObject {
            id: "test-model".to_string(),
            object: OBJECT_MODEL,
            created: 0,
            owned_by: OBJECT_OWNED_BY,
        }],
    };
    assert_eq!(
        serde_json::to_value(&models).expect("serialize models"),
        json!({
            "object": "list",
            "data": [{
                "id": "test-model",
                "object": "model",
                "created": 0,
                "owned_by": "kestrel"
            }]
        })
    );
}

#[tokio::test]
async fn api_error_into_response_emits_openai_error_json() {
    let response = ApiError::bad_request("bad parameter").into_response();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read error body");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("decode error JSON");
    assert_eq!(
        body,
        json!({
            "error": {
                "message": "bad parameter",
                "type": "invalid_request_error",
                "code": "invalid_request"
            }
        })
    );
    assert_eq!(ApiError::model_not_found().status, StatusCode::NOT_FOUND);
    assert_eq!(ApiError::not_found().status, StatusCode::NOT_FOUND);
    assert_eq!(
        ApiError::internal("boom").status,
        StatusCode::INTERNAL_SERVER_ERROR
    );
}

#[test]
fn prompt_and_stop_inputs_deserialize_both_variants() {
    let text: PromptInput = serde_json::from_value(json!("hi")).expect("text prompt");
    assert_eq!(text, PromptInput::Text("hi".to_string()));
    let tokens: PromptInput = serde_json::from_value(json!([1, 2, 3])).expect("token prompt");
    assert_eq!(tokens, PromptInput::Tokens(vec![1, 2, 3]));
    assert!(serde_json::from_value::<PromptInput>(json!({"text": "hi"})).is_err());
    assert!(serde_json::from_value::<PromptInput>(json!([-1])).is_err());

    let one: StopInput = serde_json::from_value(json!("END")).expect("string stop");
    assert_eq!(one, StopInput::One("END".to_string()));
    let many: StopInput = serde_json::from_value(json!(["END", "STOP"])).expect("array stop");
    assert_eq!(
        many,
        StopInput::Many(vec!["END".to_string(), "STOP".to_string()])
    );
    assert!(serde_json::from_value::<StopInput>(json!(5)).is_err());
    assert!(serde_json::from_value::<StopInput>(json!({"stop": "END"})).is_err());
}

#[test]
fn completion_request_parses_options_and_ignores_unknown_fields() {
    let request: CompletionRequest = serde_json::from_value(json!({
        "prompt": "hello",
        "max_tokens": 4,
        "temperature": 0.5,
        "top_p": 0.9,
        "top_k": 10,
        "min_p": 0.05,
        "seed": 42,
        "stop": ["END"],
        "stream": false,
        "unknown_field": true
    }))
    .expect("parse completion request");
    assert_eq!(request.prompt, PromptInput::Text("hello".to_string()));
    assert_eq!(request.common.max_tokens, Some(4));
    assert_eq!(request.common.max_completion_tokens, None);
    assert_eq!(request.common.temperature, Some(0.5));
    assert_eq!(request.common.top_p, Some(0.9));
    assert_eq!(request.common.top_k, Some(10));
    assert_eq!(request.common.min_p, Some(0.05));
    assert_eq!(request.common.seed, Some(42));
    assert_eq!(
        request.common.stop,
        Some(StopInput::Many(vec!["END".to_string()]))
    );
    assert_eq!(request.common.stream, Some(false));
    assert!(request.common.stream_options.is_none());
    assert_eq!(request.common.model, None);
}

#[test]
fn chat_request_collects_common_fields_and_protocol_map() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 2
    }))
    .expect("parse chat request");
    assert_eq!(request.common.model.as_deref(), Some("test-model"));
    assert_eq!(request.common.max_tokens, Some(2));
    assert_eq!(
        request.protocol.get("messages"),
        Some(&json!([{"role": "user", "content": "hello"}]))
    );
    assert!(!request.protocol.contains_key("model"));
    assert!(!request.protocol.contains_key("max_tokens"));
    assert!(request.protocol.get("tools").is_none());
    assert!(request.protocol.get("chat_template_kwargs").is_none());
}

#[test]
fn chat_request_preserves_raw_protocol_payload_for_package_validation() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": null, "reasoning_content": "plan"},
            {"role": "tool", "content": "result", "tool_call_id": "call-1"}
        ],
        "tools": [{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }],
        "chat_template_kwargs": {"enable_thinking": true},
        "thinking_token_budget": 32,
        "enable_thinking_extra": true
    }))
    .expect("parse flexible chat request");
    assert_eq!(
        request.protocol.get("tools"),
        Some(&json!([{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }]))
    );
    assert_eq!(
        request.protocol.get("chat_template_kwargs"),
        Some(&json!({"enable_thinking": true}))
    );
    assert_eq!(
        request.protocol.get("thinking_token_budget"),
        Some(&json!(32))
    );
    assert_eq!(
        request
            .protocol
            .get("messages")
            .and_then(|value| value.as_array()),
        Some(&vec![
            json!({"role": "user", "content": [{"type": "text", "text": "hi"}]}),
            json!({"role": "assistant", "content": null, "reasoning_content": "plan"}),
            json!({"role": "tool", "content": "result", "tool_call_id": "call-1"})
        ])
    );
    // Malformed protocol payloads are preserved raw; validation belongs to
    // the selected protocol's chat_render.
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": {"type": "function"},
        "chat_template_kwargs": ["enable_thinking"]
    }))
    .expect("raw malformed protocol fields parse into map");
    assert_eq!(
        request.protocol.get("tools"),
        Some(&json!({"type": "function"}))
    );
    assert_eq!(
        request.protocol.get("chat_template_kwargs"),
        Some(&json!(["enable_thinking"]))
    );
}

#[test]
fn max_completion_tokens_aliases_max_tokens_and_rejects_both() {
    let completion: CompletionRequest = serde_json::from_value(json!({
        "prompt": "hello",
        "max_completion_tokens": 7
    }))
    .expect("parse completion request");
    assert_eq!(completion.common.max_tokens, None);
    assert_eq!(completion.common.max_completion_tokens, Some(7));
    let validated = completion
        .common
        .validate("test-model")
        .expect("validate completion alias");
    assert_eq!(validated.max_tokens, Some(7));

    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hello"}],
        "max_completion_tokens": 5
    }))
    .expect("parse chat request");
    assert_eq!(chat.common.max_completion_tokens, Some(5));
    let validated = chat
        .common
        .validate("test-model")
        .expect("validate chat alias");
    assert_eq!(validated.max_tokens, Some(5));

    let conflict = CommonRequestFields {
        max_tokens: Some(2),
        max_completion_tokens: Some(3),
        ..Default::default()
    }
    .validate("test-model")
    .expect_err("both max token fields must fail");
    assert_eq!(conflict.status, StatusCode::BAD_REQUEST);
    assert!(conflict.message.contains("max_tokens"));
    assert!(conflict.message.contains("max_completion_tokens"));
}

#[test]
fn stream_options_include_usage_requires_stream_and_parses() {
    let completion: CompletionRequest = serde_json::from_value(json!({
        "prompt": "hello",
        "stream": true,
        "stream_options": {"include_usage": true}
    }))
    .expect("parse completion stream options");
    let validated = completion
        .common
        .validate("test-model")
        .expect("validate completion stream options");
    assert!(validated.include_usage);

    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true,
        "stream_options": {"include_usage": true}
    }))
    .expect("parse chat stream options");
    let validated = chat
        .common
        .validate("test-model")
        .expect("validate chat stream options");
    assert!(validated.include_usage);

    let empty_options: CompletionRequest = serde_json::from_value(json!({
        "prompt": "hello",
        "stream": true,
        "stream_options": {}
    }))
    .expect("parse empty stream options");
    assert!(
        !empty_options
            .common
            .validate("test-model")
            .expect("validate empty stream options")
            .include_usage
    );

    let disabled = CommonRequestFields {
        stream: Some(true),
        stream_options: Some(StreamOptions {
            include_usage: false,
        }),
        ..Default::default()
    }
    .validate("test-model")
    .expect("validate disabled usage");
    assert!(!disabled.include_usage);

    for fields in [
        CommonRequestFields {
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
            ..Default::default()
        },
        CommonRequestFields {
            stream: Some(false),
            stream_options: Some(StreamOptions {
                include_usage: false,
            }),
            ..Default::default()
        },
    ] {
        let error = fields
            .validate("test-model")
            .expect_err("stream_options without streaming must fail");
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(error.message.contains("stream_options"));
    }

    let malformed: Result<CompletionRequest, _> = serde_json::from_value(json!({
        "prompt": "hello",
        "stream": true,
        "stream_options": {"include_usage": "yes"}
    }));
    assert!(malformed.is_err());
}

#[test]
fn common_validation_applies_defaults_and_rejects_invalid_values() {
    let defaults = CommonRequestFields::default()
        .validate("test-model")
        .expect("default validation");
    assert_eq!(defaults.max_tokens, None);
    assert!(!defaults.include_usage);
    assert_eq!(defaults.sampling.temperature, 0.0);
    assert_eq!(defaults.sampling.top_p, 1.0);
    assert_eq!(defaults.sampling.top_k, 0);
    assert_eq!(defaults.sampling.min_p, 0.0);
    assert_ne!(defaults.sampling.seed, 0);
    let second_default = CommonRequestFields::default()
        .validate("test-model")
        .expect("second default validation");
    assert_ne!(defaults.sampling.seed, second_default.sampling.seed);
    assert_eq!(
        CommonRequestFields {
            seed: Some(0),
            ..Default::default()
        }
        .validate("test-model")
        .expect("explicit zero seed")
        .sampling
        .seed,
        0
    );
    assert_eq!(
        CommonRequestFields {
            seed: Some(123),
            ..Default::default()
        }
        .validate("test-model")
        .expect("explicit seed")
        .sampling
        .seed,
        123
    );
    assert!(defaults.stop.is_empty());

    let zero_tokens = CommonRequestFields {
        max_tokens: Some(0),
        ..Default::default()
    }
    .validate("test-model")
    .expect("zero max tokens allowed");
    assert_eq!(zero_tokens.max_tokens, Some(0));

    let wrong_model = CommonRequestFields {
        model: Some("other".to_string()),
        ..Default::default()
    }
    .validate("test-model")
    .expect_err("wrong model must fail");
    assert_eq!(wrong_model.status, StatusCode::NOT_FOUND);

    let streaming = CommonRequestFields {
        stream: Some(true),
        ..Default::default()
    }
    .validate("test-model")
    .expect("streaming flag is valid");
    assert_eq!(streaming.max_tokens, None);

    for temperature in [-0.1, f32::NAN, f32::INFINITY] {
        let error = CommonRequestFields {
            temperature: Some(temperature),
            ..Default::default()
        }
        .validate("test-model")
        .expect_err("invalid temperature must fail");
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
    }

    for top_p in [0.0, -0.5, 1.1, f32::NAN, f32::INFINITY] {
        let error = CommonRequestFields {
            top_p: Some(top_p),
            ..Default::default()
        }
        .validate("test-model")
        .expect_err("invalid top_p must fail");
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
    }

    for min_p in [-0.1, 1.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = CommonRequestFields {
            min_p: Some(min_p),
            ..Default::default()
        }
        .validate("test-model")
        .expect_err("invalid min_p must fail");
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(error.message.contains("min_p"));
    }
    let valid_min_p = CommonRequestFields {
        min_p: Some(1.0),
        ..Default::default()
    }
    .validate("test-model")
    .expect("min_p 1.0 allowed");
    assert_eq!(valid_min_p.sampling.min_p, 1.0);

    let empty_stop = CommonRequestFields {
        stop: Some(StopInput::One(String::new())),
        ..Default::default()
    }
    .validate("test-model")
    .expect_err("empty stop must fail");
    assert_eq!(empty_stop.status, StatusCode::BAD_REQUEST);
}

#[test]
fn session_ids_hash_text_and_numbers_nonzero() {
    assert_eq!(fnv1a_64(b"hello"), fnv1a_64(b"hello"));
    assert_ne!(fnv1a_64(b"hello"), fnv1a_64(b"world"));
    assert_eq!(nonzero_session_hash(0), 1);
    assert_eq!(nonzero_session_hash(42), 42);
    assert_eq!(resolve_session_id(None, None), 0);
    let text = resolve_session_id(Some(&SessionKey::Text("sess".to_string())), None);
    assert_ne!(text, 0);
    let number = resolve_session_id(None, Some(&SessionKey::Number(7)));
    assert_ne!(number, 0);
    assert_eq!(
        resolve_session_id(None, Some(&SessionKey::Number(7))),
        number
    );
}

#[test]
fn finish_reason_maps_engine_variants() {
    assert_eq!(map_finish_reason(FinishReason::Length), "length");
    assert_eq!(map_finish_reason(FinishReason::StopToken), "stop");
}

#[test]
fn context_and_usage_counts_validate_bounds() {
    assert!(validate_context(4, 4, 8).is_ok());
    let error = validate_context(4, 5, 8).expect_err("overflow context must fail");
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    let overflow = validate_context(usize::MAX, 1, 8).expect_err("add overflow must fail");
    assert_eq!(overflow.status, StatusCode::BAD_REQUEST);

    let usage = build_usage(2, 3, 1).expect("build usage");
    assert_eq!(usage.prompt_tokens, 2);
    assert_eq!(usage.completion_tokens, 3);
    assert_eq!(usage.total_tokens, 5);
    assert_eq!(usage.prompt_tokens_details.cached_tokens, 1);
    let clamped = build_usage(2, 3, 9).expect("usage clamps cached tokens");
    assert_eq!(clamped.prompt_tokens_details.cached_tokens, 2);
    let overflow = build_usage(usize::MAX, 1, 0).expect_err("usage overflow must fail");
    assert_eq!(overflow.status, StatusCode::INTERNAL_SERVER_ERROR);
}

#[test]
fn usage_serializes_cached_prompt_tokens_details() {
    let usage = build_usage(8, 2, 4).expect("build usage");
    let value = serde_json::to_value(&usage).expect("serialize usage");
    assert_eq!(
        value,
        json!({
            "prompt_tokens": 8,
            "completion_tokens": 2,
            "total_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 4}
        })
    );
}
