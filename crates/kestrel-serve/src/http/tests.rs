// SPDX-License-Identifier: Apache-2.0

use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use kestrel_engine::{FinishReason, GenerateOutput, GenerateRequest, SamplingParams};
use kestrel_model_protocol::ModelProtocol;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

use super::{AppState, build_router_with_state};
use crate::metrics::MetricsState;
use crate::openai::{ApiError, CommonRequestFields};
use crate::tokenizer::test_fixture::{EOS_TOKEN_ID, HELLO_ID, TestModelDir, WORLD_ID};

pub(crate) mod fake;
pub(crate) mod generic;
pub(crate) mod metrics;
pub(crate) mod protocol;
mod protocol_media;

pub(crate) fn test_model_dir() -> TestModelDir {
    let directory = TestModelDir::with_tokenizer();
    directory.write_json("config.json", &json!({"eos_token_id": EOS_TOKEN_ID}));
    directory
}

pub(crate) fn test_state(
    directory: &TestModelDir,
    max_context: usize,
) -> (AppState, mpsc::UnboundedReceiver<Job>) {
    test_state_for_path(directory.path(), max_context)
}

pub(crate) fn test_state_for_path(
    model_dir: &Path,
    max_context: usize,
) -> (AppState, mpsc::UnboundedReceiver<crate::worker::Job>) {
    let (service, receiver) = mpsc::unbounded_channel();
    let dense = kestrel_chat::DenseProtocol::load(model_dir).expect("load test dense protocol");
    let model_info = dense.info().expect("load test model info");
    let protocol: Arc<dyn ModelProtocol> = Arc::new(dense);
    let state = AppState {
        service,
        protocol,
        model_info,
        model_name: Arc::from("test-model"),
        max_context,
        metrics: MetricsState::new(),
        counter: Arc::new(AtomicU64::new(0)),
        api_key: None,
    };
    (state, receiver)
}

use crate::worker::Job;

fn spawn_fake_worker(
    mut receiver: mpsc::UnboundedReceiver<Job>,
    mut respond: impl FnMut(&GenerateRequest) -> crate::worker::JobResult + Send + 'static,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            let result = respond(&job.request);
            let _ = job.reply.send(result);
        }
    })
}

pub(crate) fn get_request(uri: &str) -> Request<Body> {
    Request::builder()
        .method(Method::GET)
        .uri(uri)
        .body(Body::empty())
        .expect("build GET request")
}

pub(crate) fn post_json(uri: &str, body: &Value) -> Request<Body> {
    let bytes = serde_json::to_vec(body).expect("serialize request body");
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(bytes))
        .expect("build POST request")
}

pub(crate) fn post_raw(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("build POST request")
}

pub(crate) async fn send_json(router: &Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = router
        .clone()
        .oneshot(request)
        .await
        .expect("route response");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read response body");
    let body = serde_json::from_slice(&bytes).expect("decode response JSON");
    (status, body)
}

#[tokio::test]
async fn health_and_models_routes_return_expected_metadata() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state);

    let (status, body) = send_json(&router, get_request("/health")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"status": "ok", "model": "test-model"}));

    let (status, body) = send_json(&router, get_request("/v1/models")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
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
async fn completion_text_prompt_round_trips_through_fake_worker() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 32);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_for_worker = Arc::clone(&captured);
    let _worker = spawn_fake_worker(receiver, move |request| {
        captured_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![WORLD_ID, EOS_TOKEN_ID],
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
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["id"], "cmpl-0");
    assert_eq!(body["object"], "text_completion");
    assert!(body["created"].is_u64());
    assert_eq!(body["model"], "test-model");
    assert_eq!(
        body["choices"],
        json!([{
            "text": "world",
            "index": 0,
            "logprobs": null,
            "finish_reason": "stop"
        }])
    );
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3, "prompt_tokens_details": {"cached_tokens": 0}})
    );

    let requests = captured.lock().expect("lock captured requests");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].prompt, vec![HELLO_ID]);
    assert_eq!(requests[0].max_new_tokens, 31);
    assert_eq!(requests[0].sampling.temperature, 0.0);
    assert_eq!(requests[0].sampling.top_p, 1.0);
    assert_eq!(requests[0].sampling.top_k, 0);
    assert_eq!(requests[0].sampling.min_p, 0.0);
    assert_ne!(requests[0].sampling.seed, 0);
    assert_eq!(requests[0].stop_tokens, vec![EOS_TOKEN_ID]);
}

#[tokio::test]
async fn completion_token_prompt_applies_options_and_stop_string() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_for_worker = Arc::clone(&captured);
    let _worker = spawn_fake_worker(receiver, move |request| {
        captured_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![HELLO_ID, WORLD_ID],
            finish_reason: FinishReason::Length,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);

    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/completions",
            &json!({
                "model": "test-model",
                "prompt": [HELLO_ID],
                "max_tokens": 4,
                "temperature": 0.5,
                "top_p": 0.9,
                "top_k": 5,
                "min_p": 0.1,
                "seed": 42,
                "stop": ["lo w"]
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["text"], "hel");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3, "prompt_tokens_details": {"cached_tokens": 0}})
    );

    let requests = captured.lock().expect("lock captured requests");
    assert_eq!(requests[0].prompt, vec![HELLO_ID]);
    assert_eq!(requests[0].max_new_tokens, 4);
    assert_eq!(
        requests[0].sampling,
        SamplingParams {
            temperature: 0.5,
            top_p: 0.9,
            top_k: 5,
            min_p: 0.1,
            seed: 42,
        }
    );
}

#[tokio::test]
async fn zero_max_tokens_returns_empty_text_with_length_finish() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 32);
    let _worker = spawn_fake_worker(receiver, |_| {
        Ok(GenerateOutput {
            tokens: Vec::new(),
            finish_reason: FinishReason::Length,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);

    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/completions",
            &json!({"prompt": [HELLO_ID], "max_tokens": 0}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["text"], "");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}})
    );
}

#[tokio::test]
async fn chat_completion_renders_chatml_and_formats_response() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_for_worker = Arc::clone(&captured);
    let _worker = spawn_fake_worker(receiver, move |request| {
        captured_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![HELLO_ID, WORLD_ID, EOS_TOKEN_ID],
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
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "hello"}
                ],
                "max_tokens": 8
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["id"], "chatcmpl-0");
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "test-model");
    assert_eq!(
        body["choices"],
        json!([{
            "index": 0,
            "message": {"role": "assistant", "content": "hello world"},
            "finish_reason": "stop"
        }])
    );

    let expected_prompt = concat!(
        "<|im_start|>system\nsys<|im_end|>\n",
        "<|im_start|>user\nhello<|im_end|>\n",
        "<|im_start|>assistant\n"
    );
    let tokenizer =
        crate::tokenizer::TokenizerWrapper::load(directory.path()).expect("load test tokenizer");
    let expected_ids = tokenizer
        .encode(expected_prompt)
        .expect("encode expected prompt");
    let requests = captured.lock().expect("lock captured requests");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].prompt, expected_ids);
    assert_eq!(requests[0].max_new_tokens, 8);
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": expected_ids.len(), "completion_tokens": 3,
        "total_tokens": expected_ids.len() + 3, "prompt_tokens_details": {"cached_tokens": 0}})
    );
}

#[tokio::test]
async fn max_completion_tokens_aliases_max_tokens_and_conflicts_fail_on_both_routes() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_for_worker = Arc::clone(&captured);
    let _worker = spawn_fake_worker(receiver, move |request| {
        captured_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![WORLD_ID],
            finish_reason: FinishReason::Length,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);

    let (status, _body) = send_json(
        &router,
        post_json(
            "/v1/completions",
            &json!({"prompt": [HELLO_ID], "max_completion_tokens": 3}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hello"}],
                "max_completion_tokens": 5
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    {
        let requests = captured.lock().expect("lock captured requests");
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].max_new_tokens, 3);
        assert_eq!(requests[1].max_new_tokens, 5);
    }

    for (uri, payload) in [
        (
            "/v1/completions",
            json!({
                "prompt": [HELLO_ID],
                "max_tokens": 2,
                "max_completion_tokens": 3
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 2,
                "max_completion_tokens": 3
            }),
        ),
    ] {
        let (status, body) = send_json(&router, post_json(uri, &payload)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "payload: {payload}");
        let message = body["error"]["message"].as_str().expect("error message");
        assert!(message.contains("max_tokens"), "message: {message}");
        assert!(
            message.contains("max_completion_tokens"),
            "message: {message}"
        );
    }
    assert_eq!(captured.lock().expect("lock captured requests").len(), 2);
}

#[tokio::test]
async fn stream_options_without_stream_returns_bad_request_on_both_routes() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state);

    for (uri, payload) in [
        (
            "/v1/completions",
            json!({
                "prompt": [HELLO_ID],
                "stream_options": {"include_usage": true}
            }),
        ),
        (
            "/v1/completions",
            json!({
                "prompt": [HELLO_ID],
                "stream": false,
                "stream_options": {"include_usage": true}
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "stream_options": {"include_usage": true}
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "stream": false,
                "stream_options": {"include_usage": false}
            }),
        ),
    ] {
        let (status, body) = send_json(&router, post_json(uri, &payload)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "payload: {payload}");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "invalid_request");
        let message = body["error"]["message"].as_str().expect("error message");
        assert!(message.contains("stream_options"), "message: {message}");
    }
}

#[tokio::test]
async fn malformed_json_returns_openai_error_body() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state);

    let (status, body) = send_json(&router, post_raw("/v1/completions", "{not json")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request");
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(message.contains("invalid request body"));

    let (status, body) = send_json(
        &router,
        post_json("/v1/chat/completions", &json!({"max_tokens": 2})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"].is_string());
}

#[tokio::test]
async fn completion_validation_returns_openai_error_statuses() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 8);
    let router = build_router_with_state(state);

    let cases = [
        (
            json!({"prompt": "hello", "model": "other"}),
            StatusCode::NOT_FOUND,
            "model not found",
        ),
        (
            json!({"prompt": "hello", "temperature": -1.0}),
            StatusCode::BAD_REQUEST,
            "temperature",
        ),
        (
            json!({"prompt": "hello", "top_p": 0.0}),
            StatusCode::BAD_REQUEST,
            "top_p",
        ),
        (
            json!({"prompt": ""}),
            StatusCode::BAD_REQUEST,
            "prompt must not be empty",
        ),
        (
            json!({"prompt": []}),
            StatusCode::BAD_REQUEST,
            "prompt must not be empty",
        ),
        (
            json!({"prompt": [HELLO_ID], "max_tokens": 8}),
            StatusCode::BAD_REQUEST,
            "exceeds max_context",
        ),
    ];
    for (payload, expected_status, expected_fragment) in cases {
        let (status, body) = send_json(&router, post_json("/v1/completions", &payload)).await;
        assert_eq!(status, expected_status, "payload: {payload}");
        assert!(body["error"]["type"].is_string());
        assert!(body["error"]["code"].is_string());
        let message = body["error"]["message"].as_str().expect("error message");
        assert!(
            message.contains(expected_fragment),
            "message {message:?} missing {expected_fragment:?}"
        );
    }
}

#[tokio::test]
async fn chat_validation_rejects_bad_messages() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 64);
    let router = build_router_with_state(state);

    let cases = [
        (
            json!({"messages": [], "max_tokens": 1}),
            StatusCode::BAD_REQUEST,
            "messages must not be empty",
        ),
        (
            json!({"messages": [{"role": "tool", "content": "x"}], "max_tokens": 1}),
            StatusCode::BAD_REQUEST,
            "unsupported message role",
        ),
        (
            json!({
                "messages": [{"role": "user", "content": [{"type": "image_url"}]}],
                "max_tokens": 1
            }),
            StatusCode::BAD_REQUEST,
            "image_url",
        ),
        (
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {"name": "f"}}],
                "max_tokens": 1
            }),
            StatusCode::BAD_REQUEST,
            "tools are not supported",
        ),
        (
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "model": "other"
            }),
            StatusCode::NOT_FOUND,
            "model not found",
        ),
    ];
    for (payload, expected_status, expected_fragment) in cases {
        let (status, body) = send_json(&router, post_json("/v1/chat/completions", &payload)).await;
        assert_eq!(status, expected_status, "payload: {payload}");
        let message = body["error"]["message"].as_str().expect("error message");
        assert!(
            message.contains(expected_fragment),
            "message {message:?} missing {expected_fragment:?}"
        );
    }
}

#[tokio::test]
async fn unknown_route_returns_404_openai_error() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state);

    let (status, body) = send_json(&router, get_request("/unknown")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        body,
        json!({
            "error": {
                "message": "route not found",
                "type": "invalid_request_error",
                "code": "not_found"
            }
        })
    );
}

#[tokio::test]
async fn engine_errors_map_to_bad_request_and_aborted_worker_to_internal_error() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 32);
    let _worker = spawn_fake_worker(receiver, |_| {
        Err("invalid argument: prompt token out of range".to_string())
    });
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/completions",
            &json!({"prompt": [HELLO_ID], "max_tokens": 1}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        body["error"]["message"],
        "invalid argument: prompt token out of range"
    );
    assert_eq!(body["error"]["type"], "invalid_request_error");

    let (state, receiver) = test_state(&directory, 32);
    drop(receiver);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/completions",
            &json!({"prompt": [HELLO_ID], "max_tokens": 1}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["code"], "internal_error");

    let (state, mut receiver) = test_state(&directory, 32);
    let _worker = tokio::spawn(async move {
        if let Some(job) = receiver.recv().await {
            drop(job);
        }
    });
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/completions",
            &json!({"prompt": [HELLO_ID], "max_tokens": 1}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(message.contains("stopped before replying"));
}

#[tokio::test]
async fn api_key_auth_gates_endpoints_when_configured() {
    let directory = test_model_dir();
    let (mut state, _receiver) = test_state(&directory, 32);
    state.api_key = Some(Arc::from("secret-key"));
    let router = build_router_with_state(state);

    let (status, _) = send_json(&router, get_request("/health")).await;
    assert_eq!(status, StatusCode::OK);

    let (status, body) = send_json(&router, get_request("/v1/models")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(body["error"]["type"], "authentication_error");
    assert_eq!(body["error"]["code"], "invalid_api_key");

    let wrong_bearer = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(header::AUTHORIZATION, "Bearer wrong-key")
        .body(Body::empty())
        .expect("build wrong bearer request");
    let (status, _) = send_json(&router, wrong_bearer).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let bearer = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(header::AUTHORIZATION, "bearer secret-key")
        .body(Body::empty())
        .expect("build bearer request");
    let (status, body) = send_json(&router, bearer).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "list");

    let x_api_key = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header("x-api-key", "secret-key")
        .body(Body::empty())
        .expect("build x-api-key request");
    let (status, _) = send_json(&router, x_api_key).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn api_error_helpers_preserve_statuses_and_messages() {
    let error = ApiError::bad_request("bad");
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert_eq!(error.code, "invalid_request");
    let missing = ApiError::not_found();
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    let fields = CommonRequestFields::default();
    assert!(fields.validate("test-model").is_ok());
}

#[tokio::test]
async fn tokenize_endpoint_accepts_prompt_or_messages_and_validates_shape() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state);

    let (status, body) = send_json(
        &router,
        post_json(
            "/tokenize",
            &json!({"prompt": "hello", "return_token_strs": true}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body["count"],
        body["tokens"].as_array().expect("tokens").len()
    );
    assert_eq!(body["max_model_len"], 32);
    assert_eq!(
        body["token_strs"].as_array().expect("token_strs").len(),
        body["count"].as_u64().expect("count") as usize
    );

    let (status, body) = send_json(
        &router,
        post_json(
            "/tokenize",
            &json!({"messages": [{"role": "user", "content": "hello"}]}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body["count"].as_u64().expect("count") > 0);

    for invalid in [
        json!({}),
        json!({"prompt": "hello", "messages": [{"role": "user", "content": "hello"}]}),
    ] {
        let (status, _) = send_json(&router, post_json("/tokenize", &invalid)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    let (status, _) = send_json(
        &router,
        post_json("/tokenize", &json!({"model": "other", "prompt": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn large_agent_body_respects_the_configured_window() {
    let directory = test_model_dir();
    let data = json!({"prompt":"hello","padding":"x".repeat(2<<20)});
    for (limit, expected) in [(2048, StatusCode::BAD_REQUEST), (524288, StatusCode::OK)] {
        let (state, _receiver) = test_state(&directory, limit);
        let router = build_router_with_state(state);
        let (status, _) = send_json(&router, post_json("/tokenize", &data)).await;
        assert_eq!(status, expected);
    }
}
