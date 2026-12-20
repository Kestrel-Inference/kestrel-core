// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod fixture;

use std::path::Path;

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode, header};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{Engine, EngineConfig, GenerateRequest, SamplingParams, StageBackend};
use kestrel_serve::{ServeConfig, TokenizerWrapper, build_router};
use serde_json::{Value, json};
use tower::ServiceExt;

use fixture::{EOS_TOKEN_ID, MAX_POSITION_EMBEDDINGS, TempModelDir, resolve_plugin_path};

const MODEL_NAME: &str = "test-model";
const PROMPT_TEXT: &str = "t1 t2 t3";
const PROMPT_TOKENS: [u32; 3] = [1, 2, 3];
const MAX_NEW_TOKENS: usize = 4;
const CHAT_MAX_TOKENS: usize = 2;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 16;
const KV_BLOCKS_OVERRIDE: usize = 32;
const MAX_BATCH: usize = 4;
const RESPONSE_BODY_LIMIT: usize = 1024 * 1024;

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run tools/v3/check_serve.sh"]
fn serve_http_e2e_with_real_engine_and_reference_plugin() {
    let plugin_path = resolve_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built kestrel-backend-cpu cdylib not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu`",
        plugin_path.display()
    );
    let model_dir = TempModelDir::with_fixture();
    let expected_tokens = expected_completion_tokens(model_dir.path(), &plugin_path);
    assert_eq!(
        expected_tokens.len(),
        MAX_NEW_TOKENS,
        "fixture generation should use all max_new_tokens: {expected_tokens:?}"
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    runtime.block_on(run_e2e(&plugin_path, model_dir.path(), &expected_tokens));
}

fn engine_config() -> EngineConfig {
    EngineConfig {
        max_context: MAX_POSITION_EMBEDDINGS,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS_OVERRIDE),
        post_load_vram_reserve_bytes: 512 * 1024 * 1024,
        model_options: Default::default(),
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run tools/v3/check_serve.sh"]
fn serve_http_e2e_two_stage_pipeline_matches_single_stage() {
    let plugin_path = resolve_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built kestrel-backend-cpu cdylib not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu`",
        plugin_path.display()
    );
    let model_dir = TempModelDir::with_fixture();
    let single_tokens = expected_completion_tokens(model_dir.path(), &plugin_path);
    let two_stage_backends = vec![
        single_stage_backend(&plugin_path),
        single_stage_backend(&plugin_path),
    ];
    let mut two_stage_engine =
        Engine::load_stages(&two_stage_backends, model_dir.path(), engine_config())
            .expect("load two-stage reference engine");
    assert_eq!(two_stage_engine.plan().pipeline_size(), 2);
    assert_eq!(two_stage_engine.plan().stages.len(), 2);
    let two_stage_tokens = generate_expected_tokens(&mut two_stage_engine);
    assert_eq!(
        two_stage_tokens, single_tokens,
        "two-stage pipeline tokens must match single-stage tokens"
    );
    let tokenizer = verify_tokenizer_fixture(model_dir.path());
    let expected_text = tokenizer
        .decode(strip_trailing_eos(&two_stage_tokens), true)
        .expect("decode expected tokens");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    runtime.block_on(async {
        let router = build_router(serve_config_for_backends(
            two_stage_backends,
            model_dir.path(),
        ))
        .expect("build two-stage router");
        assert_token_prompt_completion(&router, &two_stage_tokens, &expected_text).await;
        assert_text_prompt_completion(&router, &two_stage_tokens, &expected_text).await;
    });
}

fn single_stage_backend(plugin_path: &Path) -> StageBackend {
    StageBackend {
        plugin_path: plugin_path.to_path_buf(),
        device_index: 0,
    }
}

fn serve_config(plugin_path: &Path, model_dir: &Path) -> ServeConfig {
    let stage_backends = vec![single_stage_backend(plugin_path)];
    serve_config_for_backends(stage_backends, model_dir)
}

fn serve_config_for_backends(stage_backends: Vec<StageBackend>, model_dir: &Path) -> ServeConfig {
    ServeConfig::with_stage_backends(
        stage_backends,
        model_dir,
        MODEL_NAME,
        engine_config(),
        MAX_BATCH,
    )
}

fn expected_completion_tokens(model_dir: &Path, plugin_path: &Path) -> Vec<u32> {
    let mut engine =
        Engine::load(plugin_path, model_dir, engine_config()).expect("load reference engine");
    generate_expected_tokens(&mut engine)
}

fn generate_expected_tokens(engine: &mut Engine) -> Vec<u32> {
    let request = GenerateRequest {
        prompt: PROMPT_TOKENS.to_vec(),
        max_new_tokens: MAX_NEW_TOKENS,
        sampling: SamplingParams::greedy(),
        stop_tokens: vec![EOS_TOKEN_ID],
        session_id: 0,
        thinking_budget: None,
        media: Vec::new(),
    };
    let outputs = engine
        .generate_batch(&[request])
        .expect("generate expected completion");
    assert_eq!(outputs.len(), 1);
    outputs
        .into_iter()
        .next()
        .expect("single generate output")
        .tokens
}

fn verify_tokenizer_fixture(model_dir: &Path) -> TokenizerWrapper {
    let tokenizer = TokenizerWrapper::load(model_dir).expect("load tokenizer wrapper");
    assert_eq!(
        tokenizer.encode(PROMPT_TEXT).expect("encode prompt text"),
        PROMPT_TOKENS
    );
    let raw = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .expect("load raw tokenizer");
    assert_eq!(raw.token_to_id("t0"), Some(EOS_TOKEN_ID));
    tokenizer
}

fn strip_trailing_eos(tokens: &[u32]) -> &[u32] {
    let mut end = tokens.len();
    while end > 0 && tokens[end - 1] == EOS_TOKEN_ID {
        end -= 1;
    }
    &tokens[..end]
}

async fn run_e2e(plugin_path: &Path, model_dir: &Path, expected_tokens: &[u32]) {
    let tokenizer = verify_tokenizer_fixture(model_dir);
    let expected_text = tokenizer
        .decode(strip_trailing_eos(expected_tokens), true)
        .expect("decode expected tokens");
    let router = build_router(serve_config(plugin_path, model_dir)).expect("build router");

    assert_health_and_models(&router).await;
    assert_token_prompt_completion(&router, expected_tokens, &expected_text).await;
    assert_text_prompt_completion(&router, expected_tokens, &expected_text).await;
    assert_chat_completion(&router).await;
    assert_streaming_completion(&router, &expected_text).await;
    assert_streaming_chat_completion(&router).await;
    assert_error_responses(&router).await;

    drop(router);
}

async fn assert_health_and_models(router: &Router) {
    let (status, body) = send_json(router, get_request("/health")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"status": "ok", "model": MODEL_NAME}));

    let (status, body) = send_json(router, get_request("/v1/models")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "list");
    let models = body["data"].as_array().expect("models data array");
    assert!(
        models.iter().any(|model| model["id"] == MODEL_NAME),
        "models list missing {MODEL_NAME}: {body}"
    );
}

async fn assert_token_prompt_completion(
    router: &Router,
    expected_tokens: &[u32],
    expected_text: &str,
) {
    let request = post_json(
        "/v1/completions",
        &completion_request_body(json!(PROMPT_TOKENS)),
    );
    let (status, body) = send_json(router, request).await;
    assert_completion_response(&body, status, expected_tokens, expected_text);
}

async fn assert_text_prompt_completion(
    router: &Router,
    expected_tokens: &[u32],
    expected_text: &str,
) {
    let request = post_json(
        "/v1/completions",
        &completion_request_body(json!(PROMPT_TEXT)),
    );
    let (status, body) = send_json(router, request).await;
    assert_completion_response(&body, status, expected_tokens, expected_text);
}

fn completion_request_body(prompt: Value) -> Value {
    json!({
        "model": MODEL_NAME,
        "prompt": prompt,
        "max_tokens": MAX_NEW_TOKENS,
        "temperature": 0.0,
    })
}

fn assert_completion_response(
    body: &Value,
    status: StatusCode,
    expected_tokens: &[u32],
    expected_text: &str,
) {
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["model"], MODEL_NAME);
    let id = body["id"].as_str().expect("completion id string");
    assert!(id.starts_with("cmpl-"), "unexpected completion id: {id}");
    assert!(body["created"].is_u64());

    let choice = &body["choices"][0];
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["logprobs"], Value::Null);
    assert_eq!(choice["text"], expected_text);
    let finish_reason = choice["finish_reason"].as_str().expect("finish_reason");
    assert!(
        matches!(finish_reason, "length" | "stop"),
        "unexpected finish_reason: {finish_reason}"
    );
    assert_eq!(
        body["usage"],
        json!({
            "prompt_tokens": PROMPT_TOKENS.len(),
            "completion_tokens": expected_tokens.len(),
            "total_tokens": PROMPT_TOKENS.len() + expected_tokens.len(),
        })
    );
}

async fn assert_chat_completion(router: &Router) {
    let request = post_json(
        "/v1/chat/completions",
        &json!({
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": PROMPT_TEXT}],
            "max_tokens": CHAT_MAX_TOKENS,
            "temperature": 0.0,
        }),
    );
    let (status, body) = send_json(router, request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], MODEL_NAME);
    let id = body["id"].as_str().expect("chat completion id string");
    assert!(id.starts_with("chatcmpl-"), "unexpected chat id: {id}");
    assert!(body["created"].is_u64());

    let choice = &body["choices"][0];
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["message"]["role"], "assistant");
    assert!(choice["message"]["content"].is_string());
    let finish_reason = choice["finish_reason"].as_str().expect("finish_reason");
    assert!(
        matches!(finish_reason, "length" | "stop"),
        "unexpected finish_reason: {finish_reason}"
    );

    let completion_tokens = u64::try_from(CHAT_MAX_TOKENS).expect("chat max tokens fit u64");
    let usage = &body["usage"];
    let prompt_tokens = usage["prompt_tokens"]
        .as_u64()
        .expect("prompt_tokens number");
    assert!(prompt_tokens > 0);
    assert_eq!(usage["completion_tokens"].as_u64(), Some(completion_tokens));
    assert_eq!(
        usage["total_tokens"].as_u64(),
        Some(prompt_tokens + completion_tokens)
    );
}

async fn assert_streaming_completion(router: &Router, expected_text: &str) {
    let body = completion_request_body(json!(PROMPT_TOKENS));
    let (unary_status, unary) = send_json(router, post_json("/v1/completions", &body)).await;
    assert_eq!(unary_status, StatusCode::OK);
    let unary_text = unary["choices"][0]["text"]
        .as_str()
        .expect("unary completion text");
    let unary_finish = unary["choices"][0]["finish_reason"]
        .as_str()
        .expect("unary completion finish_reason");
    assert_eq!(unary_text, expected_text);

    let request = post_json("/v1/completions", &enable_stream_with_usage(body));
    let (status, headers, bytes) = send_raw(router, request).await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let frames = parse_sse(&bytes);
    assert!(
        frames.len() >= 2,
        "stream must emit at least the final chunk and usage chunk"
    );
    let id = frames[0]["id"].as_str().expect("completion chunk id");
    assert!(id.starts_with("cmpl-"), "unexpected completion id: {id}");
    let created = frames[0]["created"].as_u64().expect("completion created");
    for frame in &frames {
        assert_eq!(frame["object"], "text_completion");
        assert_eq!(frame["model"], MODEL_NAME);
        assert_eq!(frame["id"], id);
        assert_eq!(frame["created"], created);
    }
    let usage_frame = frames.last().expect("completion usage chunk");
    assert_eq!(usage_frame["choices"], json!([]));
    assert_eq!(usage_frame["usage"], unary["usage"]);
    let chunks = &frames[..frames.len() - 1];
    for chunk in chunks {
        assert_eq!(chunk["choices"][0]["index"], 0);
        assert_eq!(chunk["choices"][0]["logprobs"], Value::Null);
    }
    let final_frame = chunks.last().expect("final completion chunk");
    assert_eq!(final_frame["choices"][0]["text"], "");
    assert_eq!(
        final_frame["choices"][0]["finish_reason"].as_str(),
        Some(unary_finish)
    );
    for frame in &chunks[..chunks.len() - 1] {
        assert_eq!(frame["choices"][0]["finish_reason"], Value::Null);
    }
    let streamed_text: String = chunks
        .iter()
        .filter_map(|frame| frame["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(streamed_text, unary_text);
}

async fn assert_streaming_chat_completion(router: &Router) {
    let body = json!({
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": PROMPT_TEXT}],
        "max_tokens": CHAT_MAX_TOKENS,
        "temperature": 0.0,
    });
    let (unary_status, unary) = send_json(router, post_json("/v1/chat/completions", &body)).await;
    assert_eq!(unary_status, StatusCode::OK);
    let unary_content = unary["choices"][0]["message"]["content"]
        .as_str()
        .expect("unary chat content");
    let unary_finish = unary["choices"][0]["finish_reason"]
        .as_str()
        .expect("unary chat finish_reason");

    let request = post_json("/v1/chat/completions", &enable_stream_with_usage(body));
    let (status, headers, bytes) = send_raw(router, request).await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let frames = parse_sse(&bytes);
    assert!(
        frames.len() >= 3,
        "chat stream must emit role, final, and usage chunks"
    );
    let id = frames[0]["id"].as_str().expect("chat chunk id");
    assert!(id.starts_with("chatcmpl-"), "unexpected chat id: {id}");
    let created = frames[0]["created"].as_u64().expect("chat created");
    for frame in &frames {
        assert_eq!(frame["object"], "chat.completion.chunk");
        assert_eq!(frame["model"], MODEL_NAME);
        assert_eq!(frame["id"], id);
        assert_eq!(frame["created"], created);
    }
    let usage_frame = frames.last().expect("chat usage chunk");
    assert_eq!(usage_frame["choices"], json!([]));
    assert_eq!(usage_frame["usage"], unary["usage"]);
    let chunks = &frames[..frames.len() - 1];
    for chunk in chunks {
        assert_eq!(chunk["choices"][0]["index"], 0);
    }
    assert_eq!(
        chunks[0]["choices"][0]["delta"],
        json!({"role": "assistant"})
    );
    let final_frame = chunks.last().expect("final chat chunk");
    assert_eq!(final_frame["choices"][0]["delta"], json!({}));
    assert_eq!(
        final_frame["choices"][0]["finish_reason"].as_str(),
        Some(unary_finish)
    );
    let streamed_content: String = chunks
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(streamed_content, unary_content);
}

fn enable_stream_with_usage(mut body: Value) -> Value {
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    body
}

fn parse_sse(bytes: &[u8]) -> Vec<Value> {
    let text = std::str::from_utf8(bytes).expect("SSE body must be UTF-8");
    assert!(
        text.ends_with("data: [DONE]\n\n"),
        "SSE body must end with DONE: {text:?}"
    );
    let mut frames = Vec::new();
    let mut done = false;
    for frame in text.split("\n\n").filter(|frame| !frame.is_empty()) {
        let data = frame
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("SSE frame missing data prefix: {frame:?}"));
        if data == "[DONE]" {
            assert!(!done, "duplicate DONE frame");
            done = true;
            continue;
        }
        assert!(!done, "SSE data after DONE: {data:?}");
        frames.push(
            serde_json::from_str(data)
                .unwrap_or_else(|error| panic!("decode SSE JSON {data:?}: {error}")),
        );
    }
    assert!(done, "missing DONE frame");
    frames
}

fn assert_sse_headers(headers: &HeaderMap) {
    assert_eq!(
        headers
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("text/event-stream")
    );
    assert_eq!(
        headers
            .get(header::CACHE_CONTROL)
            .and_then(|value| value.to_str().ok()),
        Some("no-cache")
    );
}

async fn send_raw(router: &Router, request: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let response = router
        .clone()
        .oneshot(request)
        .await
        .expect("route response");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = axum::body::to_bytes(response.into_body(), RESPONSE_BODY_LIMIT)
        .await
        .expect("read response body");
    (status, headers, bytes.to_vec())
}

async fn assert_error_responses(router: &Router) {
    let request = post_json(
        "/v1/completions",
        &json!({
            "model": "other-model",
            "prompt": PROMPT_TOKENS,
            "max_tokens": MAX_NEW_TOKENS,
        }),
    );
    let (status, body) = send_json(router, request).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        body,
        json!({
            "error": {
                "message": "model not found",
                "type": "invalid_request_error",
                "code": "model_not_found",
            }
        })
    );

    let request = post_json(
        "/v1/chat/completions",
        &json!({
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": PROMPT_TEXT}],
            "stream": true,
            "top_p": 0.0,
        }),
    );
    let (status, body) = send_json(router, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request");
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(message.contains("top_p"), "message: {message}");

    let request = post_json(
        "/v1/completions",
        &json!({
            "model": MODEL_NAME,
            "prompt": PROMPT_TOKENS,
            "top_p": 0.0,
        }),
    );
    let (status, body) = send_json(router, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request");
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(message.contains("top_p"), "message: {message}");

    let (status, body) = send_json(router, post_raw("/v1/completions", "{not json")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].is_object());
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request");
    assert!(body["error"]["message"].is_string());

    let request = post_json(
        "/v1/completions",
        &json!({
            "model": MODEL_NAME,
            "prompt": PROMPT_TOKENS,
            "stream_options": {"include_usage": true},
        }),
    );
    let (status, body) = send_json(router, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request");
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(message.contains("stream_options"), "message: {message}");
}

fn get_request(uri: &str) -> Request<Body> {
    Request::builder()
        .method(Method::GET)
        .uri(uri)
        .body(Body::empty())
        .expect("build GET request")
}

fn post_json(uri: &str, body: &Value) -> Request<Body> {
    let bytes = serde_json::to_vec(body).expect("serialize request body");
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(bytes))
        .expect("build POST request")
}

fn post_raw(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("build POST request")
}

async fn send_json(router: &Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = router
        .clone()
        .oneshot(request)
        .await
        .expect("route response");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), RESPONSE_BODY_LIMIT)
        .await
        .expect("read response body");
    let body = serde_json::from_slice(&bytes).expect("decode response JSON");
    (status, body)
}
