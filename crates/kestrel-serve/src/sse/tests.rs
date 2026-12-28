// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode, header};
use kestrel_engine::{FinishReason, GenerateOutput, GenerateRequest};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

use crate::http::build_router_with_state;
use crate::http::tests::{post_json, test_model_dir, test_state};
use crate::tokenizer::test_fixture::{EOS_TOKEN_ID, HELLO_ID, WORLD_ID};
use crate::worker::{Job, JobResult};

const RESPONSE_BODY_LIMIT: usize = 1024 * 1024;

pub(super) fn spawn_fake_streaming_worker(
    mut receiver: mpsc::UnboundedReceiver<Job>,
    mut respond: impl FnMut(&GenerateRequest, Option<&mpsc::UnboundedSender<u32>>) -> JobResult
    + Send
    + 'static,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            let result = respond(&job.request, job.token_tx.as_ref());
            let _ = job.reply.send(result);
        }
    })
}

pub(super) async fn send_stream(
    router: &Router,
    request: Request<Body>,
) -> (StatusCode, HeaderMap, String) {
    let response = router
        .clone()
        .oneshot(request)
        .await
        .expect("route response");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = axum::body::to_bytes(response.into_body(), RESPONSE_BODY_LIMIT)
        .await
        .expect("read SSE response body");
    let body = String::from_utf8(bytes.to_vec()).expect("SSE body must be UTF-8");
    (status, headers, body)
}

pub(super) fn assert_sse_headers(headers: &HeaderMap) {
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

pub(super) fn parse_sse(body: &str) -> (Vec<Value>, bool) {
    assert!(
        body.ends_with("data: [DONE]\n\n"),
        "SSE body must end with DONE: {body:?}"
    );
    let mut frames = Vec::new();
    let mut done = false;
    for frame in body.split("\n\n").filter(|frame| !frame.is_empty()) {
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
    (frames, done)
}

pub(super) fn concatenated_completion_text(frames: &[Value]) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["text"].as_str())
        .collect()
}

pub(super) fn concatenated_chat_content(frames: &[Value]) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect()
}

#[tokio::test]
async fn completion_stream_emits_text_chunks_final_chunk_and_done() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 32);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_for_worker = Arc::clone(&captured);
    let _worker = spawn_fake_streaming_worker(receiver, move |request, token_tx| {
        captured_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        let sender = token_tx.expect("streaming job must carry a token channel");
        for token in [HELLO_ID, WORLD_ID, EOS_TOKEN_ID] {
            sender.send(token).expect("send token");
        }
        Ok(GenerateOutput {
            tokens: vec![HELLO_ID, WORLD_ID, EOS_TOKEN_ID],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);

    let (status, headers, body) = send_stream(
        &router,
        post_json(
            "/v1/completions",
            &json!({
                "prompt": [HELLO_ID],
                "max_tokens": 4,
                "stream": true
            }),
        ),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 3);
    for frame in &frames {
        assert_eq!(frame["id"], "cmpl-0");
        assert_eq!(frame["object"], "text_completion");
        assert_eq!(frame["model"], "test-model");
        assert!(frame["created"].is_u64());
    }
    assert_eq!(
        frames[0]["choices"],
        json!([{
            "text": "hello",
            "index": 0,
            "logprobs": null,
            "finish_reason": null
        }])
    );
    assert_eq!(
        frames[1]["choices"],
        json!([{
            "text": " world",
            "index": 0,
            "logprobs": null,
            "finish_reason": null
        }])
    );
    assert_eq!(
        frames[2]["choices"],
        json!([{
            "text": "",
            "index": 0,
            "logprobs": null,
            "finish_reason": "stop"
        }])
    );
    assert_eq!(concatenated_completion_text(&frames), "hello world");

    let requests = captured.lock().expect("lock captured requests");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].prompt, vec![HELLO_ID]);
    assert_eq!(requests[0].max_new_tokens, 4);
    assert_eq!(requests[0].stop_tokens, vec![EOS_TOKEN_ID]);
}

#[tokio::test]
async fn chat_stream_emits_role_content_and_final_chunks() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming job must carry a token channel");
        for token in [HELLO_ID, WORLD_ID, EOS_TOKEN_ID] {
            sender.send(token).expect("send token");
        }
        Ok(GenerateOutput {
            tokens: vec![HELLO_ID, WORLD_ID, EOS_TOKEN_ID],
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
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
                "stream": true
            }),
        ),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 4);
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
            "delta": {"content": "hello"},
            "finish_reason": null
        }])
    );
    assert_eq!(
        frames[2]["choices"],
        json!([{
            "index": 0,
            "delta": {"content": " world"},
            "finish_reason": null
        }])
    );
    assert_eq!(
        frames[3]["choices"],
        json!([{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }])
    );
    assert_eq!(concatenated_chat_content(&frames), "hello world");
}

#[tokio::test]
async fn completion_stream_truncates_at_user_stop_string() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming job must carry a token channel");
        for token in [HELLO_ID, WORLD_ID] {
            sender.send(token).expect("send token");
        }
        Ok(GenerateOutput {
            tokens: vec![HELLO_ID, WORLD_ID],
            finish_reason: FinishReason::Length,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);

    let (status, headers, body) = send_stream(
        &router,
        post_json(
            "/v1/completions",
            &json!({
                "prompt": [HELLO_ID],
                "max_tokens": 4,
                "stop": ["lo w"],
                "stream": true
            }),
        ),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(concatenated_completion_text(&frames), "hel");
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0]["choices"][0]["text"], "he");
    assert_eq!(frames[1]["choices"][0]["text"], "l");
    let final_frame = frames.last().expect("final chunk");
    assert_eq!(final_frame["choices"][0]["text"], "");
    assert_eq!(final_frame["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn completion_stream_reports_worker_error_as_sse_error_event() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 32);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming job must carry a token channel");
        sender.send(HELLO_ID).expect("send token");
        Err("engine exploded".to_string())
    });
    let router = build_router_with_state(state);

    let (status, headers, body) = send_stream(
        &router,
        post_json(
            "/v1/completions",
            &json!({
                "prompt": [HELLO_ID],
                "max_tokens": 4,
                "stream": true
            }),
        ),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0]["choices"][0]["text"], "hello");
    assert_eq!(
        frames[1],
        json!({
            "error": {
                "message": "engine exploded",
                "type": "server_error",
                "code": null
            }
        })
    );
}

#[tokio::test]
async fn completion_stream_zero_tokens_emits_length_final_chunk() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 32);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, _token_tx| {
        Ok(GenerateOutput {
            tokens: Vec::new(),
            finish_reason: FinishReason::Length,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);

    let (status, headers, body) = send_stream(
        &router,
        post_json(
            "/v1/completions",
            &json!({
                "prompt": [HELLO_ID],
                "max_tokens": 0,
                "stream": true
            }),
        ),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 1);
    assert_eq!(
        frames[0]["choices"],
        json!([{
            "text": "",
            "index": 0,
            "logprobs": null,
            "finish_reason": "length"
        }])
    );
}

#[tokio::test]
async fn streaming_validation_errors_return_json_bad_request() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state);

    let response = router
        .clone()
        .oneshot(post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hello"}],
                "top_p": 0.0,
                "stream": true
            }),
        ))
        .await
        .expect("route response");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(response.into_body(), RESPONSE_BODY_LIMIT)
        .await
        .expect("read error body");
    let body: Value = serde_json::from_slice(&bytes).expect("decode JSON error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request");
    assert!(
        body["error"]["message"]
            .as_str()
            .expect("error message")
            .contains("top_p")
    );
}
