// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use kestrel_engine::{FinishReason, GenerateOutput, SamplingParams};
use serde_json::json;

use super::{post_json, send_json, spawn_fake_worker, test_model_dir, test_state};
use crate::http::build_router_with_state;
use crate::tokenizer::TokenizerWrapper;
use crate::tokenizer::test_fixture::{EOS_TOKEN_ID, HELLO_ID, WORLD_ID};

#[tokio::test]
async fn chat_content_arrays_are_flattened_and_null_content_is_accepted() {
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
            tokens: vec![WORLD_ID, EOS_TOKEN_ID],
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
                    {"role": "user", "content": [
                        {"type": "text", "text": "hel"},
                        {"type": "text", "text": "lo"}
                    ]},
                    {"role": "assistant", "content": null}
                ],
                "max_tokens": 4
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body["choices"][0]["message"],
        json!({"role": "assistant", "content": "world"})
    );
    let expected_prompt = concat!(
        "<|im_start|>user\nhello<|im_end|>\n",
        "<|im_start|>assistant\n<|im_end|>\n",
        "<|im_start|>assistant\n"
    );
    let tokenizer = TokenizerWrapper::load(directory.path()).expect("load test tokenizer");
    assert_eq!(
        captured.lock().expect("lock captured requests")[0].prompt,
        tokenizer.encode(expected_prompt).expect("encode prompt")
    );
}

#[tokio::test]
async fn generation_config_defaults_apply_when_request_omits_sampling_fields() {
    let directory = test_model_dir();
    directory.write_json(
        "generation_config.json",
        &json!({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.05}),
    );
    let (state, receiver) = test_state(&directory, 64);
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
    let (status, _body) = send_json(
        &router,
        post_json("/v1/completions", &json!({"prompt": "hello", "seed": 7})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 1.0,
                "seed": 7
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    {
        let requests = captured.lock().expect("lock captured requests");
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].sampling,
            SamplingParams {
                temperature: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.05,
                seed: 7
            }
        );
        assert_eq!(
            requests[1].sampling,
            SamplingParams {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.05,
                seed: 7
            }
        );
    }

    let greedy_dir = test_model_dir();
    greedy_dir.write_json(
        "generation_config.json",
        &json!({"do_sample": false, "temperature": 0.7, "top_p": 0.9, "top_k": 30}),
    );
    let (state, receiver) = test_state(&greedy_dir, 64);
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
    let (status, _body) = send_json(
        &router,
        post_json("/v1/completions", &json!({"prompt": "hello", "seed": 0})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        captured.lock().expect("lock captured requests")[0].sampling,
        SamplingParams::greedy()
    );
}

#[tokio::test]
async fn chat_prompt_exceeding_max_context_returns_bad_request() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 4);
    let router = build_router_with_state(state);

    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("exceeds max_context"),
        "message: {message}"
    );

    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/completions",
            &json!({"prompt": [HELLO_ID, HELLO_ID], "max_tokens": 3}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("exceeds max_context"),
        "message: {message}"
    );
}

#[tokio::test]
async fn responses_report_prefix_cached_prompt_tokens_in_usage() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let _worker = spawn_fake_worker(receiver, |_request| {
        Ok(GenerateOutput {
            tokens: vec![WORLD_ID, EOS_TOKEN_ID],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 3,
        })
    });
    let router = build_router_with_state(state);

    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let prompt_tokens = body["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt tokens");
    assert_eq!(
        body["usage"]["prompt_tokens_details"],
        json!({"cached_tokens": 3})
    );
    assert!(
        prompt_tokens >= 3,
        "cached tokens cannot exceed prompt: {body}"
    );

    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/completions",
            &json!({"prompt": [HELLO_ID], "max_tokens": 4}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["usage"]["prompt_tokens"], 1);
    assert_eq!(
        body["usage"]["prompt_tokens_details"],
        json!({"cached_tokens": 1}),
        "cached_tokens must be clamped to prompt_tokens"
    );
}
