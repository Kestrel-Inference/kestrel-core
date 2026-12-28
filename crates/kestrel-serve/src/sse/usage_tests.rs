// SPDX-License-Identifier: Apache-2.0

use axum::http::StatusCode;
use kestrel_engine::{FinishReason, GenerateOutput};
use serde_json::{Value, json};

use super::tests::{
    assert_sse_headers, concatenated_chat_content, concatenated_completion_text, parse_sse,
    send_stream, spawn_fake_streaming_worker,
};
use crate::http::build_router_with_state;
use crate::http::tests::{post_json, send_json, test_model_dir, test_state};
use crate::tokenizer::TokenizerWrapper;
use crate::tokenizer::test_fixture::{EOS_TOKEN_ID, HELLO_ID, WORLD_ID};

fn assert_usage_frame(
    frame: &Value,
    object: &str,
    id: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) {
    assert_eq!(frame["object"], object);
    assert_eq!(frame["id"], id);
    assert_eq!(frame["model"], "test-model");
    assert!(frame["created"].is_u64());
    assert_eq!(frame["choices"], json!([]));
    assert_eq!(
        frame["usage"],
        json!({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": 0}
        })
    );
}

fn assert_chunks_without_usage(frames: &[Value]) {
    for frame in frames {
        assert!(frame.get("usage").is_none(), "unexpected usage: {frame}");
        assert!(
            !frame["choices"]
                .as_array()
                .expect("choices array")
                .is_empty(),
            "chunk without choices: {frame}"
        );
    }
}

#[tokio::test]
async fn completion_stream_include_usage_emits_usage_chunk_before_done() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 32);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming job must carry a token channel");
        let tokens = [HELLO_ID, WORLD_ID, EOS_TOKEN_ID];
        for token in tokens {
            sender.send(token).expect("send token");
        }
        Ok(GenerateOutput {
            tokens: tokens.to_vec(),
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
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        ),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 4);
    assert_eq!(concatenated_completion_text(&frames), "hello world");
    assert_eq!(frames[2]["choices"][0]["text"], "");
    assert_eq!(frames[2]["choices"][0]["finish_reason"], "stop");
    assert_usage_frame(&frames[3], "text_completion", "cmpl-0", 1, 3);
    assert_chunks_without_usage(&frames[..3]);
}

#[tokio::test]
async fn chat_stream_include_usage_emits_usage_chunk_before_done() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming job must carry a token channel");
        let tokens = [HELLO_ID, WORLD_ID, EOS_TOKEN_ID];
        for token in tokens {
            sender.send(token).expect("send token");
        }
        Ok(GenerateOutput {
            tokens: tokens.to_vec(),
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let expected_prompt = concat!(
        "<|im_start|>user\nhello<|im_end|>\n",
        "<|im_start|>assistant\n"
    );
    let prompt_tokens = TokenizerWrapper::load(directory.path())
        .expect("load tokenizer")
        .encode(expected_prompt)
        .expect("encode expected prompt")
        .len();

    let (status, headers, body) = send_stream(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        ),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 5);
    assert_eq!(concatenated_chat_content(&frames), "hello world");
    assert_eq!(frames[3]["choices"][0]["delta"], json!({}));
    assert_eq!(frames[3]["choices"][0]["finish_reason"], "stop");
    assert_usage_frame(
        &frames[4],
        "chat.completion.chunk",
        "chatcmpl-0",
        prompt_tokens,
        3,
    );
    assert_chunks_without_usage(&frames[..4]);
}

#[tokio::test]
async fn stream_options_include_usage_false_omits_usage_chunk() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming job must carry a token channel");
        let tokens = [HELLO_ID, WORLD_ID, EOS_TOKEN_ID];
        for token in tokens {
            sender.send(token).expect("send token");
        }
        Ok(GenerateOutput {
            tokens: tokens.to_vec(),
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);

    let payloads = [
        (
            "/v1/completions",
            json!({
                "prompt": [HELLO_ID],
                "max_tokens": 4,
                "stream": true,
                "stream_options": {"include_usage": false}
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
                "stream": true,
                "stream_options": {"include_usage": false}
            }),
        ),
    ];
    for (uri, payload) in payloads {
        let (status, headers, body) = send_stream(&router, post_json(uri, &payload)).await;
        assert_eq!(status, StatusCode::OK);
        assert_sse_headers(&headers);
        let (frames, done) = parse_sse(&body);
        assert!(done);
        assert_chunks_without_usage(&frames);
        let final_frame = frames.last().expect("final chunk");
        assert_eq!(final_frame["choices"][0]["finish_reason"], "stop");
    }
}

#[tokio::test]
async fn user_stop_stream_include_usage_reports_stop_reason_and_raw_completion_tokens() {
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
                "stop": ["zzz", "lo w"],
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        ),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 4);
    assert_eq!(concatenated_completion_text(&frames), "hel");
    assert_eq!(frames[2]["choices"][0]["text"], "");
    assert_eq!(frames[2]["choices"][0]["finish_reason"], "stop");
    assert_usage_frame(&frames[3], "text_completion", "cmpl-0", 1, 2);
    assert_chunks_without_usage(&frames[..3]);
}

#[tokio::test]
async fn unary_and_streaming_stop_truncation_share_text_finish_and_usage_semantics() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let tokens = [HELLO_ID, WORLD_ID, EOS_TOKEN_ID];
        if let Some(sender) = token_tx {
            for token in tokens {
                sender.send(token).expect("send token");
            }
        }
        Ok(GenerateOutput {
            tokens: tokens.to_vec(),
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let payload = json!({
        "prompt": [HELLO_ID],
        "max_tokens": 4,
        "stop": ["lo w"]
    });

    let (status, unary) = send_json(&router, post_json("/v1/completions", &payload)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(unary["choices"][0]["text"], "hel");
    assert_eq!(unary["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        unary["usage"],
        json!({
            "prompt_tokens": 1,
            "completion_tokens": 3,
            "total_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 0}
        })
    );

    let mut stream_payload = payload;
    stream_payload["stream"] = json!(true);
    stream_payload["stream_options"] = json!({"include_usage": true});
    let (status, headers, body) =
        send_stream(&router, post_json("/v1/completions", &stream_payload)).await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(
        concatenated_completion_text(&frames),
        unary["choices"][0]["text"].as_str().expect("unary text")
    );
    let final_chunk = &frames[frames.len() - 2];
    assert_eq!(
        final_chunk["choices"][0]["finish_reason"],
        unary["choices"][0]["finish_reason"]
    );
    let usage_frame = frames.last().expect("usage chunk");
    assert_eq!(usage_frame["choices"], json!([]));
    assert_eq!(usage_frame["usage"], unary["usage"]);
}

#[tokio::test]
async fn completion_stream_zero_tokens_include_usage_emits_zero_completion_tokens() {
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
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        ),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0]["choices"][0]["finish_reason"], "length");
    assert_usage_frame(&frames[1], "text_completion", "cmpl-0", 1, 0);
}

#[tokio::test]
async fn streaming_error_with_include_usage_emits_error_without_usage_chunk() {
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
                "stream": true,
                "stream_options": {"include_usage": true}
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
    assert!(frames[0].get("usage").is_none());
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
    assert!(frames[1].get("usage").is_none());
}

#[tokio::test]
async fn streaming_usage_reports_prefix_cached_prompt_tokens() {
    let directory = test_model_dir();
    let (state, receiver) = test_state(&directory, 64);
    let _worker = spawn_fake_streaming_worker(receiver, |_request, token_tx| {
        let sender = token_tx.expect("streaming job must carry a token channel");
        let tokens = [HELLO_ID, WORLD_ID, EOS_TOKEN_ID];
        for token in tokens {
            sender.send(token).expect("send token");
        }
        Ok(GenerateOutput {
            tokens: tokens.to_vec(),
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 4,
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
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_sse_headers(&headers);
    let (frames, done) = parse_sse(&body);
    assert!(done);
    let usage = &frames.last().expect("usage frame")["usage"];
    let prompt_tokens = usage["prompt_tokens"].as_u64().expect("prompt tokens");
    assert_eq!(usage["prompt_tokens_details"], json!({"cached_tokens": 4}));
    assert!(
        prompt_tokens >= 4,
        "cached tokens cannot exceed prompt: {usage}"
    );
}
