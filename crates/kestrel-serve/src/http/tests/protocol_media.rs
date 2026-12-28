// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use kestrel_engine::{FinishReason, GenerateOutput};
use kestrel_model_protocol::{ChatMediaPlan, ChatRenderResult, ModelInfo};
use serde_json::json;
use tower::ServiceExt;

use super::fake::{fake_info, state_with_fake};
use super::{post_json, send_json, spawn_fake_worker};
use crate::http::build_router_with_state;

fn ppm_data_url() -> String {
    use base64::Engine as _;
    let ppm = b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00";
    format!(
        "data:image/x-portable-pixmap;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(ppm)
    )
}

fn image_chat_body(stream: bool) -> serde_json::Value {
    json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": ppm_data_url()}}
            ]
        }],
        "max_tokens": 4,
        "stream": stream
    })
}

fn valid_media_plan() -> ChatMediaPlan {
    ChatMediaPlan {
        media_index: 0,
        kind: 0,
        token_offset: 1,
        token_count: 3,
        grid_t: 1,
        grid_h: 1,
        grid_w: 1,
        visual_token_positions: vec![2],
    }
}

fn vision_info() -> ModelInfo {
    ModelInfo {
        capabilities: vec!["vision".to_string()],
        ..fake_info()
    }
}

#[tokio::test]
async fn chat_completion_image_data_url_forwards_media_to_engine() {
    let fake =
        super::fake::FakeProtocol::new(vision_info()).with_chat_render_result(ChatRenderResult {
            tokens: vec![31, 32, 33, 34],
            open_thinking: false,
            thinking_budget_max: None,
            thinking_close_token_id: None,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            media: vec![valid_media_plan()],
        });
    let (state, receiver, capture) = state_with_fake(fake, "test-model", 64);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_for_worker = Arc::clone(&captured);
    let _worker = spawn_fake_worker(receiver, move |request| {
        captured_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![10],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json("/v1/chat/completions", &image_chat_body(false)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(body["usage"]["prompt_tokens"], 4);

    let requests = captured.lock().expect("lock captured requests");
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.prompt, vec![31, 32, 33, 34]);
    assert_eq!(request.media.len(), 1);
    let media = &request.media[0];
    assert_eq!(media.media_index, 0);
    assert_eq!(media.kind, 0);
    assert_eq!(media.width, 2);
    assert_eq!(media.height, 1);
    assert_eq!(media.frame_count, 1);
    assert_eq!(media.pixels, vec![255, 0, 0, 0, 255, 0]);
    assert_eq!(media.token_offset, 1);
    assert_eq!(media.token_count, 3);
    assert_eq!(media.grid_h, 1);
    assert_eq!(media.grid_w, 1);
    assert_eq!(media.visual_token_positions, vec![2]);
    assert_eq!(
        media.content_hash,
        kestrel_model_protocol::fnv1a_64_rgb_image(2, 1, &media.pixels)
    );

    let capture = capture.lock().expect("lock fake capture");
    assert_eq!(capture.chat_media_requests.len(), 1);
    let (sanitized, infos) = &capture.chat_media_requests[0];
    assert_eq!(infos.len(), 1);
    assert_eq!(infos[0].media_index, 0);
    assert_eq!(infos[0].width, 2);
    assert_eq!(infos[0].height, 1);
    assert_eq!(infos[0].frame_count, 1);
    let content = sanitized["messages"][0]["content"]
        .as_array()
        .expect("content array");
    assert_eq!(content[0], json!({"type": "text", "text": "describe"}));
    assert_eq!(
        content[1],
        json!({"type": "text", "text": crate::media_parse::MEDIA_PLACEHOLDER})
    );
    let parser_request = capture.parser_options[0]
        .request
        .as_ref()
        .expect("parser request");
    assert_eq!(
        parser_request["messages"][0]["content"][1]["type"],
        json!("image_url")
    );
}

#[tokio::test]
async fn chat_completion_image_rejects_non_vision_model_before_fetch() {
    let fake = super::fake::FakeProtocol::new(fake_info());
    let (state, _receiver, capture) = state_with_fake(fake, "test-model", 64);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json(
            "/v1/chat/completions",
            &json!({
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "image_url",
                        "image_url": {"url": "http://127.0.0.1:1/a.png"}
                    }]
                }],
                "max_tokens": 4
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(message.contains("vision"), "{message}");
    assert!(
        capture
            .lock()
            .expect("lock fake capture")
            .chat_media_requests
            .is_empty()
    );
}

#[tokio::test]
async fn chat_completion_image_rejects_invalid_media_plan() {
    let mut bad_plan = valid_media_plan();
    bad_plan.token_offset = 4;
    bad_plan.token_count = 2;
    let fake =
        super::fake::FakeProtocol::new(vision_info()).with_chat_render_result(ChatRenderResult {
            tokens: vec![31, 32, 33, 34],
            open_thinking: false,
            thinking_budget_max: None,
            thinking_close_token_id: None,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            media: vec![bad_plan],
        });
    let (state, _receiver, capture) = state_with_fake(fake, "test-model", 64);
    let router = build_router_with_state(state);
    let (status, body) = send_json(
        &router,
        post_json("/v1/chat/completions", &image_chat_body(false)),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(message.contains("media plan"), "{message}");
    assert_eq!(
        capture
            .lock()
            .expect("lock fake capture")
            .chat_media_requests
            .len(),
        1
    );
}

#[tokio::test]
async fn chat_completion_image_streaming_forwards_media() {
    let fake =
        super::fake::FakeProtocol::new(vision_info()).with_chat_render_result(ChatRenderResult {
            tokens: vec![31, 32, 33, 34],
            open_thinking: false,
            thinking_budget_max: None,
            thinking_close_token_id: None,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            media: vec![valid_media_plan()],
        });
    let (state, receiver, _capture) = state_with_fake(fake, "test-model", 64);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_for_worker = Arc::clone(&captured);
    let _worker = spawn_fake_worker(receiver, move |request| {
        captured_for_worker
            .lock()
            .expect("lock captured requests")
            .push(request.clone());
        Ok(GenerateOutput {
            tokens: vec![10],
            finish_reason: FinishReason::StopToken,
            cached_prompt_tokens: 0,
        })
    });
    let router = build_router_with_state(state);
    let response = router
        .oneshot(post_json("/v1/chat/completions", &image_chat_body(true)))
        .await
        .expect("stream response");
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("stream body");
    let body = String::from_utf8(bytes.to_vec()).expect("utf8 stream");
    assert!(body.contains("data: [DONE]"), "body: {body}");
    let requests = captured.lock().expect("lock captured requests");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].media.len(), 1);
    assert_eq!(requests[0].media[0].pixels, vec![255, 0, 0, 0, 255, 0]);
}
