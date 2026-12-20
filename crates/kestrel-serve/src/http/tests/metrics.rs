// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::metrics::{ExpertOffloadTelemetry, KvTierTelemetry};
use kestrel_engine::SpecDecodeStats;

const METRICS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";
const TEST_MODEL: &str = "test-model";

async fn metrics_response(router: &Router) -> (StatusCode, String, String) {
    let response = router
        .clone()
        .oneshot(get_request("/metrics"))
        .await
        .expect("metrics route response");
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read metrics body");
    let body = String::from_utf8(bytes.to_vec()).expect("metrics body utf-8");
    (status, content_type, body)
}

#[tokio::test]
async fn metrics_route_returns_prometheus_text_with_zero_counters() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state);

    let (status, content_type, body) = metrics_response(&router).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, METRICS_CONTENT_TYPE);
    assert!(body.ends_with('\n'));

    for metric in [
        "kestrel_spec_decode_draft_tokens_total",
        "kestrel_spec_decode_draft_accepted_total",
        "kestrel_spec_decode_verified_tokens_total",
        "kestrel_spec_decode_delivered_tokens_total",
        "kestrel_spec_decode_trimmed_tokens_total",
        "kestrel_spec_decode_rounds_total",
    ] {
        assert!(body.contains(&format!("# HELP {metric} ")));
        assert!(body.contains(&format!("# TYPE {metric} counter\n")));
        assert!(body.contains(&format!("{metric}{{model=\"{TEST_MODEL}\"}} 0\n")));
    }
    assert!(body.contains("# HELP kestrel_spec_decode_accept_ratio "));
    assert!(body.contains("# TYPE kestrel_spec_decode_accept_ratio gauge\n"));
    assert!(body.contains(&format!(
        "kestrel_spec_decode_accept_ratio{{model=\"{TEST_MODEL}\"}} 0.000000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_requests_total{{model=\"{TEST_MODEL}\"}} 0\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_queue_wait_seconds_count{{model=\"{TEST_MODEL}\"}} 0\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_queue_wait_seconds_sum{{model=\"{TEST_MODEL}\"}} 0.000000000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_queue_wait_seconds_max{{model=\"{TEST_MODEL}\"}} 0.000000000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_itl_seconds_count{{model=\"{TEST_MODEL}\"}} 0\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_itl_seconds_sum{{model=\"{TEST_MODEL}\"}} 0.000000000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_itl_seconds_max{{model=\"{TEST_MODEL}\"}} 0.000000000\n"
    )));
    assert!(body.contains("# HELP kestrel_scheduler_policy "));
    assert!(body.contains("# TYPE kestrel_scheduler_policy gauge\n"));
    assert!(body.contains(&format!(
        "kestrel_scheduler_policy{{model=\"{TEST_MODEL}\",policy=\"lpm\"}} 1\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_policy{{model=\"{TEST_MODEL}\",policy=\"fcfs\"}} 0\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_conservativeness{{model=\"{TEST_MODEL}\"}} 1.000000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_queue_depth{{model=\"{TEST_MODEL}\"}} 0\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_admission_deferred_total{{model=\"{TEST_MODEL}\"}} 0\n"
    )));
    assert!(!body.contains("kestrel_expert_cache_"));
    assert!(!body.contains("kestrel_kv_tier_"));
}

#[tokio::test]
async fn metrics_route_reports_expert_offload_stats_when_enabled_and_clears_when_disabled() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state.clone());
    let stats = ExpertOffloadTelemetry {
        hits: 11,
        misses: 7,
        uploads: 5,
        evictions: 3,
        upload_bytes: 4096,
        cpu_fallbacks: 2,
        resident_slots: 4,
        max_slots: 8,
    };
    state.metrics.update_expert_offload(Some(stats));
    assert_eq!(state.metrics.expert_offload_snapshot(), Some(stats));

    let (status, content_type, body) = metrics_response(&router).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, METRICS_CONTENT_TYPE);
    assert_eq!(body.lines().count(), 110);
    for metric in [
        "kestrel_expert_cache_enabled",
        "kestrel_expert_cache_slots",
        "kestrel_expert_cache_resident_slots",
        "kestrel_expert_cache_hits_total",
        "kestrel_expert_cache_misses_total",
        "kestrel_expert_cache_uploads_total",
        "kestrel_expert_cache_evictions_total",
        "kestrel_expert_cache_upload_bytes_total",
        "kestrel_expert_cache_cpu_fallbacks_total",
    ] {
        assert!(body.contains(&format!("# HELP {metric} ")));
        assert!(body.contains(&format!("# TYPE {metric} ")));
    }
    for (metric, expected) in [
        ("kestrel_expert_cache_enabled", "1"),
        ("kestrel_expert_cache_slots", "8"),
        ("kestrel_expert_cache_resident_slots", "4"),
        ("kestrel_expert_cache_hits_total", "11"),
        ("kestrel_expert_cache_misses_total", "7"),
        ("kestrel_expert_cache_uploads_total", "5"),
        ("kestrel_expert_cache_evictions_total", "3"),
        ("kestrel_expert_cache_upload_bytes_total", "4096"),
        ("kestrel_expert_cache_cpu_fallbacks_total", "2"),
    ] {
        assert!(
            body.contains(&format!("{metric}{{model=\"{TEST_MODEL}\"}} {expected}\n")),
            "missing {metric}={expected}"
        );
    }

    state.metrics.update_expert_offload(None);
    assert_eq!(state.metrics.expert_offload_snapshot(), None);
    let (_, _, body) = metrics_response(&router).await;
    assert_eq!(body.lines().count(), 83);
    assert!(!body.contains("kestrel_expert_cache_"));
}

#[tokio::test]
async fn metrics_route_reports_kv_tier_stats_when_enabled_and_clears_when_disabled() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state.clone());
    state
        .metrics
        .update_kv_tier(Some(KvTierTelemetry::default()));
    assert_eq!(
        state.metrics.kv_tier_snapshot(),
        Some(KvTierTelemetry::default())
    );
    let (status, content_type, body) = metrics_response(&router).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, METRICS_CONTENT_TYPE);
    assert_eq!(body.lines().count(), 110);
    for (metric, metric_type) in [
        ("kestrel_kv_tier_enabled", "gauge"),
        ("kestrel_kv_tier_page_reads_total", "counter"),
        ("kestrel_kv_tier_page_writes_total", "counter"),
        ("kestrel_kv_tier_cache_hits_total", "counter"),
        ("kestrel_kv_tier_cache_misses_total", "counter"),
        ("kestrel_kv_tier_cache_evictions_total", "counter"),
        ("kestrel_kv_tier_staged_tokens_total", "counter"),
        ("kestrel_kv_tier_attention_calls_total", "counter"),
        ("kestrel_kv_tier_quant_mode", "gauge"),
    ] {
        assert!(body.contains(&format!("# HELP {metric} ")));
        assert!(body.contains(&format!("# TYPE {metric} {metric_type}\n")));
    }
    assert!(body.contains(&format!(
        "kestrel_kv_tier_enabled{{model=\"{TEST_MODEL}\"}} 1\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_kv_tier_quant_mode{{model=\"{TEST_MODEL}\"}} 0\n"
    )));
    for metric in [
        "kestrel_kv_tier_page_reads_total",
        "kestrel_kv_tier_page_writes_total",
        "kestrel_kv_tier_cache_hits_total",
        "kestrel_kv_tier_cache_misses_total",
        "kestrel_kv_tier_cache_evictions_total",
        "kestrel_kv_tier_staged_tokens_total",
        "kestrel_kv_tier_attention_calls_total",
    ] {
        assert!(body.contains(&format!("{metric}{{model=\"{TEST_MODEL}\"}} 0\n")));
    }
    let stats = KvTierTelemetry {
        page_reads: 21,
        page_writes: 8,
        cache_hits: 34,
        cache_misses: 13,
        evictions: 3,
        staged_tokens: 512,
        attention_calls: 9,
        quant_mode: 2,
    };
    state.metrics.update_kv_tier(Some(stats));
    assert_eq!(state.metrics.kv_tier_snapshot(), Some(stats));
    let (_, _, body) = metrics_response(&router).await;
    assert_eq!(body.lines().count(), 110);
    for (metric, expected) in [
        ("kestrel_kv_tier_enabled", "1"),
        ("kestrel_kv_tier_page_reads_total", "21"),
        ("kestrel_kv_tier_page_writes_total", "8"),
        ("kestrel_kv_tier_cache_hits_total", "34"),
        ("kestrel_kv_tier_cache_misses_total", "13"),
        ("kestrel_kv_tier_cache_evictions_total", "3"),
        ("kestrel_kv_tier_staged_tokens_total", "512"),
        ("kestrel_kv_tier_attention_calls_total", "9"),
        ("kestrel_kv_tier_quant_mode", "2"),
    ] {
        assert!(body.contains(&format!("{metric}{{model=\"{TEST_MODEL}\"}} {expected}\n")));
    }
    state.metrics.update_kv_tier(None);
    assert_eq!(state.metrics.kv_tier_snapshot(), None);
    let (_, _, body) = metrics_response(&router).await;
    assert_eq!(body.lines().count(), 83);
    assert!(!body.contains("kestrel_kv_tier_"));
}

#[tokio::test]
async fn metrics_route_reports_request_queue_wait_and_itl_telemetry() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    let router = build_router_with_state(state.clone());

    state.metrics.record_request();
    state.metrics.record_request();
    state
        .metrics
        .record_queue_wait(std::time::Duration::from_millis(3));
    state
        .metrics
        .record_queue_wait(std::time::Duration::from_millis(5));
    state
        .metrics
        .record_itl(std::time::Duration::from_micros(1500));
    state
        .metrics
        .record_itl(std::time::Duration::from_micros(2500));
    state
        .metrics
        .set_scheduler(crate::scheduler::SchedulePolicy::Fcfs, 1.5);
    state.metrics.set_scheduler_queue_depth(4);
    state.metrics.record_admission_deferred(1);

    let (status, content_type, body) = metrics_response(&router).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, METRICS_CONTENT_TYPE);
    assert!(body.contains(&format!(
        "kestrel_requests_total{{model=\"{TEST_MODEL}\"}} 2\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_queue_wait_seconds_count{{model=\"{TEST_MODEL}\"}} 2\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_queue_wait_seconds_sum{{model=\"{TEST_MODEL}\"}} 0.008000000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_queue_wait_seconds_max{{model=\"{TEST_MODEL}\"}} 0.005000000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_itl_seconds_count{{model=\"{TEST_MODEL}\"}} 2\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_itl_seconds_sum{{model=\"{TEST_MODEL}\"}} 0.004000000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_request_itl_seconds_max{{model=\"{TEST_MODEL}\"}} 0.002500000\n"
    )));
    assert!(body.contains("# HELP kestrel_requests_total "));
    assert!(body.contains("# TYPE kestrel_requests_total counter\n"));
    assert!(body.contains("# HELP kestrel_request_queue_wait_seconds_max "));
    assert!(body.contains("# TYPE kestrel_request_queue_wait_seconds_max gauge\n"));
    assert!(body.contains("# HELP kestrel_request_itl_seconds_sum "));
    assert!(body.contains("# TYPE kestrel_request_itl_seconds_sum counter\n"));
    assert!(body.contains(&format!(
        "kestrel_scheduler_policy{{model=\"{TEST_MODEL}\",policy=\"fcfs\"}} 1\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_conservativeness{{model=\"{TEST_MODEL}\"}} 1.500000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_queue_depth{{model=\"{TEST_MODEL}\"}} 4\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_admission_deferred_total{{model=\"{TEST_MODEL}\"}} 1\n"
    )));
}

#[tokio::test]
async fn metrics_route_reports_populated_spec_decode_stats() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 32);
    state.metrics.update(SpecDecodeStats {
        draft_rounds: 20,
        draft_proposed: 100,
        draft_accepted: 80,
        verified_tokens: 120,
        delivered_tokens: 62,
        trimmed_tokens: 20,
    });
    let router = build_router_with_state(state);

    let (status, content_type, body) = metrics_response(&router).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, METRICS_CONTENT_TYPE);
    assert!(body.contains("kestrel_spec_decode_draft_tokens_total{model=\"test-model\"} 100\n"));
    assert!(body.contains("kestrel_spec_decode_draft_accepted_total{model=\"test-model\"} 80\n"));
    assert!(body.contains("kestrel_spec_decode_verified_tokens_total{model=\"test-model\"} 120\n"));
    assert!(body.contains("kestrel_spec_decode_delivered_tokens_total{model=\"test-model\"} 62\n"));
    assert!(body.contains("kestrel_spec_decode_trimmed_tokens_total{model=\"test-model\"} 20\n"));
    assert!(body.contains("kestrel_spec_decode_rounds_total{model=\"test-model\"} 20\n"));
    assert!(body.contains("kestrel_spec_decode_accept_ratio{model=\"test-model\"} 0.800000\n"));
    assert!(body.contains("kestrel_requests_total{model=\"test-model\"} 0\n"));
    assert!(body.contains("kestrel_request_queue_wait_seconds_count{model=\"test-model\"} 0\n"));
    assert!(
        body.contains("kestrel_request_queue_wait_seconds_sum{model=\"test-model\"} 0.000000000\n")
    );
    assert!(body.contains("kestrel_request_itl_seconds_max{model=\"test-model\"} 0.000000000\n"));
    assert!(body.ends_with('\n'));
}

#[tokio::test]
async fn chat_completion_malformed_json_and_missing_content_type_return_openai_400() {
    let directory = test_model_dir();
    let (state, _receiver) = test_state(&directory, 64);
    let router = build_router_with_state(state);

    let (status, body) = send_json(&router, post_raw("/v1/chat/completions", "{not json")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request");
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("invalid request body"),
        "message: {message}"
    );

    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .body(Body::from(
            r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":1}"#,
        ))
        .expect("build request without content-type");
    let (status, body) = send_json(&router, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request");
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("invalid request body"),
        "message: {message}"
    );
}
