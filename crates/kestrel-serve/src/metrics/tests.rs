// SPDX-License-Identifier: Apache-2.0

use super::{MetricsState, PrefixTelemetry, RequestTelemetry};
use crate::scheduler::SchedulePolicy;
use kestrel_engine::{
    HybridCacheTierMetrics, HybridCheckpointLevel, PrefixCacheStats, RadixEvictionPolicy,
    SpecDecodeStats,
};
use std::time::Duration;
const MODEL: &str = "qwen4-moe";
const COUNTER_METRICS: [&str; 6] = [
    "kestrel_spec_decode_draft_tokens_total",
    "kestrel_spec_decode_draft_accepted_total",
    "kestrel_spec_decode_verified_tokens_total",
    "kestrel_spec_decode_delivered_tokens_total",
    "kestrel_spec_decode_trimmed_tokens_total",
    "kestrel_spec_decode_rounds_total",
];
fn sample_stats() -> SpecDecodeStats {
    SpecDecodeStats {
        draft_rounds: 20,
        draft_proposed: 100,
        draft_accepted: 80,
        verified_tokens: 120,
        delivered_tokens: 62,
        trimmed_tokens: 20,
    }
}
#[test]
fn zero_state_renders_all_spec_decode_metrics() {
    let body = MetricsState::new().render_prometheus(MODEL);
    for metric in COUNTER_METRICS {
        assert!(body.contains(&format!("# HELP {metric} ")));
        assert!(body.contains(&format!("# TYPE {metric} counter\n")));
        assert!(body.contains(&format!("{metric}{{model=\"{MODEL}\"}} 0\n")));
    }
    assert!(body.contains("# HELP kestrel_spec_decode_accept_ratio "));
    assert!(body.contains("# TYPE kestrel_spec_decode_accept_ratio gauge\n"));
    assert!(body.contains(&format!(
        "kestrel_spec_decode_accept_ratio{{model=\"{MODEL}\"}} 0.000000\n"
    )));
    assert!(body.ends_with('\n'));
}
#[test]
fn zero_state_renders_request_telemetry_metrics() {
    let body = MetricsState::new().render_prometheus(MODEL);
    for (metric, metric_type, value) in [
        ("kestrel_requests_total", "counter", "0"),
        ("kestrel_request_queue_wait_seconds_count", "counter", "0"),
        (
            "kestrel_request_queue_wait_seconds_sum",
            "counter",
            "0.000000000",
        ),
        (
            "kestrel_request_queue_wait_seconds_max",
            "gauge",
            "0.000000000",
        ),
        ("kestrel_request_itl_seconds_count", "counter", "0"),
        ("kestrel_request_itl_seconds_sum", "counter", "0.000000000"),
        ("kestrel_request_itl_seconds_max", "gauge", "0.000000000"),
    ] {
        assert!(body.contains(&format!("# HELP {metric} ")));
        assert!(body.contains(&format!("# TYPE {metric} {metric_type}\n")));
        assert!(body.contains(&format!("{metric}{{model=\"{MODEL}\"}} {value}\n")));
    }
}
#[test]
fn record_request_queue_wait_and_itl_render_prometheus_values() {
    let state = MetricsState::new();
    state.record_request();
    state.record_request();
    state.record_queue_wait(Duration::from_millis(5));
    state.record_queue_wait(Duration::from_millis(8));
    state.record_queue_wait(Duration::from_millis(2));
    state.record_itl(Duration::from_micros(1500));
    state.record_itl(Duration::from_micros(2500));
    state.record_itl(Duration::from_micros(500));
    let expected = RequestTelemetry {
        requests_total: 2,
        queue_wait_count: 3,
        queue_wait_sum_nanos: 15_000_000,
        queue_wait_max_nanos: 8_000_000,
        itl_count: 3,
        itl_sum_nanos: 4_500_000,
        itl_max_nanos: 2_500_000,
    };
    assert_eq!(state.request_snapshot(), expected);
    assert_eq!(state.clone().request_snapshot(), expected);
    let body = state.render_prometheus(MODEL);
    assert!(body.contains("kestrel_requests_total{model=\"qwen4-moe\"} 2\n"));
    assert!(body.contains("kestrel_request_queue_wait_seconds_count{model=\"qwen4-moe\"} 3\n"));
    assert!(
        body.contains("kestrel_request_queue_wait_seconds_sum{model=\"qwen4-moe\"} 0.015000000\n")
    );
    assert!(
        body.contains("kestrel_request_queue_wait_seconds_max{model=\"qwen4-moe\"} 0.008000000\n")
    );
    assert!(body.contains("kestrel_request_itl_seconds_count{model=\"qwen4-moe\"} 3\n"));
    assert!(body.contains("kestrel_request_itl_seconds_sum{model=\"qwen4-moe\"} 0.004500000\n"));
    assert!(body.contains("kestrel_request_itl_seconds_max{model=\"qwen4-moe\"} 0.002500000\n"));
}
#[test]
fn update_snapshots_and_renders_populated_stats_through_clones() {
    let state = MetricsState::new();
    let stats = sample_stats();
    state.update(stats);
    assert_eq!(state.snapshot(), stats);
    let clone = state.clone();
    assert_eq!(clone.snapshot(), stats);
    let updated = SpecDecodeStats {
        draft_rounds: 21,
        ..stats
    };
    clone.update(updated);
    assert_eq!(state.snapshot(), updated);
    let body = state.render_prometheus(MODEL);
    assert!(body.contains("kestrel_spec_decode_draft_tokens_total{model=\"qwen4-moe\"} 100\n"));
    assert!(body.contains("kestrel_spec_decode_draft_accepted_total{model=\"qwen4-moe\"} 80\n"));
    assert!(body.contains("kestrel_spec_decode_verified_tokens_total{model=\"qwen4-moe\"} 120\n"));
    assert!(body.contains("kestrel_spec_decode_delivered_tokens_total{model=\"qwen4-moe\"} 62\n"));
    assert!(body.contains("kestrel_spec_decode_trimmed_tokens_total{model=\"qwen4-moe\"} 20\n"));
    assert!(body.contains("kestrel_spec_decode_rounds_total{model=\"qwen4-moe\"} 21\n"));
    assert!(body.contains("kestrel_spec_decode_accept_ratio{model=\"qwen4-moe\"} 0.800000\n"));
}
#[test]
fn accept_ratio_is_zero_without_proposed_tokens() {
    let state = MetricsState::new();
    state.update(SpecDecodeStats {
        draft_accepted: 3,
        ..SpecDecodeStats::default()
    });
    let body = state.render_prometheus(MODEL);
    assert!(body.contains("kestrel_spec_decode_accept_ratio{model=\"qwen4-moe\"} 0.000000\n"));
}
#[test]
fn label_values_escape_backslash_quote_and_newline() {
    let state = MetricsState::new();
    state.update(sample_stats());
    let model = "org/kestrel\"qwen\\4\nmini";
    let body = state.render_prometheus(model);
    assert!(body.contains(
        "kestrel_spec_decode_draft_tokens_total{model=\"org/kestrel\\\"qwen\\\\4\\nmini\"} 100\n"
    ));
    assert!(body.contains("kestrel_requests_total{model=\"org/kestrel\\\"qwen\\\\4\\nmini\"} 0\n"));
    assert!(body.ends_with('\n'));
    assert_eq!(body.lines().count(), 83);
}
#[test]
fn prefix_cache_telemetry_renders_prometheus_values_and_zero_defaults() {
    let state = MetricsState::new();
    assert_eq!(state.prefix_snapshot(), PrefixTelemetry::default());
    let zero = state.render_prometheus(MODEL);
    for (metric, metric_type, value) in [
        ("kestrel_prefix_cache_hits_total", "counter", "0"),
        ("kestrel_prefix_cache_misses_total", "counter", "0"),
        ("kestrel_prefix_cache_cached_blocks", "gauge", "0"),
        ("kestrel_prefix_cache_matched_tokens_total", "counter", "0"),
        ("kestrel_prefix_cache_periodic_reserve", "gauge", "0"),
        ("kestrel_prefix_cache_evictions_total", "counter", "0"),
    ] {
        assert!(zero.contains(&format!("# HELP {metric} ")));
        assert!(zero.contains(&format!("# TYPE {metric} {metric_type}\n")));
        assert!(zero.contains(&format!("{metric}{{model=\"{MODEL}\"}} {value}\n")));
    }
    for line in [
        "kestrel_prefix_cache_state_slots{model=\"qwen4-moe\",state=\"total\"} 0\n",
        "kestrel_prefix_cache_state_slots{model=\"qwen4-moe\",state=\"free\"} 0\n",
        "kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"endpoint\"} 0\n",
        "kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"fork\"} 0\n",
        "kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"periodic\"} 0\n",
        "kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"superseded\"} 0\n",
    ] {
        assert!(zero.contains(line), "missing {line}");
    }
    state.update_prefix(
        Some(PrefixCacheStats {
            hits: 3,
            misses: 2,
            cached_blocks: 5,
            matched_tokens: 64,
        }),
        Some(HybridCacheTierMetrics {
            capacity: 4,
            free_slots: 1,
            endpoint_count: 2,
            fork_count: 1,
            periodic_count: 0,
            superseded_count: 1,
            periodic_reserve: 0,
            evictions: 2,
            eviction_policy: RadixEvictionPolicy::StateCost,
            checkpoint_level: HybridCheckpointLevel::ForkEndpoint,
        }),
    );
    let expected = PrefixTelemetry {
        hits: 3,
        misses: 2,
        cached_blocks: 5,
        matched_tokens: 64,
        slot_capacity: 4,
        free_slots: 1,
        endpoints: 2,
        forks: 1,
        periodic: 0,
        superseded: 1,
        periodic_reserve: 0,
        evictions: 2,
    };
    assert_eq!(state.prefix_snapshot(), expected);
    let body = state.render_prometheus(MODEL);
    assert!(body.contains("kestrel_prefix_cache_hits_total{model=\"qwen4-moe\"} 3\n"));
    assert!(body.contains("kestrel_prefix_cache_misses_total{model=\"qwen4-moe\"} 2\n"));
    assert!(body.contains("kestrel_prefix_cache_cached_blocks{model=\"qwen4-moe\"} 5\n"));
    assert!(body.contains("kestrel_prefix_cache_matched_tokens_total{model=\"qwen4-moe\"} 64\n"));
    assert!(
        body.contains("kestrel_prefix_cache_state_slots{model=\"qwen4-moe\",state=\"total\"} 4\n")
    );
    assert!(
        body.contains("kestrel_prefix_cache_state_slots{model=\"qwen4-moe\",state=\"free\"} 1\n")
    );
    assert!(
        body.contains(
            "kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"endpoint\"} 2\n"
        )
    );
    assert!(
        body.contains("kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"fork\"} 1\n")
    );
    assert!(
        body.contains(
            "kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"superseded\"} 1\n"
        )
    );
    assert!(body.contains("kestrel_prefix_cache_evictions_total{model=\"qwen4-moe\"} 2\n"));
}
#[test]
fn scheduler_metrics_render_defaults_and_updates() {
    let state = MetricsState::new();
    let zero = state.render_prometheus(MODEL);
    for (metric, metric_type, value) in [
        ("kestrel_scheduler_conservativeness", "gauge", "1.000000"),
        ("kestrel_scheduler_queue_depth", "gauge", "0"),
        ("kestrel_scheduler_admission_deferred_total", "counter", "0"),
    ] {
        assert!(zero.contains(&format!("# HELP {metric} ")));
        assert!(zero.contains(&format!("# TYPE {metric} {metric_type}\n")));
        assert!(zero.contains(&format!("{metric}{{model=\"{MODEL}\"}} {value}\n")));
    }
    assert!(zero.contains("# HELP kestrel_scheduler_policy "));
    assert!(zero.contains("# TYPE kestrel_scheduler_policy gauge\n"));
    assert!(zero.contains(&format!(
        "kestrel_scheduler_policy{{model=\"{MODEL}\",policy=\"lpm\"}} 1\n"
    )));
    assert!(zero.contains(&format!(
        "kestrel_scheduler_policy{{model=\"{MODEL}\",policy=\"fcfs\"}} 0\n"
    )));
    state.set_scheduler(SchedulePolicy::Fcfs, 2.5);
    state.set_scheduler_queue_depth(3);
    state.record_admission_deferred(0);
    state.record_admission_deferred(2);
    state.record_admission_deferred(4);
    let body = state.render_prometheus(MODEL);
    assert!(body.contains(&format!(
        "kestrel_scheduler_policy{{model=\"{MODEL}\",policy=\"lpm\"}} 0\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_policy{{model=\"{MODEL}\",policy=\"fcfs\"}} 1\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_conservativeness{{model=\"{MODEL}\"}} 2.500000\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_queue_depth{{model=\"{MODEL}\"}} 3\n"
    )));
    assert!(body.contains(&format!(
        "kestrel_scheduler_admission_deferred_total{{model=\"{MODEL}\"}} 6\n"
    )));
}
#[test]
fn render_prometheus_is_newline_terminated() {
    let body = MetricsState::new().render_prometheus(MODEL);
    assert!(body.ends_with('\n'));
    assert!(!body.ends_with("\n\n"));
    assert!(body.lines().all(|line| !line.is_empty()));
}
