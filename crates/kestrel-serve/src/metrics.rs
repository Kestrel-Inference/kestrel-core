// SPDX-License-Identifier: Apache-2.0
use crate::scheduler::{DEFAULT_SCHEDULE_CONSERVATIVENESS, SchedulePolicy};
use kestrel_engine::{HybridCacheTierMetrics, PrefixCacheStats, SpecDecodeStats};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;
const INITIAL_COUNTER_VALUE: u64 = 0;
const NANOS_PER_SECOND: f64 = 1_000_000_000.0;
const SCHEDULER_POLICY_LPM: u64 = 0;
const SCHEDULER_POLICY_FCFS: u64 = 1;
#[derive(Clone)]
pub(crate) struct MetricsState {
    draft_rounds: Arc<AtomicU64>,
    draft_proposed: Arc<AtomicU64>,
    draft_accepted: Arc<AtomicU64>,
    verified_tokens: Arc<AtomicU64>,
    delivered_tokens: Arc<AtomicU64>,
    trimmed_tokens: Arc<AtomicU64>,
    requests_total: Arc<AtomicU64>,
    queue_wait_count: Arc<AtomicU64>,
    queue_wait_sum_nanos: Arc<AtomicU64>,
    queue_wait_max_nanos: Arc<AtomicU64>,
    itl_count: Arc<AtomicU64>,
    itl_sum_nanos: Arc<AtomicU64>,
    itl_max_nanos: Arc<AtomicU64>,
    prefix_hits: Arc<AtomicU64>,
    prefix_misses: Arc<AtomicU64>,
    prefix_cached_blocks: Arc<AtomicU64>,
    prefix_matched_tokens: Arc<AtomicU64>,
    prefix_slot_capacity: Arc<AtomicU64>,
    prefix_free_slots: Arc<AtomicU64>,
    prefix_endpoints: Arc<AtomicU64>,
    prefix_forks: Arc<AtomicU64>,
    prefix_periodic: Arc<AtomicU64>,
    prefix_superseded: Arc<AtomicU64>,
    prefix_periodic_reserve: Arc<AtomicU64>,
    prefix_evictions: Arc<AtomicU64>,
    scheduler_policy: Arc<AtomicU64>,
    scheduler_conservativeness: Arc<AtomicU32>,
    scheduler_queue_depth: Arc<AtomicU64>,
    scheduler_admission_deferred_total: Arc<AtomicU64>,
    expert_offload: Arc<Mutex<Option<ExpertOffloadTelemetry>>>,
    kv_tier: Arc<Mutex<Option<KvTierTelemetry>>>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PrefixTelemetry {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) cached_blocks: u64,
    pub(crate) matched_tokens: u64,
    pub(crate) slot_capacity: u64,
    pub(crate) free_slots: u64,
    pub(crate) endpoints: u64,
    pub(crate) forks: u64,
    pub(crate) periodic: u64,
    pub(crate) superseded: u64,
    pub(crate) periodic_reserve: u64,
    pub(crate) evictions: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct RequestTelemetry {
    pub(crate) requests_total: u64,
    pub(crate) queue_wait_count: u64,
    pub(crate) queue_wait_sum_nanos: u64,
    pub(crate) queue_wait_max_nanos: u64,
    pub(crate) itl_count: u64,
    pub(crate) itl_sum_nanos: u64,
    pub(crate) itl_max_nanos: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ExpertOffloadTelemetry {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) uploads: u64,
    pub(crate) evictions: u64,
    pub(crate) upload_bytes: u64,
    pub(crate) cpu_fallbacks: u64,
    pub(crate) resident_slots: u64,
    pub(crate) max_slots: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct KvTierTelemetry {
    pub(crate) page_reads: u64,
    pub(crate) page_writes: u64,
    pub(crate) cache_hits: u64,
    pub(crate) cache_misses: u64,
    pub(crate) evictions: u64,
    pub(crate) staged_tokens: u64,
    pub(crate) attention_calls: u64,
    pub(crate) quant_mode: u64,
}
impl MetricsState {
    pub(crate) fn new() -> Self {
        Self {
            draft_rounds: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            draft_proposed: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            draft_accepted: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            verified_tokens: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            delivered_tokens: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            trimmed_tokens: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            requests_total: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            queue_wait_count: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            queue_wait_sum_nanos: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            queue_wait_max_nanos: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            itl_count: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            itl_sum_nanos: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            itl_max_nanos: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_hits: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_misses: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_cached_blocks: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_matched_tokens: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_slot_capacity: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_free_slots: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_endpoints: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_forks: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_periodic: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_superseded: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_periodic_reserve: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            prefix_evictions: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            scheduler_policy: Arc::new(AtomicU64::new(SCHEDULER_POLICY_LPM)),
            scheduler_conservativeness: Arc::new(AtomicU32::new(
                DEFAULT_SCHEDULE_CONSERVATIVENESS.to_bits(),
            )),
            scheduler_queue_depth: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            scheduler_admission_deferred_total: Arc::new(AtomicU64::new(INITIAL_COUNTER_VALUE)),
            expert_offload: Arc::new(Mutex::new(None)),
            kv_tier: Arc::new(Mutex::new(None)),
        }
    }
    pub(crate) fn snapshot(&self) -> SpecDecodeStats {
        SpecDecodeStats {
            draft_rounds: self.draft_rounds.load(Ordering::Relaxed),
            draft_proposed: self.draft_proposed.load(Ordering::Relaxed),
            draft_accepted: self.draft_accepted.load(Ordering::Relaxed),
            verified_tokens: self.verified_tokens.load(Ordering::Relaxed),
            delivered_tokens: self.delivered_tokens.load(Ordering::Relaxed),
            trimmed_tokens: self.trimmed_tokens.load(Ordering::Relaxed),
        }
    }
    pub(crate) fn update(&self, stats: SpecDecodeStats) {
        self.draft_rounds
            .store(stats.draft_rounds, Ordering::Relaxed);
        self.draft_proposed
            .store(stats.draft_proposed, Ordering::Relaxed);
        self.draft_accepted
            .store(stats.draft_accepted, Ordering::Relaxed);
        self.verified_tokens
            .store(stats.verified_tokens, Ordering::Relaxed);
        self.delivered_tokens
            .store(stats.delivered_tokens, Ordering::Relaxed);
        self.trimmed_tokens
            .store(stats.trimmed_tokens, Ordering::Relaxed);
    }
    pub(crate) fn record_request(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
    }
    pub(crate) fn record_queue_wait(&self, wait: Duration) {
        let nanos = duration_nanos(wait);
        self.queue_wait_count.fetch_add(1, Ordering::Relaxed);
        self.queue_wait_sum_nanos
            .fetch_add(nanos, Ordering::Relaxed);
        self.queue_wait_max_nanos
            .fetch_max(nanos, Ordering::Relaxed);
    }
    pub(crate) fn record_itl(&self, interval: Duration) {
        let nanos = duration_nanos(interval);
        self.itl_count.fetch_add(1, Ordering::Relaxed);
        self.itl_sum_nanos.fetch_add(nanos, Ordering::Relaxed);
        self.itl_max_nanos.fetch_max(nanos, Ordering::Relaxed);
    }
    pub(crate) fn request_snapshot(&self) -> RequestTelemetry {
        RequestTelemetry {
            requests_total: self.requests_total.load(Ordering::Relaxed),
            queue_wait_count: self.queue_wait_count.load(Ordering::Relaxed),
            queue_wait_sum_nanos: self.queue_wait_sum_nanos.load(Ordering::Relaxed),
            queue_wait_max_nanos: self.queue_wait_max_nanos.load(Ordering::Relaxed),
            itl_count: self.itl_count.load(Ordering::Relaxed),
            itl_sum_nanos: self.itl_sum_nanos.load(Ordering::Relaxed),
            itl_max_nanos: self.itl_max_nanos.load(Ordering::Relaxed),
        }
    }
    pub(crate) fn update_prefix(
        &self,
        stats: Option<PrefixCacheStats>,
        tiers: Option<HybridCacheTierMetrics>,
    ) {
        let stats = stats.unwrap_or_default();
        let tiers = tiers.unwrap_or_default();
        self.prefix_hits.store(stats.hits, Ordering::Relaxed);
        self.prefix_misses.store(stats.misses, Ordering::Relaxed);
        self.prefix_cached_blocks
            .store(stats.cached_blocks as u64, Ordering::Relaxed);
        self.prefix_matched_tokens
            .store(stats.matched_tokens, Ordering::Relaxed);
        self.prefix_slot_capacity
            .store(tiers.capacity as u64, Ordering::Relaxed);
        self.prefix_free_slots
            .store(tiers.free_slots as u64, Ordering::Relaxed);
        self.prefix_endpoints
            .store(tiers.endpoint_count as u64, Ordering::Relaxed);
        self.prefix_forks
            .store(tiers.fork_count as u64, Ordering::Relaxed);
        self.prefix_periodic
            .store(tiers.periodic_count as u64, Ordering::Relaxed);
        self.prefix_superseded
            .store(tiers.superseded_count as u64, Ordering::Relaxed);
        self.prefix_periodic_reserve
            .store(tiers.periodic_reserve as u64, Ordering::Relaxed);
        self.prefix_evictions
            .store(tiers.evictions, Ordering::Relaxed);
    }
    pub(crate) fn set_scheduler(&self, policy: SchedulePolicy, conservativeness: f32) {
        let policy_code = match policy {
            SchedulePolicy::Lpm => SCHEDULER_POLICY_LPM,
            SchedulePolicy::Fcfs => SCHEDULER_POLICY_FCFS,
        };
        self.scheduler_policy.store(policy_code, Ordering::Relaxed);
        self.scheduler_conservativeness
            .store(conservativeness.to_bits(), Ordering::Relaxed);
    }
    pub(crate) fn set_scheduler_queue_depth(&self, depth: usize) {
        self.scheduler_queue_depth
            .store(u64::try_from(depth).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
    pub(crate) fn record_admission_deferred(&self, count: u64) {
        if count > 0 {
            self.scheduler_admission_deferred_total
                .fetch_add(count, Ordering::Relaxed);
        }
    }
    pub(crate) fn prefix_snapshot(&self) -> PrefixTelemetry {
        PrefixTelemetry {
            hits: self.prefix_hits.load(Ordering::Relaxed),
            misses: self.prefix_misses.load(Ordering::Relaxed),
            cached_blocks: self.prefix_cached_blocks.load(Ordering::Relaxed),
            matched_tokens: self.prefix_matched_tokens.load(Ordering::Relaxed),
            slot_capacity: self.prefix_slot_capacity.load(Ordering::Relaxed),
            free_slots: self.prefix_free_slots.load(Ordering::Relaxed),
            endpoints: self.prefix_endpoints.load(Ordering::Relaxed),
            forks: self.prefix_forks.load(Ordering::Relaxed),
            periodic: self.prefix_periodic.load(Ordering::Relaxed),
            superseded: self.prefix_superseded.load(Ordering::Relaxed),
            periodic_reserve: self.prefix_periodic_reserve.load(Ordering::Relaxed),
            evictions: self.prefix_evictions.load(Ordering::Relaxed),
        }
    }
    pub(crate) fn update_expert_offload(&self, stats: Option<ExpertOffloadTelemetry>) {
        *self
            .expert_offload
            .lock()
            .expect("expert offload metrics lock") = stats;
    }
    pub(crate) fn expert_offload_snapshot(&self) -> Option<ExpertOffloadTelemetry> {
        *self
            .expert_offload
            .lock()
            .expect("expert offload metrics lock")
    }
    pub(crate) fn update_kv_tier(&self, stats: Option<KvTierTelemetry>) {
        *self.kv_tier.lock().expect("kv tier metrics lock") = stats;
    }
    pub(crate) fn kv_tier_snapshot(&self) -> Option<KvTierTelemetry> {
        *self.kv_tier.lock().expect("kv tier metrics lock")
    }
    pub(crate) fn render_prometheus(&self, model: &str) -> String {
        let stats = self.snapshot();
        let telemetry = self.request_snapshot();
        let prefix = self.prefix_snapshot();
        let expert = self.expert_offload_snapshot();
        let model = escape_label_value(model);
        let accept_ratio = if stats.draft_proposed == 0 {
            0.0
        } else {
            stats.draft_accepted as f64 / stats.draft_proposed as f64
        };
        let queue_wait_sum = nanos_to_seconds(telemetry.queue_wait_sum_nanos);
        let queue_wait_max = nanos_to_seconds(telemetry.queue_wait_max_nanos);
        let itl_sum = nanos_to_seconds(telemetry.itl_sum_nanos);
        let itl_max = nanos_to_seconds(telemetry.itl_max_nanos);
        let scheduler_policy = self.scheduler_policy.load(Ordering::Relaxed);
        let scheduler_lpm = u64::from(scheduler_policy == SCHEDULER_POLICY_LPM);
        let scheduler_fcfs = u64::from(scheduler_policy == SCHEDULER_POLICY_FCFS);
        let scheduler_conservativeness =
            f32::from_bits(self.scheduler_conservativeness.load(Ordering::Relaxed));
        let scheduler_queue_depth = self.scheduler_queue_depth.load(Ordering::Relaxed);
        let scheduler_admission_deferred = self
            .scheduler_admission_deferred_total
            .load(Ordering::Relaxed);
        let mut body = format!(
            "# HELP kestrel_spec_decode_draft_tokens_total Cumulative draft tokens proposed by the drafter.\n\
             # TYPE kestrel_spec_decode_draft_tokens_total counter\n\
             kestrel_spec_decode_draft_tokens_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_spec_decode_draft_accepted_total Cumulative draft tokens accepted by verification.\n\
             # TYPE kestrel_spec_decode_draft_accepted_total counter\n\
             kestrel_spec_decode_draft_accepted_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_spec_decode_verified_tokens_total Cumulative tokens processed by speculative verification rounds.\n\
             # TYPE kestrel_spec_decode_verified_tokens_total counter\n\
             kestrel_spec_decode_verified_tokens_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_spec_decode_delivered_tokens_total Cumulative target tokens delivered by speculative decoding.\n\
             # TYPE kestrel_spec_decode_delivered_tokens_total counter\n\
             kestrel_spec_decode_delivered_tokens_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_spec_decode_trimmed_tokens_total Cumulative speculative tokens trimmed after acceptance.\n\
             # TYPE kestrel_spec_decode_trimmed_tokens_total counter\n\
             kestrel_spec_decode_trimmed_tokens_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_spec_decode_rounds_total Cumulative speculative verification rounds.\n\
             # TYPE kestrel_spec_decode_rounds_total counter\n\
             kestrel_spec_decode_rounds_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_spec_decode_accept_ratio Accepted draft tokens over proposed draft tokens [0..1].\n\
             # TYPE kestrel_spec_decode_accept_ratio gauge\n\
             kestrel_spec_decode_accept_ratio{{model=\"{model}\"}} {:.6}\n\
             # HELP kestrel_requests_total Cumulative inference requests dispatched to the engine worker.\n\
             # TYPE kestrel_requests_total counter\n\
             kestrel_requests_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_request_queue_wait_seconds_count Number of requests with a recorded queue wait.\n\
             # TYPE kestrel_request_queue_wait_seconds_count counter\n\
             kestrel_request_queue_wait_seconds_count{{model=\"{model}\"}} {}\n\
             # HELP kestrel_request_queue_wait_seconds_sum Cumulative request queue wait in seconds.\n\
             # TYPE kestrel_request_queue_wait_seconds_sum counter\n\
             kestrel_request_queue_wait_seconds_sum{{model=\"{model}\"}} {:.9}\n\
             # HELP kestrel_request_queue_wait_seconds_max Maximum request queue wait in seconds.\n\
             # TYPE kestrel_request_queue_wait_seconds_max gauge\n\
             kestrel_request_queue_wait_seconds_max{{model=\"{model}\"}} {:.9}\n\
             # HELP kestrel_request_itl_seconds_count Number of inter-token latency observations.\n\
             # TYPE kestrel_request_itl_seconds_count counter\n\
             kestrel_request_itl_seconds_count{{model=\"{model}\"}} {}\n\
             # HELP kestrel_request_itl_seconds_sum Cumulative inter-token latency in seconds.\n\
             # TYPE kestrel_request_itl_seconds_sum counter\n\
             kestrel_request_itl_seconds_sum{{model=\"{model}\"}} {:.9}\n\
             # HELP kestrel_request_itl_seconds_max Maximum inter-token latency in seconds.\n\
             # TYPE kestrel_request_itl_seconds_max gauge\n\
             kestrel_request_itl_seconds_max{{model=\"{model}\"}} {:.9}\n\
             # HELP kestrel_scheduler_policy Active waiting-queue scheduling policy.\n\
             # TYPE kestrel_scheduler_policy gauge\n\
             kestrel_scheduler_policy{{model=\"{model}\",policy=\"lpm\"}} {}\n\
             kestrel_scheduler_policy{{model=\"{model}\",policy=\"fcfs\"}} {}\n\
             # HELP kestrel_scheduler_conservativeness Admission KV watermark conservativeness factor.\n\
             # TYPE kestrel_scheduler_conservativeness gauge\n\
             kestrel_scheduler_conservativeness{{model=\"{model}\"}} {:.6}\n\
             # HELP kestrel_scheduler_queue_depth Current pending requests waiting for scheduler admission.\n\
             # TYPE kestrel_scheduler_queue_depth gauge\n\
             kestrel_scheduler_queue_depth{{model=\"{model}\"}} {}\n\
             # HELP kestrel_scheduler_admission_deferred_total Cumulative requests deferred by scheduler admission limits.\n\
             # TYPE kestrel_scheduler_admission_deferred_total counter\n\
             kestrel_scheduler_admission_deferred_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_prefix_cache_hits_total Cumulative hybrid prefix-state cache hits.\n\
             # TYPE kestrel_prefix_cache_hits_total counter\n\
             kestrel_prefix_cache_hits_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_prefix_cache_misses_total Cumulative hybrid prefix-state cache misses.\n\
             # TYPE kestrel_prefix_cache_misses_total counter\n\
             kestrel_prefix_cache_misses_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_prefix_cache_cached_blocks Resident cached prefix-state checkpoint entries.\n\
             # TYPE kestrel_prefix_cache_cached_blocks gauge\n\
             kestrel_prefix_cache_cached_blocks{{model=\"{model}\"}} {}\n\
             # HELP kestrel_prefix_cache_matched_tokens_total Cumulative matched prefix tokens restored from cache.\n\
             # TYPE kestrel_prefix_cache_matched_tokens_total counter\n\
             kestrel_prefix_cache_matched_tokens_total{{model=\"{model}\"}} {}\n\
             # HELP kestrel_prefix_cache_state_slots Dedicated hybrid prefix-state snapshot slot capacity and free count.\n\
             # TYPE kestrel_prefix_cache_state_slots gauge\n\
             kestrel_prefix_cache_state_slots{{model=\"{model}\",state=\"total\"}} {}\n\
             kestrel_prefix_cache_state_slots{{model=\"{model}\",state=\"free\"}} {}\n\
             # HELP kestrel_prefix_cache_checkpoints Cached hybrid state checkpoints by tier.\n\
             # TYPE kestrel_prefix_cache_checkpoints gauge\n\
             kestrel_prefix_cache_checkpoints{{model=\"{model}\",tier=\"endpoint\"}} {}\n\
             kestrel_prefix_cache_checkpoints{{model=\"{model}\",tier=\"fork\"}} {}\n\
             kestrel_prefix_cache_checkpoints{{model=\"{model}\",tier=\"periodic\"}} {}\n\
             kestrel_prefix_cache_checkpoints{{model=\"{model}\",tier=\"superseded\"}} {}\n\
             # HELP kestrel_prefix_cache_periodic_reserve Protected periodic checkpoint slot reserve.\n\
             # TYPE kestrel_prefix_cache_periodic_reserve gauge\n\
             kestrel_prefix_cache_periodic_reserve{{model=\"{model}\"}} {}\n\
             # HELP kestrel_prefix_cache_evictions_total Cumulative hybrid prefix-state checkpoint evictions.\n\
             # TYPE kestrel_prefix_cache_evictions_total counter\n\
             kestrel_prefix_cache_evictions_total{{model=\"{model}\"}} {}\n",
            stats.draft_proposed,
            stats.draft_accepted,
            stats.verified_tokens,
            stats.delivered_tokens,
            stats.trimmed_tokens,
            stats.draft_rounds,
            accept_ratio,
            telemetry.requests_total,
            telemetry.queue_wait_count,
            queue_wait_sum,
            queue_wait_max,
            telemetry.itl_count,
            itl_sum,
            itl_max,
            scheduler_lpm,
            scheduler_fcfs,
            scheduler_conservativeness,
            scheduler_queue_depth,
            scheduler_admission_deferred,
            prefix.hits,
            prefix.misses,
            prefix.cached_blocks,
            prefix.matched_tokens,
            prefix.slot_capacity,
            prefix.free_slots,
            prefix.endpoints,
            prefix.forks,
            prefix.periodic,
            prefix.superseded,
            prefix.periodic_reserve,
            prefix.evictions,
        );
        if let Some(expert) = expert {
            body.push_str(&format!(
                "# HELP kestrel_expert_cache_enabled Whether routed-expert host offload is active.\n\
                 # TYPE kestrel_expert_cache_enabled gauge\n\
                 kestrel_expert_cache_enabled{{model=\"{model}\"}} 1\n\
                 # HELP kestrel_expert_cache_slots Maximum configured device expert cache slots.\n\
                 # TYPE kestrel_expert_cache_slots gauge\n\
                 kestrel_expert_cache_slots{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_expert_cache_resident_slots Current resident device expert cache slots.\n\
                 # TYPE kestrel_expert_cache_resident_slots gauge\n\
                 kestrel_expert_cache_resident_slots{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_expert_cache_hits_total Cumulative routed-expert cache hits.\n\
                 # TYPE kestrel_expert_cache_hits_total counter\n\
                 kestrel_expert_cache_hits_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_expert_cache_misses_total Cumulative routed-expert cache misses.\n\
                 # TYPE kestrel_expert_cache_misses_total counter\n\
                 kestrel_expert_cache_misses_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_expert_cache_uploads_total Cumulative routed-expert cache uploads.\n\
                 # TYPE kestrel_expert_cache_uploads_total counter\n\
                 kestrel_expert_cache_uploads_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_expert_cache_evictions_total Cumulative routed-expert cache evictions.\n\
                 # TYPE kestrel_expert_cache_evictions_total counter\n\
                 kestrel_expert_cache_evictions_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_expert_cache_upload_bytes_total Cumulative routed-expert cache upload bytes.\n\
                 # TYPE kestrel_expert_cache_upload_bytes_total counter\n\
                 kestrel_expert_cache_upload_bytes_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_expert_cache_cpu_fallbacks_total Cumulative routed-expert CPU fallbacks.\n\
                 # TYPE kestrel_expert_cache_cpu_fallbacks_total counter\n\
                 kestrel_expert_cache_cpu_fallbacks_total{{model=\"{model}\"}} {}\n",
                expert.max_slots,
                expert.resident_slots,
                expert.hits,
                expert.misses,
                expert.uploads,
                expert.evictions,
                expert.upload_bytes,
                expert.cpu_fallbacks,
            ));
        }
        if let Some(kv) = self.kv_tier_snapshot() {
            body.push_str(&format!(
                "# HELP kestrel_kv_tier_enabled Whether tiered host/SSD KV cache is active.\n\
                 # TYPE kestrel_kv_tier_enabled gauge\n\
                 kestrel_kv_tier_enabled{{model=\"{model}\"}} 1\n\
                 # HELP kestrel_kv_tier_page_reads_total Cumulative 4KiB KV pages loaded from the backing store.\n\
                 # TYPE kestrel_kv_tier_page_reads_total counter\n\
                 kestrel_kv_tier_page_reads_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_kv_tier_page_writes_total Cumulative 4KiB KV pages written to the backing store.\n\
                 # TYPE kestrel_kv_tier_page_writes_total counter\n\
                 kestrel_kv_tier_page_writes_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_kv_tier_cache_hits_total Cumulative host KV page cache hits.\n\
                 # TYPE kestrel_kv_tier_cache_hits_total counter\n\
                 kestrel_kv_tier_cache_hits_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_kv_tier_cache_misses_total Cumulative host KV page cache misses.\n\
                 # TYPE kestrel_kv_tier_cache_misses_total counter\n\
                 kestrel_kv_tier_cache_misses_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_kv_tier_cache_evictions_total Cumulative host KV page cache evictions.\n\
                 # TYPE kestrel_kv_tier_cache_evictions_total counter\n\
                 kestrel_kv_tier_cache_evictions_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_kv_tier_staged_tokens_total Cumulative KV token rows staged for tiered attention.\n\
                 # TYPE kestrel_kv_tier_staged_tokens_total counter\n\
                 kestrel_kv_tier_staged_tokens_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_kv_tier_attention_calls_total Cumulative tiered KV attention calls.\n\
                 # TYPE kestrel_kv_tier_attention_calls_total counter\n\
                 kestrel_kv_tier_attention_calls_total{{model=\"{model}\"}} {}\n\
                 # HELP kestrel_kv_tier_quant_mode Active KV tier storage quantization mode (0=none, 1=int8, 2=fp8, 3=w4).\n\
                 # TYPE kestrel_kv_tier_quant_mode gauge\n\
                 kestrel_kv_tier_quant_mode{{model=\"{model}\"}} {}\n",
                kv.page_reads, kv.page_writes, kv.cache_hits, kv.cache_misses, kv.evictions, kv.staged_tokens, kv.attention_calls, kv.quant_mode,
            ));
        }
        body
    }
}
fn duration_nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}
fn nanos_to_seconds(nanos: u64) -> f64 {
    nanos as f64 / NANOS_PER_SECOND
}
impl Default for MetricsState {
    fn default() -> Self {
        Self::new()
    }
}
fn escape_label_value(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            other => escaped.push(other),
        }
    }
    escaped
}
#[cfg(test)]
mod tests {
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
            body.contains(
                "kestrel_request_queue_wait_seconds_sum{model=\"qwen4-moe\"} 0.015000000\n"
            )
        );
        assert!(
            body.contains(
                "kestrel_request_queue_wait_seconds_max{model=\"qwen4-moe\"} 0.008000000\n"
            )
        );
        assert!(body.contains("kestrel_request_itl_seconds_count{model=\"qwen4-moe\"} 3\n"));
        assert!(
            body.contains("kestrel_request_itl_seconds_sum{model=\"qwen4-moe\"} 0.004500000\n")
        );
        assert!(
            body.contains("kestrel_request_itl_seconds_max{model=\"qwen4-moe\"} 0.002500000\n")
        );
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
        assert!(
            body.contains("kestrel_spec_decode_draft_accepted_total{model=\"qwen4-moe\"} 80\n")
        );
        assert!(
            body.contains("kestrel_spec_decode_verified_tokens_total{model=\"qwen4-moe\"} 120\n")
        );
        assert!(
            body.contains("kestrel_spec_decode_delivered_tokens_total{model=\"qwen4-moe\"} 62\n")
        );
        assert!(
            body.contains("kestrel_spec_decode_trimmed_tokens_total{model=\"qwen4-moe\"} 20\n")
        );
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
        assert!(
            body.contains("kestrel_requests_total{model=\"org/kestrel\\\"qwen\\\\4\\nmini\"} 0\n")
        );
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
        assert!(
            body.contains("kestrel_prefix_cache_matched_tokens_total{model=\"qwen4-moe\"} 64\n")
        );
        assert!(
            body.contains(
                "kestrel_prefix_cache_state_slots{model=\"qwen4-moe\",state=\"total\"} 4\n"
            )
        );
        assert!(
            body.contains(
                "kestrel_prefix_cache_state_slots{model=\"qwen4-moe\",state=\"free\"} 1\n"
            )
        );
        assert!(body.contains(
            "kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"endpoint\"} 2\n"
        ));
        assert!(
            body.contains(
                "kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"fork\"} 1\n"
            )
        );
        assert!(body.contains(
            "kestrel_prefix_cache_checkpoints{model=\"qwen4-moe\",tier=\"superseded\"} 1\n"
        ));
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
}
