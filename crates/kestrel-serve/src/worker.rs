// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::SyncSender;
use std::time::{Duration, Instant};

use kestrel_engine::{EngineConfig, GenerateOutput, GenerateRequest, LoadedEngine, StageBackend};
use tokio::sync::{mpsc, oneshot};

use crate::metrics::{ExpertOffloadTelemetry, KvTierTelemetry, MetricsState};
use crate::round_batch;
use crate::scheduler::{
    SchedulePolicy, SchedulerEntry, SchedulerPolicyConfig, SelectionSpec, select_batch,
};

pub(crate) type JobResult = Result<GenerateOutput, String>;
pub(crate) type JobSender = mpsc::UnboundedSender<Job>;

pub(crate) const RECENT_PROMPT_HISTORY_CAP: usize = 8;

/// How long the worker waits for a companion request that is already inside
/// the HTTP layer but has not reached the queue yet, so near-simultaneous
/// requests (e.g. two client sessions) share one engine batch instead of being
/// serialised behind it. The window closes as soon as the pending queue
/// reaches the batch capacity (`max_batch` capped by `max_sequences`), and it
/// is only entered while another request is still preparing: a request that
/// arrives at an idle server pays no waiting at all.
const BATCH_COALESCE_WINDOW: Duration = Duration::from_millis(20);

pub(crate) struct Job {
    pub(crate) request: GenerateRequest,
    pub(crate) token_tx: Option<mpsc::UnboundedSender<u32>>,
    pub(crate) reply: oneshot::Sender<JobResult>,
    pub(crate) enqueued_at: Instant,
}

pub(crate) struct PendingJob {
    job: Job,
    wait_steps: usize,
    bypassed_by_long: bool,
    /// Resident-prefix estimate sampled while the engine is free; the
    /// round-admission callback scores with this snapshot because the engine
    /// is borrowed for the duration of the batch.
    pub(crate) resident_prefix_tokens: usize,
}

impl PendingJob {
    pub(crate) fn new(job: Job) -> Self {
        Self {
            job,
            wait_steps: 0,
            bypassed_by_long: false,
            resident_prefix_tokens: 0,
        }
    }
}

pub(crate) struct EngineSource {
    pub(crate) stage_backends: Vec<StageBackend>,
    pub(crate) model_package: Option<PathBuf>,
    pub(crate) model_dir: PathBuf,
    pub(crate) engine_config: EngineConfig,
}

impl EngineSource {
    fn load(self) -> Result<LoadedEngine, kestrel_engine::EngineError> {
        let Self {
            stage_backends,
            model_package,
            model_dir,
            engine_config,
        } = self;
        match model_package {
            Some(package) if stage_backends.len() == 1 => {
                LoadedEngine::load_package(&package, &stage_backends[0], &model_dir, engine_config)
            }
            Some(_) => Err(kestrel_engine::EngineError::Unsupported(
                "model packages support exactly one backend stage".to_string(),
            )),
            None => LoadedEngine::load_stages(&stage_backends, &model_dir, engine_config),
        }
    }
}

pub(crate) struct BatchPolicy {
    pub(crate) max_batch: usize,
    pub(crate) scheduler: SchedulerPolicyConfig,
}

pub(crate) fn run(
    source: EngineSource,
    policy: BatchPolicy,
    metrics: MetricsState,
    mut receiver: mpsc::UnboundedReceiver<Job>,
    ready: SyncSender<Result<(), String>>,
) {
    let max_sequences = source.engine_config.max_sequences;
    let loaded = source.load();
    let mut engine = match loaded {
        Ok(engine) => engine,
        Err(error) => {
            let _ = ready.send(Err(error.to_string()));
            return;
        }
    };
    metrics.set_scheduler(policy.scheduler.policy, policy.scheduler.conservativeness);
    metrics.set_scheduler_queue_depth(0);
    update_expert_offload_metrics(&engine, &metrics);
    update_kv_tier_metrics(&engine, &metrics);
    if ready.send(Ok(())).is_err() {
        return;
    }
    let mut pending: VecDeque<PendingJob> = VecDeque::new();
    let mut recent_prompts: Vec<Vec<u32>> = Vec::new();
    let batch_capacity = policy.max_batch.min(max_sequences).max(1);
    loop {
        if pending.is_empty() {
            let Some(job) = receiver.blocking_recv() else {
                break;
            };
            pending.push_back(PendingJob::new(job));
        }
        while let Ok(job) = receiver.try_recv() {
            pending.push_back(PendingJob::new(job));
        }
        // Coalesce window: hold the batch briefly (until it is full or the
        // window expires) so requests arriving together enter the same batch.
        // It only opens when another request is already preparing in the HTTP
        // layer, so a lone request does not pay a fixed delay.
        let window = coalesce_window(pending.len(), batch_capacity, metrics.requests_preparing());
        coalesce_batch(&mut receiver, &mut pending, batch_capacity, window);
        metrics.set_scheduler_queue_depth(pending.len());

        let batch = policy.admit(
            &engine,
            &mut pending,
            &recent_prompts,
            max_sequences,
            &metrics,
        );
        if batch.is_empty() && !pending.is_empty() {
            debug_assert!(false, "scheduler deferred every pending request");
            continue;
        }
        metrics.set_scheduler_queue_depth(pending.len());

        if engine.supports_round_admission() {
            // Round admission: the batch runs over `batch_capacity` entry slots
            // and the engine fills each freed entry from the pending queue at a
            // round boundary (see `round_batch`). `recent_prompts` and `pending`
            // are updated in place by the batch's callbacks.
            for pending_job in pending.iter_mut() {
                pending_job.resident_prefix_tokens = match policy.scheduler.policy {
                    SchedulePolicy::Lpm => {
                        engine.resident_prefix_tokens(&pending_job.job.request.prompt)
                    }
                    SchedulePolicy::Fcfs => 0,
                };
            }
            round_batch::run(round_batch::RoundRun {
                engine: &mut engine,
                policy: &policy,
                initial: batch,
                pending: &mut pending,
                recent_prompts: &mut recent_prompts,
                receiver: &mut receiver,
                limits: round_batch::RoundBatch {
                    capacity: batch_capacity,
                    max_sequences,
                },
                metrics: &metrics,
            });
        } else {
            let prompts = process_batch(&mut engine, batch, &metrics);
            for prompt in prompts {
                if recent_prompts.len() >= RECENT_PROMPT_HISTORY_CAP {
                    recent_prompts.remove(0);
                }
                recent_prompts.push(prompt);
            }
        }
        metrics.update(engine.spec_stats());
        metrics.update_prefix(
            engine.prefix_cache_stats(),
            engine.prefix_cache_tier_metrics(),
        );
        update_expert_offload_metrics(&engine, &metrics);
        update_kv_tier_metrics(&engine, &metrics);
    }
}

/// Decides how long to hold a partial batch.
///
/// The window only opens when a companion request is already inside the HTTP
/// layer (counted by `preparing`, which excludes every job that has reached
/// the queue already). A lone request whose companions are all in `pending`
/// or nowhere pays no waiting; a server that is genuinely serving two
/// sessions statistically still waits for the one that is a few milliseconds
/// behind in rendering/tokenising its transcript. A full batch
/// (`pending >= capacity`) never waits.
fn coalesce_window(pending: usize, capacity: usize, preparing: u64) -> Duration {
    if pending >= capacity || preparing == 0 {
        return Duration::ZERO;
    }
    BATCH_COALESCE_WINDOW
}

/// Holds the batch for up to `window` so requests arriving right after the
/// first one join it, returning early when `pending` reaches `capacity`.
///
/// Cost model: a lone request waits 0 ms (the window stays shut while no
/// other request is preparing); a pair of near-simultaneous requests each
/// waits only until the other one's job reaches the queue (~1-10 ms); a full
/// batch pays nothing. Requests that arrive while a batch runs are drained at
/// the top of the loop and still share their own batch.
fn coalesce_batch(
    receiver: &mut mpsc::UnboundedReceiver<Job>,
    pending: &mut VecDeque<PendingJob>,
    capacity: usize,
    window: Duration,
) {
    if pending.len() >= capacity || window.is_zero() {
        return;
    }
    let deadline = Instant::now() + window;
    while pending.len() < capacity {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        match receiver.try_recv() {
            Ok(job) => pending.push_back(PendingJob::new(job)),
            Err(mpsc::error::TryRecvError::Empty) => {
                if remaining.is_zero() {
                    break;
                }
                std::thread::sleep(remaining.min(Duration::from_micros(100)));
            }
            Err(mpsc::error::TryRecvError::Disconnected) => break,
        }
    }
}

/// Scheduler inputs that cap one selection: `limit` is the number of free
/// entries this call may fill, `max_sequences` caps entries per batch, and
/// `capacity` is the KV pool headroom sampled before the engine call.
pub(crate) struct SelectionLimits {
    pub(crate) max_sequences: usize,
    pub(crate) limit: usize,
    pub(crate) capacity: Option<kestrel_engine::KvCapacity>,
}

impl BatchPolicy {
    fn admit(
        &self,
        engine: &LoadedEngine,
        pending: &mut VecDeque<PendingJob>,
        recent_prompts: &[Vec<u32>],
        max_sequences: usize,
        metrics: &MetricsState,
    ) -> Vec<Job> {
        let limits = SelectionLimits {
            max_sequences,
            limit: max_sequences,
            capacity: engine.kv_capacity(),
        };
        self.select_jobs(engine, pending, recent_prompts, &limits, metrics)
    }

    /// Picks up to `limits.limit` pending jobs with the configured scheduler
    /// policy and KV watermark. `resident_prefix_tokens` is read from `engine`
    /// for LPM; the round-admission path passes an engine-free variant that
    /// reuses the hints sampled before the batch started.
    pub(crate) fn select_jobs(
        &self,
        engine: &LoadedEngine,
        pending: &mut VecDeque<PendingJob>,
        recent_prompts: &[Vec<u32>],
        limits: &SelectionLimits,
        metrics: &MetricsState,
    ) -> Vec<Job> {
        let resident_prefix_tokens: Vec<usize> = match self.scheduler.policy {
            SchedulePolicy::Lpm => pending
                .iter()
                .map(|pending_job| engine.resident_prefix_tokens(&pending_job.job.request.prompt))
                .collect(),
            SchedulePolicy::Fcfs => vec![0; pending.len()],
        };
        self.select_jobs_with_resident(
            pending,
            recent_prompts,
            &resident_prefix_tokens,
            limits,
            metrics,
        )
    }

    /// Selection core shared by the initial batch and the round-admission
    /// callback (which runs while the engine is borrowed, so it scores with
    /// the pre-sampled resident hints in `resident_prefix_tokens`).
    pub(crate) fn select_jobs_with_resident(
        &self,
        pending: &mut VecDeque<PendingJob>,
        recent_prompts: &[Vec<u32>],
        resident_prefix_tokens: &[usize],
        limits: &SelectionLimits,
        metrics: &MetricsState,
    ) -> Vec<Job> {
        let policy = self.scheduler.policy;
        let (outcome, updated_entries) = {
            let mut entries: Vec<SchedulerEntry<'_>> = pending
                .iter()
                .map(|pending_job| SchedulerEntry {
                    prompt: &pending_job.job.request.prompt,
                    enqueued_at: pending_job.job.enqueued_at,
                    wait_steps: pending_job.wait_steps,
                    session_id: pending_job.job.request.session_id,
                    bypassed_by_long: pending_job.bypassed_by_long,
                })
                .collect();
            let spec = SelectionSpec {
                policy,
                watermark: self.scheduler.watermark(),
                lpm_max_wait_steps: self.scheduler.lpm_max_wait_steps,
                max_batch: self.max_batch.min(limits.limit).max(1),
                max_sequences: Some(limits.max_sequences),
                capacity: limits.capacity,
                resident_prefix_tokens,
                recent_prefixes: recent_prompts,
                now: Instant::now(),
            };
            let outcome = select_batch(&mut entries, &spec);
            let updated = entries
                .iter()
                .map(|entry| (entry.wait_steps, entry.bypassed_by_long))
                .collect::<Vec<_>>();
            (outcome, updated)
        };
        for (pending_job, (wait_steps, bypassed_by_long)) in pending.iter_mut().zip(updated_entries)
        {
            pending_job.wait_steps = wait_steps;
            pending_job.bypassed_by_long = bypassed_by_long;
        }
        metrics.record_admission_deferred(u64::try_from(outcome.deferred).unwrap_or(u64::MAX));

        let mut slots: Vec<Option<PendingJob>> =
            std::mem::take(pending).into_iter().map(Some).collect();
        let mut batch = Vec::with_capacity(outcome.selected.len());
        for index in outcome.selected {
            if let Some(pending_job) = slots.get_mut(index).and_then(Option::take) {
                batch.push(pending_job.job);
            }
        }
        let mut remaining = VecDeque::with_capacity(slots.len());
        for pending_job in slots.into_iter().flatten() {
            remaining.push_back(pending_job);
        }
        *pending = remaining;

        batch
    }
}

fn update_expert_offload_metrics(engine: &LoadedEngine, metrics: &MetricsState) {
    let stats = engine
        .expert_offload_stats()
        .map(|stats| ExpertOffloadTelemetry {
            hits: stats.hits,
            misses: stats.misses,
            uploads: stats.uploads,
            evictions: stats.evictions,
            upload_bytes: stats.upload_bytes,
            cpu_fallbacks: stats.cpu_fallbacks,
            resident_slots: u64::try_from(stats.resident_slots).unwrap_or(u64::MAX),
            max_slots: u64::try_from(stats.max_slots).unwrap_or(u64::MAX),
        });
    metrics.update_expert_offload(stats);
}

fn update_kv_tier_metrics(engine: &LoadedEngine, metrics: &MetricsState) {
    let stats = engine.kv_tier_stats().map(|stats| KvTierTelemetry {
        page_reads: stats.page_reads,
        page_writes: stats.page_writes,
        cache_hits: stats.cache_hits,
        cache_misses: stats.cache_misses,
        evictions: stats.evictions,
        staged_tokens: stats.staged_tokens,
        attention_calls: stats.attention_calls,
        quant_mode: u64::from(stats.quant.code()),
    });
    metrics.update_kv_tier(stats);
}

fn process_batch(
    engine: &mut LoadedEngine,
    jobs: Vec<Job>,
    metrics: &MetricsState,
) -> Vec<Vec<u32>> {
    let count = jobs.len();
    let mut requests = Vec::with_capacity(count);
    let mut token_channels = Vec::with_capacity(count);
    let mut replies = Vec::with_capacity(count);
    let mut prompt_tokens = Vec::with_capacity(count);
    let mut max_new_tokens = Vec::with_capacity(count);
    let mut queue_waits = Vec::with_capacity(count);
    let batch_started = Instant::now();
    for job in jobs {
        metrics.record_request();
        let queue_wait = batch_started.saturating_duration_since(job.enqueued_at);
        metrics.record_queue_wait(queue_wait);
        prompt_tokens.push(job.request.prompt.len());
        max_new_tokens.push(job.request.max_new_tokens);
        queue_waits.push(queue_wait);
        requests.push(job.request);
        token_channels.push(job.token_tx);
        replies.push(job.reply);
    }
    let mut last_emitted: Vec<Option<Instant>> = vec![None; count];
    let mut first_emitted: Vec<Option<Instant>> = vec![None; count];
    let mut token_counts: Vec<usize> = vec![0; count];
    let results: Vec<JobResult> =
        match engine.generate_batch_streaming(&requests, |index, token| {
            if let Some(sender) = token_channels.get(index).and_then(Option::as_ref) {
                let _ = sender.send(token);
            }
            let now = Instant::now();
            if let Some(first) = first_emitted.get_mut(index)
                && first.is_none()
            {
                *first = Some(now);
            }
            if let Some(count) = token_counts.get_mut(index) {
                *count = count.saturating_add(1);
            }
            if let Some(last) = last_emitted.get_mut(index) {
                if let Some(previous) = *last {
                    metrics.record_itl(now.saturating_duration_since(previous));
                }
                *last = Some(now);
            }
        }) {
            Ok(outputs) if outputs.len() == count => outputs.into_iter().map(Ok).collect(),
            Ok(outputs) => {
                let message = format!(
                    "engine returned {} outputs for {count} requests",
                    outputs.len()
                );
                (0..count).map(|_| Err(message.clone())).collect()
            }
            Err(error) => {
                let message = error.to_string();
                (0..count).map(|_| Err(message.clone())).collect()
            }
        };
    drop(token_channels);
    let finished = Instant::now();
    for index in 0..count {
        let queue_ms = queue_waits[index].as_secs_f64() * 1000.0;
        let ttft_ms = first_emitted[index]
            .map_or(finished.saturating_duration_since(batch_started), |first| {
                first.saturating_duration_since(batch_started)
            })
            .as_secs_f64()
            * 1000.0;
        let total_ms = last_emitted[index]
            .unwrap_or(finished)
            .saturating_duration_since(batch_started)
            .as_secs_f64()
            * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.0);
        let output_tokens = token_counts[index];
        let tok_per_s = if decode_ms > 0.0 {
            output_tokens.saturating_sub(1) as f64 * 1000.0 / decode_ms
        } else {
            0.0
        };
        let status = if results[index].is_ok() {
            "ok"
        } else {
            "error"
        };
        tracing::info!(
            "request {index} {status} prompt_tokens={} max_new_tokens={} queue_ms={queue_ms:.1} ttft_ms={ttft_ms:.1} total_ms={total_ms:.1} decode_tok_s={tok_per_s:.1} output_tokens={output_tokens}",
            prompt_tokens[index],
            max_new_tokens[index]
        );
    }
    for (reply, result) in replies.into_iter().zip(results) {
        let _ = reply.send(result);
    }
    requests.into_iter().map(|request| request.prompt).collect()
}

#[cfg(test)]
mod tests {
    use super::{BATCH_COALESCE_WINDOW, Job, PendingJob, coalesce_batch, coalesce_window};
    use std::collections::VecDeque;
    use std::time::{Duration, Instant};
    use tokio::sync::{mpsc, oneshot};

    fn job() -> Job {
        let (reply, _rx) = oneshot::channel();
        Job {
            request: kestrel_engine::GenerateRequest {
                session_id: 0,
                thinking_budget: None,
                prompt: vec![1],
                max_new_tokens: 1,
                sampling: kestrel_engine::SamplingParams::greedy(),
                stop_tokens: Vec::new(),
                media: Vec::new(),
            },
            token_tx: None,
            reply,
            enqueued_at: Instant::now(),
        }
    }

    #[test]
    fn coalesce_window_collects_a_request_arriving_just_after_the_first() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        tx.send(job()).expect("send first job");
        let mut pending: VecDeque<PendingJob> = VecDeque::new();
        pending.push_back(PendingJob::new(rx.try_recv().expect("first job")));
        let sender = tx.clone();
        let late = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1));
            let _ = sender.send(job());
        });
        let started = Instant::now();
        coalesce_batch(&mut rx, &mut pending, 2, Duration::from_millis(50));
        assert_eq!(pending.len(), 2, "late request must join the same batch");
        assert!(
            started.elapsed() < Duration::from_millis(50),
            "window must close once the batch is full, waited {:?}",
            started.elapsed()
        );
        late.join().expect("late sender thread");
    }

    #[test]
    fn coalesce_window_is_bounded_for_a_lone_request() {
        let (_tx, mut rx) = mpsc::unbounded_channel();
        let mut pending: VecDeque<PendingJob> = VecDeque::new();
        pending.push_back(PendingJob::new(job()));
        let started = Instant::now();
        coalesce_batch(&mut rx, &mut pending, 4, Duration::from_millis(10));
        let waited = started.elapsed();
        assert_eq!(pending.len(), 1);
        assert!(waited >= Duration::from_millis(9), "waited {waited:?}");
        assert!(waited < Duration::from_millis(120), "waited {waited:?}");
    }

    #[test]
    fn default_window_stays_small_for_single_requests() {
        assert!(BATCH_COALESCE_WINDOW >= Duration::from_millis(1));
        assert!(BATCH_COALESCE_WINDOW <= Duration::from_millis(50));
    }

    #[test]
    fn lone_request_does_not_open_the_coalesce_window() {
        assert_eq!(coalesce_window(1, 2, 0), Duration::ZERO);
        assert_eq!(coalesce_window(1, 4, 0), Duration::ZERO);
    }

    #[test]
    fn a_preparing_companion_opens_the_coalesce_window() {
        assert_eq!(coalesce_window(1, 2, 1), BATCH_COALESCE_WINDOW);
        assert_eq!(coalesce_window(1, 4, 2), BATCH_COALESCE_WINDOW);
    }

    #[test]
    fn full_batches_do_not_wait() {
        assert_eq!(coalesce_window(2, 2, 1), Duration::ZERO);
        assert_eq!(coalesce_window(2, 2, 0), Duration::ZERO);
        // A full batch never waits even when more requests are on the way.
        assert_eq!(coalesce_window(2, 2, 3), Duration::ZERO);
    }

    #[test]
    fn extra_preparing_requests_do_not_shut_a_partial_batch_window() {
        // Four sessions in flight for two slots: the head batch can still be
        // filled to capacity, so the window stays open for its companion.
        assert_eq!(coalesce_window(1, 2, 3), BATCH_COALESCE_WINDOW);
        assert_eq!(coalesce_window(1, 2, 2), BATCH_COALESCE_WINDOW);
        assert_eq!(coalesce_window(2, 4, 2), BATCH_COALESCE_WINDOW);
    }
}
