// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::SyncSender;
use std::time::Instant;

use kestrel_engine::{EngineConfig, GenerateOutput, GenerateRequest, LoadedEngine, StageBackend};
use tokio::sync::{mpsc, oneshot};

use crate::metrics::{ExpertOffloadTelemetry, KvTierTelemetry, MetricsState};
use crate::scheduler::{
    SchedulePolicy, SchedulerEntry, SchedulerPolicyConfig, SelectionSpec, select_batch,
};

pub(crate) type JobResult = Result<GenerateOutput, String>;
pub(crate) type JobSender = mpsc::UnboundedSender<Job>;

const RECENT_PROMPT_HISTORY_CAP: usize = 8;

pub(crate) struct Job {
    pub(crate) request: GenerateRequest,
    pub(crate) token_tx: Option<mpsc::UnboundedSender<u32>>,
    pub(crate) reply: oneshot::Sender<JobResult>,
    pub(crate) enqueued_at: Instant,
}

struct PendingJob {
    job: Job,
    wait_steps: usize,
    bypassed_by_long: bool,
}

impl PendingJob {
    fn new(job: Job) -> Self {
        Self {
            job,
            wait_steps: 0,
            bypassed_by_long: false,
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

        let prompts = process_batch(&mut engine, batch, &metrics);
        for prompt in prompts {
            if recent_prompts.len() >= RECENT_PROMPT_HISTORY_CAP {
                recent_prompts.remove(0);
            }
            recent_prompts.push(prompt);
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

impl BatchPolicy {
    fn admit(
        &self,
        engine: &LoadedEngine,
        pending: &mut VecDeque<PendingJob>,
        recent_prompts: &[Vec<u32>],
        max_sequences: usize,
        metrics: &MetricsState,
    ) -> Vec<Job> {
        let policy = self.scheduler.policy;
        let capacity = engine.kv_capacity();
        let resident_prefix_tokens: Vec<usize> = match policy {
            SchedulePolicy::Lpm => pending
                .iter()
                .map(|pending_job| engine.resident_prefix_tokens(&pending_job.job.request.prompt))
                .collect(),
            SchedulePolicy::Fcfs => vec![0; pending.len()],
        };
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
                max_batch: self.max_batch,
                max_sequences: Some(max_sequences),
                capacity,
                resident_prefix_tokens: &resident_prefix_tokens,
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
    let batch_started = Instant::now();
    for job in jobs {
        metrics.record_request();
        metrics.record_queue_wait(batch_started.saturating_duration_since(job.enqueued_at));
        requests.push(job.request);
        token_channels.push(job.token_tx);
        replies.push(job.reply);
    }
    let mut last_emitted: Vec<Option<Instant>> = vec![None; count];
    let results: Vec<JobResult> =
        match engine.generate_batch_streaming(&requests, |index, token| {
            if let Some(sender) = token_channels.get(index).and_then(Option::as_ref) {
                let _ = sender.send(token);
            }
            if let Some(last) = last_emitted.get_mut(index) {
                let now = Instant::now();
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
    for (reply, result) in replies.into_iter().zip(results) {
        let _ = reply.send(result);
    }
    requests.into_iter().map(|request| request.prompt).collect()
}
