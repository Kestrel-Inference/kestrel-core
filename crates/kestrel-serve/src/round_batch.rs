// SPDX-License-Identifier: Apache-2.0

//! Round-admission batch processing for the serve worker.
//!
//! A round-admission package runs one batch over a fixed `capacity` of entry
//! slots and calls back at round boundaries with a window of free entries. The
//! worker fills each window from its pending queue with the same scheduler
//! policy and KV watermark used for the initial batch, so a queued request
//! starts as soon as an entry frees instead of waiting for the whole batch.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::time::Instant;

use kestrel_engine::{
    EngineError, GenerateOutput, GenerateRequest, KvCapacity, LoadedEngine, RoundAdmitWindow,
};
use tokio::sync::{mpsc, oneshot};

use crate::metrics::MetricsState;
use crate::worker::{
    BatchPolicy, Job, JobResult, PendingJob, RECENT_PROMPT_HISTORY_CAP, SelectionLimits,
};

/// Bookkeeping for one active batch entry.
struct EntryState {
    reply: Option<oneshot::Sender<JobResult>>,
    token_tx: Option<mpsc::UnboundedSender<u32>>,
    prompt: Vec<u32>,
    prompt_tokens: usize,
    max_new_tokens: usize,
    queue_wait_ms: f64,
    batch_started: Instant,
    first_emitted: Option<Instant>,
    last_emitted: Option<Instant>,
    token_count: usize,
}

impl EntryState {
    fn from_job(job: Job, batch_started: Instant, metrics: &MetricsState) -> Self {
        metrics.record_request();
        let queue_wait = batch_started.saturating_duration_since(job.enqueued_at);
        metrics.record_queue_wait(queue_wait);
        let prompt_tokens = job.request.prompt.len();
        let max_new_tokens = job.request.max_new_tokens;
        Self {
            reply: Some(job.reply),
            token_tx: job.token_tx,
            prompt: job.request.prompt,
            prompt_tokens,
            max_new_tokens,
            queue_wait_ms: queue_wait.as_secs_f64() * 1000.0,
            batch_started,
            first_emitted: None,
            last_emitted: None,
            token_count: 0,
        }
    }

    /// Streams one token to the client channel and records timing.
    fn emit(&mut self, token: u32, now: Instant, metrics: &MetricsState) {
        if let Some(sender) = self.token_tx.as_ref() {
            let _ = sender.send(token);
        }
        if self.first_emitted.is_none() {
            self.first_emitted = Some(now);
        }
        self.token_count = self.token_count.saturating_add(1);
        if let Some(previous) = self.last_emitted {
            metrics.record_itl(now.saturating_duration_since(previous));
        }
        self.last_emitted = Some(now);
    }

    /// Answers the entry's client and logs its request line.
    fn finish(mut self, entry: usize, result: JobResult) {
        let finished = Instant::now();
        let ttft_ms = self
            .first_emitted
            .map_or(
                finished.saturating_duration_since(self.batch_started),
                |first| first.saturating_duration_since(self.batch_started),
            )
            .as_secs_f64()
            * 1000.0;
        let total_ms = self
            .last_emitted
            .unwrap_or(finished)
            .saturating_duration_since(self.batch_started)
            .as_secs_f64()
            * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.0);
        let tok_per_s = if decode_ms > 0.0 {
            self.token_count.saturating_sub(1) as f64 * 1000.0 / decode_ms
        } else {
            0.0
        };
        let status = if result.is_ok() { "ok" } else { "error" };
        tracing::info!(
            "request {entry} {status} prompt_tokens={} max_new_tokens={} queue_ms={:.1} ttft_ms={ttft_ms:.1} total_ms={total_ms:.1} decode_tok_s={tok_per_s:.1} output_tokens={}",
            self.prompt_tokens,
            self.max_new_tokens,
            self.queue_wait_ms,
            self.token_count
        );
        if let Some(reply) = self.reply.take() {
            let _ = reply.send(result);
        }
    }
}

/// State shared by the three engine callbacks of one round batch: the entry
/// slots, the pending queue they are filled from, the recent-prompt history
/// the scheduler uses as an LCP hint, and the KV capacity sampled before the
/// engine call (the engine is mutably borrowed while the batch runs).
struct RoundBook<'a> {
    slots: RefCell<Vec<Option<EntryState>>>,
    pending: RefCell<&'a mut VecDeque<PendingJob>>,
    recent_prompts: RefCell<&'a mut Vec<Vec<u32>>>,
    capacity_kv: Option<KvCapacity>,
    max_sequences: usize,
    batch_started: Instant,
}

/// Fills one admission window from the pending queue: drains the channel,
/// selects up to `window.max_count` jobs with the scheduler policy, books
/// them into entries `window.index..` and returns their requests in order.
fn admit_window(
    book: &RoundBook<'_>,
    policy: &BatchPolicy,
    receiver: &mut mpsc::UnboundedReceiver<Job>,
    window: RoundAdmitWindow,
    metrics: &MetricsState,
) -> Result<Vec<GenerateRequest>, EngineError> {
    drain_receiver(receiver, &mut book.pending.borrow_mut());
    let limits = SelectionLimits {
        max_sequences: book.max_sequences,
        limit: window.max_count,
        capacity: book.capacity_kv,
    };
    let mut pending = book.pending.borrow_mut();
    let resident: Vec<usize> = pending
        .iter()
        .map(|job| job.resident_prefix_tokens)
        .collect();
    let jobs = policy.select_jobs_with_resident(
        &mut pending,
        &book.recent_prompts.borrow(),
        &resident,
        &limits,
        metrics,
    );
    drop(pending);
    let mut slots = book.slots.borrow_mut();
    let mut requests = Vec::with_capacity(jobs.len());
    for (offset, job) in jobs.into_iter().enumerate() {
        let entry = window.index + offset;
        let Some(slot) = slots.get_mut(entry) else {
            return Err(EngineError::InvalidArgument(format!(
                "round admit entry {entry} exceeds capacity {}",
                slots.len()
            )));
        };
        if slot.is_some() {
            return Err(EngineError::InvalidArgument(format!(
                "round admit entry {entry} is already active"
            )));
        }
        requests.push(job.request.clone());
        *slot = Some(EntryState::from_job(job, book.batch_started, metrics));
    }
    Ok(requests)
}

/// Inputs owned by the worker loop for one round-admission batch.
pub(crate) struct RoundBatch {
    pub(crate) capacity: usize,
    pub(crate) max_sequences: usize,
}

/// Runs one round-admission batch to completion: `initial` (already booked in
/// entries `0..initial.len()`) starts the batch and every window the engine
/// opens is filled from `pending`. `pending` and `recent_prompts` are updated
/// in place by the batch's callbacks.
pub(crate) struct RoundRun<'a> {
    pub(crate) engine: &'a mut LoadedEngine,
    pub(crate) policy: &'a BatchPolicy,
    pub(crate) initial: Vec<Job>,
    pub(crate) pending: &'a mut VecDeque<PendingJob>,
    pub(crate) recent_prompts: &'a mut Vec<Vec<u32>>,
    pub(crate) receiver: &'a mut mpsc::UnboundedReceiver<Job>,
    pub(crate) limits: RoundBatch,
    pub(crate) metrics: &'a MetricsState,
}

pub(crate) fn run(run: RoundRun<'_>) {
    let RoundRun {
        engine,
        policy,
        initial,
        pending,
        recent_prompts,
        receiver,
        limits,
        metrics,
    } = run;
    let RoundBatch {
        capacity,
        max_sequences,
    } = limits;
    drain_receiver(receiver, pending);
    let capacity_kv = engine.kv_capacity();
    let batch_started = Instant::now();
    let mut requests = Vec::with_capacity(initial.len());
    let mut slot_states: Vec<Option<EntryState>> = (0..capacity).map(|_| None).collect();
    for (entry, job) in initial.into_iter().enumerate() {
        if let Some(slot) = slot_states.get_mut(entry) {
            requests.push(job.request.clone());
            *slot = Some(EntryState::from_job(job, batch_started, metrics));
        }
    }
    let book = RoundBook {
        slots: RefCell::new(slot_states),
        pending: RefCell::new(pending),
        recent_prompts: RefCell::new(recent_prompts),
        capacity_kv,
        max_sequences,
        batch_started,
    };
    let outcome = {
        let mut admit = |window: RoundAdmitWindow, out: &mut Vec<GenerateRequest>| {
            let admitted = admit_window(&book, policy, receiver, window, metrics)?;
            out.extend(admitted);
            Ok(())
        };
        let mut on_token = |entry: usize, token: u32| {
            if let Some(Some(state)) = book.slots.borrow_mut().get_mut(entry) {
                state.emit(token, Instant::now(), metrics);
            }
        };
        let mut on_finish = |entry: usize, output: GenerateOutput| {
            finish_entry(&book, entry, output);
        };
        engine.generate_batch_round(
            capacity,
            &requests,
            &mut admit,
            &mut on_token,
            &mut on_finish,
        )
    };
    let mut slots = book.slots.into_inner();
    if let Err(error) = outcome {
        let message = error.to_string();
        for (entry, slot) in slots.iter_mut().enumerate() {
            if let Some(state) = slot.take() {
                state.finish(entry, Err(message.clone()));
            }
        }
    }
    metrics.set_scheduler_queue_depth(book.pending.borrow().len());
}

/// Answers one finished entry and records its prompt for the LCP hint.
fn finish_entry(book: &RoundBook<'_>, entry: usize, output: GenerateOutput) {
    let state = book
        .slots
        .borrow_mut()
        .get_mut(entry)
        .and_then(Option::take);
    let Some(state) = state else {
        return;
    };
    let prompt = state.prompt.clone();
    state.finish(entry, Ok(output));
    let mut recent = book.recent_prompts.borrow_mut();
    if recent.len() >= RECENT_PROMPT_HISTORY_CAP {
        recent.remove(0);
    }
    recent.push(prompt);
}

/// Drains the request channel into `pending` without blocking.
fn drain_receiver(receiver: &mut mpsc::UnboundedReceiver<Job>, pending: &mut VecDeque<PendingJob>) {
    while let Ok(job) = receiver.try_recv() {
        pending.push_back(PendingJob::new(job));
    }
}
