// SPDX-License-Identifier: Apache-2.0

//! SGLang-aligned waiting-queue scheduling for the synchronous V3 serve worker.
//!
//! The worker processes one engine batch to completion at a time, holding the
//! remaining requests in a pending queue. Between batches this module decides
//! which pending requests to admit next:
//!
//! - [`SchedulePolicy::Fcfs`] keeps strict arrival order.
//! - [`SchedulePolicy::Lpm`] prefers prompts whose prefix is already resident
//!   in the engine prefix cache and prompts sharing long prefixes with other
//!   pending or recently completed requests, with bounded anti-starvation.
//! - [`AdmissionWatermark`] reserves KV headroom for decode growth based on the
//!   engine's live KV pool capacity so admitting a long prompt batch cannot
//!   exhaust the headroom needed by the sequences in that batch.

use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use kestrel_engine::KvCapacity;

/// Default admission-watermark conservativeness (`--schedule-conservativeness`).
pub const DEFAULT_SCHEDULE_CONSERVATIVENESS: f32 = 1.0;
/// Default number of deferred selection rounds before LPM anti-starvation kicks in.
pub const DEFAULT_LPM_MAX_WAIT_STEPS: usize = 16;
/// Default age after which a deferred pending request is considered starved.
pub const LPM_STARVATION_WAIT: Duration = Duration::from_secs(30);
/// Prompt length at or below which a waiting request enters the SJF short fast lane.
pub const SJF_SHORT_PROMPT_TOKENS: usize = 256;
/// Deferred rounds a short prompt must wait before the SJF fast lane admits it.
pub const SJF_FAST_LANE_WAIT_STEPS: usize = 2;

/// Waiting-queue ordering policy (`--schedule-policy lpm|fcfs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulePolicy {
    /// Longest prefix match (resident prefix + shared prompt prefix affinity).
    #[default]
    Lpm,
    /// Strict first-come first-served arrival order.
    Fcfs,
}

impl SchedulePolicy {
    /// Canonical Prometheus / CLI name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lpm => "lpm",
            Self::Fcfs => "fcfs",
        }
    }

    /// Parses `lpm` (or `longest_prefix_match`) and `fcfs` (or `fifo`).
    pub fn parse_str(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "lpm" | "longest_prefix_match" => Ok(Self::Lpm),
            "fcfs" | "fifo" => Ok(Self::Fcfs),
            other => bail!("unsupported schedule policy '{other}' (expected lpm or fcfs)"),
        }
    }
}

/// SGLang-style admission KV watermark (`--schedule-conservativeness`).
///
/// Reserves KV blocks proportional to the number of active decoders in the
/// admitted batch so prompt prefill cannot consume the decode headroom and
/// trigger KV OOM preemption inside the batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmissionWatermark {
    conservativeness: f32,
}

impl Default for AdmissionWatermark {
    fn default() -> Self {
        Self {
            conservativeness: DEFAULT_SCHEDULE_CONSERVATIVENESS,
        }
    }
}

impl AdmissionWatermark {
    /// Minimum total KV block count before watermark reservation activates.
    pub const MIN_POOL_BLOCKS: usize = 32;

    /// Clamps finite factors to `0.0..=4.0`; non-finite values fall back to `1.0`.
    pub fn new(conservativeness: f32) -> Self {
        let clamped = if conservativeness.is_finite() {
            conservativeness.clamp(0.0, 4.0)
        } else {
            DEFAULT_SCHEDULE_CONSERVATIVENESS
        };
        Self {
            conservativeness: clamped,
        }
    }

    /// Effective conservativeness factor after clamping.
    #[inline]
    pub fn conservativeness(&self) -> f32 {
        self.conservativeness
    }

    /// Updates the factor; non-finite values are ignored and finite values clamp.
    #[inline]
    pub fn set_conservativeness(&mut self, conservativeness: f32) {
        if conservativeness.is_finite() {
            self.conservativeness = conservativeness.clamp(0.0, 4.0);
        }
    }

    /// Extra KV blocks reserved for `active_decoders` decoding sequences.
    ///
    /// Returns `0` when idle, when conservativeness is disabled, or when the
    /// pool is smaller than [`Self::MIN_POOL_BLOCKS`].
    #[inline]
    pub fn reserved_blocks(&self, active_decoders: usize, total_blocks: usize) -> usize {
        if active_decoders == 0
            || self.conservativeness <= 0.0
            || total_blocks < Self::MIN_POOL_BLOCKS
        {
            return 0;
        }
        let raw = ((active_decoders as f32) * self.conservativeness * 2.0).ceil() as usize;
        raw.min(total_blocks / 8)
    }
}

/// Validated scheduler configuration shared by `ServeConfig` and the worker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchedulerPolicyConfig {
    pub policy: SchedulePolicy,
    pub conservativeness: f32,
    pub lpm_max_wait_steps: usize,
}

impl Default for SchedulerPolicyConfig {
    fn default() -> Self {
        Self {
            policy: SchedulePolicy::Lpm,
            conservativeness: DEFAULT_SCHEDULE_CONSERVATIVENESS,
            lpm_max_wait_steps: DEFAULT_LPM_MAX_WAIT_STEPS,
        }
    }
}

impl SchedulerPolicyConfig {
    /// Validates that conservativeness is finite and within `0.0..=4.0`.
    pub fn validate_conservativeness(value: f32) -> Result<(), String> {
        if !value.is_finite() || !(0.0..=4.0).contains(&value) {
            return Err(format!(
                "schedule conservativeness must be finite and between 0.0 and 4.0 (got {value})"
            ));
        }
        Ok(())
    }

    /// Builds a config with default anti-starvation threshold.
    pub fn new(policy: SchedulePolicy, conservativeness: f32) -> Result<Self, String> {
        Self::validate_conservativeness(conservativeness)?;
        Ok(Self {
            policy,
            conservativeness,
            lpm_max_wait_steps: DEFAULT_LPM_MAX_WAIT_STEPS,
        })
    }

    /// Admission watermark derived from the configured conservativeness.
    pub fn watermark(&self) -> AdmissionWatermark {
        AdmissionWatermark::new(self.conservativeness)
    }
}

/// Borrowed view of one pending request for pure scheduler selection.
#[derive(Debug, Clone, Copy)]
pub struct SchedulerEntry<'a> {
    pub prompt: &'a [u32],
    pub enqueued_at: Instant,
    pub wait_steps: usize,
    pub session_id: u64,
    /// Set when a long prompt was admitted while this short prompt stayed pending.
    pub bypassed_by_long: bool,
}

/// Resident-prefix and shared-prefix affinity score for an LPM candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LpmScore {
    pub resident_tokens: usize,
    pub lcp_tokens: usize,
}

impl LpmScore {
    /// Combined LPM score (higher is preferred).
    #[inline]
    pub fn total(self) -> usize {
        self.resident_tokens.saturating_add(self.lcp_tokens)
    }
}

/// Inputs for one scheduler selection round.
#[derive(Debug, Clone, Copy)]
pub struct SelectionSpec<'a> {
    pub policy: SchedulePolicy,
    pub watermark: AdmissionWatermark,
    pub lpm_max_wait_steps: usize,
    pub max_batch: usize,
    pub max_sequences: Option<usize>,
    pub capacity: Option<KvCapacity>,
    /// Resident prefix token estimate per pending entry (parallel to entries).
    pub resident_prefix_tokens: &'a [usize],
    /// Bounded recent completed prompt history used as an LCP tie-break hint.
    pub recent_prefixes: &'a [Vec<u32>],
    pub now: Instant,
}

/// Result of one selection round. `selected` holds pending indices in dispatch
/// priority order; `deferred` counts entries left pending this round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectionOutcome {
    pub selected: Vec<usize>,
    pub deferred: usize,
}

/// Longest common prefix length in tokens.
#[inline]
pub fn common_prefix_len(left: &[u32], right: &[u32]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

/// Scores every entry for LPM: resident engine prefix plus the longest common
/// prefix with any other pending entry or recent completed prompt.
pub fn score_lpm(
    entries: &[SchedulerEntry<'_>],
    resident_prefix_tokens: &[usize],
    recent_prefixes: &[Vec<u32>],
) -> Vec<LpmScore> {
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let resident_tokens = resident_prefix_tokens.get(index).copied().unwrap_or(0);
            let mut lcp_tokens = 0usize;
            for (other_index, other) in entries.iter().enumerate() {
                if other_index != index {
                    lcp_tokens = lcp_tokens.max(common_prefix_len(entry.prompt, other.prompt));
                }
            }
            for recent in recent_prefixes {
                lcp_tokens = lcp_tokens.max(common_prefix_len(entry.prompt, recent));
            }
            LpmScore {
                resident_tokens,
                lcp_tokens,
            }
        })
        .collect()
}

/// Selects the next batch from `entries`, incrementing `wait_steps` on every
/// entry left pending. At least one entry is admitted whenever `entries` is
/// non-empty so a single oversized prompt cannot livelock the worker (the
/// engine reports its own KV error if the prompt truly cannot fit).
pub fn select_batch(
    entries: &mut [SchedulerEntry<'_>],
    spec: &SelectionSpec<'_>,
) -> SelectionOutcome {
    if entries.is_empty() {
        return SelectionOutcome {
            selected: Vec::new(),
            deferred: 0,
        };
    }
    let limit = spec
        .max_batch
        .min(spec.max_sequences.unwrap_or(usize::MAX))
        .max(1);
    let order = priority_order(entries, spec);
    let mut selected = Vec::with_capacity(limit.min(entries.len()));
    let mut selected_flags = vec![false; entries.len()];
    let mut selected_prompt_blocks = 0usize;
    for index in order {
        if selected.len() >= limit {
            break;
        }
        let entry = &entries[index];
        let required_blocks = spec.capacity.map_or(0, |capacity| {
            if capacity.block_size == 0 {
                0
            } else {
                entry.prompt.len().div_ceil(capacity.block_size)
            }
        });
        let admit = if selected.is_empty() {
            true
        } else {
            match spec.capacity {
                Some(capacity) if capacity.block_size > 0 => {
                    let resulting = selected.len().saturating_add(1);
                    let reserved = spec
                        .watermark
                        .reserved_blocks(resulting, capacity.total_blocks);
                    selected_prompt_blocks
                        .saturating_add(required_blocks)
                        .saturating_add(reserved)
                        <= capacity.free_blocks
                }
                _ => true,
            }
        };
        if admit {
            selected_flags[index] = true;
            selected.push(index);
            selected_prompt_blocks = selected_prompt_blocks.saturating_add(required_blocks);
        }
    }
    let selected_includes_long = selected_flags.iter().enumerate().any(|(index, selected)| {
        *selected && entries[index].prompt.len() > SJF_SHORT_PROMPT_TOKENS
    });
    for (index, entry) in entries.iter_mut().enumerate() {
        if !selected_flags[index] {
            entry.wait_steps = entry.wait_steps.saturating_add(1);
            if spec.policy == SchedulePolicy::Lpm
                && selected_includes_long
                && entry.prompt.len() <= SJF_SHORT_PROMPT_TOKENS
            {
                entry.bypassed_by_long = true;
            }
        }
    }
    SelectionOutcome {
        deferred: entries.len() - selected.len(),
        selected,
    }
}

#[derive(Debug, Clone, Copy)]
struct RankedCandidate {
    index: usize,
    resident: usize,
    lcp: usize,
    score: usize,
    uncached: usize,
    starved: bool,
    short_fast_lane: bool,
}

impl RankedCandidate {
    #[inline]
    fn priority_tier(self) -> u8 {
        if self.starved {
            0
        } else if self.short_fast_lane {
            1
        } else {
            2
        }
    }
}

fn priority_order(entries: &[SchedulerEntry<'_>], spec: &SelectionSpec<'_>) -> Vec<usize> {
    match spec.policy {
        SchedulePolicy::Fcfs => {
            let mut indices: Vec<usize> = (0..entries.len()).collect();
            indices.sort_by(|&left, &right| {
                entries[left]
                    .enqueued_at
                    .cmp(&entries[right].enqueued_at)
                    .then_with(|| left.cmp(&right))
            });
            indices
        }
        SchedulePolicy::Lpm => {
            let scores = score_lpm(entries, spec.resident_prefix_tokens, spec.recent_prefixes);
            let mut ranked: Vec<RankedCandidate> = (0..entries.len())
                .map(|index| {
                    let entry = &entries[index];
                    let starved = is_starved(entry, spec);
                    let short_fast_lane = !starved
                        && entry.prompt.len() <= SJF_SHORT_PROMPT_TOKENS
                        && (entry.wait_steps >= SJF_FAST_LANE_WAIT_STEPS || entry.bypassed_by_long);
                    RankedCandidate {
                        index,
                        resident: scores[index].resident_tokens,
                        lcp: scores[index].lcp_tokens,
                        score: scores[index].total(),
                        uncached: entry
                            .prompt
                            .len()
                            .saturating_sub(scores[index].resident_tokens),
                        starved,
                        short_fast_lane,
                    }
                })
                .collect();
            ranked.sort_by(|left, right| {
                let left_tier = left.priority_tier();
                let right_tier = right.priority_tier();
                if left_tier != right_tier {
                    return left_tier.cmp(&right_tier);
                }
                let left_entry = &entries[left.index];
                let right_entry = &entries[right.index];
                match left_tier {
                    0 => left_entry
                        .enqueued_at
                        .cmp(&right_entry.enqueued_at)
                        .then_with(|| right_entry.wait_steps.cmp(&left_entry.wait_steps))
                        .then_with(|| left.index.cmp(&right.index)),
                    1 => left_entry
                        .enqueued_at
                        .cmp(&right_entry.enqueued_at)
                        .then_with(|| left.index.cmp(&right.index)),
                    _ => right
                        .score
                        .cmp(&left.score)
                        .then_with(|| left.uncached.cmp(&right.uncached))
                        .then_with(|| right.resident.cmp(&left.resident))
                        .then_with(|| right.lcp.cmp(&left.lcp))
                        .then_with(|| left_entry.enqueued_at.cmp(&right_entry.enqueued_at))
                        .then_with(|| left.index.cmp(&right.index)),
                }
            });
            ranked
                .into_iter()
                .map(|candidate| candidate.index)
                .collect()
        }
    }
}

fn is_starved(entry: &SchedulerEntry<'_>, spec: &SelectionSpec<'_>) -> bool {
    entry.wait_steps >= spec.lpm_max_wait_steps
        || spec.now.saturating_duration_since(entry.enqueued_at) >= LPM_STARVATION_WAIT
}

#[cfg(test)]
mod tests;
