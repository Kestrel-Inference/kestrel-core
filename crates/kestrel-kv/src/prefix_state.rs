// SPDX-License-Identifier: Apache-2.0
// Kestrel v1.0 — Lossless Hybrid Prefix Cache for recurrent/SWA checkpoints
// synchronized with `PagedKvPool` via FlashStates `state_cost`, Unit Eviction,
// and optional session soft-protection.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::block_pool::PagedKvPool;
use crate::prefix_policy::prefill_cost_units;
pub use crate::prefix_policy::{
    CheckpointTier, DetachedStateEviction, HybridCacheTierMetrics, HybridCheckpointLevel,
    HybridPrefixEntry, HybridStateKind, PrefixCacheStats, RadixEvictionPolicy,
    SparseCheckpointPolicy,
};
use crate::radix_cache::EvictedBlocks;

/// Retention policy and reconstruction cost for a prefix checkpoint.
pub struct CheckpointMeta {
    pub tier: CheckpointTier,
    pub is_fork: bool,
    pub rebuild_tokens: usize,
}

#[path = "prefix_state_ops.rs"]
mod prefix_state_ops;

/// Maximum active endpoint checkpoints soft-protected per explicit `session_id` before older
/// turns in the same session are demoted to `CheckpointTier::Superseded`.
const SESSION_SOFT_PROTECT_TURNS: usize = 2;

/// Synchronized prefix checkpoint manager for hybrid recurrent-state and sliding-window architectures.
///
/// Maps `PagedKvPool` `UnifiedRadixCache` block hashes (`u64`) to exact state snapshots so
/// prefix hits restore BOTH paged KV blocks and recurrent/SWA state bit-for-bit.
pub struct HybridPrefixCache {
    free_state_slots: VecDeque<i32>,
    state_slot_capacity: usize,
    periodic_reserve: usize,
    default_periodic_reserve: usize,
    max_entries: usize,
    max_boundary_bytes: usize,
    boundary_bytes_used: usize,
    entries: HashMap<u64, HybridPrefixEntry>,
    policy: SparseCheckpointPolicy,
    eviction_policy: RadixEvictionPolicy,
    checkpoint_level: HybridCheckpointLevel,
    session_history: HashMap<u64, VecDeque<u64>>,
    detached_evictions: Vec<DetachedStateEviction>,
    tick: u64,
    aging_clock: f64,
    evictions: u64,
    hits: AtomicU64,
    misses: AtomicU64,
    matched_tokens: AtomicU64,
}

impl HybridPrefixCache {
    /// Creates a cache managing dedicated state snapshot slots `[slot_start .. slot_start + n)`.
    pub fn new_state_slots(slot_start: i32, num_checkpoint_slots: usize) -> Self {
        Self::new(slot_start, num_checkpoint_slots, num_checkpoint_slots, 0)
    }

    /// Creates a cache managing compact CPU boundary states bounded by entries & RAM bytes (`0` = unbounded).
    pub fn new_compact(max_entries: usize, max_boundary_bytes: usize) -> Self {
        Self::new(0, 0, max_entries, max_boundary_bytes)
    }

    pub fn new(
        state_slot_start: i32,
        state_checkpoint_slots: usize,
        max_entries: usize,
        max_boundary_bytes: usize,
    ) -> Self {
        let free_state_slots = crate::slot_ids::free_ids(state_slot_start, state_checkpoint_slots);
        let state_checkpoint_slots = free_state_slots.len(); // Reserve ~12.5% of large production state snapshot pools (`cap >= 64`) for interior
        // `Periodic` checkpoints so active `Endpoint` traffic never starves mid-prompt fallback
        // checkpoints to zero, while small/tight pools (`cap < 64`, e.g. `cap=17` at C=16) keep
        // full `Endpoint` capacity (`RSI-0076` / `RSI-0081`).
        let periodic_reserve = if state_checkpoint_slots >= 64 {
            (state_checkpoint_slots / 8).clamp(4, 128)
        } else {
            0
        };
        Self {
            free_state_slots,
            state_slot_capacity: state_checkpoint_slots,
            periodic_reserve,
            default_periodic_reserve: periodic_reserve,
            max_entries,
            max_boundary_bytes,
            boundary_bytes_used: 0,
            entries: HashMap::new(),
            policy: SparseCheckpointPolicy::default(),
            eviction_policy: RadixEvictionPolicy::default(),
            checkpoint_level: HybridCheckpointLevel::default(),
            session_history: HashMap::new(),
            detached_evictions: Vec::new(),
            tick: 0,
            aging_clock: 0.0,
            evictions: 0,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            matched_tokens: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn policy(&self) -> SparseCheckpointPolicy {
        self.policy
    }
    #[inline]
    pub fn set_policy(&mut self, policy: SparseCheckpointPolicy) {
        self.policy = policy;
        if self.checkpoint_level == HybridCheckpointLevel::Minimal {
            self.policy.retention_interval_tokens = 0;
        }
    }

    #[inline]
    pub fn eviction_policy(&self) -> RadixEvictionPolicy {
        self.eviction_policy
    }
    #[inline]
    pub fn set_eviction_policy(&mut self, policy: RadixEvictionPolicy) {
        self.eviction_policy = policy;
    }

    #[inline]
    pub fn checkpoint_level(&self) -> HybridCheckpointLevel {
        self.checkpoint_level
    }

    /// Protect one interior checkpoint per eight slots when a tight state-slot pool
    /// (`cap < 64`) can still fit two slots per admitted sequence (`cap / 2 >= concurrency`).
    /// Sub-eight and `concurrency + 1` pools keep their full endpoint capacity.
    pub fn with_endpoint_capacity(mut self, concurrency: usize) -> Self {
        let cap = self.state_slot_capacity;
        if cap < 64 && cap / 2 >= concurrency.max(1) {
            self.default_periodic_reserve = cap / 8;
            if self.checkpoint_level != HybridCheckpointLevel::Minimal {
                self.periodic_reserve = self.default_periodic_reserve;
            }
        }
        self
    }
    pub fn set_checkpoint_level(&mut self, level: HybridCheckpointLevel) {
        self.checkpoint_level = level;
        match level {
            HybridCheckpointLevel::Minimal => {
                self.periodic_reserve = 0;
                self.policy.retention_interval_tokens = 0;
            }
            HybridCheckpointLevel::ForkEndpoint | HybridCheckpointLevel::Chunked => {
                self.periodic_reserve = self.default_periodic_reserve;
            }
        }
    }

    /// Drains state checkpoints evicted by slot/memory pressure since the previous drain so
    /// `PagedKvPool` can immediately execute FlashStates Unit Eviction on their exclusive KV tail.
    pub fn drain_detached_evictions(&mut self) -> Vec<DetachedStateEviction> {
        std::mem::take(&mut self.detached_evictions)
    }

    /// Drains state checkpoints evicted by slot/memory pressure and executes FlashStates Unit
    /// Eviction on `kv_pool` for each: detaches the state anchor, reclaims exclusive trailing
    /// unpinned KV blocks, and atomically offloads the state snapshot + KV metadata to L2
    /// HiCache when enabled. Aggregated reclaimed physical block IDs and hashes are returned.
    pub fn detach_evicted_units(&mut self, kv_pool: &mut PagedKvPool) -> EvictedBlocks {
        let mut total = EvictedBlocks::default();
        for ev in self.drain_detached_evictions() {
            let evicted = match ev.state {
                HybridStateKind::StateSlot(slot) if slot >= 0 => kv_pool
                    .detach_state_anchor_and_reclaim_unit_with_snapshot(
                        ev.block_hash,
                        Some(slot as usize),
                        None,
                    ),
                HybridStateKind::StateSlot(_) => {
                    kv_pool.detach_state_anchor_and_reclaim_unit(ev.block_hash)
                }
                HybridStateKind::CompactBoundary(bytes) => kv_pool
                    .detach_state_anchor_and_reclaim_unit_with_snapshot(
                        ev.block_hash,
                        Some(0),
                        Some(bytes),
                    ),
            };
            total.block_ids.extend(evicted.block_ids);
            total.hashes.extend(evicted.hashes);
        }
        total
    }

    /// Number of dedicated state checkpoint slots managed by this cache.
    #[inline]
    pub fn state_slot_capacity(&self) -> usize {
        self.state_slot_capacity
    }

    /// Number of currently free state checkpoint slots.
    #[inline]
    pub fn free_state_slots(&self) -> usize {
        self.free_state_slots.len()
    }

    /// Returns a structured snapshot of state-checkpoint tier occupancy and active policies.
    pub fn tier_metrics(&self) -> HybridCacheTierMetrics {
        let (mut endpoints, mut forks, mut periodic, mut superseded) = (0, 0, 0, 0);
        for e in self.entries.values() {
            match e.tier {
                CheckpointTier::Endpoint => endpoints += 1,
                CheckpointTier::Periodic => periodic += 1,
                CheckpointTier::Superseded => superseded += 1,
            }
            if e.is_fork {
                forks += 1;
            }
        }
        HybridCacheTierMetrics {
            capacity: self.state_slot_capacity,
            free_slots: self.free_state_slots.len(),
            endpoint_count: endpoints,
            fork_count: forks,
            periodic_count: periodic,
            superseded_count: superseded,
            periodic_reserve: self.periodic_reserve,
            evictions: self.evictions,
            eviction_policy: self.eviction_policy,
            checkpoint_level: self.checkpoint_level,
        }
    }

    /// Associates `block_hash` with logical `session_id` (host-side `--enable-session-radix-cache`
    /// semantics): keeps up to the newest 2 active endpoint turns per session protected and
    /// demotes older non-fork unpinned turns in the same session to `CheckpointTier::Superseded`.
    pub fn record_session_checkpoint(&mut self, session_id: u64, block_hash: u64) {
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.session_id = Some(session_id);
        } else {
            return;
        }
        let clock = self.aging_clock;
        let hist = self.session_history.entry(session_id).or_default();
        hist.retain(|&h| h != block_hash && self.entries.contains_key(&h));
        hist.push_back(block_hash);
        while hist.len() > SESSION_SOFT_PROTECT_TURNS {
            let Some(old_hash) = hist.pop_front() else {
                break;
            };
            if self.checkpoint_level != HybridCheckpointLevel::Chunked
                && let Some(old) = self.entries.get_mut(&old_hash)
                && !old.is_fork
                && old.ref_count == 0
                && old.tier == CheckpointTier::Endpoint
            {
                old.tier = CheckpointTier::Superseded;
                old.cost_priority = clock;
            }
        }
    }

    /// Plans sparse recurrent-state checkpoint token offsets strictly within `(cached_tokens, prompt_len)`.
    pub fn plan_checkpoint_boundaries(
        &self,
        prompt_len: usize,
        block_size: usize,
        cached_tokens: usize,
        split_boundaries: &[usize],
    ) -> Vec<usize> {
        self.policy
            .plan_boundaries(prompt_len, block_size, cached_tokens, split_boundaries)
    }

    #[inline]
    pub fn boundary_bytes_used(&self) -> usize {
        self.boundary_bytes_used
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    #[inline]
    pub fn contains(&self, block_hash: u64) -> bool {
        self.entries.contains_key(&block_hash)
    }
    #[inline]
    pub fn get(&self, block_hash: u64) -> Option<&HybridPrefixEntry> {
        self.entries.get(&block_hash)
    }

    #[inline]
    pub fn endpoint_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.tier == CheckpointTier::Endpoint)
            .count()
    }
    #[inline]
    pub fn periodic_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.tier == CheckpointTier::Periodic)
            .count()
    }
    #[inline]
    pub fn superseded_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.tier == CheckpointTier::Superseded)
            .count()
    }
    #[inline]
    pub fn fork_count(&self) -> usize {
        self.entries.values().filter(|e| e.is_fork).count()
    }
    #[inline]
    pub fn periodic_reserve(&self) -> usize {
        self.periodic_reserve
    }
    #[inline]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Finds the longest prefix in `block_hashes` (contiguous resident KV hashes, e.g. from
    /// [`PagedKvPool::peek_prefix_hashes`]) that has a matching hybrid state checkpoint.
    pub fn lookup_longest_prefix(
        &self,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        for matched_blocks in (1..=block_hashes.len()).rev() {
            if let Some(entry) = self.entries.get(&block_hashes[matched_blocks - 1]) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                self.matched_tokens
                    .fetch_add(entry.token_count as u64, Ordering::Relaxed);
                return Some((matched_blocks, entry));
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Finds the longest contiguous prefix whose KV blocks are ALL resident in `kv_pool`
    /// AND whose terminal block has a matching hybrid state checkpoint.
    pub fn lookup_longest_prefix_with_pool(
        &self,
        kv_pool: &PagedKvPool,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        let resident_len = block_hashes
            .iter()
            .take_while(|&&h| kv_pool.contains_prefix_hash(h))
            .count();
        self.lookup_longest_prefix(&block_hashes[..resident_len])
    }

    /// Mutable variant of [`Self::lookup_longest_prefix_with_pool`] that also refreshes
    /// `lru_tick`, `hit_count`, and FlashStates `cost_priority`. Uses O(`entries.len()`) direct
    /// probing when `resident_len` exceeds `2 * entries.len()` (sub-2 us even at 1M context).
    pub fn lookup_longest_prefix_mut(
        &mut self,
        kv_pool: &PagedKvPool,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        self.lookup_longest_prefix_mut_shaped(kv_pool, block_hashes, &[])
    }

    /// Shape-aware variant of [`Self::lookup_longest_prefix_mut`]: a checkpoint is only a hit
    /// when its recorded boundary-block shape tag equals the current request's expected tag at
    /// that boundary (`expected_tags[matched_blocks - 1]`; missing entries mean unspecified).
    pub fn lookup_longest_prefix_mut_shaped(
        &mut self,
        kv_pool: &PagedKvPool,
        block_hashes: &[u64],
        expected_tags: &[crate::shape_tag::ShapeTag],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        let expected_at = |m: usize| -> crate::shape_tag::ShapeTag {
            expected_tags
                .get(m - 1)
                .copied()
                .unwrap_or(crate::shape_tag::SHAPE_TAG_UNSPECIFIED)
        };
        let resident_len = block_hashes
            .iter()
            .take_while(|&&h| kv_pool.contains_prefix_hash(h))
            .count();
        let bs = kv_pool.block_size();
        // Shape gating: a checkpoint is only reusable when the resident prefix blocks still
        // carry the shape tags the current request would have produced cold (bit-identical
        // KV pass class), and their ordered digest equals the one recorded at snapshot time.
        let digests = kv_pool.prefix_shape_digests(&block_hashes[..resident_len]);
        let shape_ok = |h: u64, m: usize, e: &HybridPrefixEntry| {
            let want = expected_at(m);
            if e.shape_digest == 0 && e.shape_tag == crate::shape_tag::SHAPE_TAG_UNSPECIFIED {
                return want == crate::shape_tag::SHAPE_TAG_UNSPECIFIED;
            }
            if e.shape_digest != 0 && digests.get(m - 1).copied() != Some(e.shape_digest) {
                return false;
            }
            if e.shape_tag != crate::shape_tag::SHAPE_TAG_UNSPECIFIED
                && kv_pool.block_shape_tag_for_hash(h) != Some(e.shape_tag)
            {
                return false;
            }
            if want != crate::shape_tag::SHAPE_TAG_UNSPECIFIED {
                if e.shape_tag != want {
                    return false;
                }
                if kv_pool.shape_compatible_prefix_len(&block_hashes[..m], &expected_tags[..m]) != m
                {
                    return false;
                }
            }
            true
        };
        let found = if bs > 0 && resident_len > self.entries.len().saturating_mul(2) {
            let mut best: Option<(usize, u64)> = None;
            let mut all_aligned = true;
            for (&h, e) in &self.entries {
                if e.token_count == 0 || !e.token_count.is_multiple_of(bs) {
                    all_aligned = false;
                    break;
                }
                let m = e.token_count / bs;
                if m >= 1
                    && m <= resident_len
                    && block_hashes[m - 1] == h
                    && shape_ok(h, m, e)
                    && best.is_none_or(|(bm, _)| m > bm)
                {
                    best = Some((m, h));
                }
            }
            if all_aligned {
                best
            } else {
                (1..=resident_len).rev().find_map(|m| {
                    self.entries
                        .get(&block_hashes[m - 1])
                        .filter(|e| shape_ok(block_hashes[m - 1], m, e))
                        .map(|_| (m, block_hashes[m - 1]))
                })
            }
        } else {
            (1..=resident_len).rev().find_map(|m| {
                self.entries
                    .get(&block_hashes[m - 1])
                    .filter(|e| shape_ok(block_hashes[m - 1], m, e))
                    .map(|_| (m, block_hashes[m - 1]))
            })
        };
        let Some((matched_blocks, h)) = found else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let t = self.next_tick();
        let clock = self.aging_clock;
        let tok_count = {
            let e = self.entries.get_mut(&h)?;
            e.lru_tick = t;
            e.hit_count = e.hit_count.saturating_add(1);
            // Concurrent hit while already pinned proves a shared branch point!
            if e.ref_count > 0 {
                e.is_fork = true;
                e.tier = CheckpointTier::Endpoint;
            } else if e.tier == CheckpointTier::Superseded {
                // Retried previous turn: restore active Endpoint status so retries stay warm.
                e.tier = CheckpointTier::Endpoint;
            }
            e.cost_priority = clock + prefill_cost_units(e.rebuild_tokens, e.is_fork, e.hit_count);
            e.token_count as u64
        };
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.matched_tokens.fetch_add(tok_count, Ordering::Relaxed);
        Some((matched_blocks, self.entries.get(&h)?))
    }

    /// Invalidates a checkpoint when `PagedKvPool` evicts its physical block, recycling any `StateSlot`.
    pub fn invalidate_hash(&mut self, block_hash: u64) -> Option<HybridPrefixEntry> {
        let removed = self.entries.remove(&block_hash)?;
        if let Some(sid) = removed.session_id
            && let Some(hist) = self.session_history.get_mut(&sid)
        {
            hist.retain(|&h| h != block_hash);
            if hist.is_empty() {
                self.session_history.remove(&sid);
            }
        }
        match &removed.state {
            HybridStateKind::StateSlot(slot) => self.push_free_state_slot(*slot),
            HybridStateKind::CompactBoundary(bytes) => {
                self.boundary_bytes_used = self.boundary_bytes_used.saturating_sub(bytes.len());
            }
        }
        Some(removed)
    }

    /// Drains all block hashes evicted by `kv_pool` and invalidates matching hybrid checkpoints,
    /// recycling their state slots. Any stale state anchors for evicted hashes are also removed.
    pub fn sync_evictions(&mut self, kv_pool: &mut PagedKvPool) -> usize {
        let mut invalidated = 0usize;
        for h in kv_pool.take_evicted_hashes() {
            // `RadixCache::evict_blocks` drops anchors with the evicted block; clear any stale
            // anchor membership defensively for hashes that are no longer resident.
            if !kv_pool.contains_prefix_hash(h) {
                let _ = kv_pool.forget_state_anchor(h);
            }
            if self.invalidate_hash(h).is_some() {
                invalidated += 1;
            }
        }
        invalidated
    }

    /// Removes any checkpoints whose KV block hash is no longer resident in `kv_pool`.
    pub fn prune_missing_from_pool(&mut self, kv_pool: &PagedKvPool) -> usize {
        let stale: Vec<u64> = self
            .entries
            .keys()
            .copied()
            .filter(|&h| !kv_pool.contains_prefix_hash(h))
            .collect();
        let n = stale.len();
        for h in stale {
            self.invalidate_hash(h);
        }
        n
    }

    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            cached_blocks: self.entries.len(),
            matched_tokens: self.matched_tokens.load(Ordering::Relaxed),
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn push_free_state_slot(&mut self, slot: i32) {
        if !self.free_state_slots.contains(&slot) {
            self.free_state_slots.push_back(slot);
        }
    }
}

#[cfg(test)]
#[path = "prefix_state_tests.rs"]
mod tests;
