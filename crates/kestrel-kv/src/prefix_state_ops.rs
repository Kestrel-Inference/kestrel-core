// SPDX-License-Identifier: Apache-2.0
// Kestrel v1.0 — Hybrid prefix cache slot allocation, cost/tier eviction, and checkpoint insertion.

use super::{CheckpointMeta, HybridPrefixCache};
use crate::prefix_policy::{
    CheckpointTier, DetachedStateEviction, HybridCheckpointLevel, HybridPrefixEntry,
    HybridStateKind, RadixEvictionPolicy, boundary_len, prefill_cost_units,
};

impl HybridPrefixCache {
    /// Allocates a free state checkpoint slot for an `Endpoint` checkpoint, reclaiming `Superseded`
    /// linear-parent turns first, then `Periodic` overflow above the reserve floor, then lowest
    /// `state_cost` unpinned `Endpoint` entries.
    pub fn alloc_checkpoint_slot(&mut self) -> Option<i32> {
        self.alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
    }

    /// Allocates a free state checkpoint slot with host-side FlashStates tier + `state_cost` eviction:
    /// 1. Free slot;
    /// 2. Lowest-cost unpinned `Superseded` linear-parent turn (always reclaimed first);
    /// 3. For `Endpoint`: lowest-cost unpinned `Periodic` above `periodic_reserve`, then lowest-cost
    ///    unpinned `Endpoint`, falling back to any unpinned `Periodic` only if all `Endpoint`s are pinned;
    /// 4. For `Periodic`: lowest-cost unpinned `Periodic` (when at/above reserve or reserve == 0),
    ///    or lowest-cost unpinned non-fork `Endpoint` when below `periodic_reserve` so mid-prompt
    ///    checkpoints are never permanently starved to zero in production pools.
    pub fn alloc_checkpoint_slot_with_tier(&mut self, tier: CheckpointTier) -> Option<i32> {
        if let Some(slot) = self.free_state_slots.pop_front() {
            return Some(slot);
        }
        if self
            .evict_one_by_cost(|_, e| {
                e.tier == CheckpointTier::Superseded
                    && matches!(e.state, HybridStateKind::StateSlot(_))
            })
            .is_some()
        {
            return self.free_state_slots.pop_front();
        }
        let cur_periodic = self.periodic_count();
        match tier {
            CheckpointTier::Endpoint => {
                if cur_periodic > self.periodic_reserve
                    && self
                        .evict_one_by_cost(|_, e| {
                            e.tier == CheckpointTier::Periodic
                                && matches!(e.state, HybridStateKind::StateSlot(_))
                        })
                        .is_some()
                {
                    return self.free_state_slots.pop_front();
                }
                if self
                    .evict_one_by_cost(|_, e| {
                        e.tier == CheckpointTier::Endpoint
                            && matches!(e.state, HybridStateKind::StateSlot(_))
                    })
                    .is_some()
                {
                    return self.free_state_slots.pop_front();
                }
                // Fallback when all Endpoint entries are actively pinned: reclaim any unpinned slot.
                self.evict_one_by_cost(|_, e| matches!(e.state, HybridStateKind::StateSlot(_)))?;
                self.free_state_slots.pop_front()
            }
            CheckpointTier::Periodic => {
                if (cur_periodic >= self.periodic_reserve || self.periodic_reserve == 0)
                    && self
                        .evict_one_by_cost(|_, e| {
                            e.tier == CheckpointTier::Periodic
                                && matches!(e.state, HybridStateKind::StateSlot(_))
                        })
                        .is_some()
                {
                    return self.free_state_slots.pop_front();
                }
                if self.periodic_reserve > 0 && cur_periodic < self.periodic_reserve {
                    if self
                        .evict_one_by_cost(|_, e| {
                            e.tier == CheckpointTier::Endpoint
                                && !e.is_fork
                                && matches!(e.state, HybridStateKind::StateSlot(_))
                        })
                        .is_some()
                    {
                        return self.free_state_slots.pop_front();
                    }
                    if self
                        .evict_one_by_cost(|_, e| {
                            e.tier == CheckpointTier::Periodic
                                && matches!(e.state, HybridStateKind::StateSlot(_))
                        })
                        .is_some()
                    {
                        return self.free_state_slots.pop_front();
                    }
                }
                None
            }
            CheckpointTier::Superseded => None,
        }
    }

    /// Returns an unused state checkpoint slot back to the checkpoint free-list.
    pub fn recycle_state_slot(&mut self, slot: i32) {
        self.push_free_state_slot(slot);
    }

    /// Pins a cached checkpoint so LRU eviction will not reclaim it while in flight.
    pub fn pin(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.ref_count = e.ref_count.saturating_add(1);
            e.lru_tick = t;
            true
        } else {
            false
        }
    }

    /// Releases one pin reference on a cached checkpoint.
    pub fn unpin(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.ref_count = e.ref_count.saturating_sub(1);
            e.lru_tick = t;
            true
        } else {
            false
        }
    }

    /// Refreshes LRU recency and `state_cost` priority for `block_hash` without modifying `ref_count`.
    pub fn touch(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        let clock = self.aging_clock;
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.lru_tick = t;
            e.cost_priority = if e.tier == CheckpointTier::Superseded {
                clock
            } else {
                clock + prefill_cost_units(e.rebuild_tokens, e.is_fork, e.hit_count)
            };
            true
        } else {
            false
        }
    }

    /// Promotes an existing checkpoint to a shared-prefix fork point (`is_fork = true`,
    /// `CheckpointTier::Endpoint`) so multi-session shared prompts are protected from demotion.
    pub fn mark_fork(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        let clock = self.aging_clock;
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.is_fork = true;
            e.tier = CheckpointTier::Endpoint;
            e.lru_tick = t;
            e.hit_count = e.hit_count.saturating_add(1);
            e.cost_priority = clock + prefill_cost_units(e.rebuild_tokens, true, e.hit_count);
            true
        } else {
            false
        }
    }

    /// Records that `child_hash` extended `parent_hash` along a multi-turn continuation
    /// (host-side `--hybrid-cache-checkpoints-level 2` / Issue #20144 semantics):
    /// - First linear extension of a non-fork unpinned `Endpoint` demotes `parent_hash` to
    ///   `CheckpointTier::Superseded` (reclaimed first under pressure, kept warm for retries).
    /// - A second distinct child or a concurrent sibling pin (`ref_count > 0`) proves
    ///   `parent_hash` is a shared branch point, promoting it to `is_fork = true` + `Endpoint`.
    pub fn mark_parent_extended(&mut self, parent_hash: u64, child_hash: u64) {
        if parent_hash == child_hash {
            return;
        }
        let t = self.next_tick();
        let clock = self.aging_clock;
        if let Some(parent) = self.entries.get_mut(&parent_hash) {
            match parent.last_child_hash {
                None => {
                    parent.last_child_hash = Some(child_hash);
                    if self.checkpoint_level != HybridCheckpointLevel::Chunked
                        && !parent.is_fork
                        && parent.ref_count == 0
                        && parent.tier == CheckpointTier::Endpoint
                    {
                        parent.tier = CheckpointTier::Superseded;
                        parent.cost_priority = clock;
                    } else if parent.ref_count > 0 {
                        parent.is_fork = true;
                        parent.tier = CheckpointTier::Endpoint;
                        parent.lru_tick = t;
                        parent.hit_count = parent.hit_count.saturating_add(1);
                        parent.cost_priority = clock
                            + prefill_cost_units(parent.rebuild_tokens, true, parent.hit_count);
                    }
                }
                Some(prev_child) if prev_child != child_hash => {
                    parent.is_fork = true;
                    parent.tier = CheckpointTier::Endpoint;
                    parent.lru_tick = t;
                    parent.hit_count = parent.hit_count.saturating_add(1);
                    parent.cost_priority =
                        clock + prefill_cost_units(parent.rebuild_tokens, true, parent.hit_count);
                }
                Some(_) => {}
            }
        }
    }

    /// O(`entries.len()`) refresh of all resident `Periodic` and `is_fork` ancestors strictly
    /// before `matched_blocks`, keeping both shared system-prompt split boundaries (arbitrary
    /// block offsets like `432`, `736`, `1936`) and mid-prompt periodic checkpoints hot even at
    /// 1M context, without refreshing obsolete `Superseded` linear-turn snapshots.
    pub fn touch_resident_ancestors_fast(
        &mut self,
        resident: &[u64],
        matched_blocks: usize,
        block_size: usize,
    ) {
        if self.entries.is_empty() || block_size == 0 || matched_blocks <= 1 {
            return;
        }
        let limit = matched_blocks.min(resident.len()).saturating_sub(1);
        let t = self.next_tick();
        let clock = self.aging_clock;
        for (&hash, entry) in &mut self.entries {
            if entry.tier == CheckpointTier::Superseded {
                continue;
            }
            if entry.token_count == 0 || !entry.token_count.is_multiple_of(block_size) {
                continue;
            }
            let blk = entry.token_count / block_size;
            if blk >= 1 && blk <= limit && resident[blk - 1] == hash {
                entry.lru_tick = t;
                if entry.is_fork {
                    entry.hit_count = entry.hit_count.saturating_add(1);
                }
                entry.cost_priority = clock
                    + prefill_cost_units(entry.rebuild_tokens, entry.is_fork, entry.hit_count);
            }
        }
    }

    /// Inserts or replaces a hybrid checkpoint anchored at `block_hash` with `Endpoint` tier.
    pub fn insert_checkpoint(
        &mut self,
        block_hash: u64,
        token_count: usize,
        state: HybridStateKind,
    ) -> Vec<HybridStateKind> {
        self.insert_checkpoint_with_tier(block_hash, token_count, state, CheckpointTier::Endpoint)
    }

    /// Inserts or replaces a hybrid checkpoint anchored at `block_hash` with explicit priority
    /// `tier`.
    pub fn insert_checkpoint_with_tier(
        &mut self,
        block_hash: u64,
        token_count: usize,
        state: HybridStateKind,
        tier: CheckpointTier,
    ) -> Vec<HybridStateKind> {
        self.insert_checkpoint_with_meta(
            block_hash,
            token_count,
            state,
            CheckpointMeta {
                tier,
                is_fork: false,
                rebuild_tokens: token_count,
            },
        )
    }

    /// Records the forward-shape tag of the boundary block and the ordered shape digest of
    /// the checkpoint's prefix blocks for a resident checkpoint.
    pub fn set_checkpoint_shape(
        &mut self,
        block_hash: u64,
        shape_tag: crate::shape_tag::ShapeTag,
        shape_digest: u64,
    ) -> bool {
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.shape_tag = shape_tag;
            entry.shape_digest = shape_digest;
            true
        } else {
            false
        }
    }

    /// Records the forward-shape tag of the boundary block for a resident checkpoint.
    pub fn set_checkpoint_shape_tag(
        &mut self,
        block_hash: u64,
        shape_tag: crate::shape_tag::ShapeTag,
    ) -> bool {
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.shape_tag = shape_tag;
            true
        } else {
            false
        }
    }

    /// Inserts or replaces a hybrid checkpoint with full host-side FlashStates metadata (`is_fork`
    /// protection for shared-prefix split boundaries and `rebuild_tokens` for `state_cost` ranking).
    pub fn insert_checkpoint_with_meta(
        &mut self,
        block_hash: u64,
        token_count: usize,
        state: HybridStateKind,
        meta: CheckpointMeta,
    ) -> Vec<HybridStateKind> {
        let CheckpointMeta {
            tier,
            is_fork,
            rebuild_tokens,
        } = meta;

        self.claim_checkpoint(&state);
        let new_bytes = boundary_len(&state);
        if self.max_entries == 0
            || (self.max_boundary_bytes > 0 && new_bytes > self.max_boundary_bytes)
        {
            self.recycle_if_state_slot(&state);
            return Vec::new();
        }

        let effective_rebuild = rebuild_tokens.max(token_count.min(16));
        let mut evicted = Vec::new();
        if let Some(old_bytes) = self
            .entries
            .get(&block_hash)
            .map(|e| boundary_len(&e.state))
        {
            if !self.ensure_boundary_budget(
                new_bytes.saturating_sub(old_bytes),
                Some(block_hash),
                &mut evicted,
            ) {
                self.recycle_if_state_slot(&state);
                return evicted;
            }
            let t = self.next_tick();
            let clock = self.aging_clock;
            let replaced = if let Some(e) = self.entries.get_mut(&block_hash) {
                let new_slot = match &state {
                    HybridStateKind::StateSlot(s) => Some(*s),
                    _ => None,
                };
                let old = std::mem::replace(&mut e.state, state);
                e.token_count = token_count;
                e.lru_tick = t;
                if is_fork {
                    e.is_fork = true;
                }
                if tier == CheckpointTier::Endpoint || e.is_fork {
                    e.tier = CheckpointTier::Endpoint;
                }
                e.rebuild_tokens = e.rebuild_tokens.max(effective_rebuild);
                e.cost_priority = if e.tier == CheckpointTier::Superseded {
                    clock
                } else {
                    clock + prefill_cost_units(e.rebuild_tokens, e.is_fork, e.hit_count)
                };
                let same = matches!(
                    (&old, new_slot),
                    (HybridStateKind::StateSlot(a), Some(b)) if *a == b
                );
                Ok((old, same))
            } else {
                Err(state)
            };
            let (old_state, same_slot) = match replaced {
                Ok(pair) => pair,
                Err(state) => {
                    self.recycle_if_state_slot(&state);
                    return evicted;
                }
            };
            self.boundary_bytes_used =
                self.boundary_bytes_used.saturating_sub(old_bytes) + new_bytes;
            if !same_slot {
                self.recycle_if_state_slot(&old_state);
                evicted.push(old_state);
            }
            return evicted;
        }

        while self.entries.len() >= self.max_entries {
            let victim = self.evict_for_checkpoint(tier);
            match victim {
                Some(st) => evicted.push(st),
                None => {
                    self.recycle_if_state_slot(&state);
                    return evicted;
                }
            }
        }
        if !self.ensure_boundary_budget(new_bytes, None, &mut evicted) {
            self.recycle_if_state_slot(&state);
            return evicted;
        }

        let t = self.next_tick();
        let eff_tier = if is_fork {
            CheckpointTier::Endpoint
        } else {
            tier
        };
        let cost_priority = if eff_tier == CheckpointTier::Superseded {
            self.aging_clock
        } else {
            self.aging_clock + prefill_cost_units(effective_rebuild, is_fork, 1)
        };
        self.boundary_bytes_used += new_bytes;
        self.entries.insert(
            block_hash,
            HybridPrefixEntry {
                state,
                token_count,
                lru_tick: t,
                ref_count: 0,
                tier: eff_tier,
                is_fork,
                hit_count: 1,
                rebuild_tokens: effective_rebuild,
                cost_priority,
                last_child_hash: None,
                session_id: None,
                shape_tag: crate::shape_tag::SHAPE_TAG_UNSPECIFIED,
                shape_digest: 0,
            },
        );
        evicted
    }

    fn claim_checkpoint(&mut self, state: &HybridStateKind) {
        if let HybridStateKind::StateSlot(slot) = state
            && let Some(pos) = self.free_state_slots.iter().position(|s| s == slot)
        {
            self.free_state_slots.remove(pos);
        }
    }

    fn evict_for_checkpoint(&mut self, tier: CheckpointTier) -> Option<HybridStateKind> {
        let cur_periodic = self.periodic_count();
        self.evict_one_by_cost(|_, e| e.tier == CheckpointTier::Superseded)
            .or_else(|| {
                (cur_periodic > self.periodic_reserve || tier == CheckpointTier::Periodic)
                    .then(|| self.evict_one_by_cost(|_, e| e.tier == CheckpointTier::Periodic))
                    .flatten()
            })
            .or_else(|| {
                (tier == CheckpointTier::Endpoint)
                    .then(|| self.evict_one_by_cost(|_, _| true))
                    .flatten()
            })
            .or_else(|| {
                (tier == CheckpointTier::Periodic
                    && self.periodic_reserve > 0
                    && cur_periodic < self.periodic_reserve)
                    .then(|| {
                        self.evict_one_by_cost(|_, e| {
                            e.tier == CheckpointTier::Endpoint && !e.is_fork
                        })
                    })
                    .flatten()
            })
    }

    fn recycle_if_state_slot(&mut self, state: &HybridStateKind) {
        if let HybridStateKind::StateSlot(slot) = *state {
            self.push_free_state_slot(slot);
        }
    }

    fn ensure_boundary_budget(
        &mut self,
        additional_bytes: usize,
        exclude_hash: Option<u64>,
        evicted: &mut Vec<HybridStateKind>,
    ) -> bool {
        if self.max_boundary_bytes == 0 || additional_bytes == 0 {
            return true;
        }
        while self.boundary_bytes_used + additional_bytes > self.max_boundary_bytes {
            match self.evict_one_by_cost(|k, e| {
                Some(k) != exclude_hash && matches!(e.state, HybridStateKind::CompactBoundary(_))
            }) {
                Some(st) => evicted.push(st),
                None => return false,
            }
        }
        true
    }

    fn evict_one_by_cost<F: Fn(u64, &HybridPrefixEntry) -> bool>(
        &mut self,
        pred: F,
    ) -> Option<HybridStateKind> {
        let (victim, victim_prio) = match self.eviction_policy {
            RadixEvictionPolicy::Lru => self
                .entries
                .iter()
                .filter(|&(&k, e)| e.ref_count == 0 && pred(k, e))
                .min_by_key(|(_, e)| e.lru_tick)
                .map(|(&k, e)| (k, e.cost_priority))?,
            RadixEvictionPolicy::StateCost => self
                .entries
                .iter()
                .filter(|&(&k, e)| e.ref_count == 0 && pred(k, e))
                .min_by(|(_, a), (_, b)| {
                    a.cost_priority
                        .total_cmp(&b.cost_priority)
                        .then_with(|| a.lru_tick.cmp(&b.lru_tick))
                })
                .map(|(&k, e)| (k, e.cost_priority))?,
        };
        if self.eviction_policy == RadixEvictionPolicy::StateCost && victim_prio.is_finite() {
            self.aging_clock = self.aging_clock.max(victim_prio);
        }
        self.evictions = self.evictions.saturating_add(1);
        let removed = self.invalidate_hash(victim)?;
        self.detached_evictions.push(DetachedStateEviction {
            block_hash: victim,
            state: removed.state.clone(),
        });
        Some(removed.state)
    }
}
