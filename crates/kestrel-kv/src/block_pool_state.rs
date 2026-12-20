// SPDX-License-Identifier: Apache-2.0
// Kestrel v1.0 — PagedKvPool FlashStates Unit Eviction, state anchors & L2 offload wiring.

use crate::block_pool::PagedKvPool;
use crate::prefix_state::HybridStateKind;
use crate::radix_cache::{EvictedBlocks, UnitEvictionStats};

impl PagedKvPool {
    /// Enables or disables stateful/hybrid component coupling on the underlying `RadixCache`.
    pub fn set_requires_state_component(&mut self, required: bool) {
        self.radix.set_requires_state_component(required);
    }

    #[inline]
    pub fn requires_state_component(&self) -> bool {
        self.radix.requires_state_component()
    }

    /// Enables FlashStates Unit Eviction and Orphan-First KV eviction for hybrid/stateful models.
    pub fn enable_stateful_prefix_cache(&mut self) {
        self.set_requires_state_component(true);
    }

    /// Marks `block_hash` as carrying a live hybrid/SWA state checkpoint in the RadixTree.
    #[inline]
    pub fn attach_state_anchor(&mut self, block_hash: u64) -> bool {
        self.radix.attach_state_anchor(block_hash)
    }

    #[inline]
    pub fn has_state_anchor(&self, block_hash: u64) -> bool {
        self.radix.has_state_anchor(block_hash)
    }

    #[inline]
    pub fn state_anchor_count(&self) -> usize {
        self.radix.state_anchor_count()
    }

    /// Removes a state anchor's metadata without reclaiming KV blocks.
    #[inline]
    pub fn forget_state_anchor(&mut self, block_hash: u64) -> bool {
        self.radix.forget_state_anchor(block_hash)
    }

    #[inline]
    pub fn unit_evictions(&self) -> u64 {
        self.radix.unit_evictions()
    }

    #[inline]
    pub fn unit_kv_blocks_reclaimed(&self) -> u64 {
        self.radix.unit_kv_blocks_reclaimed()
    }

    #[inline]
    pub fn orphan_kv_blocks_reclaimed(&self) -> u64 {
        self.radix.orphan_kv_blocks_reclaimed()
    }

    #[inline]
    pub fn unit_eviction_stats(&self) -> UnitEvictionStats {
        self.radix.unit_eviction_stats()
    }

    /// Executes FlashStates **Unit Eviction** for `block_hash`: detaches the state anchor in the
    /// RadixTree, reclaims exclusive trailing unpinned KV blocks back to DCP-parity free shards,
    /// records L2 HiCache eviction metadata when HiCache is enabled, and queues `HiCacheEvictOp`
    /// entries in `pending_evict_ops`.
    pub fn detach_state_anchor_and_reclaim_unit(&mut self, block_hash: u64) -> EvictedBlocks {
        self.detach_state_anchor_and_reclaim_inner(block_hash, None, None, true)
    }

    /// Snapshot-aware variant of [`Self::detach_state_anchor_and_reclaim_unit`]: offloads the
    /// evicted KV blocks together with the detached state snapshot into L2 HiCache (when enabled).
    pub fn detach_state_anchor_and_reclaim_unit_with_snapshot(
        &mut self,
        block_hash: u64,
        state_snapshot_slot: Option<usize>,
        state_payload: Option<Vec<u8>>,
    ) -> EvictedBlocks {
        self.detach_state_anchor_and_reclaim_inner(
            block_hash,
            state_snapshot_slot,
            state_payload,
            true,
        )
    }

    /// Reclaims a detached [`HybridStateKind`] snapshot's KV unit and optionally
    /// offloads KV + state to L2 HiCache. Returns the number of reclaimed physical
    /// KV blocks.
    pub fn reclaim_unit_evicted_state(
        &mut self,
        block_hash: u64,
        state: &HybridStateKind,
        allow_l2_offload: bool,
    ) -> usize {
        let (slot, payload) = state_snapshot_args(state);
        let evicted =
            self.detach_state_anchor_and_reclaim_inner(block_hash, slot, payload, allow_l2_offload);
        evicted.block_ids.len()
    }

    fn detach_state_anchor_and_reclaim_inner(
        &mut self,
        block_hash: u64,
        state_snapshot_slot: Option<usize>,
        state_payload: Option<Vec<u8>>,
        allow_l2_offload: bool,
    ) -> EvictedBlocks {
        let evicted = self.radix.detach_state_anchor_and_reclaim_unit(block_hash);
        for (&ev_hash, &phys_id) in evicted.hashes.iter().zip(evicted.block_ids.iter()) {
            if allow_l2_offload {
                let is_anchor = ev_hash == block_hash;
                let op = self.hicache.as_mut().and_then(|l2| {
                    l2.record_evict(
                        ev_hash,
                        phys_id as usize,
                        if is_anchor { state_snapshot_slot } else { None },
                        if is_anchor {
                            state_payload.clone()
                        } else {
                            None
                        },
                    )
                });
                if let Some(op) = op {
                    self.pending_evict_ops.push(op);
                }
            }
            let blk = &mut self.blocks[phys_id as usize];
            debug_assert!(
                blk.ref_count == 0 && blk.in_radix,
                "unit eviction reclaimed non-radix/referenced block {phys_id}"
            );
            blk.in_radix = false;
            let shard = (phys_id as usize) % self.dcp_size;
            self.free_unhashed_shards[shard].push_back(phys_id);
            self.free_unhashed_count += 1;
        }
        if allow_l2_offload
            && (state_snapshot_slot.is_some() || state_payload.is_some())
            && self.hicache.is_some()
        {
            let slot = state_snapshot_slot.unwrap_or(0);
            let _ = self.attach_evicted_state_snapshot(block_hash, slot, state_payload);
        }
        self.evicted_hashes.extend_from_slice(&evicted.hashes);
        evicted
    }
}

fn state_snapshot_args(state: &HybridStateKind) -> (Option<usize>, Option<Vec<u8>>) {
    match state {
        HybridStateKind::StateSlot(slot) if *slot >= 0 => (Some(*slot as usize), None),
        HybridStateKind::CompactBoundary(bytes) => (Some(0), Some(bytes.clone())),
        _ => (None, None),
    }
}
