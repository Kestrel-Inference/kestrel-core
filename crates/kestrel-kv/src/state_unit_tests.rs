// SPDX-License-Identifier: Apache-2.0
// Kestrel v1.0 — Integration tests for pool unit eviction, HiCache offload & hybrid sync.

use crate::block_pool::PagedKvPool;
use crate::prefix_policy::RadixEvictionPolicy;
use crate::prefix_state::{HybridPrefixCache, HybridStateKind};
use crate::radix_cache::UnitEvictionStats;

fn scan_free(pool: &PagedKvPool) -> usize {
    pool.blocks.iter().filter(|b| b.ref_count == 0).count()
}

fn assert_pool_invariants(pool: &PagedKvPool) {
    let mut in_free = vec![false; pool.blocks.len()];
    let mut shard_total = 0usize;
    for (shard_idx, shard) in pool.free_unhashed_shards.iter().enumerate() {
        for &id in shard {
            let idx = id as usize;
            assert!(idx < pool.blocks.len(), "invalid free block id {id}");
            assert!(!in_free[idx], "duplicate free block id {id}");
            in_free[idx] = true;
            assert_eq!(
                idx % pool.dcp_size,
                shard_idx,
                "shard parity drift for {id}"
            );
            assert_eq!(pool.blocks[idx].ref_count, 0);
            assert!(!pool.blocks[idx].in_radix);
            shard_total += 1;
        }
    }
    assert_eq!(shard_total, pool.free_unhashed_count);
    for (idx, blk) in pool.blocks.iter().enumerate() {
        if !in_free[idx] {
            assert!(
                blk.ref_count > 0 || blk.in_radix,
                "block {idx} orphaned: ref_count={} in_radix={}",
                blk.ref_count,
                blk.in_radix
            );
        }
    }
    let resident = pool.blocks.iter().filter(|b| b.in_radix).count();
    assert_eq!(resident, pool.radix_cached_blocks());
    assert_eq!(
        pool.free_blocks(),
        pool.free_unhashed_count + pool.radix_evictable_blocks()
    );
    pool.radix.assert_invariants();
}

#[test]
fn pool_detach_reclaims_exclusive_blocks_and_preserves_dcp_parity() {
    let mut pool = PagedKvPool::new(8, 4, true).with_dcp_size(2);
    pool.enable_stateful_prefix_cache();
    assert!(pool.requires_state_component());
    let prompt: Vec<i32> = (0..12).collect();
    let hashes = pool.compute_block_hashes(&prompt);
    pool.register_sequence(1, &prompt, true).unwrap();
    pool.append_slots(1, prompt.len()).unwrap();
    pool.commit_prefix_blocks(1, &prompt);
    let anchor = hashes[2];
    assert!(pool.attach_state_anchor(anchor));
    assert!(!pool.attach_state_anchor(anchor));
    assert!(pool.has_state_anchor(anchor));
    assert_eq!(pool.state_anchor_count(), 1);
    pool.free_sequence(1);
    assert_eq!(pool.radix_cached_blocks(), 3);
    assert_pool_invariants(&pool);

    let evicted = pool.detach_state_anchor_and_reclaim_unit(anchor);
    assert_eq!(evicted.hashes, vec![hashes[2], hashes[1], hashes[0]]);
    assert_eq!(evicted.block_ids, vec![2, 1, 0]);
    assert_eq!(pool.radix_cached_blocks(), 0);
    assert_eq!(pool.state_anchor_count(), 0);
    assert!(!pool.has_state_anchor(anchor));
    assert_eq!(
        pool.unit_eviction_stats(),
        UnitEvictionStats {
            unit_evictions: 1,
            unit_kv_blocks_reclaimed: 3,
            orphan_kv_blocks_reclaimed: 0,
        }
    );
    assert_eq!(pool.last_evicted_hashes().len(), 3);
    assert_eq!(pool.free_blocks(), 8);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    assert_pool_invariants(&pool);
    assert!(
        pool.detach_state_anchor_and_reclaim_unit(anchor)
            .block_ids
            .is_empty()
    );

    // Reclaimed blocks are immediately allocatable again with shard parity intact.
    let other: Vec<i32> = (100..112).collect();
    pool.register_sequence(2, &other, true).unwrap();
    pool.append_slots(2, other.len()).unwrap();
    assert_eq!(pool.block_table(2).unwrap(), &[4, 3, 6]);
    for (lp, &bid) in pool.block_table(2).unwrap().iter().enumerate() {
        assert_eq!((bid as usize) % 2, lp % 2);
    }
    assert_pool_invariants(&pool);
}

#[test]
fn pool_detach_with_snapshot_offloads_kv_and_state_to_l2_with_ops() {
    let mut pool = PagedKvPool::new(16, 4, true);
    pool.enable_stateful_prefix_cache();
    pool.enable_hicache(64 * 1024, 1024);
    let prompt: Vec<i32> = (1..=16).collect();
    let hashes = pool.compute_block_hashes(&prompt);
    pool.register_sequence(1, &prompt, true).unwrap();
    pool.append_slots(1, prompt.len()).unwrap();
    pool.commit_prefix_blocks(1, &prompt);
    let anchor = hashes[3];
    assert!(pool.attach_state_anchor(anchor));
    pool.free_sequence(1);
    assert_pool_invariants(&pool);

    let evicted = pool.detach_state_anchor_and_reclaim_unit_with_snapshot(anchor, Some(7), None);
    assert_eq!(evicted.block_ids.len(), 4);
    let l2 = pool.hicache().unwrap();
    assert_eq!(l2.l2_blocks_stored(), 4);
    assert!(l2.has_state_snapshot(anchor));
    assert_eq!(l2.state_snapshot_slot(anchor), Some(7));
    let ops = pool.take_evict_ops();
    assert_eq!(ops.len(), 4);
    let anchor_op = ops.iter().find(|op| op.block_hash == anchor).unwrap();
    assert_eq!(anchor_op.state_snapshot_slot, Some(7));

    // CompactBoundary payload offload keeps payload bytes on the anchor L2 entry.
    let prompt2: Vec<i32> = (101..=116).collect();
    let hashes2 = pool.compute_block_hashes(&prompt2);
    pool.register_sequence(2, &prompt2, true).unwrap();
    pool.append_slots(2, prompt2.len()).unwrap();
    pool.commit_prefix_blocks(2, &prompt2);
    let anchor2 = hashes2[3];
    assert!(pool.attach_state_anchor(anchor2));
    pool.free_sequence(2);
    let payload = vec![0xABu8; 24];
    let evicted2 = pool.detach_state_anchor_and_reclaim_unit_with_snapshot(
        anchor2,
        Some(0),
        Some(payload.clone()),
    );
    assert_eq!(evicted2.block_ids.len(), 4);
    let l2 = pool.hicache().unwrap();
    assert_eq!(l2.state_payload(anchor2), Some(payload.as_slice()));
    assert_eq!(l2.state_snapshot_slot(anchor2), Some(0));
    let ops2 = pool.take_evict_ops();
    let anchor2_op = ops2.iter().find(|op| op.block_hash == anchor2).unwrap();
    assert_eq!(anchor2_op.state_snapshot_slot, Some(0));
    assert_pool_invariants(&pool);
}

#[test]
fn pool_unit_eviction_end_to_end_with_hybrid_slot_pressure_and_l2_offload() {
    let mut pool = PagedKvPool::new(16, 4, true);
    pool.enable_stateful_prefix_cache();
    pool.enable_hicache(1024 * 1024, 1024);
    let mut hc = HybridPrefixCache::new_state_slots(10, 2);
    let p1: Vec<i32> = (1..=16).collect();
    let p2: Vec<i32> = (101..=116).collect();
    let p3: Vec<i32> = (201..=216).collect();

    let mut anchors = Vec::new();
    for (seq_id, prompt) in [(1u64, &p1), (2u64, &p2)] {
        pool.register_sequence(seq_id, prompt, true).unwrap();
        pool.append_slots(seq_id, prompt.len()).unwrap();
        pool.commit_prefix_blocks(seq_id, prompt);
        let (_, last_h) = pool.sequence_last_block_hash(seq_id).unwrap();
        let slot = hc.alloc_checkpoint_slot().unwrap();
        hc.insert_checkpoint(last_h, prompt.len(), HybridStateKind::StateSlot(slot));
        assert!(pool.attach_state_anchor(last_h));
        anchors.push(last_h);
        pool.free_sequence(seq_id);
    }
    assert_eq!(pool.radix_cached_blocks(), 8);
    assert_eq!(pool.state_anchor_count(), 2);
    assert_pool_invariants(&pool);

    // 3rd checkpoint allocation forces slot eviction of p1's Endpoint checkpoint.
    let slot3 = hc.alloc_checkpoint_slot().unwrap();
    assert_eq!(slot3, 10, "evicted state slot 10 is recycled & reused");
    assert_eq!(hc.free_state_slots(), 0);
    assert!(hc.contains(anchors[1]) && !hc.contains(anchors[0]));
    let detached = hc.drain_detached_evictions();
    assert_eq!(detached.len(), 1);
    assert_eq!(detached[0].block_hash, anchors[0]);
    assert!(matches!(detached[0].state, HybridStateKind::StateSlot(10)));

    let reclaimed =
        pool.reclaim_unit_evicted_state(detached[0].block_hash, &detached[0].state, true);
    assert_eq!(reclaimed, 4);
    assert_eq!(pool.radix_cached_blocks(), 4);
    assert_eq!(pool.unit_evictions(), 1);
    assert_eq!(pool.unit_kv_blocks_reclaimed(), 4);
    assert_eq!(pool.orphan_kv_blocks_reclaimed(), 0);
    assert!(!pool.has_state_anchor(anchors[0]));
    assert!(pool.has_state_anchor(anchors[1]));
    assert_eq!(pool.state_anchor_count(), 1);
    assert_eq!(pool.last_evicted_hashes().len(), 4);
    let l2 = pool.hicache().unwrap();
    assert!(l2.has_state_snapshot(anchors[0]));
    assert_eq!(l2.state_snapshot_slot(anchors[0]), Some(10));
    let ops = pool.take_evict_ops();
    assert_eq!(ops.len(), 4);
    assert!(
        ops.iter()
            .any(|op| { op.block_hash == anchors[0] && op.state_snapshot_slot == Some(10) })
    );
    assert_pool_invariants(&pool);

    pool.register_sequence(3, &p3, true).unwrap();
    pool.free_sequence(3);
    assert_eq!(pool.free_blocks(), 16);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    assert_pool_invariants(&pool);
}

#[test]
fn hybrid_detach_evicted_units_reclaims_tail_while_anchored_ancestor_survives() {
    let mut pool = PagedKvPool::new(16, 4, true);
    pool.enable_stateful_prefix_cache();
    pool.enable_hicache(1024 * 1024, 1024);
    let mut hc = HybridPrefixCache::new_state_slots(50, 2);
    hc.set_eviction_policy(RadixEvictionPolicy::Lru);

    let base: Vec<i32> = (1..=16).collect();
    pool.register_sequence(1, &base, true).unwrap();
    pool.append_slots(1, base.len()).unwrap();
    pool.commit_prefix_blocks(1, &base);
    let base_hashes = pool.compute_block_hashes(&base);
    let base_anchor = base_hashes[3];
    let base_slot = hc.alloc_checkpoint_slot().unwrap();
    hc.insert_checkpoint(
        base_anchor,
        base.len(),
        HybridStateKind::StateSlot(base_slot),
    );
    assert!(pool.attach_state_anchor(base_anchor));
    pool.free_sequence(1);

    let mut branch = base.clone();
    branch.extend(101..=104);
    pool.register_sequence(2, &branch, true).unwrap();
    pool.append_slots(2, 4).unwrap();
    pool.commit_prefix_blocks(2, &branch);
    let branch_hashes = pool.compute_block_hashes(&branch);
    let branch_anchor = branch_hashes[4];
    let branch_slot = hc.alloc_checkpoint_slot().unwrap();
    hc.insert_checkpoint(
        branch_anchor,
        branch.len(),
        HybridStateKind::StateSlot(branch_slot),
    );
    assert!(pool.attach_state_anchor(branch_anchor));
    pool.free_sequence(2);
    assert_eq!(pool.radix_cached_blocks(), 5);
    assert_eq!(pool.state_anchor_count(), 2);
    assert_pool_invariants(&pool);

    // Touch base so LRU slot pressure evicts the newer branch checkpoint.
    assert!(hc.touch(base_anchor));
    let recycled_slot = hc.alloc_checkpoint_slot().unwrap();
    assert_eq!(recycled_slot, branch_slot, "branch state slot recycled");
    assert!(hc.contains(base_anchor) && !hc.contains(branch_anchor));

    let reclaimed = hc.detach_evicted_units(&mut pool);
    assert_eq!(reclaimed.block_ids.len(), 1);
    assert_eq!(reclaimed.hashes, vec![branch_anchor]);
    assert!(hc.drain_detached_evictions().is_empty());
    assert_eq!(pool.radix_cached_blocks(), 4);
    assert_eq!(pool.state_anchor_count(), 1);
    assert!(pool.has_state_anchor(base_anchor));
    assert!(!pool.has_state_anchor(branch_anchor));
    assert!(pool.contains_prefix_hash(base_hashes[0]));
    assert!(pool.contains_prefix_hash(base_anchor));
    assert!(!pool.contains_prefix_hash(branch_anchor));
    assert_eq!(pool.unit_evictions(), 1);
    assert_eq!(pool.unit_kv_blocks_reclaimed(), 1);
    assert_eq!(pool.orphan_kv_blocks_reclaimed(), 0);
    assert_eq!(pool.last_evicted_hashes(), &[branch_anchor]);
    let l2 = pool.hicache().unwrap();
    assert!(l2.has_state_snapshot(branch_anchor));
    assert_eq!(
        l2.state_snapshot_slot(branch_anchor),
        Some(branch_slot as usize)
    );
    let ops = pool.take_evict_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].block_hash, branch_anchor);
    assert_eq!(ops[0].state_snapshot_slot, Some(branch_slot as usize));

    hc.recycle_state_slot(recycled_slot);
    assert_eq!(hc.free_state_slots(), 1);
    assert_pool_invariants(&pool);
}

#[test]
fn pool_pressure_prefers_orphan_leaves_over_anchored_leaves() {
    let mut pool = PagedKvPool::new(4, 4, true);
    pool.enable_stateful_prefix_cache();
    let anchored: Vec<i32> = (1..=8).collect();
    pool.register_sequence(1, &anchored, true).unwrap();
    pool.append_slots(1, anchored.len()).unwrap();
    pool.commit_prefix_blocks(1, &anchored);
    let anchored_hashes = pool.compute_block_hashes(&anchored);
    assert_eq!(anchored_hashes.len(), 2);
    assert!(pool.attach_state_anchor(anchored_hashes[1]));
    pool.free_sequence(1);

    let orphan: Vec<i32> = (50..=57).collect();
    pool.register_sequence(2, &orphan, true).unwrap();
    pool.append_slots(2, orphan.len()).unwrap();
    pool.commit_prefix_blocks(2, &orphan);
    let orphan_hashes = pool.compute_block_hashes(&orphan);
    assert_eq!(orphan_hashes.len(), 2);
    pool.free_sequence(2);
    assert_eq!(pool.radix_cached_blocks(), 4);
    assert_eq!(pool.free_blocks(), 4);
    assert_pool_invariants(&pool);

    // New sequence needs 2 blocks: newer orphan leaf is reclaimed before older anchored leaf.
    let fresh: Vec<i32> = (100..=107).collect();
    pool.register_sequence(3, &fresh, true).unwrap();
    pool.append_slots(3, fresh.len()).unwrap();
    let evicted = pool.take_evicted_hashes();
    assert_eq!(evicted, vec![orphan_hashes[1], orphan_hashes[0]]);
    assert_eq!(pool.orphan_kv_blocks_reclaimed(), 2);
    assert_eq!(pool.unit_evictions(), 0);
    assert!(pool.has_state_anchor(anchored_hashes[1]));
    assert!(pool.contains_prefix_hash(anchored_hashes[1]));
    assert_eq!(pool.radix_cached_blocks(), 2);
    assert_pool_invariants(&pool);
}

#[test]
fn sync_evictions_recycles_state_slot_after_kv_eviction_without_double_unit_reclaim() {
    let mut pool = PagedKvPool::new(4, 4, true);
    pool.enable_stateful_prefix_cache();
    let mut hc = HybridPrefixCache::new_state_slots(20, 4);
    let prompt: Vec<i32> = (1..=8).collect();
    pool.register_sequence(1, &prompt, true).unwrap();
    pool.append_slots(1, prompt.len()).unwrap();
    pool.commit_prefix_blocks(1, &prompt);
    let hashes = pool.compute_block_hashes(&prompt);
    let anchor = hashes[1];
    let slot = hc.alloc_checkpoint_slot().unwrap();
    hc.insert_checkpoint(anchor, prompt.len(), HybridStateKind::StateSlot(slot));
    assert!(pool.attach_state_anchor(anchor));
    pool.free_sequence(1);
    assert_eq!(hc.free_state_slots(), 3);

    // KV pressure evicts both cached blocks (including the anchored hash) before state eviction.
    let other: Vec<i32> = (101..=116).collect();
    pool.register_sequence(2, &other, true).unwrap();
    pool.append_slots(2, other.len()).unwrap();
    assert_eq!(pool.radix_cached_blocks(), 0);
    assert_eq!(pool.state_anchor_count(), 0);
    assert!(!pool.has_state_anchor(anchor));
    assert_eq!(pool.last_evicted_hashes().len(), 2);
    assert_pool_invariants(&pool);

    assert_eq!(hc.sync_evictions(&mut pool), 1);
    assert!(hc.is_empty());
    assert_eq!(hc.free_state_slots(), 4, "evicted checkpoint slot recycled");
    assert!(pool.last_evicted_hashes().is_empty());

    // A later detached-unit drain must be a no-op (no double reclaim or double free).
    let reclaimed = hc.detach_evicted_units(&mut pool);
    assert!(reclaimed.block_ids.is_empty());
    assert_eq!(pool.unit_evictions(), 0);
    assert_eq!(pool.radix_cached_blocks(), 0);
    assert_pool_invariants(&pool);
    pool.free_sequence(2);
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
}

#[test]
fn physical_slot_ids_never_wrap_at_the_signed_boundary() {
    let mut last = HybridPrefixCache::new_state_slots(i32::MAX, 1);
    assert_eq!(last.alloc_checkpoint_slot(), Some(i32::MAX));
    assert_eq!(last.alloc_checkpoint_slot(), None);
    for start in [-1, i32::MAX] {
        let mut invalid = HybridPrefixCache::new_state_slots(start, 2);
        assert_eq!(invalid.state_slot_capacity(), 0);
        assert_eq!(invalid.alloc_checkpoint_slot(), None);
    }
}

#[test]
fn impossible_id_counts_are_rejected_before_reserving_memory() {
    let count = i32::MAX as usize + 2;
    let mut kv = PagedKvPool::new(count, 1, false);
    assert_eq!(kv.free_blocks(), 0);
    assert!(kv.register_sequence(0, &[1], false).is_err());
    assert!(kv.register_sequence_with_l2(0, &[1], 0).is_err());
    let mut slots = crate::HybridStatePool::new(count);
    assert_eq!(slots.free_count(), 0);
    assert!(slots.alloc_slot(0).is_err());
}
