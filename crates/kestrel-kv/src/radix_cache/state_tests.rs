// SPDX-License-Identifier: Apache-2.0
// Kestrel v1.0 — Unit tests for state-anchor liveness, Unit Eviction & Orphan-First eviction.

use super::*;

#[test]
fn flashstates_unit_eviction_reclaims_exclusive_tail_and_stops_at_surviving_anchor() {
    let mut tree = RadixCache::new();
    assert!(!tree.requires_state_component());
    tree.set_requires_state_component(true);
    assert!(tree.requires_state_component());

    let k = PrefixKey::from_tokens(&(0..24i32).collect::<Vec<_>>(), 4);
    let h = k.as_slice();
    tree.insert_from(None, h, &[10, 11, 12, 13, 14, 15], false);
    assert!(tree.attach_state_anchor(h[1]));
    assert!(
        !tree.attach_state_anchor(h[1]),
        "duplicate anchor is rejected"
    );
    assert!(tree.attach_state_anchor(h[5]));
    assert_eq!(tree.state_anchor_count(), 2);
    assert!(tree.has_state_anchor(h[1]) && tree.has_state_anchor(h[5]));
    tree.assert_invariants();

    let ev1 = tree.detach_state_anchor_and_reclaim_unit(h[5]);
    assert_eq!(ev1.block_ids, vec![15, 14, 13, 12]);
    assert_eq!(ev1.hashes, vec![h[5], h[4], h[3], h[2]]);
    assert_eq!(tree.total_cached_blocks(), 2);
    assert_eq!(
        tree.unit_eviction_stats(),
        UnitEvictionStats {
            unit_evictions: 1,
            unit_kv_blocks_reclaimed: 4,
            orphan_kv_blocks_reclaimed: 0,
        }
    );
    assert!(tree.contains_hash(h[1]) && !tree.contains_hash(h[2]));
    assert!(!tree.has_state_anchor(h[5]) && tree.has_state_anchor(h[1]));
    tree.assert_invariants();

    let ev2 = tree.detach_state_anchor_and_reclaim_unit(h[1]);
    assert_eq!(ev2.block_ids, vec![11, 10]);
    assert_eq!((tree.total_cached_blocks(), tree.live_node_count()), (0, 0));
    assert_eq!(tree.unit_evictions(), 2);
    assert_eq!(tree.unit_kv_blocks_reclaimed(), 6);
    assert_eq!(tree.state_anchor_count(), 0);
    tree.assert_invariants();
    assert!(
        tree.detach_state_anchor_and_reclaim_unit(h[1])
            .block_ids
            .is_empty()
    );
}

#[test]
fn unit_eviction_preserves_shared_parent_then_walks_up_orphan_ancestors() {
    let mut tree = RadixCache::new();
    tree.set_requires_state_component(true);

    let t1: Vec<i32> = (0..8).collect();
    let t2: Vec<i32> = (0..16).collect();
    let k1 = PrefixKey::from_tokens(&t1, 4);
    let k2 = PrefixKey::from_tokens(&t2, 4);

    let (leaf1, _) = tree.insert_from(None, k1.as_slice(), &[10, 11], false);
    assert!(leaf1.is_some());
    assert!(tree.attach_state_anchor(k1.as_slice()[1]));
    let (leaf2, _) = tree.insert_from(leaf1, &k2.as_slice()[2..], &[12, 13], false);
    assert!(leaf2.is_some());
    assert!(tree.attach_state_anchor(k2.as_slice()[3]));
    assert_eq!(tree.live_node_count(), 2);
    tree.assert_invariants();

    // Parent is still a branch junction for the live child -> zero KV reclaimed.
    let ev_parent = tree.detach_state_anchor_and_reclaim_unit(k1.as_slice()[1]);
    assert!(ev_parent.block_ids.is_empty());
    assert_eq!(tree.total_cached_blocks(), 4);
    tree.assert_invariants();

    // Evicting child anchor removes child leaf AND walks up the now-unanchored parent.
    let ev_child = tree.detach_state_anchor_and_reclaim_unit(k2.as_slice()[3]);
    assert_eq!(ev_child.block_ids, vec![13, 12, 11, 10]);
    assert_eq!((tree.total_cached_blocks(), tree.live_node_count()), (0, 0));
    assert_eq!(tree.unit_evictions(), 1);
    tree.assert_invariants();
}

#[test]
fn orphan_first_eviction_reclaims_unanchored_leaves_before_older_live_leaves() {
    let mut tree = RadixCache::new();
    tree.set_requires_state_component(true);

    let ka = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8], 4);
    tree.insert_from(None, ka.as_slice(), &[10, 11], false);
    assert!(tree.attach_state_anchor(ka.as_slice()[1]));

    let kb = PrefixKey::from_tokens(&[90, 91, 92, 93, 94, 95, 96, 97], 4);
    tree.insert_from(None, kb.as_slice(), &[20, 21], false);
    tree.assert_invariants();

    // Newer orphan leaf B is evicted strictly before older anchored leaf A.
    let ev = tree.evict_blocks(2);
    assert_eq!(ev.block_ids, vec![21, 20]);
    assert_eq!(ev.hashes, vec![kb.as_slice()[1], kb.as_slice()[0]]);
    assert_eq!(tree.orphan_kv_blocks_reclaimed(), 2);
    assert!(tree.contains_hash(ka.as_slice()[0]) && tree.contains_hash(ka.as_slice()[1]));
    tree.assert_invariants();

    // Extending and splitting a compressed edge preserves state_count and emits an orphan suffix.
    let kc = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 52, 53], 4);
    let m = tree.match_and_pin(kc.as_slice(), 3);
    let (leaf_c, _) = tree.insert_from(m.last_node, &kc.as_slice()[2..], &[30], true);
    tree.dec_lock_ref(leaf_c.unwrap());
    let m_split = tree.match_and_pin(kc.as_slice(), 2);
    assert_eq!(tree.live_node_count(), 2);
    tree.assert_invariants();
    let ev_suffix = tree.evict_blocks(1);
    assert_eq!(ev_suffix.block_ids, vec![30]);
    assert_eq!(tree.orphan_kv_blocks_reclaimed(), 3);
    tree.dec_lock_ref(m_split.last_node.unwrap());
    tree.assert_invariants();
}

#[test]
fn split_distributes_state_counts_and_in_place_extend_preserves_anchor() {
    let mut tree = RadixCache::new();
    tree.set_requires_state_component(true);

    let k4 = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], 4);
    let k_ext = PrefixKey::from_tokens(
        &[
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        ],
        4,
    );
    let (leaf, _) = tree.insert_from(None, k4.as_slice(), &[10, 11, 12, 13], true);
    assert!(tree.attach_state_anchor(k4.as_slice()[1]));
    let (ext_leaf, adopted) = tree.insert_from(leaf, &k_ext.as_slice()[4..], &[14], true);
    assert_eq!(adopted, vec![true]);
    assert_eq!(ext_leaf, leaf);
    assert_eq!(tree.total_cached_blocks(), 5);
    assert_eq!(tree.state_anchor_count(), 1);
    tree.assert_invariants();
    tree.dec_lock_ref(ext_leaf.unwrap());

    // Detaching the anchor reclaims the whole exclusive 5-block leaf (state_count drops to 0).
    let ev_ext = tree.detach_state_anchor_and_reclaim_unit(k4.as_slice()[1]);
    assert_eq!(ev_ext.block_ids, vec![14, 13, 12, 11, 10]);
    assert_eq!(tree.total_cached_blocks(), 0);
    tree.assert_invariants();

    // Now split one compressed node with two anchors across prefix/suffix.
    tree.insert_from(None, k4.as_slice(), &[20, 21, 22, 23], false);
    assert!(tree.attach_state_anchor(k4.as_slice()[1]));
    assert!(tree.attach_state_anchor(k4.as_slice()[3]));
    let m = tree.match_and_pin(k4.as_slice(), 2);
    assert_eq!(tree.live_node_count(), 2);
    assert_eq!(tree.evictable_blocks(), 2, "only unpinned suffix evictable");
    tree.assert_invariants();

    // Detaching suffix anchor reclaims suffix leaf only; prefix anchor stays pinned & resident.
    let ev_suffix = tree.detach_state_anchor_and_reclaim_unit(k4.as_slice()[3]);
    assert_eq!(ev_suffix.block_ids, vec![23, 22]);
    assert_eq!(tree.total_cached_blocks(), 2);
    assert!(tree.contains_hash(k4.as_slice()[1]));
    assert!(tree.has_state_anchor(k4.as_slice()[1]));
    tree.assert_invariants();

    let ev_prefix = tree.detach_state_anchor_and_reclaim_unit(k4.as_slice()[1]);
    assert!(ev_prefix.block_ids.is_empty(), "pinned prefix is preserved");
    tree.dec_lock_ref(m.last_node.unwrap());
    let ev_rest = tree.evict_blocks(2);
    assert_eq!(ev_rest.block_ids, vec![21, 20]);
    tree.assert_invariants();
}

#[test]
fn pinned_anchor_unit_eviction_defers_reclaim_until_unpinned_then_evicts_orphan_first() {
    let mut tree = RadixCache::new();
    tree.set_requires_state_component(true);

    let k = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], 4);
    let h = k.as_slice();
    assert_eq!(h.len(), 4);
    tree.insert_from(None, h, &[10, 11, 12, 13], false);
    assert!(tree.attach_state_anchor(h[1]));
    tree.assert_invariants();

    // Splitting at 3 moves the anchor into the prefix node; suffix h[3] is a new orphan leaf.
    let m = tree.match_and_pin(h, 3);
    assert_eq!(tree.live_node_count(), 2);
    assert_eq!(tree.evictable_blocks(), 1);
    assert_eq!(tree.evictable_leaves.len(), 1);
    tree.assert_invariants();

    // While pinned, detaching the anchor reclaims zero KV blocks.
    let ev_pinned = tree.detach_state_anchor_and_reclaim_unit(h[1]);
    assert!(ev_pinned.block_ids.is_empty());
    assert_eq!(tree.total_cached_blocks(), 4);
    assert!(!tree.has_state_anchor(h[1]));
    tree.assert_invariants();

    // Release pin: suffix unanchored leaf (rank 0) is evicted first.
    tree.dec_lock_ref(m.last_node.unwrap());
    let ev_suffix = tree.evict_blocks(1);
    assert_eq!(ev_suffix.block_ids, vec![13]);
    assert_eq!(tree.orphan_kv_blocks_reclaimed(), 1);
    assert_eq!(tree.unit_evictions(), 0);
    tree.assert_invariants();

    // Now the prefix is an unpinned orphan leaf; normal eviction removes all 3 blocks.
    let ev_rest = tree.evict_blocks(3);
    assert_eq!(ev_rest.block_ids, vec![12, 11, 10]);
    assert_eq!(tree.total_cached_blocks(), 0);
    tree.assert_invariants();
}

#[test]
fn disable_state_component_restores_pure_lru_and_detach_only_updates_metadata() {
    let mut tree = RadixCache::new();
    let ka = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8], 4);
    let kb = PrefixKey::from_tokens(&[90, 91, 92, 93, 94, 95, 96, 97], 4);
    assert!(!tree.attach_state_anchor(ka.as_slice()[0]), "absent hash");
    tree.insert_from(None, ka.as_slice(), &[10, 11], false);
    assert!(tree.attach_state_anchor(ka.as_slice()[1]));
    tree.insert_from(None, kb.as_slice(), &[20, 21], false);

    // requires_state_component == false: older anchored leaf A is still evicted before newer B.
    let ev = tree.evict_blocks(1);
    assert_eq!(ev.block_ids, vec![11]);
    assert_eq!(tree.orphan_kv_blocks_reclaimed(), 0);
    assert_eq!(
        tree.state_anchor_count(),
        0,
        "anchor removed with evicted key"
    );
    tree.assert_invariants();

    // detach when state component disabled only removes metadata, never reclaims blocks.
    assert!(tree.attach_state_anchor(kb.as_slice()[1]));
    let ev_detach = tree.detach_state_anchor_and_reclaim_unit(kb.as_slice()[1]);
    assert!(ev_detach.block_ids.is_empty());
    assert!(tree.contains_hash(kb.as_slice()[1]));
    assert_eq!(tree.unit_evictions(), 0);

    // Toggling state component on rebuilds orphan ranks; unanchored leaves are orphan rank 0.
    tree.set_requires_state_component(true);
    assert_eq!(tree.evictable_blocks(), 3);
    assert_eq!(tree.orphan_kv_blocks_reclaimed(), 0);
    tree.assert_invariants();

    // forget_state_anchor removes stale metadata and restores orphan rank without reclaiming.
    assert!(tree.attach_state_anchor(kb.as_slice()[0]));
    assert!(tree.forget_state_anchor(kb.as_slice()[0]));
    assert!(!tree.has_state_anchor(kb.as_slice()[0]));
    assert!(!tree.forget_state_anchor(kb.as_slice()[0]));
    tree.assert_invariants();

    let ev_orphan = tree.evict_blocks(1);
    assert_eq!(ev_orphan.block_ids, vec![10]);
    assert_eq!(tree.orphan_kv_blocks_reclaimed(), 1);
    assert!(
        tree.detach_state_anchor_and_reclaim_unit(12345)
            .hashes
            .is_empty()
    );
}
