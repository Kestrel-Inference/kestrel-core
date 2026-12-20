// SPDX-License-Identifier: Apache-2.0
// Kestrel v1.0 — State-anchor liveness, FlashStates Unit Eviction & Orphan-First ranking.

use super::{
    EVICT_RANK_LIVE, EVICT_RANK_ORPHAN, EvictedBlocks, ROOT_ID, RadixCache, RadixNode,
    UnitEvictionStats,
};

impl RadixCache {
    /// Enables or disables stateful/hybrid component coupling (FlashStates Unit Eviction +
    /// Orphan-First KV eviction). Pure-attention models keep this `false` for zero overhead.
    pub fn set_requires_state_component(&mut self, required: bool) {
        if self.requires_state_component == required {
            return;
        }
        self.requires_state_component = required;
        self.evictable_leaves.clear();
        for (nid, slot) in self.nodes.iter().enumerate() {
            if nid == ROOT_ID {
                continue;
            }
            if let Some(node) = slot
                && node.lock_ref == 0
                && node.children.is_empty()
            {
                let rank = self.leaf_evict_rank(node);
                self.evictable_leaves
                    .insert((rank, node.last_access_tick, nid));
            }
        }
    }

    #[inline]
    pub fn requires_state_component(&self) -> bool {
        self.requires_state_component
    }

    #[inline]
    pub fn state_anchor_count(&self) -> usize {
        self.state_anchors.len()
    }

    #[inline]
    pub fn unit_evictions(&self) -> u64 {
        self.unit_evictions
    }

    #[inline]
    pub fn unit_kv_blocks_reclaimed(&self) -> u64 {
        self.unit_kv_blocks_reclaimed
    }

    #[inline]
    pub fn orphan_kv_blocks_reclaimed(&self) -> u64 {
        self.orphan_kv_blocks_reclaimed
    }

    #[inline]
    pub fn unit_eviction_stats(&self) -> UnitEvictionStats {
        UnitEvictionStats {
            unit_evictions: self.unit_evictions,
            unit_kv_blocks_reclaimed: self.unit_kv_blocks_reclaimed,
            orphan_kv_blocks_reclaimed: self.orphan_kv_blocks_reclaimed,
        }
    }

    #[inline]
    pub fn has_state_anchor(&self, block_hash: u64) -> bool {
        self.state_anchors.contains(&block_hash)
    }

    #[inline]
    pub(super) fn leaf_evict_rank(&self, node: &RadixNode) -> u8 {
        if self.requires_state_component && node.state_count == 0 {
            EVICT_RANK_ORPHAN
        } else {
            EVICT_RANK_LIVE
        }
    }

    /// Registers `block_hash` as carrying a live hybrid/SWA state checkpoint on its resident
    /// `RadixNode`, promoting an unpinned orphan leaf back to live eviction rank.
    /// Returns `false` when the hash is not resident or already anchored.
    pub fn attach_state_anchor(&mut self, block_hash: u64) -> bool {
        let Some(&nid) = self.hash_to_node.get(&block_hash) else {
            return false;
        };
        if self.node(nid).is_none() || self.state_anchors.contains(&block_hash) {
            return false;
        }
        self.state_anchors.insert(block_hash);
        let requires = self.requires_state_component;
        if let Some(node) = self.node_mut(nid) {
            let eligible = node.lock_ref == 0 && node.children.is_empty();
            let old_rank = if requires && node.state_count == 0 {
                EVICT_RANK_ORPHAN
            } else {
                EVICT_RANK_LIVE
            };
            let tick = node.last_access_tick;
            node.state_count = node.state_count.saturating_add(1);
            let new_rank = EVICT_RANK_LIVE;
            if eligible && old_rank != new_rank {
                self.evictable_leaves.remove(&(old_rank, tick, nid));
                self.evictable_leaves.insert((new_rank, tick, nid));
            }
        }
        true
    }

    /// Removes a state anchor without reclaiming any KV blocks (metadata-only cleanup for a
    /// hash whose KV block was already evicted). Returns `false` when no anchor existed.
    pub fn forget_state_anchor(&mut self, block_hash: u64) -> bool {
        if !self.state_anchors.remove(&block_hash) {
            return false;
        }
        if let Some(&nid) = self.hash_to_node.get(&block_hash) {
            let requires = self.requires_state_component;
            if let Some(node) = self.node_mut(nid) {
                let eligible = node.lock_ref == 0 && node.children.is_empty();
                let old_rank = if requires && node.state_count == 0 {
                    EVICT_RANK_ORPHAN
                } else {
                    EVICT_RANK_LIVE
                };
                let tick = node.last_access_tick;
                node.state_count = node.state_count.saturating_sub(1);
                let new_rank = if requires && node.state_count == 0 {
                    EVICT_RANK_ORPHAN
                } else {
                    EVICT_RANK_LIVE
                };
                if eligible && old_rank != new_rank {
                    self.evictable_leaves.remove(&(old_rank, tick, nid));
                    self.evictable_leaves.insert((new_rank, tick, nid));
                }
            }
        }
        true
    }

    /// Detaches a state checkpoint at `block_hash` and executes host-side FlashStates **Unit Eviction**:
    /// - When `requires_state_component` is active and the anchor sits on an unpinned leaf,
    ///   immediately reclaims all exclusive trailing KV blocks back to the nearest surviving live
    ///   state anchor, branch junction, or pinned ancestor (walking up empty orphan parents).
    /// - When the node is still pinned or has live children, leaves shared KV blocks intact and
    ///   demotes the node's `state_count` so it becomes an Orphan-First (rank 0) target if it
    ///   later turns into an unpinned leaf.
    pub fn detach_state_anchor_and_reclaim_unit(&mut self, block_hash: u64) -> EvictedBlocks {
        if !self.state_anchors.remove(&block_hash) {
            return EvictedBlocks::default();
        }
        let Some(&nid) = self.hash_to_node.get(&block_hash) else {
            return EvictedBlocks::default();
        };

        let requires = self.requires_state_component;
        let is_unpinned_leaf = if let Some(node) = self.node_mut(nid) {
            let eligible = node.lock_ref == 0 && node.children.is_empty();
            let old_rank = if requires && node.state_count == 0 {
                EVICT_RANK_ORPHAN
            } else {
                EVICT_RANK_LIVE
            };
            let tick = node.last_access_tick;
            node.state_count = node.state_count.saturating_sub(1);
            let new_rank = if requires && node.state_count == 0 {
                EVICT_RANK_ORPHAN
            } else {
                EVICT_RANK_LIVE
            };
            if eligible && old_rank != new_rank {
                self.evictable_leaves.remove(&(old_rank, tick, nid));
                self.evictable_leaves.insert((new_rank, tick, nid));
            }
            eligible
        } else {
            return EvictedBlocks::default();
        };

        if !requires || !is_unpinned_leaf {
            return EvictedBlocks::default();
        }

        let mut evicted = EvictedBlocks::default();
        let mut cur = Some(nid);
        while let Some(cid) = cur {
            if cid == ROOT_ID {
                break;
            }
            let Some((eligible, state_count, tick)) = self.node(cid).map(|n| {
                (
                    n.lock_ref == 0 && n.children.is_empty(),
                    n.state_count,
                    n.last_access_tick,
                )
            }) else {
                break;
            };
            if !eligible {
                break;
            }
            if state_count > 0 {
                // Trim only exclusive trailing unanchored KV blocks past the deepest surviving
                // state checkpoint residing in this same compressed node.
                let mut popped = 0usize;
                if let Some(node) = self.nodes.get_mut(cid).and_then(Option::as_mut) {
                    while node
                        .keys
                        .last()
                        .is_some_and(|k| !self.state_anchors.contains(k))
                    {
                        if let (Some(k), Some(bid)) = (node.keys.pop(), node.blocks.pop()) {
                            self.hash_to_node.remove(&k);
                            evicted.hashes.push(k);
                            evicted.block_ids.push(bid);
                            popped += 1;
                        } else {
                            break;
                        }
                    }
                }
                self.total_blocks -= popped;
                self.evictable_blocks -= popped;
                break;
            }

            // Entire unpinned orphan leaf (`state_count == 0`): remove it atomically and walk up.
            self.evictable_leaves
                .remove(&(EVICT_RANK_ORPHAN, tick, cid));
            let Some(node) = self.nodes.get_mut(cid).and_then(Option::take) else {
                break;
            };
            self.free_ids.push(cid);
            self.live_nodes -= 1;

            let leaf_len = node.blocks.len();
            let first_key = node.keys.first().copied();
            let parent_id = node.parent;
            for (&k, &bid) in node.keys.iter().rev().zip(node.blocks.iter().rev()) {
                self.hash_to_node.remove(&k);
                evicted.hashes.push(k);
                evicted.block_ids.push(bid);
            }
            self.total_blocks -= leaf_len;
            self.evictable_blocks -= leaf_len;

            cur = None;
            if let (Some(pid), Some(fk)) = (parent_id, first_key) {
                let promote_parent = self.node_mut(pid).and_then(|p| {
                    p.children.remove(&fk);
                    if pid != ROOT_ID && p.lock_ref == 0 && p.children.is_empty() {
                        let prank = if requires && p.state_count == 0 {
                            EVICT_RANK_ORPHAN
                        } else {
                            EVICT_RANK_LIVE
                        };
                        Some((prank, p.last_access_tick))
                    } else {
                        None
                    }
                });
                if let Some((prank, ptick)) = promote_parent {
                    self.evictable_leaves.insert((prank, ptick, pid));
                    cur = Some(pid);
                }
            }
        }

        if !evicted.block_ids.is_empty() {
            self.unit_evictions = self.unit_evictions.saturating_add(1);
            self.unit_kv_blocks_reclaimed = self
                .unit_kv_blocks_reclaimed
                .saturating_add(evicted.block_ids.len() as u64);
        }
        evicted
    }
}
