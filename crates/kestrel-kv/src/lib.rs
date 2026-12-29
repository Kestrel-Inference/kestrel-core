// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

pub mod block_pool;
mod block_pool_state;
pub mod hicache;
mod hicache_pool;
mod hybrid_state_pool;
pub mod prefix_policy;
pub mod prefix_state;
pub mod radix_cache;
pub mod shape_tag;
pub mod slot_ids;

#[cfg(test)]
mod state_unit_tests;

pub use block_pool::{PagedKvPool, PrefixMatch};
pub use hicache::{
    DEFAULT_HICACHE_MAX_BYTES, HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCacheMetrics,
    HiCachePrefetchOp, L2HostHiCache, PrefixL2Match,
};
pub use hybrid_state_pool::HybridStatePool;
pub use prefix_state::{
    CheckpointMeta, CheckpointTier, DetachedStateEviction, HybridCacheTierMetrics,
    HybridCheckpointLevel, HybridPrefixCache, HybridPrefixEntry, HybridStateKind, PrefixCacheStats,
    RadixEvictionPolicy, SparseCheckpointPolicy,
};
pub use radix_cache::{
    EvictedBlocks, NodeId, PrefixKey, PrefixToken, RadixCache, RadixMatch, UnitEvictionStats,
    hash_text_block, lora_adapter_hash, mix_image_patch_hash, root_prefix_seed,
};
pub use shape_tag::{
    SHAPE_TAG_UNSHAREABLE, SHAPE_TAG_UNSPECIFIED, ShapeDigestChain, ShapeTag, shape_digest,
    shape_digest_complete, shape_digest_fold, shape_digest_seed, shape_tag_for_rows,
    shape_tags_compatible, tag_block_key,
};
