// SPDX-License-Identifier: Apache-2.0
// Kestrel v1.0 — Forward-shape equivalence tags for physical KV blocks.
//
// Quantized KV storage (int8 KV, NVFP4 dense projections) makes a block's exact
// bits depend on the row count `m` of the forward pass that wrote it. Measured
// on Qwen4-35B-A3B (nvfp4 dense + int8 KV), block-0 hash classes:
//   m < 16       : one class per m (m=1,2,4,8,15 all differ)
//   m 16..=63    : one class
//   m 64..=128   : one class
//   m 129..=255  : one class
//   m 256..=511  : one class
//   m >= 512     : one class
// A block written by more than one forward pass (chunk boundary inside the
// block) matches no single-pass class and is never shareable. Blocks with no
// reported shape (`SHAPE_TAG_UNSPECIFIED`) only match other unspecified blocks
// so legacy callers keep the previous canonicalization behavior.

/// Equivalence class of the forward pass(es) that wrote a physical KV block.
pub type ShapeTag = u16;

/// No shape reported (legacy callers / tests): matches other unspecified tags.
pub const SHAPE_TAG_UNSPECIFIED: ShapeTag = 0;

/// Block was written by more than one forward pass: never shareable.
pub const SHAPE_TAG_UNSHAREABLE: ShapeTag = ShapeTag::MAX;

/// Maps a single forward pass row count `m` to its measured KV equivalence class.
/// `m == 0` (no rows written) is reported as unspecified.
#[inline]
pub fn shape_tag_for_rows(rows: usize) -> ShapeTag {
    match rows {
        0 => SHAPE_TAG_UNSPECIFIED,
        1..=15 => ShapeTag::try_from(rows).unwrap_or(SHAPE_TAG_UNSPECIFIED),
        16..=63 => 16,
        64..=128 => 17,
        129..=255 => 18,
        256..=511 => 19,
        _ => 20,
    }
}

/// True when two blocks' tags may be treated as bit-identical KV content.
#[inline]
pub fn shape_tags_compatible(a: ShapeTag, b: ShapeTag) -> bool {
    a == b && a != SHAPE_TAG_UNSHAREABLE
}

/// Composes a block's token-chain hash with its forward-shape tag into the radix key.
///
/// `SHAPE_TAG_UNSPECIFIED` is the identity so legacy callers (no reported forward shape)
/// keep their token-hash-only keys unchanged. Every other tag gets a distinct key space so
/// blocks written by different forward shapes occupy separate radix branches and can never
/// be canonicalized onto or matched with each other.
#[inline]
pub fn tag_block_key(raw_hash: u64, tag: ShapeTag) -> u64 {
    if tag == SHAPE_TAG_UNSPECIFIED {
        return raw_hash;
    }
    let mut h = raw_hash ^ (u64::from(tag).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    h = h.rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 31;
    if h == raw_hash { h ^ 0xA5A5_5A5A } else { h }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_classes_match_the_measured_buckets() {
        assert_eq!(shape_tag_for_rows(0), SHAPE_TAG_UNSPECIFIED);
        for m in 1..=15usize {
            assert_eq!(shape_tag_for_rows(m), m as ShapeTag);
        }
        assert!(
            shape_tag_for_rows(16) == shape_tag_for_rows(42)
                && shape_tag_for_rows(42) == shape_tag_for_rows(63)
        );
        assert_ne!(shape_tag_for_rows(15), shape_tag_for_rows(16));
        assert_eq!(shape_tag_for_rows(64), shape_tag_for_rows(128));
        assert_ne!(shape_tag_for_rows(63), shape_tag_for_rows(64));
        assert_eq!(shape_tag_for_rows(129), shape_tag_for_rows(255));
        assert_eq!(shape_tag_for_rows(256), shape_tag_for_rows(511));
        assert_eq!(shape_tag_for_rows(512), shape_tag_for_rows(20000));
        // Full-width m>=512 class differs from every smaller class.
        let mut seen = Vec::new();
        for m in [1usize, 2, 8, 15, 16, 42, 64, 128, 129, 255, 256, 511, 512] {
            seen.push(shape_tag_for_rows(m));
        }
        assert_eq!(seen, vec![1, 2, 8, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20]);
    }

    #[test]
    fn unshareable_and_unspecified_tag_rules() {
        assert!(!shape_tags_compatible(
            SHAPE_TAG_UNSHAREABLE,
            SHAPE_TAG_UNSHAREABLE
        ));
        assert!(shape_tags_compatible(
            SHAPE_TAG_UNSPECIFIED,
            SHAPE_TAG_UNSPECIFIED
        ));
        assert!(!shape_tags_compatible(16, 17));
        assert!(shape_tags_compatible(20, 20));
    }

    #[test]
    fn tagged_block_key_is_identity_for_unspecified_and_distinct_per_tag() {
        assert_eq!(
            tag_block_key(0x1234_5678_9ABC_DEF0, SHAPE_TAG_UNSPECIFIED),
            0x1234_5678_9ABC_DEF0
        );
        let raw = 0x1234_5678_9ABC_DEF0;
        let a = tag_block_key(raw, shape_tag_for_rows(42));
        let b = tag_block_key(raw, shape_tag_for_rows(2348));
        assert_ne!(a, raw);
        assert_ne!(b, raw);
        assert_ne!(a, b);
        assert_eq!(a, tag_block_key(raw, shape_tag_for_rows(16)));
    }

    #[test]
    fn shape_digest_changes_with_order_or_length_and_rejects_unshareable() {
        let a = shape_digest(&[16, 17]);
        let b = shape_digest(&[17, 16]);
        let c = shape_digest(&[16, 17, 18]);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, 0);
        assert_eq!(shape_digest(&[16, SHAPE_TAG_UNSHAREABLE]), 0);
        assert_eq!(shape_digest(&[]), 0);
        // Incremental chain equals the slice digest and rejects unshareable blocks.
        let mut chain = ShapeDigestChain::new();
        chain.push(16);
        assert_ne!(chain.digest(), a);
        chain.push(17);
        assert_eq!(chain.digest(), a);
        chain.push(SHAPE_TAG_UNSHAREABLE);
        assert_eq!(chain.digest(), 0);
        // Unspecified tags still produce a stable non-zero digest (legacy callers).
        assert_ne!(
            shape_digest(&[SHAPE_TAG_UNSPECIFIED, SHAPE_TAG_UNSPECIFIED]),
            0
        );
    }
}

/// Seed for the ordered forward-shape digest over a prefix's block tags.
#[inline]
pub fn shape_digest_seed() -> u64 {
    0xCBF2_9CE4_8422_2325
}

/// Folds one block's shape tag (in prefix order) into the digest chain.
#[inline]
pub fn shape_digest_fold(chain: u64, tag: ShapeTag) -> u64 {
    let mut h = chain ^ u64::from(tag).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 33)
}

/// Completes a running digest chain of `len` folded tags. Length-prefixed so a prefix can
/// never collide with its extension; the result is never `0` (which is the "unverified" sentinel).
#[inline]
pub fn shape_digest_complete(chain: u64, len: usize) -> u64 {
    let length_tag = ShapeTag::try_from(len & usize::from(ShapeTag::MAX)).unwrap_or(0);
    let h = shape_digest_fold(chain, length_tag & !SHAPE_TAG_UNSHAREABLE);
    if h == 0 { 1 } else { h }
}

/// Ordered digest of `tags`. Returns `0` when the list is empty or any block is unshareable,
/// so a caller cannot publish or match a checkpoint whose KV bits have no stable shape class.
pub fn shape_digest(tags: &[ShapeTag]) -> u64 {
    if tags.is_empty() || tags.contains(&SHAPE_TAG_UNSHAREABLE) {
        return 0;
    }
    let mut chain = shape_digest_seed();
    for &t in tags {
        chain = shape_digest_fold(chain, t);
    }
    shape_digest_complete(chain, tags.len())
}

/// Incremental prefix-digest accumulator (one fold per block, O(1) memory).
#[derive(Debug, Clone, Copy)]
pub struct ShapeDigestChain {
    chain: u64,
    len: usize,
    unshareable: bool,
}

impl ShapeDigestChain {
    #[inline]
    pub fn new() -> Self {
        Self {
            chain: shape_digest_seed(),
            len: 0,
            unshareable: false,
        }
    }

    #[inline]
    pub fn push(&mut self, tag: ShapeTag) {
        if tag == SHAPE_TAG_UNSHAREABLE {
            self.unshareable = true;
        }
        self.chain = shape_digest_fold(self.chain, tag);
        self.len += 1;
    }

    /// Digest of everything pushed so far (`0` = unshareable/empty, i.e. not publishable).
    #[inline]
    pub fn digest(&self) -> u64 {
        if self.len == 0 || self.unshareable {
            return 0;
        }
        shape_digest_complete(self.chain, self.len)
    }
}

impl Default for ShapeDigestChain {
    fn default() -> Self {
        Self::new()
    }
}
