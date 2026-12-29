// SPDX-License-Identifier: Apache-2.0

//! Forward-shape tag queries and sequential shape digests on `PagedKvPool`.

use anyhow::{Result, bail};

use crate::shape_tag::{SHAPE_TAG_UNSPECIFIED, ShapeTag, shape_tag_for_rows};

use super::PagedKvPool;

impl PagedKvPool {
    /// Forward-shape tags recorded for the sequence's blocks `0..blocks` (empty when the
    /// sequence has fewer blocks than requested). Only full blocks are reported.
    pub fn sequence_block_tags(&self, seq_id: u64, blocks: usize) -> Vec<ShapeTag> {
        let Some(seq) = self.seqs.get(&seq_id) else {
            return Vec::new();
        };
        seq.block_table
            .iter()
            .take(blocks)
            .map(|&id| self.blocks[id as usize].shape_tag)
            .collect()
    }

    /// Records that a forward pass of `rows` rows wrote tokens `[token_start, token_end)`
    /// of `seq_id`, folding the pass row-count class into each touched block's shape tag.
    ///
    /// A block whose every writer pass falls in the same measured class keeps that class;
    /// a block written by passes of different classes becomes unshareable (holds no single
    /// forward-shape class, so its KV bits cannot be reused by another shape).
    pub fn record_write_pass(
        &mut self,
        seq_id: u64,
        token_start: usize,
        token_end: usize,
        rows: usize,
    ) -> Result<()> {
        let bs = self.block_size;
        if bs == 0 {
            bail!("invalid KV block size 0");
        }
        if token_end <= token_start || rows == 0 {
            return Ok(());
        }
        let pass_tag = shape_tag_for_rows(rows);
        let Some(seq) = self.seqs.get(&seq_id) else {
            bail!("unknown sequence {seq_id} in PagedKvPool");
        };
        let first_block = token_start / bs;
        let last_block = (token_end - 1) / bs;
        let mut touched = Vec::new();
        for b in first_block..=last_block {
            let Some(&phys_id) = seq.block_table.get(b) else {
                break;
            };
            touched.push(phys_id);
        }
        for phys_id in touched {
            let blk = &mut self.blocks[phys_id as usize];
            blk.shape_tag = match blk.shape_tag {
                SHAPE_TAG_UNSPECIFIED => pass_tag,
                existing if existing == pass_tag => existing,
                _ => crate::shape_tag::SHAPE_TAG_UNSHAREABLE,
            };
        }
        Ok(())
    }

    /// Forward-shape tag currently recorded for physical block `phys_id`.
    #[inline]
    pub fn block_shape_tag(&self, phys_id: i32) -> Option<ShapeTag> {
        self.blocks.get(phys_id as usize).map(|b| b.shape_tag)
    }

    /// Forward-shape tag of the resident physical block for `block_hash` (`None` when absent).
    pub fn block_shape_tag_for_hash(&self, block_hash: u64) -> Option<ShapeTag> {
        let phys_id = self.radix.physical_block_for_hash(block_hash)?;
        self.blocks.get(phys_id as usize).map(|b| b.shape_tag)
    }

    /// Leading count of `hashes` whose resident block's shape tag equals `expected[i]`.
    /// Stops at the first missing hash or mismatching tag (prefix reuse is contiguous only).
    /// An unshareable expected tag never matches anything.
    pub fn shape_compatible_prefix_len(&self, hashes: &[u64], expected: &[ShapeTag]) -> usize {
        hashes
            .iter()
            .zip(expected.iter())
            .take_while(|&(&h, &want)| {
                crate::shape_tag::shape_tags_compatible(want, want)
                    && self.block_shape_tag_for_hash(h) == Some(want)
            })
            .count()
    }

    /// Ordered forward-shape digest over the resident physical blocks behind `hashes`.
    /// Returns `0` when any hash is not resident or any block is unshareable (not verifiable).
    pub fn prefix_shape_digest(&self, hashes: &[u64]) -> u64 {
        self.prefix_shape_digests(hashes)
            .last()
            .copied()
            .unwrap_or(0)
    }

    /// Cumulative forward-shape digests: element `i` is the digest of `hashes[..=i]`.
    /// Once a block is missing or unshareable every later element is `0`.
    pub fn prefix_shape_digests(&self, hashes: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(hashes.len());
        let mut chain = crate::shape_tag::ShapeDigestChain::new();
        let mut broken = false;
        for &h in hashes {
            if broken {
                out.push(0);
                continue;
            }
            let tag = self.block_shape_tag_for_hash(h);
            match tag {
                Some(tag) => {
                    chain.push(tag);
                    let d = chain.digest();
                    if d == 0 {
                        broken = true;
                    }
                    out.push(d);
                }
                None => {
                    broken = true;
                    out.push(0);
                }
            }
        }
        out
    }
}
