// SPDX-License-Identifier: Apache-2.0

//! Slot capacity, append and rollback share the same physical block table.

use super::{PagedKvPool, div_ceil};
use anyhow::{Result, bail};

impl PagedKvPool {
    // The backend addresses every physical slot with a non-negative i32.
    fn slot_range(
        &self,
        start: usize,
        count: usize,
        current_blocks: usize,
    ) -> Result<(usize, usize)> {
        let bs = self.block_size;
        let capacity = self.num_blocks.checked_mul(bs);
        if bs == 0 || !matches!(capacity, Some(n) if n <= i32::MAX as usize + 1) {
            bail!(
                "invalid KV slot geometry: {} blocks of {bs} tokens",
                self.num_blocks
            );
        }
        let end = start
            .checked_add(count)
            .ok_or_else(|| anyhow::anyhow!("KV sequence length overflows"))?;
        let extra = end.div_ceil(bs).saturating_sub(current_blocks);
        if extra > self.free_blocks() {
            bail!(
                "KV pool needs {extra} additional blocks, {} available",
                self.free_blocks()
            );
        }
        Ok((end, extra))
    }

    /// Checks whether enough free/evictable blocks exist to append `num_new_tokens` to `seq_id`.
    pub fn can_append(&self, seq_id: u64, num_new_tokens: usize) -> bool {
        let Some(seq) = self.seqs.get(&seq_id) else {
            return false;
        };
        self.slot_range(seq.committed_len, num_new_tokens, seq.block_table.len())
            .is_ok()
    }

    /// Ensures blocks cover `start_pos..start_pos + count` (advancing `committed_len` when needed)
    /// and appends their physical KV slot indices directly into `out` with zero temporary `Vec`.
    pub fn ensure_slots_into(
        &mut self,
        seq_id: u64,
        start_pos: usize,
        count: usize,
        out: &mut Vec<i32>,
    ) -> Result<()> {
        let Some(current_blocks) = self.seqs.get(&seq_id).map(|s| s.block_table.len()) else {
            bail!("unknown sequence {seq_id} in PagedKvPool");
        };
        let (end_pos, extra) = self.slot_range(start_pos, count, current_blocks)?;
        out.try_reserve(count)?;
        let mut new_blocks = Vec::with_capacity(extra);
        for offset in 0..extra {
            match self.alloc_block_for_logical(current_blocks + offset) {
                Ok(bid) => new_blocks.push(bid),
                Err(e) => {
                    new_blocks.into_iter().for_each(|id| self.release_block(id));
                    return Err(e);
                }
            }
        }
        let Some(seq) = self.seqs.get_mut(&seq_id) else {
            bail!("unknown sequence {seq_id} in PagedKvPool");
        };
        seq.block_table.extend(new_blocks);
        seq.committed_len = seq.committed_len.max(end_pos);
        let bs = self.block_size;
        for position in start_pos..end_pos {
            let block = usize::try_from(seq.block_table[position / bs])?;
            out.push(i32::try_from(block * bs + position % bs)?);
        }
        Ok(())
    }

    /// Ensures blocks exist for `num_new_tokens` and returns their physical KV slot indices,
    /// advancing `committed_len` by `num_new_tokens`.
    pub fn append_slots(&mut self, seq_id: u64, num_new_tokens: usize) -> Result<Vec<i32>> {
        let Some(start_len) = self.seqs.get(&seq_id).map(|s| s.committed_len) else {
            bail!("unknown sequence {seq_id} in PagedKvPool");
        };
        let mut slots = Vec::new();
        self.ensure_slots_into(seq_id, start_len, num_new_tokens, &mut slots)?;
        Ok(slots)
    }

    /// Rolls back `seq_id`'s committed KV length to `new_len` (for example after a partial
    /// MTP/DFlash2 speculative accept where trailing draft KV slots were rejected), releasing
    /// any unhashed trailing physical blocks past `div_ceil(new_len, block_size)` back to the
    /// free list while keeping RadixTree invariants intact.
    pub fn rollback_seq_len(&mut self, seq_id: u64, new_len: usize) {
        let mut freed_blocks = Vec::new();
        if let Some(seq) = self.seqs.get_mut(&seq_id) {
            if new_len >= seq.committed_len {
                return;
            }
            let min_locked_len = seq.hashed_blocks * self.block_size;
            let clamped_len = new_len.max(min_locked_len);
            let needed_blocks = div_ceil(clamped_len, self.block_size).max(seq.hashed_blocks);
            if seq.block_table.len() > needed_blocks {
                freed_blocks.extend(seq.block_table.drain(needed_blocks..));
            }
            seq.committed_len = clamped_len;
        }
        for phys_id in freed_blocks {
            self.release_block(phys_id);
        }
    }
}
