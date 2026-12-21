// SPDX-License-Identifier: Apache-2.0
// Kestrel v1.0 — Hybrid Recurrent State Slot Allocator (convolution + recurrent state buffers).

use std::collections::{HashMap, VecDeque};

use anyhow::{Result, bail};

/// Manages fixed physical state slots [0..max_slots) for hybrid recurrent states.
pub struct HybridStatePool {
    max_slots: usize,
    free_slots: VecDeque<i32>,
    seq_to_slot: HashMap<u64, i32>,
}

impl HybridStatePool {
    pub fn new(max_slots: usize) -> Self {
        let free_slots = crate::slot_ids::free_ids(0, max_slots);
        Self {
            max_slots,
            free_slots,
            seq_to_slot: HashMap::new(),
        }
    }

    #[inline]
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    #[inline]
    pub fn free_count(&self) -> usize {
        self.free_slots.len()
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.seq_to_slot.len()
    }

    pub fn alloc_slot(&mut self, seq_id: u64) -> Result<i32> {
        if self.max_slots > i32::MAX as usize + 1 {
            bail!("recurrent slot count exceeds the physical i32 ID space");
        }
        if let Some(&existing) = self.seq_to_slot.get(&seq_id) {
            return Ok(existing);
        }
        let Some(slot) = self.free_slots.pop_front() else {
            bail!(
                "HybridStatePool exhausted: all {} recurrent state slots are active",
                self.max_slots
            );
        };
        self.seq_to_slot.insert(seq_id, slot);
        Ok(slot)
    }

    pub fn get_slot(&self, seq_id: u64) -> Option<i32> {
        self.seq_to_slot.get(&seq_id).copied()
    }

    pub fn free_slot(&mut self, seq_id: u64) -> Option<i32> {
        if let Some(slot) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push_back(slot);
            Some(slot)
        } else {
            None
        }
    }
}
