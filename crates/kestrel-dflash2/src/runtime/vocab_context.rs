// SPDX-License-Identifier: Apache-2.0

//! Per-slot conversation context rows for the restricted DFlash2 draft head.
//!
//! Basalt's DFlash2 vocabulary scheme scores a static base token list plus a
//! 1,024-row conversation ring (latest 768 unlisted prompt tokens, then draft
//! anchors and generated tokens) so recent unlisted tokens remain draftable
//! without reading the full target head. Context rows are gathered from the
//! target lm_head with `embedding_lookup` and prepared as a small dense F32
//! weight only when the ring changes.

use std::collections::HashSet;

use kestrel_backend::{
    Buffer, Context, EmbeddingArgs, PreparedWeight, Stream, TensorView, WeightView,
};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32};

use super::common::backend_error;
use super::vocab::DraftVocab;
use super::{DraftRuntimeError, dflash_slot_error};
use crate::DraftConfig;

/// Maximum dynamic context rows scored alongside the static base list.
pub const MAX_CONTEXT_ROWS: usize = 1024;
/// Maximum latest distinct unlisted prompt tokens seeded into the ring.
pub const PROMPT_CONTEXT_ROWS: usize = 768;

pub(super) struct ContextSlot {
    ring: Vec<u32>,
    seen: HashSet<u32>,
    next: usize,
    pub(super) dirty: bool,
    /// Unlisted token ids corresponding to the context head's rows.
    pub(super) active: Vec<u32>,
    /// Dense F32 `[active.len(), hidden]` prepared target-head rows.
    pub(super) head: Option<PreparedWeight>,
}

impl ContextSlot {
    fn new(max_rows: usize) -> Self {
        Self {
            ring: vec![u32::MAX; max_rows],
            seen: HashSet::new(),
            next: 0,
            dirty: false,
            active: Vec::new(),
            head: None,
        }
    }

    fn reset(&mut self) {
        self.ring.fill(u32::MAX);
        self.seen.clear();
        self.next = 0;
        self.dirty = false;
        self.active.clear();
        self.head = None;
    }

    fn add_unlisted(&mut self, token: u32) -> bool {
        if self.seen.contains(&token) {
            return false;
        }
        let max_rows = self.ring.len();
        let index = self.next % max_rows;
        let old = self.ring[index];
        if old != u32::MAX {
            self.seen.remove(&old);
        }
        self.ring[index] = token;
        self.seen.insert(token);
        self.next = self.next.wrapping_add(1);
        self.dirty = true;
        true
    }

    /// Keeps the latest `PROMPT_CONTEXT_ROWS` distinct unlisted tokens from
    /// the prompt, preserving their chronological order in the ring.
    fn note_prompt(&mut self, tokens: &[u32], vocab: &DraftVocab, vocab_size: usize) {
        let mut selected = Vec::new();
        let mut local = HashSet::new();
        for &token in tokens.iter().rev() {
            if token as usize >= vocab_size
                || vocab.map_token(token).is_some()
                || self.seen.contains(&token)
                || !local.insert(token)
            {
                continue;
            }
            selected.push(token);
            if selected.len() == PROMPT_CONTEXT_ROWS {
                break;
            }
        }
        selected.reverse();
        for token in selected {
            self.add_unlisted(token);
        }
    }

    fn note_tokens(&mut self, tokens: &[u32], vocab: &DraftVocab, vocab_size: usize) {
        for &token in tokens {
            if (token as usize) < vocab_size && vocab.map_token(token).is_none() {
                self.add_unlisted(token);
            }
        }
    }
}

pub(super) struct DraftContextRows {
    hidden: usize,
    vocab_size: usize,
    pub(super) slots: Vec<ContextSlot>,
    pub(super) token_buf: Buffer,
    pub(super) row_buf: Buffer,
    pub(super) topk_ids: Buffer,
    pub(super) topk_vals: Buffer,
    /// Scratch for [base ids, base vals, context ids, context vals].
    pub(super) merge: Buffer,
    /// Device token-id map for the static base vocabulary (fast path only).
    pub(super) base_tokens: Option<Buffer>,
    /// Device token-id map for the active context rows (fast path only).
    pub(super) context_tokens: Option<Buffer>,
    pub(super) fast: bool,
}

impl DraftContextRows {
    pub(super) fn new(
        ctx: &Context,
        stream: &Stream,
        config: &DraftConfig,
        active_slots: usize,
        fast: bool,
        vocab_ids: Option<&[u32]>,
    ) -> Result<Self, DraftRuntimeError> {
        let rows_cap = config.block_size.saturating_sub(1).max(1);
        let top_k = config.selector_top_k;
        let token_bytes = MAX_CONTEXT_ROWS as u64 * 4;
        let row_bytes = (MAX_CONTEXT_ROWS as u64)
            .checked_mul(config.hidden_size as u64)
            .and_then(|elements| elements.checked_mul(4))
            .ok_or_else(|| DraftRuntimeError::Backend("context row bytes overflow".into()))?;
        let topk_bytes = (rows_cap as u64)
            .checked_mul(top_k as u64)
            .and_then(|elements| elements.checked_mul(4))
            .ok_or_else(|| DraftRuntimeError::Backend("context topk bytes overflow".into()))?;
        let merge_bytes = topk_bytes
            .checked_mul(4)
            .ok_or_else(|| DraftRuntimeError::Backend("context merge bytes overflow".into()))?;
        let alloc = |bytes: u64| ctx.alloc_buffer(bytes).map_err(backend_error);
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(active_slots)
            .map_err(|_| DraftRuntimeError::Backend("context slot allocation failed".into()))?;
        for _ in 0..active_slots {
            slots.push(ContextSlot::new(MAX_CONTEXT_ROWS));
        }
        let (token_buf, row_buf, base_tokens, context_tokens) = if fast {
            let ids = vocab_ids.ok_or_else(|| {
                DraftRuntimeError::Backend(
                    "fast draft context rows require a draft vocabulary".into(),
                )
            })?;
            let mut id_bytes = Vec::with_capacity(ids.len() * 4);
            for &token in ids {
                id_bytes.extend_from_slice(&token.to_le_bytes());
            }
            let base = alloc((ids.len() as u64) * 4)?;
            ctx.copy_h2d(stream, &id_bytes, &base, 0)
                .map_err(backend_error)?;
            let context = alloc((MAX_CONTEXT_ROWS as u64) * 4)?;
            (
                alloc(token_bytes)?,
                alloc(row_bytes)?,
                Some(base),
                Some(context),
            )
        } else {
            (alloc(token_bytes)?, alloc(row_bytes)?, None, None)
        };
        Ok(Self {
            hidden: config.hidden_size,
            vocab_size: config.vocab_size,
            slots,
            token_buf,
            row_buf,
            topk_ids: alloc(topk_bytes)?,
            topk_vals: alloc(topk_bytes)?,
            merge: alloc(merge_bytes)?,
            base_tokens,
            context_tokens,
            fast,
        })
    }

    pub(super) fn reset(&mut self, slot: usize) -> Result<(), DraftRuntimeError> {
        let slot_count = self.slots.len();
        let state = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| dflash_slot_error(slot, slot_count))?;
        state.reset();
        Ok(())
    }

    pub(super) fn note_prompt(
        &mut self,
        slot: usize,
        tokens: &[u32],
        vocab: &DraftVocab,
    ) -> Result<(), DraftRuntimeError> {
        let slot_count = self.slots.len();
        let state = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| dflash_slot_error(slot, slot_count))?;
        state.note_prompt(tokens, vocab, self.vocab_size);
        Ok(())
    }

    pub(super) fn note_tokens(
        &mut self,
        slot: usize,
        tokens: &[u32],
        vocab: &DraftVocab,
    ) -> Result<(), DraftRuntimeError> {
        let slot_count = self.slots.len();
        let state = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| dflash_slot_error(slot, slot_count))?;
        state.note_tokens(tokens, vocab, self.vocab_size);
        Ok(())
    }

    /// Adds an unlisted anchor token before refreshing the context head.
    pub(super) fn note_anchor(
        &mut self,
        slot: usize,
        token: u32,
        vocab: &DraftVocab,
    ) -> Result<(), DraftRuntimeError> {
        let slot_count = self.slots.len();
        let state = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| dflash_slot_error(slot, slot_count))?;
        if (token as usize) < self.vocab_size && vocab.map_token(token).is_none() {
            state.add_unlisted(token);
        }
        Ok(())
    }

    /// Rebuilds the dense context head only when the ring changed. The target
    /// head rows are gathered on the caller stream and then prepared through
    /// the backend's default-stream prepare path; synchronize explicitly
    /// before prepare so the gathered rows are visible.
    pub(super) fn refresh(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
        target_lm_head: &PreparedWeight,
    ) -> Result<(), DraftRuntimeError> {
        let Self {
            hidden,
            vocab_size,
            slots,
            token_buf,
            row_buf,
            context_tokens,
            fast,
            ..
        } = self;
        let slot_count = slots.len();
        let state = slots
            .get_mut(slot)
            .ok_or_else(|| dflash_slot_error(slot, slot_count))?;
        if !state.dirty {
            return Ok(());
        }
        state.head = None;
        state.active.clear();
        for &token in &state.ring {
            if token != u32::MAX {
                state.active.push(token);
            }
        }
        if state.active.is_empty() {
            state.dirty = false;
            return Ok(());
        }
        let shape = target_lm_head.shape().ok_or_else(|| {
            DraftRuntimeError::Backend("target lm_head weight has no shape".into())
        })?;
        if usize::try_from(shape[0]).ok() != Some(*vocab_size)
            || usize::try_from(shape[1]).ok() != Some(*hidden)
        {
            return Err(DraftRuntimeError::Backend(format!(
                "target lm_head shape {shape:?} does not match vocab {vocab_size} hidden {hidden}"
            )));
        }
        let count = state.active.len();
        let mut id_bytes = Vec::with_capacity(count * 4);
        for &token in &state.active {
            id_bytes.extend_from_slice(&token.to_le_bytes());
        }
        if *fast {
            let context_tokens = context_tokens.as_ref().ok_or_else(|| {
                DraftRuntimeError::Backend("fast draft context token buffer is missing".into())
            })?;
            ctx.copy_h2d(stream, &id_bytes, context_tokens, 0)
                .map_err(backend_error)?;
        }
        ctx.copy_h2d(stream, &id_bytes, token_buf, 0)
            .map_err(backend_error)?;
        let token_view = TensorView::dense(token_buf, KESTREL_DTYPE_UINT32, &[count as u64])
            .map_err(backend_error)?;
        let out_view =
            TensorView::dense(row_buf, KESTREL_DTYPE_F32, &[count as u64, *hidden as u64])
                .map_err(backend_error)?;
        ctx.embedding_lookup_prevalidated(
            stream,
            &EmbeddingArgs {
                weight: target_lm_head,
                token_ids: token_view,
                out: out_view,
            },
        )
        .map_err(backend_error)?;
        // prepare_weight's device-source path runs on the default stream.
        stream.sync().map_err(backend_error)?;
        let bytes = (count as u64)
            .checked_mul(*hidden as u64)
            .and_then(|elements| elements.checked_mul(4))
            .ok_or_else(|| DraftRuntimeError::Backend("context head bytes overflow".into()))?;
        let weight = WeightView::device(
            KESTREL_DTYPE_F32,
            &[count as u64, *hidden as u64],
            row_buf,
            0,
            bytes,
        )
        .map_err(backend_error)?;
        state.head = Some(ctx.prepare_weight(&weight).map_err(backend_error)?);
        state.dirty = false;
        Ok(())
    }
}

impl DraftContextRows {
    fn view_at<'a>(
        buffer: &'a Buffer,
        dtype: u32,
        shape: &[u64],
        offset: u64,
    ) -> Result<TensorView<'a>, DraftRuntimeError> {
        TensorView::dense_at(buffer, dtype, shape, offset).map_err(backend_error)
    }

    /// Base top-k candidate indices written into the merge scratch prefix.
    pub(super) fn base_topk_ids_view(
        &self,
        rows: u64,
        top_k: u64,
    ) -> Result<TensorView<'_>, DraftRuntimeError> {
        Self::view_at(&self.merge, KESTREL_DTYPE_UINT32, &[rows, top_k], 0)
    }

    /// Base top-k candidate scores following the ids in the merge scratch.
    pub(super) fn base_topk_values_view(
        &self,
        rows: u64,
        top_k: u64,
    ) -> Result<TensorView<'_>, DraftRuntimeError> {
        let offset = rows
            .checked_mul(top_k)
            .and_then(|elements| elements.checked_mul(4))
            .ok_or_else(|| DraftRuntimeError::Backend("draft base topk offset overflows".into()))?;
        Self::view_at(&self.merge, KESTREL_DTYPE_F32, &[rows, top_k], offset)
    }

    /// Context top-k candidate indices in the dedicated buffer.
    pub(super) fn context_topk_ids_view(
        &self,
        rows: u64,
        k: u64,
    ) -> Result<TensorView<'_>, DraftRuntimeError> {
        Self::view_at(&self.topk_ids, KESTREL_DTYPE_UINT32, &[rows, k], 0)
    }

    /// Context top-k candidate scores in the dedicated buffer.
    pub(super) fn context_topk_values_view(
        &self,
        rows: u64,
        k: u64,
    ) -> Result<TensorView<'_>, DraftRuntimeError> {
        Self::view_at(&self.topk_vals, KESTREL_DTYPE_F32, &[rows, k], 0)
    }

    pub(super) fn base_tokens_view(&self) -> Result<TensorView<'_>, DraftRuntimeError> {
        let buffer = self.base_tokens.as_ref().ok_or_else(|| {
            DraftRuntimeError::Backend("fast draft base token map is missing".into())
        })?;
        let tokens = buffer.len() / 4;
        Self::view_at(buffer, KESTREL_DTYPE_UINT32, &[tokens], 0)
    }

    pub(super) fn context_token_map_view(&self) -> Result<TensorView<'_>, DraftRuntimeError> {
        let buffer = self.context_tokens.as_ref().ok_or_else(|| {
            DraftRuntimeError::Backend("fast draft context token map is missing".into())
        })?;
        Self::view_at(buffer, KESTREL_DTYPE_UINT32, &[MAX_CONTEXT_ROWS as u64], 0)
    }
}

/// Host top-k merge of base-list and context-row candidates, mapping both
/// sides back to real token ids.
pub(super) struct TopkSide<'a> {
    pub(super) ids: &'a [u32],
    pub(super) values: &'a [f32],
    pub(super) tokens: &'a [u32],
    pub(super) k: usize,
}

pub(super) fn merge_topk_rows(
    rows: usize,
    top_k: usize,
    base: TopkSide<'_>,
    context: Option<TopkSide<'_>>,
) -> Result<(Vec<u32>, Vec<f32>), DraftRuntimeError> {
    let elements = rows
        .checked_mul(top_k)
        .ok_or_else(|| DraftRuntimeError::Backend("topk merge size overflows".into()))?;
    for side in std::iter::once(&base).chain(context.iter()) {
        let side_elements = rows
            .checked_mul(side.k)
            .ok_or_else(|| DraftRuntimeError::Backend("topk merge side size overflows".into()))?;
        if side.k == 0 || side.ids.len() < side_elements || side.values.len() < side_elements {
            return Err(DraftRuntimeError::Backend(format!(
                "topk merge side has {}/{} entries for {side_elements}",
                side.ids.len(),
                side.values.len()
            )));
        }
    }
    let mut merged_ids = Vec::with_capacity(elements);
    let mut merged_values = Vec::with_capacity(elements);
    let mut entries: Vec<(u32, f32)> = Vec::with_capacity(top_k * 2);
    let map = |index: u32, tokens: &[u32]| -> Result<u32, DraftRuntimeError> {
        let index = index as usize;
        tokens.get(index).copied().ok_or_else(|| {
            DraftRuntimeError::Backend(format!(
                "selector candidate index {index} is outside token mapping of {} rows",
                tokens.len()
            ))
        })
    };
    for row in 0..rows {
        entries.clear();
        let start = row * base.k;
        for offset in 0..base.k {
            let index = start + offset;
            entries.push((map(base.ids[index], base.tokens)?, base.values[index]));
        }
        if let Some(context) = context.as_ref() {
            let start = row * context.k;
            for offset in 0..context.k {
                let index = start + offset;
                entries.push((
                    map(context.ids[index], context.tokens)?,
                    context.values[index],
                ));
            }
        }
        entries.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        entries.truncate(top_k);
        for &(token, value) in &entries {
            merged_ids.push(token);
            merged_values.push(value);
        }
    }
    Ok((merged_ids, merged_values))
}

#[cfg(test)]
mod tests {
    use super::{ContextSlot, DraftVocab, PROMPT_CONTEXT_ROWS, TopkSide, merge_topk_rows};

    #[test]
    fn prompt_keeps_latest_distinct_unlisted_and_ring_evicts_oldest() {
        let vocab = DraftVocab::from_ids(vec![1, 2, 3], 16, 1).unwrap();
        let mut slot = ContextSlot::new(4);
        slot.note_prompt(&[1, 4, 5, 4, 2, 6], &vocab, 16);
        // Only latest 4 unlisted are kept in chronological order; listed and
        // duplicate prompt rows are skipped.
        assert_eq!(
            slot.ring
                .iter()
                .copied()
                .filter(|&t| t != u32::MAX)
                .collect::<Vec<_>>(),
            vec![5, 4, 6]
        );
        assert!(slot.dirty);
        slot.note_tokens(&[7, 8, 6, 1], &vocab, 16);
        let mut active = slot.ring.clone();
        active.retain(|&t| t != u32::MAX);
        assert_eq!(active.len(), 4);
        assert!(!active.contains(&5));
        assert!(active.contains(&4));
        assert!(active.contains(&6));
        assert!(active.contains(&7));
        assert!(active.contains(&8));
        slot.reset();
        assert!(slot.ring.iter().all(|&t| t == u32::MAX));
        assert!(!slot.dirty);
    }

    #[test]
    fn prompt_cap_is_768_latest() {
        let vocab = DraftVocab::from_ids(vec![1], 4096, 1).unwrap();
        let prompt: Vec<u32> = (1000..(1000 + PROMPT_CONTEXT_ROWS + 10) as u32).collect();
        let mut slot = ContextSlot::new(1024);
        slot.note_prompt(&prompt, &vocab, 4096);
        let tokens: Vec<u32> = slot
            .ring
            .iter()
            .copied()
            .filter(|&t| t != u32::MAX)
            .collect();
        assert_eq!(tokens.len(), PROMPT_CONTEXT_ROWS);
        assert_eq!(tokens[0], 1010);
        assert_eq!(
            *tokens.last().unwrap(),
            1000 + PROMPT_CONTEXT_ROWS as u32 + 9
        );
    }

    #[test]
    fn merge_maps_indices_and_orders_both_sides() {
        let base = TopkSide {
            ids: &[0, 1],
            values: &[1.0, 3.0],
            tokens: &[10, 20],
            k: 2,
        };
        let context = TopkSide {
            ids: &[0, 1],
            values: &[4.0, 2.0],
            tokens: &[30, 40],
            k: 2,
        };
        let (ids, values) = merge_topk_rows(1, 2, base, Some(context)).expect("merge");
        assert_eq!(ids, vec![30, 20]);
        assert_eq!(values, vec![4.0, 3.0]);
        let base = TopkSide {
            ids: &[0],
            values: &[1.0],
            tokens: &[10],
            k: 1,
        };
        let (ids, values) = merge_topk_rows(1, 1, base, None).expect("merge");
        assert_eq!(ids, vec![10]);
        assert_eq!(values, vec![1.0]);
        let base = TopkSide {
            ids: &[0, 1],
            values: &[1.0, 3.0],
            tokens: &[10, 20],
            k: 2,
        };
        let context = TopkSide {
            ids: &[0],
            values: &[5.0],
            tokens: &[30],
            k: 1,
        };
        let (ids, values) = merge_topk_rows(1, 2, base, Some(context)).expect("merge");
        assert_eq!(ids, vec![30, 20]);
        assert_eq!(values, vec![5.0, 3.0]);
    }
}
