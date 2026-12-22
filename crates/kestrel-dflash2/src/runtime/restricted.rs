// SPDX-License-Identifier: Apache-2.0

//! Restricted draft-head selection: static listed base rows plus per-slot
//! dynamic context rows, merged into real-token-id selector candidates.

use kestrel_backend::{Context, PreparedWeight, Stream, TopkArgs};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32};
use kestrel_model_dflash2_ext::{Dflash2SelectorArgs, TopkMergeArgs};

use super::common::{DraftPass, backend_error, to_u32, view, view_at};
use super::vocab_context::{TopkSide, merge_topk_rows};
use super::{DraftRuntime, DraftRuntimeError as ModelError};

impl DraftRuntime {
    /// Adds the draft anchor to the context ring and refreshes the dense
    /// context head if the ring changed since the previous proposal.
    pub(super) fn refresh_context_rows(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
        anchor_token_id: u32,
        target_lm_head: &PreparedWeight,
    ) -> Result<(), ModelError> {
        let (Some(rows), Some(vocab)) = (self.context_rows.as_mut(), self.vocab.as_ref()) else {
            return Ok(());
        };
        rows.note_anchor(slot, anchor_token_id, vocab)?;
        rows.refresh(ctx, stream, slot, target_lm_head)
    }
}

#[derive(Clone, Copy)]
struct MergeTailBytes {
    base: usize,
    context: usize,
}

impl DraftPass<'_> {
    fn restricted_row_bytes(&self) -> Result<(usize, usize, u64), ModelError> {
        let draft = self.draft;
        let h = draft.config.hidden_size as u64;
        let proposal_rows = usize::try_from(self.rows.saturating_sub(1))
            .map_err(|_| ModelError::Backend("dflash2 proposal rows exceed usize".into()))?;
        let row_bytes = h
            .checked_mul(draft.elem_size)
            .ok_or_else(|| ModelError::Backend("dflash2 hidden row size overflows".into()))?;
        Ok((proposal_rows, draft.config.selector_top_k, row_bytes))
    }

    fn restricted_base_topk(&self) -> Result<(), ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let dtype = draft.compute_dtype;
        let h = draft.config.hidden_size as u64;
        let (proposal_rows, top_k, row_bytes) = self.restricted_row_bytes()?;
        let proposal_rows_u64 = proposal_rows as u64;
        let top_k_u64 = top_k as u64;
        let head = draft
            .head_subset
            .as_ref()
            .ok_or_else(|| ModelError::Backend("restricted draft head is missing".into()))?;
        let vocab = draft
            .vocab
            .as_ref()
            .ok_or_else(|| ModelError::Backend("restricted draft vocab is missing".into()))?;
        let head_columns_u64 = vocab.len() as u64;
        let aligned_u64 = head_columns_u64;
        self.gemm_view(
            view_at(&ws.final_hidden, dtype, &[proposal_rows_u64, h], row_bytes)?,
            head,
            &ws.logits,
            [proposal_rows_u64, aligned_u64],
            0.0,
        )?;
        let compact_offset = if aligned_u64 == head_columns_u64 {
            0
        } else {
            let output_row_bytes = aligned_u64
                .checked_mul(draft.elem_size)
                .ok_or_else(|| ModelError::Backend("dflash2 head row bytes overflow".into()))?;
            let keep_row_bytes = head_columns_u64
                .checked_mul(draft.elem_size)
                .ok_or_else(|| ModelError::Backend("dflash2 head row bytes overflow".into()))?;
            let padded_bytes = proposal_rows_u64
                .checked_mul(output_row_bytes)
                .ok_or_else(|| ModelError::Backend("dflash2 head bytes overflow".into()))?;
            let offset = padded_bytes
                .checked_add(255)
                .map(|value| value & !255)
                .ok_or_else(|| ModelError::Backend("dflash2 head offset overflows".into()))?;
            let compact_bytes = proposal_rows_u64
                .checked_mul(keep_row_bytes)
                .ok_or_else(|| ModelError::Backend("dflash2 head bytes overflow".into()))?;
            if offset
                .checked_add(compact_bytes)
                .is_none_or(|end| end > ws.logits.len())
            {
                return Err(ModelError::Backend(
                    "dflash2 logits buffer is too small for the restricted head".into(),
                ));
            }
            for row in 0..proposal_rows_u64 {
                self.ctx
                    .copy_d2d(
                        self.stream,
                        &ws.logits,
                        offset + row * keep_row_bytes,
                        &ws.logits,
                        row * output_row_bytes,
                        keep_row_bytes,
                    )
                    .map_err(backend_error)?;
            }
            offset
        };
        let base_logits = view_at(
            &ws.logits,
            dtype,
            &[proposal_rows_u64, head_columns_u64],
            compact_offset,
        )?;
        let (out_indices, out_values) = if draft.fast_ops.is_some() {
            let rows_state = draft
                .context_rows
                .as_ref()
                .ok_or_else(|| ModelError::Backend("draft context rows are missing".into()))?;
            (
                rows_state.base_topk_ids_view(proposal_rows_u64, top_k_u64)?,
                rows_state.base_topk_values_view(proposal_rows_u64, top_k_u64)?,
            )
        } else {
            (
                ws.candidate_ids_view(proposal_rows_u64, top_k_u64)?,
                view(
                    &ws.topk_logits,
                    KESTREL_DTYPE_F32,
                    &[proposal_rows_u64, top_k_u64],
                )?,
            )
        };
        self.ctx
            .topk(
                self.stream,
                &TopkArgs {
                    logits: base_logits,
                    out_indices,
                    out_values: Some(out_values),
                    rows: to_u32(proposal_rows_u64, "rows")?,
                    vocab: to_u32(head_columns_u64, "vocab")?,
                    k: to_u32(top_k_u64, "k")?,
                },
            )
            .map_err(backend_error)
    }

    fn restricted_context_topk(&self, slot: usize) -> Result<usize, ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let dtype = draft.compute_dtype;
        let h = draft.config.hidden_size as u64;
        let (proposal_rows, top_k, row_bytes) = self.restricted_row_bytes()?;
        let rows_state = draft
            .context_rows
            .as_ref()
            .ok_or_else(|| ModelError::Backend("draft context rows are missing".into()))?;
        let state = rows_state
            .slots
            .get(slot)
            .ok_or_else(|| ModelError::Backend(format!("draft context slot {slot} is missing")))?;
        let has_context = state.head.as_ref().is_some() && !state.active.is_empty();
        if !has_context {
            return Ok(0);
        }
        let context_k = top_k.min(state.active.len());
        let proposal_rows_u64 = proposal_rows as u64;
        let count_u64 = state.active.len() as u64;
        let context_head = state
            .head
            .as_ref()
            .ok_or_else(|| ModelError::Backend("draft context head is missing".into()))?;
        self.gemm_view(
            view_at(&ws.final_hidden, dtype, &[proposal_rows_u64, h], row_bytes)?,
            context_head,
            &ws.logits,
            [proposal_rows_u64, count_u64],
            0.0,
        )?;
        self.ctx
            .topk(
                self.stream,
                &TopkArgs {
                    logits: view(&ws.logits, dtype, &[proposal_rows_u64, count_u64])?,
                    out_indices: view(
                        &rows_state.topk_ids,
                        KESTREL_DTYPE_UINT32,
                        &[proposal_rows_u64, context_k as u64],
                    )?,
                    out_values: Some(view(
                        &rows_state.topk_vals,
                        KESTREL_DTYPE_F32,
                        &[proposal_rows_u64, context_k as u64],
                    )?),
                    rows: to_u32(proposal_rows_u64, "rows")?,
                    vocab: to_u32(count_u64, "vocab")?,
                    k: to_u32(context_k as u64, "k")?,
                },
            )
            .map_err(backend_error)?;
        Ok(context_k)
    }

    fn restricted_stage_merge(
        &self,
        proposal_rows: usize,
        top_k: usize,
        context_k: usize,
    ) -> Result<MergeTailBytes, ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let layout = ws.selector_layout;
        let rows_state = draft
            .context_rows
            .as_ref()
            .ok_or_else(|| ModelError::Backend("draft context rows are missing".into()))?;
        let elements = proposal_rows
            .checked_mul(top_k)
            .ok_or_else(|| ModelError::Backend("draft topk element count overflows".into()))?;
        let base_bytes = elements
            .checked_mul(4)
            .ok_or_else(|| ModelError::Backend("draft topk byte count overflows".into()))?;
        let context_bytes = proposal_rows
            .checked_mul(context_k)
            .and_then(|elements| elements.checked_mul(4))
            .ok_or_else(|| ModelError::Backend("draft context topk byte count overflows".into()))?;
        let copy = |dst_offset, src: &kestrel_backend::Buffer, src_offset, len| {
            self.ctx
                .copy_d2d(
                    self.stream,
                    &rows_state.merge,
                    dst_offset,
                    src,
                    src_offset,
                    len,
                )
                .map_err(backend_error)
        };
        let base_bytes_u64 = base_bytes as u64;
        let context_bytes_u64 = context_bytes as u64;
        copy(
            0,
            &ws.selector_out,
            layout.candidate_ids_offset,
            base_bytes_u64,
        )?;
        copy(base_bytes_u64, &ws.topk_logits, 0, base_bytes_u64)?;
        if context_k > 0 {
            copy(
                base_bytes_u64 * 2,
                &rows_state.topk_ids,
                0,
                context_bytes_u64,
            )?;
            copy(
                base_bytes_u64 * 2 + context_bytes_u64,
                &rows_state.topk_vals,
                0,
                context_bytes_u64,
            )?;
        }
        Ok(MergeTailBytes {
            base: base_bytes,
            context: context_bytes,
        })
    }

    fn restricted_merge_upload(
        &self,
        proposal_rows: usize,
        top_k: usize,
        context_k: usize,
        slot: usize,
        bytes: MergeTailBytes,
    ) -> Result<(), ModelError> {
        let MergeTailBytes {
            base: base_bytes,
            context: context_bytes,
        } = bytes;
        let draft = self.draft;
        let ws = &draft.workspace;
        let layout = ws.selector_layout;
        let vocab = draft
            .vocab
            .as_ref()
            .ok_or_else(|| ModelError::Backend("restricted draft vocab is missing".into()))?;
        let rows_state = draft
            .context_rows
            .as_ref()
            .ok_or_else(|| ModelError::Backend("draft context rows are missing".into()))?;
        let state = rows_state
            .slots
            .get(slot)
            .ok_or_else(|| ModelError::Backend(format!("draft context slot {slot} is missing")))?;
        let elements = proposal_rows * top_k;
        let host_len = base_bytes
            .checked_mul(2)
            .and_then(|len| len.checked_add(if context_k > 0 { context_bytes * 2 } else { 0 }))
            .ok_or_else(|| ModelError::Backend("draft topk host length overflows".into()))?;
        let mut host = vec![0_u8; host_len];
        self.ctx
            .copy_d2h(self.stream, &rows_state.merge, 0, &mut host)
            .map_err(backend_error)?;
        let base_ids = host_words(&host, 0, elements, "base ids")?;
        let base_values = host_floats(&host, base_bytes, elements, "base values")?;
        let (merged_ids, merged_values) = if context_k > 0 {
            let context_elements = proposal_rows * context_k;
            let ctx_ids = host_words(&host, base_bytes * 2, context_elements, "context ids")?;
            let ctx_values = host_floats(
                &host,
                base_bytes * 2 + context_bytes,
                context_elements,
                "context values",
            )?;
            merge_topk_rows(
                proposal_rows,
                top_k,
                TopkSide {
                    ids: &base_ids,
                    values: &base_values,
                    tokens: vocab.ids(),
                    k: top_k,
                },
                Some(TopkSide {
                    ids: &ctx_ids,
                    values: &ctx_values,
                    tokens: state.active.as_slice(),
                    k: context_k,
                }),
            )?
        } else {
            merge_topk_rows(
                proposal_rows,
                top_k,
                TopkSide {
                    ids: &base_ids,
                    values: &base_values,
                    tokens: vocab.ids(),
                    k: top_k,
                },
                None,
            )?
        };
        let mut id_bytes = Vec::with_capacity(elements * 4);
        for token in &merged_ids {
            id_bytes.extend_from_slice(&token.to_ne_bytes());
        }
        let mut value_bytes = Vec::with_capacity(elements * 4);
        for value in &merged_values {
            value_bytes.extend_from_slice(&value.to_ne_bytes());
        }
        self.ctx
            .copy_h2d(
                self.stream,
                &id_bytes,
                &ws.selector_out,
                layout.candidate_ids_offset,
            )
            .map_err(backend_error)?;
        self.ctx
            .copy_h2d(self.stream, &value_bytes, &ws.topk_logits, 0)
            .map_err(backend_error)
    }

    fn restricted_merge_fast(
        &self,
        proposal_rows: usize,
        top_k: usize,
        context_k: usize,
        slot: usize,
    ) -> Result<(), ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let rows_state = draft
            .context_rows
            .as_ref()
            .ok_or_else(|| ModelError::Backend("draft context rows are missing".into()))?;
        let _ = rows_state
            .slots
            .get(slot)
            .ok_or_else(|| ModelError::Backend(format!("draft context slot {slot} is missing")))?;
        let fast = draft
            .fast_ops
            .as_ref()
            .ok_or_else(|| ModelError::Backend("draft fast ops are missing".into()))?;
        let proposal_rows_u64 = proposal_rows as u64;
        let top_k_u64 = top_k as u64;
        let context_k_u64 = context_k as u64;
        fast.topk_merge_prevalidated(
            self.ctx,
            self.stream,
            &TopkMergeArgs {
                base_ids: rows_state.base_topk_ids_view(proposal_rows_u64, top_k_u64)?,
                base_values: rows_state.base_topk_values_view(proposal_rows_u64, top_k_u64)?,
                context_ids: rows_state.context_topk_ids_view(proposal_rows_u64, context_k_u64)?,
                context_values: rows_state
                    .context_topk_values_view(proposal_rows_u64, context_k_u64)?,
                base_tokens: rows_state.base_tokens_view()?,
                context_tokens: rows_state.context_token_map_view()?,
                out_ids: ws.candidate_ids_view(proposal_rows_u64, top_k_u64)?,
                out_values: view(
                    &ws.topk_logits,
                    KESTREL_DTYPE_F32,
                    &[proposal_rows_u64, top_k_u64],
                )?,
                rows: to_u32(proposal_rows_u64, "rows")?,
                base_k: to_u32(top_k_u64, "base_k")?,
                context_k: to_u32(context_k_u64, "context_k")?,
                top_k: to_u32(top_k_u64, "top_k")?,
            },
        )
        .map_err(backend_error)
    }

    pub(super) fn select_restricted(
        &self,
        anchor_token_id: u32,
        temperature: f32,
        uniform_values: Option<&[f32]>,
        slot: usize,
    ) -> Result<(), ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let config = &draft.config;
        let dtype = draft.compute_dtype;
        let h = config.hidden_size as u64;
        let (proposal_rows, top_k, row_bytes) = self.restricted_row_bytes()?;
        let proposal_rows_u64 = proposal_rows as u64;
        let top_k_u64 = top_k as u64;
        self.restricted_base_topk()?;
        let context_k = self.restricted_context_topk(slot)?;
        if draft.fast_ops.is_some() {
            self.restricted_merge_fast(proposal_rows, top_k, context_k, slot)?;
        } else {
            let bytes = self.restricted_stage_merge(proposal_rows, top_k, context_k)?;
            self.restricted_merge_upload(proposal_rows, top_k, context_k, slot, bytes)?;
        }
        self.gemm_view(
            view_at(&ws.final_hidden, dtype, &[proposal_rows_u64, h], row_bytes)?,
            &draft.weights.selector_hidden_projection,
            &ws.hidden_proj,
            [proposal_rows_u64, config.selector_rank as u64],
            0.0,
        )?;
        let uniforms_view = match uniform_values {
            Some(values) => Some(ws.uniforms_view(values.len() as u64)?),
            None => None,
        };
        let selector_q = ws.selector_q_view(proposal_rows_u64, top_k_u64)?;
        draft
            .dflash2_ops
            .dflash2_selector_prevalidated(
                self.ctx,
                self.stream,
                &Dflash2SelectorArgs {
                    hidden_proj: view(
                        &ws.hidden_proj,
                        dtype,
                        &[proposal_rows_u64, config.selector_rank as u64],
                    )?,
                    candidate_ids: ws.candidate_ids_view(proposal_rows_u64, top_k_u64)?,
                    unary_logits: view(
                        &ws.topk_logits,
                        KESTREL_DTYPE_F32,
                        &[proposal_rows_u64, top_k_u64],
                    )?,
                    predecessor_codebook: &draft.weights.predecessor_codebook,
                    successor_codebook: &draft.weights.successor_codebook,
                    out_proposals: ws.proposals_view(proposal_rows_u64)?,
                    out_q: Some(selector_q),
                    uniforms: uniforms_view,
                    anchor_id: anchor_token_id,
                    temperature,
                    rows: to_u32(proposal_rows_u64, "rows")?,
                    topk: to_u32(top_k_u64, "topk")?,
                    rank: to_u32(config.selector_rank as u64, "rank")?,
                    vocab: to_u32(config.vocab_size as u64, "vocab")?,
                },
            )
            .map_err(backend_error)
    }
}

fn host_words(
    bytes: &[u8],
    offset: usize,
    count: usize,
    what: &str,
) -> Result<Vec<u32>, ModelError> {
    let end = offset
        .checked_add(
            count
                .checked_mul(4)
                .ok_or_else(|| ModelError::Backend(format!("draft topk {what} size overflows")))?,
        )
        .ok_or_else(|| ModelError::Backend(format!("draft topk {what} range overflows")))?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        ModelError::Backend(format!("draft topk {what} host range is out of bounds"))
    })?;
    Ok(slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| u32::from_ne_bytes(word))
        .collect())
}

fn host_floats(
    bytes: &[u8],
    offset: usize,
    count: usize,
    what: &str,
) -> Result<Vec<f32>, ModelError> {
    let end = offset
        .checked_add(
            count
                .checked_mul(4)
                .ok_or_else(|| ModelError::Backend(format!("draft topk {what} size overflows")))?,
        )
        .ok_or_else(|| ModelError::Backend(format!("draft topk {what} range overflows")))?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        ModelError::Backend(format!("draft topk {what} host range is out of bounds"))
    })?;
    Ok(slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| f32::from_ne_bytes(word))
        .collect())
}
