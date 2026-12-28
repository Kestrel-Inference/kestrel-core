// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Context, Stream};

use super::common::{DraftPass, view_at};
use super::graph_cache::AppendGraphKey;
use super::{DraftRuntime, DraftRuntimeError as ModelError, DraftTaps, dflash_slot_error};

impl DraftRuntime {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tap rows have separate source offsets and absolute destination positions per slot"
    )]
    pub fn append_context_taps(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
        taps: &DraftTaps<'_>,
        row_offset: usize,
        rows: usize,
        start_position: usize,
    ) -> Result<(), ModelError> {
        if slot >= self.active_slots {
            return Err(dflash_slot_error(slot, self.active_slots));
        }
        let expected_start = self.context_ends[slot];
        if start_position != expected_start {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 slot {slot} context starts at {start_position}, expected {expected_start}"
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let config = &self.config;
        let num_taps = config.num_taps();
        if taps.num_taps != num_taps {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 expects {num_taps} target taps, got {}",
                taps.num_taps
            )));
        }
        if taps.dtype != self.compute_dtype {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 tap dtype {} does not match draft compute dtype {}",
                taps.dtype, self.compute_dtype
            )));
        }
        if taps.hidden != config.hidden_size {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 tap hidden {} does not match draft hidden {}",
                taps.hidden, config.hidden_size
            )));
        }
        if taps.rows != 0 && row_offset.saturating_add(rows) > taps.rows {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 tap rows {row_offset}+{rows} exceed available rows {}",
                taps.rows
            )));
        }
        let end_position = start_position
            .checked_add(rows)
            .ok_or_else(|| ModelError::InvalidInput("dflash2 context end overflows".to_string()))?;
        if end_position > self.max_context {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 context end {end_position} exceeds max_context {}",
                self.max_context
            )));
        }
        self.workspace
            .rope_cache
            .ensure(ctx, stream, config, end_position)?;
        let rope_generation = self.workspace.rope_cache.generation();
        self.append_graphs
            .bind_tap_storage(taps.buffer.raw_handle() as usize, taps.generation);
        let ring_size = self.ring_size;
        let ring_offset = self.ring_offset(slot)?;
        let chunk_capacity = self.workspace.chunk_capacity;
        let mut processed = 0usize;
        while processed < rows {
            let count = (rows - processed).min(chunk_capacity);
            let chunk_start = start_position + processed;
            let chunk_offset = row_offset + processed;
            self.workspace
                .upload_context_metadata(ctx, stream, chunk_start, count, ring_size)?;
            let pass = DraftPass {
                ctx,
                stream,
                draft: self,
                rows: count as u64,
                ring_offset,
            };
            if count <= 8 {
                let key = AppendGraphKey {
                    rows: count,
                    taps_rows: taps.rows,
                    row_offset: chunk_offset,
                    ring_offset,
                    rope_generation,
                    taps_generation: taps.generation,
                };
                self.append_graphs
                    .run(ctx, stream, key, || pass.append_chunk(taps, chunk_offset))?;
            } else {
                pass.append_chunk(taps, chunk_offset)?;
            }
            processed += count;
        }
        self.context_ends[slot] = end_position;
        Ok(())
    }
}

impl DraftPass<'_> {
    fn append_chunk(&self, taps: &DraftTaps<'_>, row_offset: usize) -> Result<(), ModelError> {
        let draft = self.draft;
        let config = &draft.config;
        let dtype = draft.compute_dtype;
        let elem_size = draft.elem_size;
        let hidden = config.hidden_size;
        let num_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let kv_dim = config.kv_dim();
        let taps_rows = taps.rows;
        let count_u64 = self.rows;
        let hidden_u64 = hidden as u64;
        let row_bytes = hidden_u64
            .checked_mul(elem_size)
            .ok_or_else(|| ModelError::Backend("dflash2 tap row size overflows".to_string()))?;
        for (tap_index, fc_tap) in draft.weights.fc_taps.iter().enumerate() {
            let row_index = tap_index
                .checked_mul(taps_rows)
                .and_then(|value| value.checked_add(row_offset))
                .ok_or_else(|| ModelError::Backend("dflash2 tap offset overflows".to_string()))?;
            let byte_offset = (row_index as u64)
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::Backend("dflash2 tap bytes overflow".to_string()))?;
            let input = view_at(taps.buffer, dtype, &[count_u64, hidden_u64], byte_offset)?;
            self.gemm_view(
                input,
                fc_tap,
                &draft.workspace.ctx_proj,
                [count_u64, hidden_u64],
                if tap_index == 0 { 0.0 } else { 1.0 },
            )?;
        }
        self.rms_norm(
            &draft.workspace.ctx_proj,
            &draft.weights.hidden_norm,
            &draft.workspace.ctx_norm,
            [count_u64, hidden_u64],
        )?;
        let workspace = &draft.workspace;
        for (layer_index, layer) in draft.weights.layers.iter().enumerate() {
            let ring = &draft.rings[layer_index];
            self.gemm(
                &workspace.ctx_norm,
                &layer.attention.k_proj,
                &workspace.ctx_k_raw,
                hidden_u64,
                kv_dim as u64,
            )?;
            self.rms_norm(
                &workspace.ctx_k_raw,
                &layer.attention.k_norm,
                &workspace.ctx_k,
                [count_u64 * num_kv_heads as u64, head_dim as u64],
            )?;
            self.gemm(
                &workspace.ctx_norm,
                &layer.attention.v_proj,
                &workspace.ctx_v,
                hidden_u64,
                kv_dim as u64,
            )?;
            self.rotate(&workspace.ctx_dummy_q, &workspace.ctx_k)?;
            self.write_ring(ring, &workspace.ctx_k, &workspace.ctx_v)?;
        }
        Ok(())
    }
}
