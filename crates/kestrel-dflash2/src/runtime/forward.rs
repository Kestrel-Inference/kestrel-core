// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{AddArgs, Buffer, Context, PreparedWeight, SiluAndMulArgs, Stream, TopkArgs};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_dflash2_ext::{Dflash2AttentionArgs, Dflash2ConvArgs, Dflash2SelectorArgs};

use super::common::{DraftPass, backend_error, to_u32, view, view_at};
use super::filter::{ProposalFilter, filter_proposals};
use super::weights::{ConvWeights, LayerWeights};
use super::{DraftBlockProposal, DraftRuntime, DraftRuntimeError as ModelError, dflash_slot_error};

/// Inputs for one draft proposal window.
pub struct ProposalRequest<'a> {
    pub slot: usize,
    pub anchor_token_id: u32,
    pub anchor_position: usize,
    pub target_embed: &'a PreparedWeight,
    pub target_lm_head: &'a PreparedWeight,
    pub temperature: f32,
    pub uniforms: Option<&'a [f32]>,
    pub rows_total: usize,
    pub filter: ProposalFilter,
}

impl DraftRuntime {
    #[allow(
        clippy::too_many_arguments,
        reason = "The proposal borrows target embeddings and head while consuming block uniforms"
    )]
    pub fn propose_block(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
        anchor_token_id: u32,
        anchor_position: usize,
        target_embed: &PreparedWeight,
        target_lm_head: &PreparedWeight,
        temperature: f32,
        uniforms: Option<&[f32]>,
    ) -> Result<DraftBlockProposal, ModelError> {
        self.propose_block_window_filtered(
            ctx,
            stream,
            ProposalRequest {
                slot,
                anchor_token_id,
                anchor_position,
                target_embed,
                target_lm_head,
                temperature,
                uniforms,
                rows_total: self.config.block_size,
                filter: ProposalFilter::NONE,
            },
        )
    }

    /// Proposes only `rows_total - 1` tokens at the start of the draft block,
    /// applying the optional host-side truncation filter to sampled proposal
    /// distributions. The proposal token and returned `q_probs` are resampled
    /// from the filtered distribution so verification sees a consistent
    /// proposal `q`.
    pub fn propose_block_window_filtered(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        request: ProposalRequest<'_>,
    ) -> Result<DraftBlockProposal, ModelError> {
        let ProposalRequest {
            slot,
            anchor_token_id,
            anchor_position,
            target_embed,
            target_lm_head,
            temperature,
            uniforms,
            rows_total,
            filter,
        } = request;
        if slot >= self.active_slots {
            return Err(dflash_slot_error(slot, self.active_slots));
        }
        let config = &self.config;
        if rows_total < 2 || rows_total > config.block_size {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 proposal window {rows_total} must be in [2, {}]",
                config.block_size
            )));
        }
        let proposal_rows = rows_total - 1;
        let context_end = self.context_ends[slot];
        if anchor_position != context_end {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 anchor position {anchor_position} does not match slot {slot} context length {context_end}"
            )));
        }
        let rope_needed = anchor_position.checked_add(rows_total).ok_or_else(|| {
            ModelError::InvalidInput("dflash2 block positions overflow".to_string())
        })?;
        if anchor_token_id as usize >= config.vocab_size {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 anchor token id {anchor_token_id} is outside vocab_size {}",
                config.vocab_size
            )));
        }
        if (config.output_multiplier - 1.0).abs() > f32::EPSILON {
            return Err(ModelError::Unsupported(format!(
                "dflash2 output_multiplier {} is not supported; expected 1.0",
                config.output_multiplier
            )));
        }
        let uniform_values = sampling_uniforms(temperature, uniforms, proposal_rows)?;
        let ring_size = self.ring_size;
        let ring_offset = self.ring_offset(slot)?;
        let mask = u32::try_from(config.mask_token_id)
            .map_err(|_| ModelError::Config("dflash2 mask_token_id invalid".to_string()))?;
        let (embed_anchor, embed_mask) = embedding_indices(
            config.vocab_size,
            config.hidden_size,
            target_embed.shape(),
            anchor_token_id,
            mask,
        )?;
        self.workspace
            .rope_cache
            .ensure(ctx, stream, config, rope_needed)?;
        let rope_generation = self.workspace.rope_cache.generation();
        self.workspace.upload_block_metadata(
            ctx,
            stream,
            super::workspace::DraftWindow {
                anchor_token_id: embed_anchor,
                mask_token_id: embed_mask,
                anchor_position,
                rows_total,
                ring_size,
            },
            uniform_values,
        )?;
        self.refresh_context_rows(ctx, stream, slot, anchor_token_id, target_lm_head)?;
        self.run_draft_prefix(
            ctx,
            stream,
            target_embed,
            rows_total,
            ring_offset,
            rope_generation,
        )?;
        let pass = DraftPass {
            ctx,
            stream,
            draft: self,
            rows: rows_total as u64,
            ring_offset,
        };
        pass.select(
            target_lm_head,
            anchor_token_id,
            temperature,
            uniform_values,
            slot,
        )?;
        let mut proposal = pass.read_proposal()?;
        if temperature > 0.0
            && filter.is_active()
            && let Some(values) = uniform_values
        {
            filter_proposals(&mut proposal, filter, values)?;
        }
        Ok(proposal)
    }
}

// With a host vocabulary, the caller can prepare just the current anchor
// and mask as a two-row table. The selector still receives the original id.
fn embedding_indices(
    vocab: usize,
    hidden: usize,
    shape: Option<&[u64; 2]>,
    anchor: u32,
    mask: u32,
) -> Result<(u32, u32), ModelError> {
    match shape {
        Some([rows, width]) if *rows == vocab as u64 && *width == hidden as u64 => {
            Ok((anchor, mask))
        }
        Some([2, width]) if *width == hidden as u64 && vocab > 2 => Ok((0, 1)),
        _ => Err(ModelError::InvalidInput(
            "invalid draft embedding table shape".into(),
        )),
    }
}

fn sampling_uniforms(
    temperature: f32,
    uniforms: Option<&[f32]>,
    proposal_rows: usize,
) -> Result<Option<&[f32]>, ModelError> {
    if !temperature.is_finite() {
        return Err(ModelError::InvalidInput(
            "dflash2 selector temperature must be finite".to_string(),
        ));
    }
    if temperature <= 0.0 {
        return Ok(None);
    }
    let values = uniforms.ok_or_else(|| {
        ModelError::InvalidInput("dflash2 sampled proposals require uniforms".to_string())
    })?;
    if values.len() != proposal_rows {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 uniforms length {} must equal {proposal_rows}",
            values.len()
        )));
    }
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() || !(0.0..1.0).contains(&value) {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 uniform[{index}]={value} must be in [0, 1)"
            )));
        }
    }
    Ok(Some(values))
}

impl DraftRuntime {
    fn prefix_emit(
        &self,
        ctx: &Context,
        stream: &Stream,
        target_embed: &PreparedWeight,
        rows_total: usize,
        ring_offset: u64,
    ) -> Result<(), ModelError> {
        let pass = DraftPass {
            ctx,
            stream,
            draft: self,
            rows: rows_total as u64,
            ring_offset,
        };
        pass.embed(target_embed)?;
        for (index, layer) in self.weights.layers.iter().enumerate() {
            pass.attention(index, layer)?;
            pass.feed_forward(layer)?;
        }
        Ok(())
    }

    /// Runs the fixed-shape draft prefix eagerly on the first occurrence of a
    /// geometry, captures it on the second, and replays the cached graph after
    /// that. Metadata and context-row uploads happen before this call, so the
    /// captured kernels read fresh device buffers on every replay.
    fn run_draft_prefix(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        target_embed: &PreparedWeight,
        rows_total: usize,
        ring_offset: u64,
        rope_generation: u64,
    ) -> Result<(), ModelError> {
        use super::graph_cache::{DraftGraphDecision, DraftGraphKey};

        let key = DraftGraphKey {
            rows_total,
            ring_offset,
            rope_generation,
        };
        let decision = self.draft_graphs.decide(key);
        match decision {
            DraftGraphDecision::Eager => {
                self.prefix_emit(ctx, stream, target_embed, rows_total, ring_offset)
            }
            DraftGraphDecision::Warm => {
                self.prefix_emit(ctx, stream, target_embed, rows_total, ring_offset)?;
                self.draft_graphs.set_warmed(key);
                Ok(())
            }
            DraftGraphDecision::Replay => {
                let replay = match self.draft_graphs.graph(key) {
                    Some(graph) => ctx.graph_launch(stream, graph),
                    None => {
                        self.draft_graphs.disable();
                        return self.prefix_emit(
                            ctx,
                            stream,
                            target_embed,
                            rows_total,
                            ring_offset,
                        );
                    }
                };
                match replay {
                    Ok(()) => Ok(()),
                    Err(_) => {
                        self.draft_graphs.disable();
                        self.prefix_emit(ctx, stream, target_embed, rows_total, ring_offset)
                    }
                }
            }
            DraftGraphDecision::Capture => {
                if ctx.stream_begin_capture(stream).is_err() {
                    self.draft_graphs.disable();
                    return self.prefix_emit(ctx, stream, target_embed, rows_total, ring_offset);
                }
                let emitted = self.prefix_emit(ctx, stream, target_embed, rows_total, ring_offset);
                let ended = ctx.stream_end_capture(stream);
                match (emitted, ended) {
                    (Ok(()), Ok(graph)) => match ctx.graph_launch(stream, &graph) {
                        Ok(()) => {
                            self.draft_graphs.store_graph(key, graph);
                            Ok(())
                        }
                        Err(_) => {
                            let _ = ctx.graph_destroy(graph);
                            self.draft_graphs.disable();
                            self.prefix_emit(ctx, stream, target_embed, rows_total, ring_offset)
                        }
                    },
                    (Ok(()), Err(_)) => {
                        let _ = stream.sync();
                        self.draft_graphs.disable();
                        self.prefix_emit(ctx, stream, target_embed, rows_total, ring_offset)
                    }
                    (Err(error), ended) => {
                        match ended {
                            Ok(graph) => {
                                let _ = ctx.graph_destroy(graph);
                            }
                            Err(_) => {
                                let _ = stream.sync();
                            }
                        }
                        self.draft_graphs.disable();
                        match self.prefix_emit(ctx, stream, target_embed, rows_total, ring_offset) {
                            Ok(()) => Ok(()),
                            Err(_) => Err(error),
                        }
                    }
                }
            }
        }
    }
}

impl DraftPass<'_> {
    fn convolution(
        &self,
        weights: &ConvWeights,
        input: &Buffer,
        out: &Buffer,
        side: u32,
    ) -> Result<(), ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let config = &draft.config;
        let dtype = draft.compute_dtype;
        let b = self.rows;
        let h = config.hidden_size as u64;

        let num_groups = config.num_conv_groups();
        let group_size = config.conv_group_size;
        let kernel = config.conv_kernel_size;
        let conv_width = 2 * kernel * num_groups;
        draft
            .dflash2_ops
            .dflash2_conv(
                self.ctx,
                self.stream,
                &Dflash2ConvArgs {
                    input: view(input, dtype, &[b, h])?,
                    delta: view(&ws.delta, dtype, &[b, conv_width as u64])?,
                    base_kernel: view(&weights.base_kernel, dtype, &[2, kernel as u64, h])?,
                    out: view(out, dtype, &[b, h])?,
                    hidden_size: to_u32(h, "hidden_size")?,
                    group_size: to_u32(group_size as u64, "group_size")?,
                    kernel_size: to_u32(kernel as u64, "kernel_size")?,
                    block_size: to_u32(b, "block_size")?,
                    side,
                },
            )
            .map_err(backend_error)
    }

    fn begin_sublayer(
        &self,
        input: &Buffer,
        norm: &Buffer,
        weights: &ConvWeights,
    ) -> Result<(), ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let config = &draft.config;

        let b = self.rows;
        let h = config.hidden_size as u64;

        let conv_width = 2 * config.conv_kernel_size * config.num_conv_groups();
        self.rms_norm(input, norm, &ws.norm, [b, h])?;
        self.gemm(
            &ws.norm,
            &weights.kernel_projection,
            &ws.delta,
            h,
            conv_width as u64,
        )?;
        self.convolution(weights, &ws.norm, &ws.conv_in, 0)
    }

    fn finish_sublayer(
        &self,
        weights: &ConvWeights,
        residual: &Buffer,
        out: &Buffer,
    ) -> Result<(), ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let config = &draft.config;
        let dtype = draft.compute_dtype;
        let b = self.rows;
        let h = config.hidden_size as u64;

        self.convolution(weights, &ws.linear_out, &ws.conv_finish, 1)?;
        self.ctx
            .add(
                self.stream,
                &AddArgs {
                    a: view(residual, dtype, &[b, h])?,
                    b: view(&ws.conv_finish, dtype, &[b, h])?,
                    out: view(out, dtype, &[b, h])?,
                },
            )
            .map_err(backend_error)
    }

    fn attention(&self, layer_index: usize, layer: &LayerWeights) -> Result<(), ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let config = &draft.config;
        let dtype = draft.compute_dtype;
        let b = self.rows;
        let h = config.hidden_size as u64;

        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let ring_size = draft.ring_size;
        let ring_offset = self.ring_offset;
        let q_dim = config.q_dim() as u64;
        let kv_dim = config.kv_dim() as u64;
        self.begin_sublayer(&ws.hidden_a, &layer.input_layernorm, &layer.attention_conv)?;
        self.gemm(&ws.conv_in, &layer.attention.q_proj, &ws.q_raw, h, q_dim)?;
        self.rms_norm(
            &ws.q_raw,
            &layer.attention.q_norm,
            &ws.q,
            [b * num_heads as u64, head_dim as u64],
        )?;
        self.gemm(&ws.conv_in, &layer.attention.k_proj, &ws.k_raw, h, kv_dim)?;
        self.rms_norm(
            &ws.k_raw,
            &layer.attention.k_norm,
            &ws.k,
            [b * num_kv_heads as u64, head_dim as u64],
        )?;
        self.gemm(&ws.conv_in, &layer.attention.v_proj, &ws.v, h, kv_dim)?;
        self.rotate(&ws.q, &ws.k)?;
        let ring = &draft.rings[layer_index];
        self.write_ring(ring, &ws.k, &ws.v)?;
        // The ABI takes an inclusive right boundary and a lookback. RoPE and
        // KV writes use real positions. Only the attention read sees the block end.
        let split = !config.is_causal;
        let count = if split { 1 } else { b };
        for row in 0..if split { b } else { 1 } {
            let offset = row * q_dim * draft.elem_size;
            let left = if split {
                config.sliding_window as u64 - 1 + (b - 1 - row)
            } else {
                config.sliding_window as u64 - 1
            };
            // upload_block_metadata fills positions[0..rows] as
            // anchor_position + row, so the causal block is contiguous and
            // increases by 1; the non-causal path passes a one-row view where
            // contiguity is trivial.
            draft
                .dflash2_ops
                .dflash2_attention_prevalidated(
                    self.ctx,
                    self.stream,
                    &Dflash2AttentionArgs {
                        q: view_at(
                            &ws.q,
                            dtype,
                            &[count, num_heads as u64, head_dim as u64],
                            offset,
                        )?,
                        k_cache: view_at(
                            &ring.k,
                            dtype,
                            &[ring_size as u64, num_kv_heads as u64, head_dim as u64],
                            ring_offset,
                        )?,
                        v_cache: view_at(
                            &ring.v,
                            dtype,
                            &[ring_size as u64, num_kv_heads as u64, head_dim as u64],
                            ring_offset,
                        )?,
                        out: view_at(
                            &ws.attn_out,
                            dtype,
                            &[count, num_heads as u64, head_dim as u64],
                            offset,
                        )?,
                        positions: if config.is_causal {
                            ws.positions_view(b)?
                        } else {
                            ws.last_position(b)?
                        },
                        softmax_scale: draft.softmax_scale,
                        window_left: to_u32(left, "window_left")?,
                        ring_size: to_u32(ring_size as u64, "ring_size")?,
                        num_q_heads: to_u32(num_heads as u64, "num_q_heads")?,
                        num_kv_heads: to_u32(num_kv_heads as u64, "num_kv_heads")?,
                        head_dim: to_u32(head_dim as u64, "head_dim")?,
                        block_size: to_u32(count, "block_size")?,
                    },
                )
                .map_err(backend_error)?;
        }
        self.gemm(
            &ws.attn_out,
            &layer.attention.o_proj,
            &ws.linear_out,
            q_dim,
            h,
        )?;
        self.finish_sublayer(&layer.attention_conv, &ws.hidden_a, &ws.hidden_b)
    }

    fn feed_forward(&self, layer: &LayerWeights) -> Result<(), ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let config = &draft.config;
        let dtype = draft.compute_dtype;
        let b = self.rows;
        let h = config.hidden_size as u64;

        self.begin_sublayer(
            &ws.hidden_b,
            &layer.post_attention_layernorm,
            &layer.mlp_conv,
        )?;
        self.gemm(
            &ws.conv_in,
            &layer.mlp.gate_up,
            &ws.gate_up,
            h,
            2 * config.intermediate_size as u64,
        )?;
        self.ctx
            .silu_and_mul(
                self.stream,
                &SiluAndMulArgs {
                    input: view(
                        &ws.gate_up,
                        dtype,
                        &[b, 2 * config.intermediate_size as u64],
                    )?,
                    out: view(&ws.mlp_hidden, dtype, &[b, config.intermediate_size as u64])?,
                },
            )
            .map_err(backend_error)?;
        self.gemm(
            &ws.mlp_hidden,
            &layer.mlp.down_proj,
            &ws.linear_out,
            config.intermediate_size as u64,
            h,
        )?;
        self.finish_sublayer(&layer.mlp_conv, &ws.hidden_b, &ws.hidden_a)
    }

    fn select(
        &self,
        target_lm_head: &PreparedWeight,
        anchor_token_id: u32,
        temperature: f32,
        uniform_values: Option<&[f32]>,
        slot: usize,
    ) -> Result<(), ModelError> {
        let draft = self.draft;
        let ws = &draft.workspace;
        let config = &draft.config;
        let dtype = draft.compute_dtype;
        let b = self.rows;
        let h = config.hidden_size as u64;

        let proposal_rows = usize::try_from(self.rows.saturating_sub(1))
            .map_err(|_| ModelError::Backend("dflash2 proposal rows exceed usize".to_string()))?;
        self.rms_norm(&ws.hidden_a, &draft.weights.norm, &ws.final_hidden, [b, h])?;
        if draft.head_subset.is_some() {
            return self.select_restricted(anchor_token_id, temperature, uniform_values, slot);
        }
        let proposal_rows_u64 = proposal_rows as u64;
        let row_bytes = h
            .checked_mul(draft.elem_size)
            .ok_or_else(|| ModelError::Backend("dflash2 hidden row size overflows".to_string()))?;
        let input_view = view_at(&ws.final_hidden, dtype, &[proposal_rows_u64, h], row_bytes)?;
        let vocab_u64 = config.vocab_size as u64;
        self.gemm_view(
            input_view,
            target_lm_head,
            &ws.logits,
            [proposal_rows_u64, vocab_u64],
            0.0,
        )?;
        self.ctx
            .topk(
                self.stream,
                &TopkArgs {
                    logits: view(&ws.logits, dtype, &[proposal_rows_u64, vocab_u64])?,
                    out_indices: ws
                        .candidate_ids_view(proposal_rows_u64, config.selector_top_k as u64)?,
                    out_values: Some(view(
                        &ws.topk_logits,
                        KESTREL_DTYPE_F32,
                        &[proposal_rows_u64, config.selector_top_k as u64],
                    )?),
                    rows: to_u32(proposal_rows_u64, "rows")?,
                    vocab: to_u32(vocab_u64, "vocab")?,
                    k: to_u32(config.selector_top_k as u64, "k")?,
                },
            )
            .map_err(backend_error)?;
        let selector_input = view_at(&ws.final_hidden, dtype, &[proposal_rows_u64, h], row_bytes)?;
        self.gemm_view(
            selector_input,
            &draft.weights.selector_hidden_projection,
            &ws.hidden_proj,
            [proposal_rows_u64, config.selector_rank as u64],
            0.0,
        )?;
        let uniforms_view = match uniform_values {
            Some(values) => Some(ws.uniforms_view(values.len() as u64)?),
            None => None,
        };
        let top_k_u64 = config.selector_top_k as u64;
        let selector_q = ws.selector_q_view(proposal_rows_u64, top_k_u64)?;
        let selector_vocab = config.vocab_size;
        let selector_anchor = anchor_token_id;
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
                    anchor_id: selector_anchor,
                    temperature,
                    rows: to_u32(proposal_rows_u64, "rows")?,
                    topk: to_u32(top_k_u64, "topk")?,
                    rank: to_u32(config.selector_rank as u64, "rank")?,
                    vocab: to_u32(selector_vocab as u64, "vocab")?,
                },
            )
            .map_err(backend_error)
    }

    fn read_proposal(&self) -> Result<DraftBlockProposal, ModelError> {
        let ws = &self.draft.workspace;
        let config = &self.draft.config;
        let proposal_rows = usize::try_from(self.rows.saturating_sub(1))
            .map_err(|_| ModelError::Backend("dflash2 proposal rows exceed usize".to_string()))?;
        let layout = ws.selector_layout;
        let host_len = usize::try_from(layout.total_bytes).map_err(|_| {
            ModelError::Backend("dflash2 selector output exceeds usize".to_string())
        })?;
        let mut bytes = vec![0_u8; host_len];
        self.ctx
            .copy_d2h(self.stream, &ws.selector_out, 0, &mut bytes)
            .map_err(backend_error)?;
        let q_elements = proposal_rows
            .checked_mul(config.selector_top_k)
            .ok_or_else(|| {
                ModelError::Backend("dflash2 selector q element count overflows usize".to_string())
            })?;
        let proposals =
            read_selector_u32(&bytes, layout.proposals_offset, proposal_rows, "proposals")?;
        let candidate_ids = read_selector_u32(
            &bytes,
            layout.candidate_ids_offset,
            q_elements,
            "candidate ids",
        )?;
        let q_probs = read_selector_f32(&bytes, layout.q_offset, q_elements, "q probs")?;
        Ok(DraftBlockProposal {
            proposals,
            candidate_ids,
            q_probs,
            top_k: config.selector_top_k,
        })
    }
}

fn selector_host_slice<'a>(
    bytes: &'a [u8],
    offset: u64,
    count: usize,
    what: &str,
) -> Result<&'a [[u8; 4]], ModelError> {
    let start = usize::try_from(offset).map_err(|_| {
        ModelError::Backend(format!("dflash2 selector {what} offset exceeds usize"))
    })?;
    let len = count
        .checked_mul(4)
        .ok_or_else(|| ModelError::Backend(format!("dflash2 selector {what} length overflows")))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| ModelError::Backend(format!("dflash2 selector {what} range overflows")))?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        ModelError::Backend(format!(
            "dflash2 selector {what} host range is out of bounds"
        ))
    })?;
    let (chunks, remainder) = slice.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(ModelError::Backend(format!(
            "dflash2 selector {what} is not 4-byte aligned"
        )));
    }
    Ok(chunks)
}

fn read_selector_u32(
    bytes: &[u8],
    offset: u64,
    count: usize,
    what: &str,
) -> Result<Vec<u32>, ModelError> {
    let chunks = selector_host_slice(bytes, offset, count, what)?;
    Ok(chunks
        .iter()
        .map(|&word| u32::from_ne_bytes(word))
        .collect())
}

fn read_selector_f32(
    bytes: &[u8],
    offset: u64,
    count: usize,
    what: &str,
) -> Result<Vec<f32>, ModelError> {
    let chunks = selector_host_slice(bytes, offset, count, what)?;
    Ok(chunks
        .iter()
        .map(|&word| f32::from_ne_bytes(word))
        .collect())
}

#[cfg(test)]
mod tests {
    #[test]
    fn anchor_and_mask_only_remap_for_a_staged_pair() {
        let indices = |vocab, shape| super::embedding_indices(vocab, 32, shape, 17, 63);
        assert_eq!(indices(64, Some(&[64, 32])).unwrap(), (17, 63));
        assert_eq!(indices(64, Some(&[2, 32])).unwrap(), (0, 1));
        assert!(indices(64, Some(&[2, 31])).is_err());
        assert!(indices(64, None).is_err());
        assert_eq!(
            super::embedding_indices(2, 32, Some(&[2, 32]), 1, 0).unwrap(),
            (1, 0)
        );
    }
}
