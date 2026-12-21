// SPDX-License-Identifier: Apache-2.0

//! A dense pipeline stage keeps uploaded metadata and temporary tensors alive
//! through all layer calls, including when a layer is streamed on demand.
use super::{DenseModel, ForwardOutput, StageBatch, StageForwardInput, StageForwardOutput};
use crate::ModelError;
use crate::device;
use crate::error::backend_error;
use crate::load::{LayerState, LayerWeights};
use crate::validate::{ValidatedStageBatch, validate_stage_batch};
use kestrel_backend::{Buffer, Context, Stream};

struct StageLayout {
    hidden_dim: u64,
    intermediate: u64,
    vocab: u64,
    num_q_heads: u64,
    num_kv_heads: u64,
    head_dim: u64,
    rotary_dim: u32,
    q_width: u64,
    kv_width: u64,
    gate_up_width: u64,
    token_count_u64: u64,
    logit_rows: u64,
    num_seqs: u64,
    max_blocks_per_seq: u64,
    block_size: u64,
    num_kv_blocks: u64,
    max_context: u64,
}

impl StageLayout {
    fn new(
        model: &DenseModel,
        batch: &StageBatch<'_>,
        token_count: usize,
        validated: &ValidatedStageBatch,
    ) -> Result<Self, ModelError> {
        let config = &model.config;
        let hidden_dim = device::to_u64(config.hidden_size, "hidden_size")?;
        let intermediate = device::to_u64(config.intermediate_size, "intermediate_size")?;
        let vocab = device::to_u64(config.vocab_size, "vocab_size")?;
        let num_q_heads = device::to_u64(config.num_attention_heads, "num_attention_heads")?;
        let num_kv_heads = device::to_u64(config.num_key_value_heads, "num_key_value_heads")?;
        let head_dim = device::to_u64(config.head_dim, "head_dim")?;
        let rotary_dim = device::to_u32(head_dim, "rotary_dim")?;
        let q_width = device::checked_mul(num_q_heads, head_dim, "q projection width")?;
        let kv_width = device::checked_mul(num_kv_heads, head_dim, "kv projection width")?;
        let gate_up_width = device::checked_mul(intermediate, 2, "gate/up projection width")?;
        let token_count_u64 = device::to_u64(token_count, "token count")?;
        let logit_rows = device::to_u64(validated.logit_rows, "logit row count")?;
        let num_seqs = device::to_u64(validated.num_seqs, "num_seqs")?;
        let max_blocks_per_seq = device::to_u64(batch.max_blocks_per_seq, "max_blocks_per_seq")?;
        let block_size = device::to_u64(model.block_size, "block_size")?;
        let num_kv_blocks = device::to_u64(model.num_kv_blocks, "num_kv_blocks")?;
        let max_context = device::to_u64(model.max_context, "max_context")?;
        Ok(Self {
            hidden_dim,
            intermediate,
            vocab,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            q_width,
            kv_width,
            gate_up_width,
            token_count_u64,
            logit_rows,
            num_seqs,
            max_blocks_per_seq,
            block_size,
            num_kv_blocks,
            max_context,
        })
    }
}

struct StageBuffers {
    positions: Buffer,
    slot_mapping: Buffer,
    block_table: Buffer,
    seq_lens: Buffer,
    query_lens: Option<Buffer>,
    residual: Buffer,
    residual_plus_attn: Buffer,
    norm_out: Buffer,
    q_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    attn_out: Buffer,
    attn_proj: Buffer,
    gate_up_buf: Buffer,
    mlp_mid: Buffer,
    mlp_out: Buffer,
    head_workspace: Option<(Buffer, Buffer, Buffer)>,
}

impl StageBuffers {
    fn allocate(
        ctx: &Context,
        stream: &Stream,
        model: &DenseModel,
        batch: &StageBatch<'_>,
        layout: &StageLayout,
    ) -> Result<Self, ModelError> {
        let elem_size = model.elem_size;
        let StageLayout {
            hidden_dim,
            intermediate,
            vocab,
            q_width,
            kv_width,
            gate_up_width,
            token_count_u64,
            logit_rows,
            ..
        } = *layout;
        let positions = device::upload_u32s(ctx, stream, batch.positions)?;
        let slot_mapping = device::upload_i32s(ctx, stream, batch.slot_mapping)?;
        let block_table = device::upload_i32s(ctx, stream, batch.block_table)?;
        let seq_lens = device::upload_u32s(ctx, stream, batch.seq_lens)?;
        let query_lens = match batch.query_lens {
            Some(lens) => Some(device::upload_u32s(ctx, stream, lens)?),
            None => None,
        };

        let residual = device::alloc_shape(ctx, &[token_count_u64, hidden_dim], elem_size)?;
        let residual_plus_attn =
            device::alloc_shape(ctx, &[token_count_u64, hidden_dim], elem_size)?;
        let norm_out = device::alloc_shape(ctx, &[token_count_u64, hidden_dim], elem_size)?;
        let q_buf = device::alloc_shape(ctx, &[token_count_u64, q_width], elem_size)?;
        let k_buf = device::alloc_shape(ctx, &[token_count_u64, kv_width], elem_size)?;
        let v_buf = device::alloc_shape(ctx, &[token_count_u64, kv_width], elem_size)?;
        let attn_out = device::alloc_shape(ctx, &[token_count_u64, q_width], elem_size)?;
        let attn_proj = device::alloc_shape(ctx, &[token_count_u64, hidden_dim], elem_size)?;
        let gate_up_buf = device::alloc_shape(ctx, &[token_count_u64, gate_up_width], elem_size)?;
        let mlp_mid = device::alloc_shape(ctx, &[token_count_u64, intermediate], elem_size)?;
        let mlp_out = device::alloc_shape(ctx, &[token_count_u64, hidden_dim], elem_size)?;
        let head_workspace = if model.has_head {
            let final_norm_out =
                device::alloc_shape(ctx, &[token_count_u64, hidden_dim], elem_size)?;
            let logits_hidden = device::alloc_shape(ctx, &[logit_rows, hidden_dim], elem_size)?;
            let logits = device::alloc_shape(ctx, &[logit_rows, vocab], elem_size)?;
            Some((final_norm_out, logits_hidden, logits))
        } else {
            None
        };

        Ok(Self {
            positions,
            slot_mapping,
            block_table,
            seq_lens,
            query_lens,
            residual,
            residual_plus_attn,
            norm_out,
            q_buf,
            k_buf,
            v_buf,
            attn_out,
            attn_proj,
            gate_up_buf,
            mlp_mid,
            mlp_out,
            head_workspace,
        })
    }
}

struct StagePass<'a> {
    ctx: &'a Context,
    stream: &'a Stream,
    model: &'a DenseModel,
    layout: StageLayout,
    buffers: StageBuffers,
}

impl StagePass<'_> {
    fn initialize(
        &self,
        token_ids_buffer: &Option<Buffer>,
        hidden_input: Option<&Buffer>,
    ) -> Result<(), ModelError> {
        let ctx = self.ctx;
        let stream = self.stream;
        let dtype = self.model.compute_dtype;
        let elem_size = self.model.elem_size;
        let StageLayout {
            hidden_dim,
            token_count_u64,
            ..
        } = self.layout;
        match (token_ids_buffer.as_ref(), hidden_input) {
            (Some(token_ids), None) => {
                let embed = self.model.weights.embed_tokens.as_deref().ok_or_else(|| {
                    ModelError::Backend("stage has no embedding weight".to_string())
                })?;
                device::embedding_lookup(
                    ctx,
                    stream,
                    dtype,
                    &device::EmbeddingOp {
                        weight: embed,
                        token_ids,
                        out: &self.buffers.residual,
                        rows: token_count_u64,
                        hidden: hidden_dim,
                    },
                )?;
            }
            (None, Some(hidden)) => {
                let bytes = device::shape_bytes(&[token_count_u64, hidden_dim], elem_size)?;
                ctx.copy_d2d(stream, &self.buffers.residual, 0, hidden, 0, bytes)
                    .map_err(backend_error)?;
            }
            _ => {
                return Err(ModelError::Backend(
                    "stage input was neither token ids nor hidden activations".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn project_qkv(&self, layer: &LayerWeights) -> Result<(), ModelError> {
        let ctx = self.ctx;
        let stream = self.stream;
        let dtype = self.model.compute_dtype;
        let config = &self.model.config;
        let StageLayout {
            hidden_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            q_width,
            kv_width,
            token_count_u64,
            ..
        } = self.layout;
        device::rms_norm(
            ctx,
            stream,
            dtype,
            &device::RmsNormOp {
                input: &self.buffers.residual,
                weight: &layer.input_norm,
                out: &self.buffers.norm_out,
                rows: token_count_u64,
                hidden: hidden_dim,
                eps: config.rms_norm_eps,
            },
        )?;
        device::gemm(
            ctx,
            stream,
            dtype,
            &device::LinearOp {
                input: &self.buffers.norm_out,
                weight: &layer.q_proj,
                bias: layer.q_bias.as_ref(),
                out: &self.buffers.q_buf,
                rows: token_count_u64,
                input_width: hidden_dim,
                output_width: q_width,
            },
        )?;
        device::gemm(
            ctx,
            stream,
            dtype,
            &device::LinearOp {
                input: &self.buffers.norm_out,
                weight: &layer.k_proj,
                bias: layer.k_bias.as_ref(),
                out: &self.buffers.k_buf,
                rows: token_count_u64,
                input_width: hidden_dim,
                output_width: kv_width,
            },
        )?;
        device::gemm(
            ctx,
            stream,
            dtype,
            &device::LinearOp {
                input: &self.buffers.norm_out,
                weight: &layer.v_proj,
                bias: layer.v_bias.as_ref(),
                out: &self.buffers.v_buf,
                rows: token_count_u64,
                input_width: hidden_dim,
                output_width: kv_width,
            },
        )?;
        if let Some(qk_norm) = &layer.qk_norm {
            let q_rows = device::checked_mul(token_count_u64, num_q_heads, "q norm row count")?;
            device::rms_norm(
                ctx,
                stream,
                dtype,
                &device::RmsNormOp {
                    input: &self.buffers.q_buf,
                    weight: &qk_norm.q,
                    out: &self.buffers.q_buf,
                    rows: q_rows,
                    hidden: head_dim,
                    eps: config.rms_norm_eps,
                },
            )?;
            let k_rows = device::checked_mul(token_count_u64, num_kv_heads, "k norm row count")?;
            device::rms_norm(
                ctx,
                stream,
                dtype,
                &device::RmsNormOp {
                    input: &self.buffers.k_buf,
                    weight: &qk_norm.k,
                    out: &self.buffers.k_buf,
                    rows: k_rows,
                    hidden: head_dim,
                    eps: config.rms_norm_eps,
                },
            )?;
        }
        Ok(())
    }

    fn attention(&self, state: &LayerState, layer: &LayerWeights) -> Result<(), ModelError> {
        let ctx = self.ctx;
        let stream = self.stream;
        let dtype = self.model.compute_dtype;
        let StageLayout {
            hidden_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            q_width,
            token_count_u64,
            num_seqs,
            max_blocks_per_seq,
            block_size,
            num_kv_blocks,
            max_context,
            ..
        } = self.layout;
        device::rope(
            ctx,
            stream,
            dtype,
            &device::RopeOp {
                q: &self.buffers.q_buf,
                k: &self.buffers.k_buf,
                positions: &self.buffers.positions,
                cos_sin_cache: &self.model.weights.cos_sin_cache,
                num_tokens: token_count_u64,
                num_q_heads,
                num_kv_heads,
                head_dim,
                max_context,
                rotary_dim,
            },
        )?;
        device::kv_cache_write(
            ctx,
            stream,
            dtype,
            &device::KvWriteOp {
                k_cache: &state.k_cache,
                v_cache: &state.v_cache,
                k: &self.buffers.k_buf,
                v: &self.buffers.v_buf,
                slot_mapping: &self.buffers.slot_mapping,
                num_tokens: token_count_u64,
                num_kv_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            },
        )?;
        device::paged_attention(
            ctx,
            stream,
            dtype,
            &device::AttentionOp {
                q: &self.buffers.q_buf,
                k_cache: &state.k_cache,
                v_cache: &state.v_cache,
                out: &self.buffers.attn_out,
                block_table: &self.buffers.block_table,
                seq_lens: &self.buffers.seq_lens,
                query_lens: self.buffers.query_lens.as_ref(),
                num_tokens: token_count_u64,
                num_seqs,
                max_blocks_per_seq,
                num_kv_blocks,
                block_size,
                num_q_heads,
                num_kv_heads,
                head_dim,
                softmax_scale: self.model.softmax_scale,
            },
        )?;
        device::gemm(
            ctx,
            stream,
            dtype,
            &device::LinearOp {
                input: &self.buffers.attn_out,
                weight: &layer.o_proj,
                bias: layer.o_bias.as_ref(),
                out: &self.buffers.attn_proj,
                rows: token_count_u64,
                input_width: q_width,
                output_width: hidden_dim,
            },
        )?;
        device::add(
            ctx,
            stream,
            dtype,
            &device::AddOp {
                a: &self.buffers.residual,
                b: &self.buffers.attn_proj,
                out: &self.buffers.residual_plus_attn,
                rows: token_count_u64,
                cols: hidden_dim,
            },
        )?;
        Ok(())
    }

    fn feed_forward(&self, layer: &LayerWeights) -> Result<(), ModelError> {
        let ctx = self.ctx;
        let stream = self.stream;
        let dtype = self.model.compute_dtype;
        let config = &self.model.config;
        let StageLayout {
            hidden_dim,
            intermediate,
            gate_up_width,
            token_count_u64,
            ..
        } = self.layout;
        device::rms_norm(
            ctx,
            stream,
            dtype,
            &device::RmsNormOp {
                input: &self.buffers.residual_plus_attn,
                weight: &layer.post_attention_norm,
                out: &self.buffers.norm_out,
                rows: token_count_u64,
                hidden: hidden_dim,
                eps: config.rms_norm_eps,
            },
        )?;
        device::gemm(
            ctx,
            stream,
            dtype,
            &device::LinearOp {
                input: &self.buffers.norm_out,
                weight: &layer.gate_up_proj,
                bias: layer.gate_up_bias.as_ref(),
                out: &self.buffers.gate_up_buf,
                rows: token_count_u64,
                input_width: hidden_dim,
                output_width: gate_up_width,
            },
        )?;
        device::silu_and_mul(
            ctx,
            stream,
            dtype,
            &device::SiluMulOp {
                input: &self.buffers.gate_up_buf,
                out: &self.buffers.mlp_mid,
                rows: token_count_u64,
                width: intermediate,
            },
        )?;
        device::gemm(
            ctx,
            stream,
            dtype,
            &device::LinearOp {
                input: &self.buffers.mlp_mid,
                weight: &layer.down_proj,
                bias: layer.down_bias.as_ref(),
                out: &self.buffers.mlp_out,
                rows: token_count_u64,
                input_width: intermediate,
                output_width: hidden_dim,
            },
        )?;
        device::add(
            ctx,
            stream,
            dtype,
            &device::AddOp {
                a: &self.buffers.residual_plus_attn,
                b: &self.buffers.mlp_out,
                out: &self.buffers.residual,
                rows: token_count_u64,
                cols: hidden_dim,
            },
        )
    }

    fn finish(
        self,
        batch: &StageBatch<'_>,
        validated: &ValidatedStageBatch,
    ) -> Result<StageForwardOutput, ModelError> {
        let ctx = self.ctx;
        let stream = self.stream;
        let dtype = self.model.compute_dtype;
        let elem_size = self.model.elem_size;
        let config = &self.model.config;
        let StageLayout {
            hidden_dim,
            vocab,
            token_count_u64,
            logit_rows,
            ..
        } = self.layout;
        let Some((final_norm_out, logits_hidden, logits)) = self.buffers.head_workspace else {
            return Ok(StageForwardOutput::Hidden(self.buffers.residual));
        };
        let final_norm = self
            .model
            .weights
            .final_norm
            .as_ref()
            .ok_or_else(|| ModelError::Backend("stage has no final norm weight".to_string()))?;
        device::rms_norm(
            ctx,
            stream,
            dtype,
            &device::RmsNormOp {
                input: &self.buffers.residual,
                weight: final_norm,
                out: &final_norm_out,
                rows: token_count_u64,
                hidden: hidden_dim,
                eps: config.rms_norm_eps,
            },
        )?;

        let row_bytes = device::checked_mul(hidden_dim, elem_size, "hidden row bytes")?;
        for (output_row, &source_row) in batch.logit_token_indices.iter().enumerate() {
            let output_row = device::to_u64(output_row, "logit row index")?;
            let source_row = u64::from(source_row);
            let dst_offset =
                device::checked_mul(output_row, row_bytes, "logits_hidden destination offset")?;
            let src_offset =
                device::checked_mul(source_row, row_bytes, "logits_hidden source offset")?;
            ctx.copy_d2d(
                stream,
                &logits_hidden,
                dst_offset,
                &final_norm_out,
                src_offset,
                row_bytes,
            )
            .map_err(backend_error)?;
        }

        let lm_head = self
            .model
            .weights
            .lm_head
            .as_deref()
            .ok_or_else(|| ModelError::Backend("stage has no lm_head weight".to_string()))?;
        device::gemm(
            ctx,
            stream,
            dtype,
            &device::LinearOp {
                input: &logits_hidden,
                weight: lm_head,
                bias: self.model.weights.lm_head_bias.as_ref(),
                out: &logits,
                rows: logit_rows,
                input_width: hidden_dim,
                output_width: vocab,
            },
        )?;
        Ok(StageForwardOutput::Logits(ForwardOutput {
            logits,
            rows: validated.logit_rows,
            vocab_size: config.vocab_size,
        }))
    }
}

impl DenseModel {
    pub fn forward_stage(
        &self,
        ctx: &Context,
        stream: &Stream,
        input: &StageForwardInput<'_>,
    ) -> Result<StageForwardOutput, ModelError> {
        let elem_size = self.elem_size;
        let config = &self.config;
        let hidden_dim = device::to_u64(config.hidden_size, "hidden_size")?;
        let (batch, token_count, hidden_input) = match input {
            StageForwardInput::Tokens { token_ids, batch } => {
                if token_ids.is_empty() {
                    return Err(ModelError::InvalidInput(
                        "token_ids must not be empty".to_string(),
                    ));
                }
                if !self.has_embed {
                    return Err(ModelError::InvalidInput(
                        "stage without embedding requires hidden input".to_string(),
                    ));
                }
                (batch, token_ids.len(), None)
            }
            StageForwardInput::Hidden { hidden, batch } => {
                let token_count = batch.positions.len();
                if token_count == 0 {
                    return Err(ModelError::InvalidInput(
                        "hidden input must not be empty".to_string(),
                    ));
                }
                if self.has_embed {
                    return Err(ModelError::InvalidInput(
                        "stage with embedding requires token input".to_string(),
                    ));
                }
                let token_count_u64 = device::to_u64(token_count, "token count")?;
                let expected_bytes =
                    device::shape_bytes(&[token_count_u64, hidden_dim], elem_size)?;
                if hidden.len() != expected_bytes {
                    return Err(ModelError::InvalidInput(format!(
                        "hidden buffer has {} bytes, expected {expected_bytes} for {token_count} x {} tokens",
                        hidden.len(),
                        config.hidden_size
                    )));
                }
                (batch, token_count, Some(*hidden))
            }
        };
        let validated =
            validate_stage_batch(token_count, self.max_context, self.block_size, batch)?;

        let layout = StageLayout::new(self, batch, token_count, &validated)?;
        let token_ids_buffer = match input {
            StageForwardInput::Tokens { token_ids, .. } => {
                Some(device::upload_u32s(ctx, stream, token_ids)?)
            }
            StageForwardInput::Hidden { .. } => None,
        };

        let buffers = StageBuffers::allocate(ctx, stream, self, batch, &layout)?;
        let pass = StagePass {
            model: self,
            ctx,
            stream,
            layout,
            buffers,
        };
        pass.initialize(&token_ids_buffer, hidden_input)?;
        for state in &self.weights.layers {
            state.run(ctx, stream, self.weights.streamed.as_ref(), |layer| {
                pass.project_qkv(layer)?;
                pass.attention(state, layer)?;
                pass.feed_forward(layer)
            })?;
        }

        pass.finish(batch, &validated)
    }
}
