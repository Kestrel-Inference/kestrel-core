// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_weights::WeightReader;

use crate::device;
use crate::error::backend_error;
use crate::load::{Loader, ModelWeights};
use crate::validate::{compute_elem_size, validate_stage_batch, validate_stage_layout};
use crate::{DenseConfig, ModelError};

#[derive(Debug)]
pub struct ForwardInput<'a> {
    pub token_ids: &'a [u32],
    pub positions: &'a [u32],
    pub slot_mapping: &'a [i32],
    pub block_table: &'a [i32],
    pub max_blocks_per_seq: usize,
    pub seq_lens: &'a [u32],
    pub query_lens: Option<&'a [u32]>,
    pub logit_token_indices: &'a [u32],
}

#[derive(Debug)]
pub struct ForwardOutput {
    pub logits: Buffer,
    pub rows: usize,
    pub vocab_size: usize,
}

#[derive(Debug)]
pub struct StageBatch<'a> {
    pub positions: &'a [u32],
    pub slot_mapping: &'a [i32],
    pub block_table: &'a [i32],
    pub max_blocks_per_seq: usize,
    pub seq_lens: &'a [u32],
    pub query_lens: Option<&'a [u32]>,
    pub logit_token_indices: &'a [u32],
}

#[derive(Debug)]
pub enum StageForwardInput<'a> {
    Tokens {
        token_ids: &'a [u32],
        batch: StageBatch<'a>,
    },
    Hidden {
        hidden: &'a Buffer,
        batch: StageBatch<'a>,
    },
}

#[derive(Debug)]
pub enum StageForwardOutput {
    Hidden(Buffer),
    Logits(ForwardOutput),
}

pub struct StageSettings {
    pub compute_dtype: u32,
    pub max_context: usize,
    pub block_size: usize,
    pub num_kv_blocks: usize,
    pub start_layer: usize,
    pub end_layer: usize,
    pub has_embed: bool,
    pub has_head: bool,
}

pub enum WeightSource<'a> {
    Resident(&'a WeightReader),
    Streamed(std::sync::Arc<WeightReader>),
}

pub struct DenseModel {
    config: DenseConfig,
    compute_dtype: u32,
    elem_size: u64,
    max_context: usize,
    block_size: usize,
    num_kv_blocks: usize,
    start_layer: usize,
    end_layer: usize,
    has_embed: bool,
    has_head: bool,
    weights: ModelWeights,
}

impl DenseModel {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load(
        ctx: &Context,
        stream: &Stream,
        config: DenseConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
    ) -> Result<Self, ModelError> {
        let num_layers = config.num_hidden_layers;
        Self::load_stage(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            0,
            num_layers,
            true,
            true,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load_stage(
        ctx: &Context,
        stream: &Stream,
        config: DenseConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
        start_layer: usize,
        end_layer: usize,
        has_embed: bool,
        has_head: bool,
    ) -> Result<Self, ModelError> {
        Self::load_partition(
            ctx,
            stream,
            config,
            WeightSource::Resident(reader),
            StageSettings {
                compute_dtype,
                max_context,
                block_size,
                num_kv_blocks,
                start_layer,
                end_layer,
                has_embed,
                has_head,
            },
        )
    }

    pub fn load_partition(
        ctx: &Context,
        stream: &Stream,
        config: DenseConfig,
        source: WeightSource<'_>,
        settings: StageSettings,
    ) -> Result<Self, ModelError> {
        let StageSettings {
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            start_layer,
            end_layer,
            has_embed,
            has_head,
        } = settings;
        config.validate()?;
        validate_stage_layout(&config, start_layer, end_layer, has_embed, has_head)?;
        let elem_size = compute_elem_size(compute_dtype)?;
        if max_context == 0 {
            return Err(ModelError::Backend(
                "max_context must be positive, got 0".to_string(),
            ));
        }
        if block_size == 0 {
            return Err(ModelError::Backend(
                "block_size must be positive, got 0".to_string(),
            ));
        }
        if num_kv_blocks == 0 {
            return Err(ModelError::Backend(
                "num_kv_blocks must be positive, got 0".to_string(),
            ));
        }
        let reader = match &source {
            WeightSource::Resident(reader) => *reader,
            WeightSource::Streamed(reader) => reader.as_ref(),
        };
        let weights = Loader::new(ctx, stream, reader, compute_dtype, elem_size)
            .load_weights(&config, &settings, &source)?;
        Ok(Self {
            config,
            compute_dtype,
            elem_size,
            max_context,
            block_size,
            num_kv_blocks,
            start_layer,
            end_layer,
            has_embed,
            has_head,
            weights,
        })
    }

    pub fn config(&self) -> &DenseConfig {
        &self.config
    }

    pub fn compute_dtype(&self) -> u32 {
        self.compute_dtype
    }

    pub fn streams_layers(&self) -> bool {
        self.weights.streamed.is_some()
    }

    pub fn num_layers(&self) -> usize {
        self.weights.layers.len()
    }

    pub fn start_layer(&self) -> usize {
        self.start_layer
    }

    pub fn end_layer(&self) -> usize {
        self.end_layer
    }

    pub fn has_embed(&self) -> bool {
        self.has_embed
    }

    pub fn has_head(&self) -> bool {
        self.has_head
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn num_kv_blocks(&self) -> usize {
        self.num_kv_blocks
    }

    pub fn forward(
        &self,
        ctx: &Context,
        stream: &Stream,
        input: &ForwardInput<'_>,
    ) -> Result<ForwardOutput, ModelError> {
        if !self.has_embed
            || !self.has_head
            || self.start_layer != 0
            || self.end_layer != self.config.num_hidden_layers
        {
            return Err(ModelError::Unsupported(format!(
                "forward requires a full model stage; stage covers layers {}..{} (embed={}, head={})",
                self.start_layer, self.end_layer, self.has_embed, self.has_head
            )));
        }
        let batch = StageBatch {
            positions: input.positions,
            slot_mapping: input.slot_mapping,
            block_table: input.block_table,
            max_blocks_per_seq: input.max_blocks_per_seq,
            seq_lens: input.seq_lens,
            query_lens: input.query_lens,
            logit_token_indices: input.logit_token_indices,
        };
        let stage_input = StageForwardInput::Tokens {
            token_ids: input.token_ids,
            batch,
        };
        match self.forward_stage(ctx, stream, &stage_input)? {
            StageForwardOutput::Logits(output) => Ok(output),
            StageForwardOutput::Hidden(_) => Err(ModelError::Backend(
                "full model stage returned hidden activations".to_string(),
            )),
        }
    }

    pub fn forward_stage(
        &self,
        ctx: &Context,
        stream: &Stream,
        input: &StageForwardInput<'_>,
    ) -> Result<StageForwardOutput, ModelError> {
        let dtype = self.compute_dtype;
        let elem_size = self.elem_size;
        let config = &self.config;
        let hidden_dim = device::to_u64(config.hidden_size, "hidden_size")?;
        let intermediate = device::to_u64(config.intermediate_size, "intermediate_size")?;
        let vocab = device::to_u64(config.vocab_size, "vocab_size")?;
        let num_q_heads = device::to_u64(config.num_attention_heads, "num_attention_heads")?;
        let num_kv_heads = device::to_u64(config.num_key_value_heads, "num_key_value_heads")?;
        let head_dim = device::to_u64(config.head_dim, "head_dim")?;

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
        let rotary_dim = device::to_u32(head_dim, "rotary_dim")?;
        let q_width = device::checked_mul(num_q_heads, head_dim, "q projection width")?;
        let kv_width = device::checked_mul(num_kv_heads, head_dim, "kv projection width")?;
        let gate_up_width = device::checked_mul(intermediate, 2, "gate/up projection width")?;
        let token_count_u64 = device::to_u64(token_count, "token count")?;
        let logit_rows = device::to_u64(validated.logit_rows, "logit row count")?;
        let num_seqs = device::to_u64(validated.num_seqs, "num_seqs")?;
        let max_blocks_per_seq = device::to_u64(batch.max_blocks_per_seq, "max_blocks_per_seq")?;
        let block_size = device::to_u64(self.block_size, "block_size")?;
        let num_kv_blocks = device::to_u64(self.num_kv_blocks, "num_kv_blocks")?;
        let max_context = device::to_u64(self.max_context, "max_context")?;
        let softmax_scale = (1.0 / (config.head_dim as f64).sqrt()) as f32;

        let token_ids_buffer = match input {
            StageForwardInput::Tokens { token_ids, .. } => {
                Some(device::upload_u32s(ctx, stream, token_ids)?)
            }
            StageForwardInput::Hidden { .. } => None,
        };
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
        let head_workspace = if self.has_head {
            let final_norm_out =
                device::alloc_shape(ctx, &[token_count_u64, hidden_dim], elem_size)?;
            let logits_hidden = device::alloc_shape(ctx, &[logit_rows, hidden_dim], elem_size)?;
            let logits = device::alloc_shape(ctx, &[logit_rows, vocab], elem_size)?;
            Some((final_norm_out, logits_hidden, logits))
        } else {
            None
        };

        match (&token_ids_buffer, hidden_input) {
            (Some(token_ids), None) => {
                let embed = self.weights.embed_tokens.as_deref().ok_or_else(|| {
                    ModelError::Backend("stage has no embedding weight".to_string())
                })?;
                device::embedding_lookup(
                    ctx,
                    stream,
                    dtype,
                    &device::EmbeddingOp {
                        weight: embed,
                        token_ids,
                        out: &residual,
                        rows: token_count_u64,
                        hidden: hidden_dim,
                    },
                )?;
            }
            (None, Some(hidden)) => {
                let bytes = device::shape_bytes(&[token_count_u64, hidden_dim], elem_size)?;
                ctx.copy_d2d(stream, &residual, 0, hidden, 0, bytes)
                    .map_err(backend_error)?;
            }
            _ => {
                return Err(ModelError::Backend(
                    "stage input was neither token ids nor hidden activations".to_string(),
                ));
            }
        }

        for state in &self.weights.layers {
            state.run(ctx, stream, self.weights.streamed.as_ref(), |layer| {
                device::rms_norm(
                    ctx,
                    stream,
                    dtype,
                    &device::RmsNormOp {
                        input: &residual,
                        weight: &layer.input_norm,
                        out: &norm_out,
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
                        input: &norm_out,
                        weight: &layer.q_proj,
                        bias: layer.q_bias.as_ref(),
                        out: &q_buf,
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
                        input: &norm_out,
                        weight: &layer.k_proj,
                        bias: layer.k_bias.as_ref(),
                        out: &k_buf,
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
                        input: &norm_out,
                        weight: &layer.v_proj,
                        bias: layer.v_bias.as_ref(),
                        out: &v_buf,
                        rows: token_count_u64,
                        input_width: hidden_dim,
                        output_width: kv_width,
                    },
                )?;
                if let Some(qk_norm) = &layer.qk_norm {
                    let q_rows =
                        device::checked_mul(token_count_u64, num_q_heads, "q norm row count")?;
                    device::rms_norm(
                        ctx,
                        stream,
                        dtype,
                        &device::RmsNormOp {
                            input: &q_buf,
                            weight: &qk_norm.q,
                            out: &q_buf,
                            rows: q_rows,
                            hidden: head_dim,
                            eps: config.rms_norm_eps,
                        },
                    )?;
                    let k_rows =
                        device::checked_mul(token_count_u64, num_kv_heads, "k norm row count")?;
                    device::rms_norm(
                        ctx,
                        stream,
                        dtype,
                        &device::RmsNormOp {
                            input: &k_buf,
                            weight: &qk_norm.k,
                            out: &k_buf,
                            rows: k_rows,
                            hidden: head_dim,
                            eps: config.rms_norm_eps,
                        },
                    )?;
                }
                device::rope(
                    ctx,
                    stream,
                    dtype,
                    &device::RopeOp {
                        q: &q_buf,
                        k: &k_buf,
                        positions: &positions,
                        cos_sin_cache: &self.weights.cos_sin_cache,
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
                        k: &k_buf,
                        v: &v_buf,
                        slot_mapping: &slot_mapping,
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
                        q: &q_buf,
                        k_cache: &state.k_cache,
                        v_cache: &state.v_cache,
                        out: &attn_out,
                        block_table: &block_table,
                        seq_lens: &seq_lens,
                        query_lens: query_lens.as_ref(),
                        num_tokens: token_count_u64,
                        num_seqs,
                        max_blocks_per_seq,
                        num_kv_blocks,
                        block_size,
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        softmax_scale,
                    },
                )?;
                device::gemm(
                    ctx,
                    stream,
                    dtype,
                    &device::LinearOp {
                        input: &attn_out,
                        weight: &layer.o_proj,
                        bias: layer.o_bias.as_ref(),
                        out: &attn_proj,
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
                        a: &residual,
                        b: &attn_proj,
                        out: &residual_plus_attn,
                        rows: token_count_u64,
                        cols: hidden_dim,
                    },
                )?;
                device::rms_norm(
                    ctx,
                    stream,
                    dtype,
                    &device::RmsNormOp {
                        input: &residual_plus_attn,
                        weight: &layer.post_attention_norm,
                        out: &norm_out,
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
                        input: &norm_out,
                        weight: &layer.gate_up_proj,
                        bias: layer.gate_up_bias.as_ref(),
                        out: &gate_up_buf,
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
                        input: &gate_up_buf,
                        out: &mlp_mid,
                        rows: token_count_u64,
                        width: intermediate,
                    },
                )?;
                device::gemm(
                    ctx,
                    stream,
                    dtype,
                    &device::LinearOp {
                        input: &mlp_mid,
                        weight: &layer.down_proj,
                        bias: layer.down_bias.as_ref(),
                        out: &mlp_out,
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
                        a: &residual_plus_attn,
                        b: &mlp_out,
                        out: &residual,
                        rows: token_count_u64,
                        cols: hidden_dim,
                    },
                )
            })?;
        }

        let Some((final_norm_out, logits_hidden, logits)) = head_workspace else {
            return Ok(StageForwardOutput::Hidden(residual));
        };
        let final_norm = self
            .weights
            .final_norm
            .as_ref()
            .ok_or_else(|| ModelError::Backend("stage has no final norm weight".to_string()))?;
        device::rms_norm(
            ctx,
            stream,
            dtype,
            &device::RmsNormOp {
                input: &residual,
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
                bias: self.weights.lm_head_bias.as_ref(),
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
