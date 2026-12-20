// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream, WeightView};
use kestrel_weights::WeightReader;

use crate::device;
use crate::error::{backend_error, weight_error};
use crate::{DenseConfig, ModelError};

const EMBED_TOKENS: &str = "model.embed_tokens.weight";
const FINAL_NORM: &str = "model.norm.weight";
const LM_HEAD_WEIGHT: &str = "lm_head.weight";
const LM_HEAD_BIAS: &str = "lm_head.bias";

pub(crate) struct ModelWeights {
    pub(crate) cos_sin_cache: Buffer,
    pub(crate) embed_tokens: Option<Arc<PreparedWeight>>,
    pub(crate) lm_head: Option<Arc<PreparedWeight>>,
    pub(crate) final_norm: Option<Buffer>,
    pub(crate) lm_head_bias: Option<Buffer>,
    pub(crate) layers: Vec<LayerState>,
    pub(crate) streamed: Option<StreamedLayers>,
}

pub(crate) struct QkNormWeights {
    pub(crate) q: Buffer,
    pub(crate) k: Buffer,
}

pub(crate) struct LayerWeights {
    pub(crate) input_norm: Buffer,
    pub(crate) post_attention_norm: Buffer,
    pub(crate) q_proj: PreparedWeight,
    pub(crate) k_proj: PreparedWeight,
    pub(crate) v_proj: PreparedWeight,
    pub(crate) o_proj: PreparedWeight,
    pub(crate) qk_norm: Option<QkNormWeights>,
    pub(crate) q_bias: Option<Buffer>,
    pub(crate) k_bias: Option<Buffer>,
    pub(crate) v_bias: Option<Buffer>,
    pub(crate) o_bias: Option<Buffer>,
    pub(crate) gate_up_proj: PreparedWeight,
    pub(crate) gate_up_bias: Option<Buffer>,
    pub(crate) down_proj: PreparedWeight,
    pub(crate) down_bias: Option<Buffer>,
}

pub(crate) struct StreamedLayers {
    reader: Arc<WeightReader>,
    compute_dtype: u32,
    elem_size: u64,
    shape: ModelShape,
}

pub(crate) struct LayerState {
    index: usize,
    resident: Option<LayerWeights>,
    pub(crate) k_cache: Buffer,
    pub(crate) v_cache: Buffer,
}

impl LayerState {
    pub(crate) fn run(
        &self,
        ctx: &Context,
        stream: &Stream,
        source: Option<&StreamedLayers>,
        apply: impl FnOnce(&LayerWeights) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        if let Some(weights) = &self.resident {
            return apply(weights);
        }
        let source =
            source.ok_or_else(|| ModelError::Backend("missing streamed layer source".into()))?;
        let loader = Loader::new(
            ctx,
            stream,
            &source.reader,
            source.compute_dtype,
            source.elem_size,
        );
        let weights = loader.load_layer(&source.shape, self.index)?;
        let result = apply(&weights);
        let finished = stream.sync().map_err(backend_error);
        result.and(finished)
    }
}

struct ModelShape {
    vocab: u64,
    hidden: u64,
    intermediate: u64,
    head_dim: u64,
    q_width: u64,
    kv_width: u64,
    kv_cache_bytes: u64,
}

impl ModelShape {
    fn new(
        config: &DenseConfig,
        elem_size: u64,
        block_size: usize,
        num_kv_blocks: usize,
    ) -> Result<Self, ModelError> {
        let vocab = device::to_u64(config.vocab_size, "vocab_size")?;
        let hidden = device::to_u64(config.hidden_size, "hidden_size")?;
        let intermediate = device::to_u64(config.intermediate_size, "intermediate_size")?;
        let num_heads = device::to_u64(config.num_attention_heads, "num_attention_heads")?;
        let num_kv_heads = device::to_u64(config.num_key_value_heads, "num_key_value_heads")?;
        let head_dim = device::to_u64(config.head_dim, "head_dim")?;
        let q_width = device::checked_mul(num_heads, head_dim, "q projection width")?;
        let kv_width = device::checked_mul(num_kv_heads, head_dim, "kv projection width")?;
        let block_size = device::to_u64(block_size, "block_size")?;
        let num_kv_blocks = device::to_u64(num_kv_blocks, "num_kv_blocks")?;
        let kv_cache_bytes =
            device::shape_bytes(&[num_kv_blocks, block_size, kv_width], elem_size)?;
        Ok(Self {
            vocab,
            hidden,
            intermediate,
            head_dim,
            q_width,
            kv_width,
            kv_cache_bytes,
        })
    }
}

pub(crate) struct Loader<'a> {
    ctx: &'a Context,
    stream: &'a Stream,
    reader: &'a WeightReader,
    compute_dtype: u32,
    elem_size: u64,
}

impl<'a> Loader<'a> {
    pub(crate) fn new(
        ctx: &'a Context,
        stream: &'a Stream,
        reader: &'a WeightReader,
        compute_dtype: u32,
        elem_size: u64,
    ) -> Self {
        Self {
            ctx,
            stream,
            reader,
            compute_dtype,
            elem_size,
        }
    }

    pub(crate) fn load_weights(
        &self,
        config: &DenseConfig,
        settings: &crate::StageSettings,
        source: &crate::WeightSource<'_>,
    ) -> Result<ModelWeights, ModelError> {
        let crate::StageSettings {
            max_context,
            block_size,
            num_kv_blocks,
            start_layer,
            end_layer,
            has_embed,
            has_head,
            ..
        } = *settings;
        let shape = ModelShape::new(config, self.elem_size, block_size, num_kv_blocks)?;
        let cos_sin_cache = self.rotary_cache(config, max_context)?;
        let embed_shape = [shape.vocab, shape.hidden];
        let embed_tokens = if has_embed {
            Some(Arc::new(self.load_prepared(EMBED_TOKENS, &embed_shape)?))
        } else {
            None
        };
        let lm_head = if has_head {
            if config.tie_word_embeddings {
                match &embed_tokens {
                    Some(embed) => Some(Arc::clone(embed)),
                    None => Some(Arc::new(self.load_prepared(EMBED_TOKENS, &embed_shape)?)),
                }
            } else {
                Some(Arc::new(self.load_prepared(LM_HEAD_WEIGHT, &embed_shape)?))
            }
        } else {
            None
        };
        let lm_head_bias = if has_head {
            self.load_optional_buffer(LM_HEAD_BIAS, &[shape.vocab])?
        } else {
            None
        };
        let final_norm = if has_head {
            Some(self.load_buffer(FINAL_NORM, &[shape.hidden])?)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(end_layer - start_layer);
        for layer_index in start_layer..end_layer {
            let resident = match source {
                crate::WeightSource::Resident(_) => Some(self.load_layer(&shape, layer_index)?),
                crate::WeightSource::Streamed(_) => None,
            };
            layers.push(LayerState {
                resident,
                index: layer_index,
                k_cache: self
                    .ctx
                    .alloc_buffer(shape.kv_cache_bytes)
                    .map_err(backend_error)?,
                v_cache: self
                    .ctx
                    .alloc_buffer(shape.kv_cache_bytes)
                    .map_err(backend_error)?,
            });
        }
        self.stream.sync().map_err(backend_error)?;
        Ok(ModelWeights {
            cos_sin_cache,
            embed_tokens,
            lm_head,
            final_norm,
            lm_head_bias,
            layers,
            streamed: match source {
                crate::WeightSource::Resident(_) => None,
                crate::WeightSource::Streamed(reader) => Some(StreamedLayers {
                    reader: Arc::clone(reader),
                    shape,
                    compute_dtype: self.compute_dtype,
                    elem_size: self.elem_size,
                }),
            },
        })
    }

    fn load_layer(
        &self,
        shape: &ModelShape,
        layer_index: usize,
    ) -> Result<LayerWeights, ModelError> {
        let prefix = format!("model.layers.{layer_index}");
        let input_norm =
            self.load_buffer(&format!("{prefix}.input_layernorm.weight"), &[shape.hidden])?;
        let post_attention_norm = self.load_buffer(
            &format!("{prefix}.post_attention_layernorm.weight"),
            &[shape.hidden],
        )?;
        let q_proj = self.load_prepared(
            &format!("{prefix}.self_attn.q_proj.weight"),
            &[shape.q_width, shape.hidden],
        )?;
        let k_proj = self.load_prepared(
            &format!("{prefix}.self_attn.k_proj.weight"),
            &[shape.kv_width, shape.hidden],
        )?;
        let v_proj = self.load_prepared(
            &format!("{prefix}.self_attn.v_proj.weight"),
            &[shape.kv_width, shape.hidden],
        )?;
        let o_proj = self.load_prepared(
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[shape.hidden, shape.q_width],
        )?;
        let qk_norm = self.load_qk_norm(&prefix, shape.head_dim)?;
        let q_bias = self
            .load_optional_buffer(&format!("{prefix}.self_attn.q_proj.bias"), &[shape.q_width])?;
        let k_bias = self.load_optional_buffer(
            &format!("{prefix}.self_attn.k_proj.bias"),
            &[shape.kv_width],
        )?;
        let v_bias = self.load_optional_buffer(
            &format!("{prefix}.self_attn.v_proj.bias"),
            &[shape.kv_width],
        )?;
        let o_bias =
            self.load_optional_buffer(&format!("{prefix}.self_attn.o_proj.bias"), &[shape.hidden])?;
        let gate_name = format!("{prefix}.mlp.gate_proj.weight");
        let up_name = format!("{prefix}.mlp.up_proj.weight");
        let gate_up_proj =
            self.load_fused_gate_up(&gate_name, &up_name, shape.intermediate, shape.hidden)?;
        let gate_bias_name = format!("{prefix}.mlp.gate_proj.bias");
        let up_bias_name = format!("{prefix}.mlp.up_proj.bias");
        let gate_up_bias =
            self.load_optional_gate_up_bias(&gate_bias_name, &up_bias_name, shape.intermediate)?;
        let down_proj = self.load_prepared(
            &format!("{prefix}.mlp.down_proj.weight"),
            &[shape.hidden, shape.intermediate],
        )?;
        let down_bias =
            self.load_optional_buffer(&format!("{prefix}.mlp.down_proj.bias"), &[shape.hidden])?;
        Ok(LayerWeights {
            input_norm,
            post_attention_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            qk_norm,
            q_bias,
            k_bias,
            v_bias,
            o_bias,
            gate_up_proj,
            gate_up_bias,
            down_proj,
            down_bias,
        })
    }

    fn load_qk_norm(
        &self,
        prefix: &str,
        head_dim: u64,
    ) -> Result<Option<QkNormWeights>, ModelError> {
        let q_name = format!("{prefix}.self_attn.q_norm.weight");
        let k_name = format!("{prefix}.self_attn.k_norm.weight");
        match (
            self.reader.has_tensor(&q_name),
            self.reader.has_tensor(&k_name),
        ) {
            (false, false) => Ok(None),
            (true, false) => Err(ModelError::Weights(format!(
                "missing QK norm tensor '{k_name}' required alongside '{q_name}'"
            ))),
            (false, true) => Err(ModelError::Weights(format!(
                "missing QK norm tensor '{q_name}' required alongside '{k_name}'"
            ))),
            (true, true) => {
                let shape = [head_dim];
                let q = self.load_buffer(&q_name, &shape)?;
                let k = self.load_buffer(&k_name, &shape)?;
                Ok(Some(QkNormWeights { q, k }))
            }
        }
    }

    fn rotary_cache(&self, config: &DenseConfig, max_context: usize) -> Result<Buffer, ModelError> {
        let head_dim = config.head_dim;
        let half = head_dim / 2;
        let total = max_context.checked_mul(head_dim).ok_or_else(|| {
            ModelError::Backend("rotary cache element count overflows usize".to_string())
        })?;
        let mut values = Vec::new();
        values.try_reserve_exact(total).map_err(|_| {
            ModelError::Backend("failed to allocate rotary cache host values".to_string())
        })?;
        values.resize(total, 0.0f32);
        let inv_freq: Vec<f64> = (0..half)
            .map(|index| {
                let exponent = -2.0 * index as f64 / head_dim as f64;
                config.rope_theta.powf(exponent)
            })
            .collect();
        for position in 0..max_context {
            let row_start = position * head_dim;
            let row = &mut values[row_start..row_start + head_dim];
            let position_f64 = position as f64;
            for (index, &frequency) in inv_freq.iter().enumerate() {
                let angle = position_f64 * frequency;
                row[index] = angle.cos() as f32;
                row[half + index] = angle.sin() as f32;
            }
        }
        let bytes = device::f32s_to_ne_bytes(&values);
        device::upload_bytes(self.ctx, self.stream, &bytes)
    }

    fn load_prepared(
        &self,
        name: &str,
        expected_shape: &[u64],
    ) -> Result<PreparedWeight, ModelError> {
        require_shape(self.reader, name, expected_shape)?;
        let bytes = self
            .reader
            .read_converted(name, self.compute_dtype)
            .map_err(weight_error)?;
        let view = WeightView::host(self.compute_dtype, expected_shape, &bytes)
            .map_err(|error| ModelError::Weights(format!("invalid weight '{name}': {error}")))?;
        self.ctx.prepare_weight(&view).map_err(backend_error)
    }

    fn load_fused_gate_up(
        &self,
        gate_name: &str,
        up_name: &str,
        intermediate: u64,
        hidden: u64,
    ) -> Result<PreparedWeight, ModelError> {
        let row_shape = [intermediate, hidden];
        require_shape(self.reader, gate_name, &row_shape)?;
        require_shape(self.reader, up_name, &row_shape)?;
        let (bytes, shape) = self
            .reader
            .concat_rows_converted(&[gate_name, up_name], self.compute_dtype)
            .map_err(weight_error)?;
        let total_rows = intermediate.checked_mul(2).ok_or_else(|| {
            ModelError::Weights("fused gate/up row count overflows u64".to_string())
        })?;
        let expected_shape = [total_rows, hidden];
        if shape != expected_shape {
            return Err(ModelError::Weights(format!(
                "concatenated gate/up tensor has shape {shape:?}, expected {expected_shape:?}"
            )));
        }
        let view =
            WeightView::host(self.compute_dtype, &expected_shape, &bytes).map_err(|error| {
                ModelError::Weights(format!(
                    "invalid fused weight from '{gate_name}' and '{up_name}': {error}"
                ))
            })?;
        self.ctx.prepare_weight(&view).map_err(backend_error)
    }

    fn load_buffer(&self, name: &str, expected_shape: &[u64]) -> Result<Buffer, ModelError> {
        require_shape(self.reader, name, expected_shape)?;
        let bytes = self
            .reader
            .read_converted(name, self.compute_dtype)
            .map_err(weight_error)?;
        let expected_bytes = device::shape_bytes(expected_shape, self.elem_size)?;
        check_converted_len(name, &bytes, expected_bytes)?;
        device::upload_bytes(self.ctx, self.stream, &bytes)
    }

    fn load_optional_buffer(
        &self,
        name: &str,
        expected_shape: &[u64],
    ) -> Result<Option<Buffer>, ModelError> {
        if !self.reader.has_tensor(name) {
            return Ok(None);
        }
        self.load_buffer(name, expected_shape).map(Some)
    }

    fn load_optional_gate_up_bias(
        &self,
        gate_name: &str,
        up_name: &str,
        intermediate: u64,
    ) -> Result<Option<Buffer>, ModelError> {
        match (
            self.reader.has_tensor(gate_name),
            self.reader.has_tensor(up_name),
        ) {
            (false, false) => Ok(None),
            (true, false) => Err(ModelError::Weights(format!(
                "missing MLP bias '{up_name}' required alongside '{gate_name}'"
            ))),
            (false, true) => Err(ModelError::Weights(format!(
                "missing MLP bias '{gate_name}' required alongside '{up_name}'"
            ))),
            (true, true) => {
                let expected_shape = [intermediate];
                require_shape(self.reader, gate_name, &expected_shape)?;
                require_shape(self.reader, up_name, &expected_shape)?;
                let gate_bytes = self
                    .reader
                    .read_converted(gate_name, self.compute_dtype)
                    .map_err(weight_error)?;
                let up_bytes = self
                    .reader
                    .read_converted(up_name, self.compute_dtype)
                    .map_err(weight_error)?;
                let chunk_bytes = device::shape_bytes(&expected_shape, self.elem_size)?;
                check_converted_len(gate_name, &gate_bytes, chunk_bytes)?;
                check_converted_len(up_name, &up_bytes, chunk_bytes)?;
                let total_bytes = chunk_bytes.checked_mul(2).ok_or_else(|| {
                    ModelError::Backend("fused MLP bias byte size overflows u64".to_string())
                })?;
                let buffer = self.ctx.alloc_buffer(total_bytes).map_err(backend_error)?;
                self.ctx
                    .copy_h2d(self.stream, &gate_bytes, &buffer, 0)
                    .map_err(backend_error)?;
                self.ctx
                    .copy_h2d(self.stream, &up_bytes, &buffer, chunk_bytes)
                    .map_err(backend_error)?;
                Ok(Some(buffer))
            }
        }
    }
}

fn require_shape(reader: &WeightReader, name: &str, expected: &[u64]) -> Result<(), ModelError> {
    let shape = reader.shape(name).map_err(weight_error)?;
    if shape != expected {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn check_converted_len(name: &str, bytes: &[u8], expected_bytes: u64) -> Result<(), ModelError> {
    let actual = u64::try_from(bytes.len())
        .map_err(|_| ModelError::Backend("converted tensor length exceeds u64".to_string()))?;
    if actual != expected_bytes {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' converted to {actual} bytes, expected {expected_bytes}"
        )));
    }
    Ok(())
}
