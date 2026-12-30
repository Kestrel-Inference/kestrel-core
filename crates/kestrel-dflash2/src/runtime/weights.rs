// SPDX-License-Identifier: Apache-2.0

//! Generic prepared-weight loading for the DFlash2 draft model.
//!
//! Tensor names and shapes follow the upstream draft checkpoint
//! (`fc.weight`, `hidden_norm.weight`, `norm.weight`,
//! `candidate_selector.*`, and `layers.N.*`). NVFP4 projections retain their
//! checkpoint encoding. The load policy covers dense projections and the
//! packed assistant’s selector tables. Norms and base kernels remain dense.

mod packed;
use kestrel_backend::{BackendError, Buffer, Context, PreparedWeight, Stream, WeightView};
use kestrel_backend_abi::KESTREL_ERR_UNSUPPORTED;
use kestrel_weights::{
    W4_GROUP_SIZE, WeightReader, encode_f32_values, quantize_nvfp4_canonical, quantize_w4_group32,
    quantize_w8_per_channel,
};

use super::DraftRuntimeError;
use super::common::{compute_elem_size, upload_bytes};
use super::options::{DraftDenseQuant, DraftLoadOptions};
use crate::DraftConfig;

pub(crate) struct ConvWeights {
    pub(crate) kernel_projection: PreparedWeight,
    pub(crate) base_kernel: Buffer,
}

pub(crate) struct AttentionWeights {
    pub(crate) q_proj: PreparedWeight,
    pub(crate) k_proj: PreparedWeight,
    pub(crate) v_proj: PreparedWeight,
    pub(crate) o_proj: PreparedWeight,
    pub(crate) q_norm: Buffer,
    pub(crate) k_norm: Buffer,
}

pub(crate) struct MlpWeights {
    pub(crate) gate_up: PreparedWeight,
    pub(crate) down_proj: PreparedWeight,
}

pub(crate) struct LayerWeights {
    pub(crate) input_layernorm: Buffer,
    pub(crate) post_attention_layernorm: Buffer,
    pub(crate) attention: AttentionWeights,
    pub(crate) attention_conv: ConvWeights,
    pub(crate) mlp: MlpWeights,
    pub(crate) mlp_conv: ConvWeights,
}

/// Weight on the DFlash2 selector's pair term (the bigram transition score)
/// when it is blended with the head log probabilities, after Basalt's
/// `pair_weight_` (`src/models/qwen4exp/decode/dflash2_load.cpp`, commit
/// `15ac95124` "temper DFlash 2 pair scores before selecting drafts"). The
/// selector picks and records its proposal distribution from the same
/// tempered scores, so the greedy and sampled walks keep one share rule; the
/// target's logits and verification stay exact.
const SELECTOR_PAIR_WEIGHT: f32 = 0.6;

pub(crate) struct DraftWeights {
    pub(crate) fc_taps: Vec<PreparedWeight>,
    pub(crate) hidden_norm: Buffer,
    pub(crate) norm: Buffer,
    pub(crate) selector_hidden_projection: PreparedWeight,
    pub(crate) predecessor_codebook: PreparedWeight,
    pub(crate) successor_codebook: PreparedWeight,
    pub(crate) layers: Vec<LayerWeights>,
}

fn backend_error(error: BackendError) -> DraftRuntimeError {
    DraftRuntimeError::Backend(error.to_string())
}

fn weight_error(error: kestrel_weights::WeightError) -> DraftRuntimeError {
    DraftRuntimeError::Weights(error.to_string())
}

struct WeightLoader<'a> {
    nvfp4: bool,
    ctx: &'a Context,
    reader: &'a WeightReader,
    compute_dtype: u32,
    elem_size: u64,
}

impl WeightLoader<'_> {
    fn require_shape(&self, name: &str, expected: &[u64]) -> Result<(), DraftRuntimeError> {
        let shape = self.reader.shape(name).map_err(weight_error)?;
        if shape != expected {
            return Err(DraftRuntimeError::Weights(format!(
                "tensor '{name}' has shape {shape:?}, expected {expected:?}"
            )));
        }
        Ok(())
    }

    fn encode_dense(&self, values: &[f32]) -> Result<Vec<u8>, DraftRuntimeError> {
        encode_f32_values(values, self.compute_dtype).map_err(weight_error)
    }

    fn prepare_dense_bytes(
        &self,
        label: &str,
        shape: &[u64],
        bytes: &[u8],
    ) -> Result<PreparedWeight, DraftRuntimeError> {
        let view = WeightView::host(self.compute_dtype, shape, bytes).map_err(|error| {
            DraftRuntimeError::Weights(format!("invalid weight '{label}': {error}"))
        })?;
        self.prepare_or_unsupported(&view, label)
    }

    fn prepare_or_unsupported(
        &self,
        view: &WeightView<'_>,
        label: &str,
    ) -> Result<PreparedWeight, DraftRuntimeError> {
        match self.ctx.prepare_weight(view) {
            Ok(weight) => Ok(weight),
            Err(BackendError::Status { code, .. }) if code == KESTREL_ERR_UNSUPPORTED => {
                Err(DraftRuntimeError::Unsupported(format!(
                    "backend does not support prepared weight '{label}'"
                )))
            }
            Err(error) => Err(backend_error(error)),
        }
    }

    fn prepare_f32_values(
        &self,
        label: &str,
        shape: &[u64],
        values: &[f32],
        mode: DraftDenseQuant,
    ) -> Result<PreparedWeight, DraftRuntimeError> {
        if shape.len() != 2 {
            return Err(DraftRuntimeError::Weights(format!(
                "weight '{label}' must be rank 2, got shape {shape:?}"
            )));
        }
        let expected = shape[0]
            .checked_mul(shape[1])
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(|| {
                DraftRuntimeError::Weights(format!("weight '{label}' element count overflows"))
            })?;
        if values.len() != expected {
            return Err(DraftRuntimeError::Weights(format!(
                "weight '{label}' has {} values, expected shape {shape:?} ({expected})",
                values.len()
            )));
        }
        match mode {
            DraftDenseQuant::Native => {
                let bytes = self.encode_dense(values)?;
                self.prepare_dense_bytes(label, shape, &bytes)
            }
            DraftDenseQuant::W4 => {
                if !shape[1].is_multiple_of(W4_GROUP_SIZE) {
                    return Err(DraftRuntimeError::Unsupported(format!(
                        "weight '{label}' columns {} are not divisible by {W4_GROUP_SIZE} for INT4 quantization",
                        shape[1]
                    )));
                }
                let (data, scales) =
                    quantize_w4_group32(values, shape[0], shape[1], label).map_err(weight_error)?;
                let view = WeightView::host_block_scaled_int4(shape, &data, &scales, 32).map_err(
                    |error| {
                        DraftRuntimeError::Weights(format!(
                            "invalid INT4 weight '{label}': {error}"
                        ))
                    },
                )?;
                self.prepare_or_unsupported(&view, label)
            }
            DraftDenseQuant::W8 => {
                let (data, scales) = quantize_w8_per_channel(values, shape[0], shape[1], label)
                    .map_err(weight_error)?;
                let view =
                    WeightView::host_per_channel_int8(shape, &data, &scales).map_err(|error| {
                        DraftRuntimeError::Weights(format!(
                            "invalid INT8 weight '{label}': {error}"
                        ))
                    })?;
                self.prepare_or_unsupported(&view, label)
            }
            DraftDenseQuant::Nvfp4 => {
                let eligible = label.starts_with("fc.weight")
                    || label.contains(".self_attn.q_proj.")
                    || label.contains(".self_attn.k_proj.")
                    || label.contains(".self_attn.v_proj.")
                    || label.contains(".self_attn.o_proj.")
                    || label.contains(".mlp.gate_proj.")
                    || label.contains(".mlp.up_proj.")
                    || label.contains(".mlp.down_proj.")
                    || label.contains(".mlp.gate_up")
                    || label.contains(".attention_conv.kernel_projection.")
                    || label.contains(".mlp_conv.kernel_projection.")
                    || label.contains("candidate_selector.hidden_projection.");
                if !eligible {
                    let bytes = self.encode_dense(values)?;
                    return self.prepare_dense_bytes(label, shape, &bytes);
                }
                if !shape[1].is_multiple_of(16) {
                    return Err(DraftRuntimeError::Unsupported(format!(
                        "weight '{label}' columns {} are not divisible by 16 for NVFP4 quantization",
                        shape[1]
                    )));
                }
                let mut max_abs = 0.0f32;
                for &value in values {
                    if !value.is_finite() {
                        return Err(DraftRuntimeError::Weights(format!(
                            "weight '{label}' contains a non-finite value and cannot be quantized to NVFP4"
                        )));
                    }
                    max_abs = max_abs.max(value.abs());
                }
                let global = if max_abs == 0.0 {
                    1.0
                } else {
                    max_abs / (6.0 * 448.0)
                };
                let rows = usize::try_from(shape[0]).map_err(|_| {
                    DraftRuntimeError::Weights(format!("weight '{label}' rows exceed usize"))
                })?;
                let cols = usize::try_from(shape[1]).map_err(|_| {
                    DraftRuntimeError::Weights(format!("weight '{label}' cols exceed usize"))
                })?;
                let (codes, scales) = quantize_nvfp4_canonical(values, rows, cols, global, label)
                    .map_err(weight_error)?;
                let view = WeightView::host_nvfp4(shape, &codes, &scales).map_err(|error| {
                    DraftRuntimeError::Weights(format!("invalid NVFP4 weight '{label}': {error}"))
                })?;
                self.prepare_or_unsupported(&view, label)
            }
        }
    }

    fn load_matrix(
        &self,
        name: &str,
        shape: &[usize],
        mode: DraftDenseQuant,
    ) -> Result<PreparedWeight, DraftRuntimeError> {
        let shape_u64: Vec<u64> = shape.iter().map(|&dim| dim as u64).collect();
        if self.nvfp4 && (name.contains(".self_attn.") || name.contains(".mlp.")) {
            return self.packed_projection(name, &shape_u64);
        }
        self.require_shape(name, &shape_u64)?;
        match mode {
            DraftDenseQuant::Native => {
                let bytes = self
                    .reader
                    .read_converted(name, self.compute_dtype)
                    .map_err(weight_error)?;
                let expected = shape_u64
                    .iter()
                    .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
                    .and_then(|numel| numel.checked_mul(self.elem_size))
                    .ok_or_else(|| {
                        DraftRuntimeError::Weights(format!("weight '{name}' size overflows"))
                    })?;
                if expected != bytes.len() as u64 {
                    return Err(DraftRuntimeError::Weights(format!(
                        "tensor '{name}' converted length {} does not match expected {expected}",
                        bytes.len()
                    )));
                }
                self.prepare_dense_bytes(name, &shape_u64, &bytes)
            }
            _ => {
                let values = self.reader.read_f32(name).map_err(weight_error)?;
                self.prepare_f32_values(name, &shape_u64, &values, mode)
            }
        }
    }

    /// Loads a rank-2 matrix whose values are scaled by `factor` before they
    /// are prepared for the backend (used to temper the selector's successor
    /// codebook so the pair term carries `factor` in every score). The
    /// storage policy is the same as [`Self::load_matrix`]: only values, not
    /// the shape or quantization layout, change.
    fn load_matrix_scaled(
        &self,
        name: &str,
        shape: &[usize],
        mode: DraftDenseQuant,
        factor: f32,
    ) -> Result<PreparedWeight, DraftRuntimeError> {
        let shape_u64: Vec<u64> = shape.iter().map(|&dim| dim as u64).collect();
        self.require_shape(name, &shape_u64)?;
        let mut values = self.reader.read_f32(name).map_err(weight_error)?;
        let expected = shape.iter().product::<usize>();
        if values.len() != expected {
            return Err(DraftRuntimeError::Weights(format!(
                "tensor '{name}' decoded {} values, expected {expected}",
                values.len()
            )));
        }
        for value in &mut values {
            *value *= factor;
        }
        self.prepare_f32_values(name, &shape_u64, &values, mode)
    }

    fn load_concat_rows(
        &self,
        label: &str,
        names: &[&str],
        shape: &[usize],
        mode: DraftDenseQuant,
    ) -> Result<PreparedWeight, DraftRuntimeError> {
        if names.is_empty() {
            return Err(DraftRuntimeError::Weights(format!(
                "no source tensors for concatenated weight '{label}'"
            )));
        }
        if shape.len() != 2 || shape[1] == 0 {
            return Err(DraftRuntimeError::Weights(format!(
                "concatenated weight '{label}' has invalid shape {shape:?}"
            )));
        }
        let shape_u64: Vec<u64> = shape.iter().map(|&dim| dim as u64).collect();
        let rows_per = shape_u64[0] / names.len() as u64;
        if !shape_u64[0].is_multiple_of(names.len() as u64) {
            return Err(DraftRuntimeError::Weights(format!(
                "concatenated weight '{label}' rows {} are not divisible by {} sources",
                shape_u64[0],
                names.len()
            )));
        }
        if self.nvfp4 {
            return self.packed_rows(label, names, shape[0] / names.len(), shape[1]);
        }
        for &name in names {
            self.require_shape(name, &[rows_per, shape_u64[1]])?;
        }
        match mode {
            DraftDenseQuant::Native => {
                let (bytes, dims) = self
                    .reader
                    .concat_rows_converted(names, self.compute_dtype)
                    .map_err(weight_error)?;
                if dims != shape_u64 {
                    return Err(DraftRuntimeError::Weights(format!(
                        "concatenated tensor '{label}' has shape {dims:?}, expected {shape_u64:?}"
                    )));
                }
                let expected = rows_per
                    .checked_mul(shape_u64[1])
                    .and_then(|numel| numel.checked_mul(names.len() as u64))
                    .and_then(|numel| numel.checked_mul(self.elem_size))
                    .ok_or_else(|| {
                        DraftRuntimeError::Weights(format!("weight '{label}' size overflows"))
                    })?;
                if expected != bytes.len() as u64 {
                    return Err(DraftRuntimeError::Weights(format!(
                        "concatenated tensor '{label}' has {} bytes, expected {expected}",
                        bytes.len()
                    )));
                }
                self.prepare_dense_bytes(label, &shape_u64, &bytes)
            }
            _ => {
                let per_values = rows_per
                    .checked_mul(shape_u64[1])
                    .and_then(|count| usize::try_from(count).ok())
                    .ok_or_else(|| {
                        DraftRuntimeError::Weights(format!("weight '{label}' size overflows"))
                    })?;
                let total = per_values.checked_mul(names.len()).ok_or_else(|| {
                    DraftRuntimeError::Weights(format!("weight '{label}' total size overflows"))
                })?;
                let mut values = Vec::new();
                values.try_reserve_exact(total).map_err(|_| {
                    DraftRuntimeError::Backend(format!(
                        "failed to allocate weight '{label}' values"
                    ))
                })?;
                for &name in names {
                    let part = self.reader.read_f32(name).map_err(weight_error)?;
                    if part.len() != per_values {
                        return Err(DraftRuntimeError::Weights(format!(
                            "tensor '{name}' has {} values, expected {per_values}",
                            part.len()
                        )));
                    }
                    values.extend_from_slice(&part);
                }
                self.prepare_f32_values(label, &shape_u64, &values, mode)
            }
        }
    }

    fn load_vector(
        &self,
        ctx: &Context,
        stream: &Stream,
        name: &str,
        shape: &[usize],
    ) -> Result<Buffer, DraftRuntimeError> {
        let shape_u64: Vec<u64> = shape.iter().map(|&dim| dim as u64).collect();
        self.require_shape(name, &shape_u64)?;
        let values = self.reader.read_f32(name).map_err(weight_error)?;
        let expected = shape.iter().product::<usize>();
        if values.len() != expected {
            return Err(DraftRuntimeError::Weights(format!(
                "tensor '{name}' decoded {} values, expected {expected}",
                values.len()
            )));
        }
        let bytes = self.encode_dense(&values)?;
        upload_bytes(ctx, stream, &bytes)
    }
}

pub(super) fn load(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    config: &DraftConfig,
    compute_dtype: u32,
    options: DraftLoadOptions,
) -> Result<DraftWeights, DraftRuntimeError> {
    let elem_size = compute_elem_size(compute_dtype)?;
    let loader = WeightLoader {
        nvfp4: config.nvfp4,
        ctx,
        reader,
        compute_dtype,
        elem_size,
    };
    let mode = options.dense;
    let mlp_mode = options.mlp;
    let hidden = config.hidden_size;
    let taps = config.num_taps();
    let vocab = config.vocab_size;
    let rank = config.selector_rank;
    let fc_taps = if config.nvfp4 {
        loader.packed_taps(hidden, taps)?
    } else {
        let fc_name = "fc.weight";
        let fc_shape_u64 = [hidden as u64, (taps * hidden) as u64];
        loader.require_shape(fc_name, &fc_shape_u64)?;
        let fc_values = reader.read_f32(fc_name).map_err(weight_error)?;
        let expected = hidden * taps * hidden;
        if fc_values.len() != expected {
            return Err(DraftRuntimeError::Weights(format!(
                "tensor '{fc_name}' decoded {} values, expected {expected}",
                fc_values.len()
            )));
        }
        let mut fc_taps = Vec::with_capacity(taps);
        for tap in 0..taps {
            let mut slice = Vec::new();
            slice.try_reserve_exact(hidden * hidden).map_err(|_| {
                DraftRuntimeError::Backend("failed to allocate fc tap slice".to_string())
            })?;
            for row in 0..hidden {
                let start = row * taps * hidden + tap * hidden;
                slice.extend_from_slice(&fc_values[start..start + hidden]);
            }
            fc_taps.push(loader.prepare_f32_values(
                &format!("fc.weight[tap={tap}]"),
                &[hidden as u64, hidden as u64],
                &slice,
                mode,
            )?);
        }

        fc_taps
    };
    let hidden_norm = loader.load_vector(ctx, stream, "hidden_norm.weight", &[hidden])?;
    let norm = loader.load_vector(ctx, stream, "norm.weight", &[hidden])?;
    let selector_hidden_projection = loader.load_matrix(
        "candidate_selector.hidden_projection.weight",
        &[rank, hidden],
        mode,
    )?;
    // Explicit compact storage also covers the large selector dictionaries
    // of packed models. Legacy checkpoints use W8 codebooks whenever dense
    // quantization is enabled; an explicit Native policy keeps dense tables.
    // Restricted draft vocabularies map dynamic context rows back to real
    // token ids, so selectors always use the full token-id codebooks.
    let codebook_mode = options.codebook_mode(config.nvfp4, rank as u64);
    let predecessor_codebook = loader.load_matrix(
        "candidate_selector.predecessor_codebook",
        &[vocab, rank],
        codebook_mode,
    )?;
    let successor_codebook = loader.load_matrix_scaled(
        "candidate_selector.successor_codebook",
        &[vocab, rank],
        codebook_mode,
        SELECTOR_PAIR_WEIGHT,
    )?;

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for layer_index in 0..config.num_hidden_layers {
        layers.push(load_layer(
            &loader,
            stream,
            config,
            mode,
            mlp_mode,
            layer_index,
        )?);
    }
    Ok(DraftWeights {
        fc_taps,
        hidden_norm,
        norm,
        selector_hidden_projection,
        predecessor_codebook,
        successor_codebook,
        layers,
    })
}

fn load_layer(
    loader: &WeightLoader<'_>,
    stream: &Stream,
    config: &DraftConfig,
    mode: DraftDenseQuant,
    mlp_mode: DraftDenseQuant,
    layer_index: usize,
) -> Result<LayerWeights, DraftRuntimeError> {
    let ctx = loader.ctx;
    let hidden = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let intermediate = config.intermediate_size;
    let head_dim = config.head_dim;
    let kernel = config.conv_kernel_size;
    let conv_width = 2 * kernel * config.num_conv_groups();
    let kernel_shape = [2, kernel, hidden];
    let prefix = format!("layers.{layer_index}");
    let input_layernorm = loader.load_vector(
        ctx,
        stream,
        &format!("{prefix}.input_layernorm.weight"),
        &[hidden],
    )?;
    let post_attention_layernorm = loader.load_vector(
        ctx,
        stream,
        &format!("{prefix}.post_attention_layernorm.weight"),
        &[hidden],
    )?;
    let attention = AttentionWeights {
        q_proj: loader.load_matrix(
            &format!("{prefix}.self_attn.q_proj.weight"),
            &[q_dim, hidden],
            mode,
        )?,
        k_proj: loader.load_matrix(
            &format!("{prefix}.self_attn.k_proj.weight"),
            &[kv_dim, hidden],
            mode,
        )?,
        v_proj: loader.load_matrix(
            &format!("{prefix}.self_attn.v_proj.weight"),
            &[kv_dim, hidden],
            mode,
        )?,
        o_proj: loader.load_matrix(
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[hidden, q_dim],
            mode,
        )?,
        q_norm: loader.load_vector(
            ctx,
            stream,
            &format!("{prefix}.self_attn.q_norm.weight"),
            &[head_dim],
        )?,
        k_norm: loader.load_vector(
            ctx,
            stream,
            &format!("{prefix}.self_attn.k_norm.weight"),
            &[head_dim],
        )?,
    };
    let attention_conv = ConvWeights {
        kernel_projection: loader.load_matrix(
            &format!("{prefix}.attention_conv.kernel_projection.weight"),
            &[conv_width, hidden],
            mode,
        )?,
        base_kernel: loader.load_vector(
            ctx,
            stream,
            &format!("{prefix}.attention_conv.base_kernel"),
            &kernel_shape,
        )?,
    };
    let gate_name = format!("{prefix}.mlp.gate_proj.weight");
    let up_name = format!("{prefix}.mlp.up_proj.weight");
    let gate_up = loader.load_concat_rows(
        &format!("{prefix}.mlp.gate_up"),
        &[&gate_name, &up_name],
        &[2 * intermediate, hidden],
        mlp_mode,
    )?;
    let down_proj = loader.load_matrix(
        &format!("{prefix}.mlp.down_proj.weight"),
        &[hidden, intermediate],
        mlp_mode,
    )?;
    let mlp_conv = ConvWeights {
        kernel_projection: loader.load_matrix(
            &format!("{prefix}.mlp_conv.kernel_projection.weight"),
            &[conv_width, hidden],
            mode,
        )?,
        base_kernel: loader.load_vector(
            ctx,
            stream,
            &format!("{prefix}.mlp_conv.base_kernel"),
            &kernel_shape,
        )?,
    };
    Ok(LayerWeights {
        input_layernorm,
        post_attention_layernorm,
        attention,
        attention_conv,
        mlp: MlpWeights { gate_up, down_proj },
        mlp_conv,
    })
}
