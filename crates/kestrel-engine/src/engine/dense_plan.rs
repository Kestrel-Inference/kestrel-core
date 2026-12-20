// SPDX-License-Identifier: Apache-2.0

use crate::{EngineConfig, EngineError};
use kestrel_models::{DenseConfig, device::shape_bytes, validate::compute_elem_size};
use kestrel_plan::{
    DeviceCandidate, ExecutionPlan, PlanRequest, plan_with_layer_streaming, select_compute_dtype,
};
use kestrel_weights::WeightReader;

fn overflow() -> EngineError {
    EngineError::InvalidArgument("dense model memory exceeds u64".into())
}

fn tensor(reader: &WeightReader, name: &str, elem: u64) -> Result<u64, EngineError> {
    let shape = reader.shape(name)?;
    Ok(shape_bytes(shape, elem)?)
}

fn layer_bytes(reader: &WeightReader, index: usize, elem: u64) -> Result<u64, EngineError> {
    let mut bytes = 0u64;
    let base = format!("model.layers.{index}");
    for key in [
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        let name = format!("{base}.{key}.weight");
        bytes = bytes
            .checked_add(tensor(reader, &name, elem)?)
            .ok_or_else(overflow)?;
        let bias = format!("{base}.{key}.bias");
        if reader.has_tensor(&bias) {
            bytes = bytes
                .checked_add(tensor(reader, &bias, elem)?)
                .ok_or_else(overflow)?;
        }
    }
    for key in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
        let name = format!("{base}.{key}");
        if reader.has_tensor(&name) {
            bytes = bytes
                .checked_add(tensor(reader, &name, elem)?)
                .ok_or_else(overflow)?;
        }
    }
    Ok(bytes)
}

fn resident_geometry(
    config: &DenseConfig,
    reader: &WeightReader,
    elem: u64,
    max_context: usize,
) -> Result<(u64, u64), EngineError> {
    let mut fixed = shape_bytes(&[max_context as u64, config.head_dim as u64], 4)?;
    for name in [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "lm_head.bias",
    ] {
        if (name == "lm_head.weight" && config.tie_word_embeddings)
            || (name == "lm_head.bias" && !reader.has_tensor(name))
        {
            continue;
        }
        fixed = fixed
            .checked_add(tensor(reader, name, elem)?)
            .ok_or_else(overflow)?;
    }
    let mut largest = 0;
    for layer in 0..config.num_hidden_layers {
        largest = largest.max(layer_bytes(reader, layer, elem)?);
    }
    Ok((fixed, largest))
}

pub(super) fn place(
    devices: &[DeviceCandidate],
    mut request: PlanRequest,
    config: &DenseConfig,
    settings: &EngineConfig,
    reader: &WeightReader,
) -> Result<(ExecutionPlan, bool), EngineError> {
    let force = match settings.model_options.get("streamLayers") {
        None => false,
        Some(value) => value
            .as_bool()
            .or_else(|| value.as_str()?.parse().ok())
            .ok_or_else(|| {
                EngineError::InvalidArgument("streamLayers requires a boolean".into())
            })?,
    };
    let mut elem = 0;
    for candidate in devices {
        elem = elem.max(compute_elem_size(select_compute_dtype(
            candidate,
            request.preferred_dtype,
        )?)?);
    }
    let (base, layer) = resident_geometry(config, reader, elem, settings.max_context)?;
    let fixed = base
        .checked_add(settings.post_load_vram_reserve_bytes)
        .ok_or_else(overflow)?;
    if request.kv_blocks_per_stage.is_none()
        && devices
            .iter()
            .all(|d| d.caps.vram_total_bytes > 0 || d.caps.vram_free_bytes > 0)
    {
        request.kv_blocks_per_stage = Some(
            settings
                .max_context
                .div_ceil(settings.block_size)
                .checked_mul(settings.max_sequences)
                .ok_or_else(overflow)?,
        );
    }
    request.model.weight_bytes = layer
        .checked_mul(config.num_hidden_layers as u64)
        .ok_or_else(overflow)?;
    Ok(plan_with_layer_streaming(
        devices, &request, fixed, layer, force,
    )?)
}
