// SPDX-License-Identifier: Apache-2.0

//! Generic `DeviceCaps`-driven execution planner for the Kestrel engine.

use kestrel_backend::DeviceCaps;
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};

const FLOAT_DTYPES: [u32; 3] = [KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16, KESTREL_DTYPE_F32];
const USABLE_MEMORY_NUMERATOR: u64 = 9;
const USABLE_MEMORY_DENOMINATOR: u64 = 10;
const KV_TENSORS_PER_LAYER: u64 = 2;
const HALF_PRECISION_BYTES: u64 = 2;
const SINGLE_PRECISION_BYTES: u64 = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageDevice {
    pub plugin_id: String,
    pub device_index: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCandidate {
    pub plugin_id: String,
    pub device_index: u32,
    pub caps: DeviceCaps,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanModel {
    pub num_layers: usize,
    /// Decoder layers that allocate KV cache (equals `num_layers` for dense models).
    pub num_kv_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub weight_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanRequest {
    pub model: PlanModel,
    pub pipeline_stages: usize,
    pub block_size: usize,
    pub max_context: usize,
    pub max_sequences: usize,
    pub preferred_dtype: Option<u32>,
    pub kv_blocks_per_stage: Option<usize>,
    /// When true, KV cache blocks are charged against each stage's usable
    /// VRAM. When false (tiered/host-backed KV), KV bytes are not charged to
    /// VRAM: the planner validates that resident weights plus fixed overhead
    /// fit usable VRAM (when reported) and returns the required block count.
    pub kv_cache_resident: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagePlan {
    pub stage_index: usize,
    pub device: StageDevice,
    pub start_layer: usize,
    pub end_layer: usize,
    pub compute_dtype: u32,
    pub kv_dtype: u32,
    pub num_kv_blocks: usize,
    pub max_sequences: usize,
    pub max_context: usize,
    pub block_size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub stages: Vec<StagePlan>,
    pub block_size: usize,
    pub max_context: usize,
    pub max_sequences: usize,
}

impl ExecutionPlan {
    pub fn pipeline_size(&self) -> usize {
        self.stages.len()
    }

    pub fn total_layers(&self) -> usize {
        self.stages
            .iter()
            .map(|stage| stage.end_layer.saturating_sub(stage.start_layer))
            .sum()
    }
}

#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum PlanError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("insufficient memory: {0}")]
    InsufficientMemory(String),
    #[error("unknown device memory: {0}")]
    UnknownMemory(String),
}

pub fn plan_execution(
    devices: &[DeviceCandidate],
    request: &PlanRequest,
) -> Result<ExecutionPlan, PlanError> {
    plan_execution_with_fixed_overhead(devices, request, 0)
}

/// Plans execution while charging `fixed_overhead_bytes` of non-layer resident
/// memory (for example recurrent state snapshots) against every stage's usable
/// memory before deriving KV cache capacity. Unlike `model.weight_bytes`, the
/// overhead is not distributed by layer count.
pub fn plan_execution_with_fixed_overhead(
    devices: &[DeviceCandidate],
    request: &PlanRequest,
    fixed_overhead_bytes: u64,
) -> Result<ExecutionPlan, PlanError> {
    validate_request(devices, request)?;
    let stage_layers = split_layers(request.model.num_layers, request.pipeline_stages);
    let mut stages = Vec::with_capacity(request.pipeline_stages);
    let mut start_layer = 0usize;
    for (stage_index, layers_in_stage) in stage_layers.into_iter().enumerate() {
        let candidate = &devices[stage_index];
        let compute_dtype = select_compute_dtype(candidate, request.preferred_dtype)?;
        let end_layer = start_layer + layers_in_stage;
        let kv_layers_in_stage = kv_layers_in_range(&request.model, start_layer, end_layer)?;
        let kv_bytes_per_token =
            kv_bytes_per_token(kv_layers_in_stage, &request.model, compute_dtype)?;
        let num_kv_blocks = stage_kv_blocks(
            stage_index,
            candidate,
            request,
            layers_in_stage,
            kv_bytes_per_token,
            fixed_overhead_bytes,
        )?;
        stages.push(StagePlan {
            stage_index,
            device: StageDevice {
                plugin_id: candidate.plugin_id.clone(),
                device_index: candidate.device_index,
            },
            start_layer,
            end_layer,
            compute_dtype,
            kv_dtype: compute_dtype,
            num_kv_blocks,
            max_sequences: request.max_sequences,
            max_context: request.max_context,
            block_size: request.block_size,
        });
        start_layer = end_layer;
    }
    Ok(ExecutionPlan {
        stages,
        block_size: request.block_size,
        max_context: request.max_context,
        max_sequences: request.max_sequences,
    })
}

fn validate_request(devices: &[DeviceCandidate], request: &PlanRequest) -> Result<(), PlanError> {
    if devices.is_empty() {
        return Err(PlanError::InvalidArgument(
            "devices must not be empty".to_string(),
        ));
    }
    if request.pipeline_stages == 0 {
        return Err(PlanError::InvalidArgument(
            "pipeline_stages must be at least 1".to_string(),
        ));
    }
    if request.pipeline_stages > devices.len() {
        return Err(PlanError::InvalidArgument(format!(
            "pipeline_stages {} exceeds device count {}",
            request.pipeline_stages,
            devices.len()
        )));
    }
    if request.model.num_layers == 0 {
        return Err(PlanError::InvalidArgument(
            "num_layers must be at least 1".to_string(),
        ));
    }
    if request.model.num_kv_layers == 0 {
        return Err(PlanError::InvalidArgument(
            "num_kv_layers must be at least 1".to_string(),
        ));
    }
    if request.model.num_kv_layers > request.model.num_layers {
        return Err(PlanError::InvalidArgument(format!(
            "num_kv_layers {} exceeds num_layers {}",
            request.model.num_kv_layers, request.model.num_layers
        )));
    }
    if request.pipeline_stages > request.model.num_layers {
        return Err(PlanError::InvalidArgument(format!(
            "pipeline_stages {} exceeds num_layers {}",
            request.pipeline_stages, request.model.num_layers
        )));
    }
    if request.model.num_kv_heads == 0 {
        return Err(PlanError::InvalidArgument(
            "num_kv_heads must be at least 1".to_string(),
        ));
    }
    if request.model.head_dim == 0 {
        return Err(PlanError::InvalidArgument(
            "head_dim must be at least 1".to_string(),
        ));
    }
    if request.block_size == 0 {
        return Err(PlanError::InvalidArgument(
            "block_size must be at least 1".to_string(),
        ));
    }
    if request.max_context == 0 {
        return Err(PlanError::InvalidArgument(
            "max_context must be at least 1".to_string(),
        ));
    }
    if request.max_sequences == 0 {
        return Err(PlanError::InvalidArgument(
            "max_sequences must be at least 1".to_string(),
        ));
    }
    Ok(())
}

fn split_layers(num_layers: usize, pipeline_stages: usize) -> Vec<usize> {
    let base = num_layers / pipeline_stages;
    let remainder = num_layers % pipeline_stages;
    (0..pipeline_stages)
        .map(|stage| base + usize::from(stage < remainder))
        .collect()
}

/// Selects the compute dtype a stage will use from preferred dtype and device
/// capabilities, matching the planner's own dtype selection order.
pub fn select_compute_dtype(
    candidate: &DeviceCandidate,
    preferred: Option<u32>,
) -> Result<u32, PlanError> {
    if let Some(dtype) = preferred {
        if !is_float_dtype(dtype) {
            return Err(PlanError::Unsupported(format!(
                "preferred dtype {dtype} is not a supported compute dtype"
            )));
        }
        if !candidate.caps.supports_dtype(dtype) {
            return Err(PlanError::Unsupported(format!(
                "device {}:{} does not support preferred dtype {dtype}",
                candidate.plugin_id, candidate.device_index
            )));
        }
        return Ok(dtype);
    }
    for dtype in FLOAT_DTYPES {
        if candidate.caps.supports_dtype(dtype) {
            return Ok(dtype);
        }
    }
    Err(PlanError::Unsupported(format!(
        "device {}:{} does not support any floating-point compute dtype",
        candidate.plugin_id, candidate.device_index
    )))
}

fn is_float_dtype(dtype: u32) -> bool {
    FLOAT_DTYPES.contains(&dtype)
}

/// Maps a decoder-layer boundary (number of leading decoder layers) to the
/// number of KV-allocating layers in that prefix. Full-attention layers are
/// assumed uniformly interleaved among decoder layers, matching hybrid configs
/// where every `full_attention_interval`-th layer is indexed attention and
/// dense configs where every layer allocates KV. Floor division assigns each
/// interleaved full-attention layer to the stage containing its layer index,
/// keeps dense per-stage counts exact, and telescopes so every layer belongs
/// to exactly one stage and all KV layers are distributed without loss.
fn kv_layers_before(model: &PlanModel, layer_boundary: usize) -> Result<usize, PlanError> {
    let boundary = u64::try_from(layer_boundary).map_err(|_| {
        PlanError::InvalidArgument(format!(
            "layer boundary {layer_boundary} does not fit in u64"
        ))
    })?;
    let total_layers = u64::try_from(model.num_layers).map_err(|_| {
        PlanError::InvalidArgument(format!(
            "num_layers {} does not fit in u64",
            model.num_layers
        ))
    })?;
    let total_kv_layers = u64::try_from(model.num_kv_layers).map_err(|_| {
        PlanError::InvalidArgument(format!(
            "num_kv_layers {} does not fit in u64",
            model.num_kv_layers
        ))
    })?;
    let scaled = boundary
        .checked_mul(total_kv_layers)
        .ok_or_else(|| PlanError::InvalidArgument("KV layer boundary overflows u64".to_string()))?
        / total_layers;
    usize::try_from(scaled)
        .map_err(|_| PlanError::InvalidArgument("KV layer boundary exceeds usize".to_string()))
}

fn kv_layers_in_range(
    model: &PlanModel,
    start_layer: usize,
    end_layer: usize,
) -> Result<usize, PlanError> {
    let start_kv = kv_layers_before(model, start_layer)?;
    let end_kv = kv_layers_before(model, end_layer)?;
    end_kv
        .checked_sub(start_kv)
        .ok_or_else(|| PlanError::InvalidArgument("KV layer range underflows".to_string()))
}

fn kv_bytes_per_token(
    kv_layers_in_stage: usize,
    model: &PlanModel,
    compute_dtype: u32,
) -> Result<u64, PlanError> {
    let dtype_bytes = float_dtype_bytes(compute_dtype)?;
    let layers = u64::try_from(kv_layers_in_stage).map_err(|_| {
        PlanError::InvalidArgument(format!(
            "KV layers per stage {kv_layers_in_stage} does not fit in u64"
        ))
    })?;
    let heads = u64::try_from(model.num_kv_heads).map_err(|_| {
        PlanError::InvalidArgument(format!(
            "num_kv_heads {} does not fit in u64",
            model.num_kv_heads
        ))
    })?;
    let head_dim = u64::try_from(model.head_dim).map_err(|_| {
        PlanError::InvalidArgument(format!("head_dim {} does not fit in u64", model.head_dim))
    })?;
    layers
        .checked_mul(KV_TENSORS_PER_LAYER)
        .and_then(|value| value.checked_mul(heads))
        .and_then(|value| value.checked_mul(head_dim))
        .and_then(|value| value.checked_mul(dtype_bytes))
        .ok_or_else(|| {
            PlanError::InvalidArgument(format!(
                "KV bytes per token overflows u64 for {kv_layers_in_stage} KV layer(s)"
            ))
        })
}

fn float_dtype_bytes(dtype: u32) -> Result<u64, PlanError> {
    match dtype {
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Ok(HALF_PRECISION_BYTES),
        KESTREL_DTYPE_F32 => Ok(SINGLE_PRECISION_BYTES),
        other => Err(PlanError::Unsupported(format!(
            "dtype {other} is not a supported compute dtype"
        ))),
    }
}

fn stage_kv_blocks(
    stage_index: usize,
    candidate: &DeviceCandidate,
    request: &PlanRequest,
    layers_in_stage: usize,
    kv_bytes_per_token: u64,
    fixed_overhead_bytes: u64,
) -> Result<usize, PlanError> {
    let required_blocks = required_kv_blocks(request)?;
    if let Some(blocks) = request.kv_blocks_per_stage {
        return require_kv_blocks(stage_index, blocks, required_blocks);
    }
    if !request.kv_cache_resident {
        let (stage_weights, stage_resident) =
            stage_resident_bytes(stage_index, request, layers_in_stage, fixed_overhead_bytes)?;
        if let Some(basis) = reported_memory_basis(&candidate.caps) {
            let usable = basis.saturating_mul(USABLE_MEMORY_NUMERATOR) / USABLE_MEMORY_DENOMINATOR;
            if stage_resident >= usable {
                return Err(PlanError::InsufficientMemory(format!(
                    "stage {stage_index} weights {stage_weights} bytes and fixed overhead {fixed_overhead_bytes} bytes leave no usable memory out of {usable} bytes for tiered KV cache"
                )));
            }
        }
        return Ok(required_blocks);
    }
    let kv_bytes_per_block = kv_bytes_per_block(request.block_size, kv_bytes_per_token)?;
    let basis = memory_basis(stage_index, &candidate.caps)?;
    let usable = basis.saturating_mul(USABLE_MEMORY_NUMERATOR) / USABLE_MEMORY_DENOMINATOR;
    let (stage_weights, stage_resident) =
        stage_resident_bytes(stage_index, request, layers_in_stage, fixed_overhead_bytes)?;
    if stage_resident >= usable {
        return Err(PlanError::InsufficientMemory(format!(
            "stage {stage_index} weights {stage_weights} bytes and fixed overhead {fixed_overhead_bytes} bytes leave no usable memory out of {usable} bytes"
        )));
    }
    let available = if kv_bytes_per_token == 0 {
        required_blocks
    } else {
        let blocks = (usable - stage_resident) / kv_bytes_per_block;
        if blocks == 0 {
            return Err(PlanError::InsufficientMemory(format!(
                "stage {stage_index} has no memory for any KV block after {stage_weights} weight bytes and {fixed_overhead_bytes} fixed overhead bytes"
            )));
        }
        usize::try_from(blocks).map_err(|_| {
            PlanError::InvalidArgument(format!(
                "stage {stage_index} KV block capacity {blocks} exceeds the addressable block index range"
            ))
        })?
    };
    require_kv_blocks(stage_index, available, required_blocks)
}

fn stage_resident_bytes(
    stage_index: usize,
    request: &PlanRequest,
    layers_in_stage: usize,
    fixed_overhead_bytes: u64,
) -> Result<(u64, u64), PlanError> {
    let stage_weights = stage_weight_bytes(
        request.model.weight_bytes,
        layers_in_stage,
        request.model.num_layers,
    )?;
    let stage_resident = stage_weights
        .checked_add(fixed_overhead_bytes)
        .ok_or_else(|| {
            PlanError::InsufficientMemory(format!(
                "stage {stage_index} weight bytes {stage_weights} plus fixed overhead {fixed_overhead_bytes} overflow u64"
            ))
        })?;
    Ok((stage_weights, stage_resident))
}

fn reported_memory_basis(caps: &DeviceCaps) -> Option<u64> {
    if caps.vram_free_bytes > 0 {
        return Some(caps.vram_free_bytes);
    }
    (caps.vram_total_bytes > 0).then_some(caps.vram_total_bytes)
}

fn required_kv_blocks(request: &PlanRequest) -> Result<usize, PlanError> {
    let blocks_per_sequence = request.max_context.div_ceil(request.block_size);
    blocks_per_sequence
        .checked_mul(request.max_sequences)
        .ok_or_else(|| {
            PlanError::InsufficientMemory(format!(
                "required KV blocks overflow: {blocks_per_sequence} blocks per sequence x {} sequences",
                request.max_sequences
            ))
        })
}

fn kv_bytes_per_block(block_size: usize, kv_bytes_per_token: u64) -> Result<u64, PlanError> {
    let block = u64::try_from(block_size).map_err(|_| {
        PlanError::InvalidArgument(format!("block_size {block_size} does not fit in u64"))
    })?;
    block.checked_mul(kv_bytes_per_token).ok_or_else(|| {
        PlanError::InsufficientMemory(format!(
            "KV bytes per block overflows u64: block_size {block_size} x {kv_bytes_per_token} bytes per token"
        ))
    })
}

fn memory_basis(stage_index: usize, caps: &DeviceCaps) -> Result<u64, PlanError> {
    if caps.vram_free_bytes > 0 {
        return Ok(caps.vram_free_bytes);
    }
    if caps.vram_total_bytes > 0 {
        return Ok(caps.vram_total_bytes);
    }
    Err(PlanError::UnknownMemory(format!(
        "stage {stage_index} device reports no VRAM capacity"
    )))
}

fn stage_weight_bytes(
    weight_bytes: u64,
    layers_in_stage: usize,
    num_layers: usize,
) -> Result<u64, PlanError> {
    let numerator = u128::from(weight_bytes)
        .checked_mul(layers_in_stage as u128)
        .ok_or_else(|| {
            PlanError::InsufficientMemory(format!(
                "stage weight bytes overflow u128 for {weight_bytes} total weight bytes"
            ))
        })?;
    let stage_weight = numerator.div_ceil(num_layers as u128);
    u64::try_from(stage_weight).map_err(|_| {
        PlanError::InsufficientMemory(format!("stage weight bytes {stage_weight} exceed u64"))
    })
}

fn require_kv_blocks(
    stage_index: usize,
    available: usize,
    required: usize,
) -> Result<usize, PlanError> {
    if available < required {
        return Err(PlanError::InsufficientMemory(format!(
            "stage {stage_index} has {available} KV blocks but requires {required}"
        )));
    }
    Ok(available)
}

#[cfg(test)]
mod tests;
