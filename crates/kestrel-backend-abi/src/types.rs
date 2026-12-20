use core::ffi::c_void;

use crate::consts::KESTREL_MAX_TENSOR_RANK;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelPlugin {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelContext {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelBuffer {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelHostBuffer {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelStream {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelEvent {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelGraph {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelPreparedWeight {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelExpertPool {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelQuantSchema {
    pub struct_size: u32,
    pub kind: u32,
    pub storage_dtype: u32,
    pub scale_dtype: u32,
    pub zero_point_dtype: u32,
    pub group_size: u32,
    pub flags: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelDataSource {
    pub struct_size: u32,
    pub kind: u32,
    pub host_data: *const c_void,
    pub host_bytes: u64,
    pub buffer: *mut KestrelBuffer,
    pub byte_offset: u64,
    pub byte_length: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelTensorView {
    pub struct_size: u32,
    pub dtype: u32,
    pub quant: KestrelQuantSchema,
    pub buffer: *mut KestrelBuffer,
    pub byte_offset: u64,
    pub rank: u32,
    pub flags: u32,
    pub shape: [u64; KESTREL_MAX_TENSOR_RANK as usize],
    pub strides: [u64; KESTREL_MAX_TENSOR_RANK as usize],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelWeightView {
    pub struct_size: u32,
    pub dtype: u32,
    pub quant: KestrelQuantSchema,
    pub rank: u32,
    pub flags: u32,
    pub shape: [u64; KESTREL_MAX_TENSOR_RANK as usize],
    pub strides: [u64; KESTREL_MAX_TENSOR_RANK as usize],
    pub data: KestrelDataSource,
    pub scales: KestrelDataSource,
    pub zero_points: KestrelDataSource,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelDeviceCaps {
    pub struct_size: u32,
    pub caps_version: u32,
    pub vendor: [u8; 32],
    pub device_name: [u8; 128],
    pub arch: [u8; 32],
    pub compute_major: u32,
    pub compute_minor: u32,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub memory_bandwidth_bytes_per_sec: u64,
    pub compute_units: u32,
    pub max_shared_mem_per_block: u32,
    pub warp_size: u32,
    pub concurrency_flags: u32,
    pub dtype_mask: u64,
    pub quant_mask: u64,
    pub feature_mask: u64,
    pub max_concurrency_hint: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelPluginInfo {
    pub struct_size: u32,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub device_count: u32,
    pub name: [u8; 64],
    pub plugin_version: [u8; 32],
    pub vendor: [u8; 32],
    pub arch: [u8; 32],
    pub feature_mask: u64,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelExtensionInfo {
    pub struct_size: u32,
    pub version: u32,
    pub vtable: *const c_void,
    pub vtable_size: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelEmbeddingArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub weight: *mut KestrelPreparedWeight,
    pub token_ids: KestrelTensorView,
    pub out: KestrelTensorView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelRmsNormArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub input: KestrelTensorView,
    pub weight: KestrelTensorView,
    pub out: KestrelTensorView,
    pub eps: f32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelAddArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub a: KestrelTensorView,
    pub b: KestrelTensorView,
    pub out: KestrelTensorView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelSiluMulArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub input: KestrelTensorView,
    pub out: KestrelTensorView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelRopeArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k: KestrelTensorView,
    pub positions: KestrelTensorView,
    pub cos_sin_cache: KestrelTensorView,
    pub rotary_dim: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelKvWriteArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub k_cache: KestrelTensorView,
    pub v_cache: KestrelTensorView,
    pub k: KestrelTensorView,
    pub v: KestrelTensorView,
    pub slot_mapping: KestrelTensorView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelAttentionArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k_cache: KestrelTensorView,
    pub v_cache: KestrelTensorView,
    pub out: KestrelTensorView,
    pub block_table: KestrelTensorView,
    pub seq_lens: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub softmax_scale: f32,
    pub sliding_window: i32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelGemmArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub a: KestrelTensorView,
    pub weight: *mut KestrelPreparedWeight,
    pub c: KestrelTensorView,
    pub bias: KestrelTensorView,
    pub alpha: f32,
    pub beta: f32,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelArgmaxArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub logits: KestrelTensorView,
    pub out_indices: KestrelTensorView,
    pub out_values: KestrelTensorView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelSampleArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub logits: KestrelTensorView,
    pub out_tokens: KestrelTensorView,
    pub temperatures: *const f32,
    pub top_p: *const f32,
    pub top_k: *const u32,
    pub seeds: *const u64,
    pub num_rows: u32,
    pub reserved0: u32,
    pub min_p: *const f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMoeForwardArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub hidden: KestrelTensorView,
    pub out: KestrelTensorView,
    pub router_weight: *mut KestrelPreparedWeight,
    pub expert_gate_up: *const *mut KestrelPreparedWeight,
    pub expert_down: *const *mut KestrelPreparedWeight,
    pub shared_gate_up: *mut KestrelPreparedWeight,
    pub shared_down: *mut KestrelPreparedWeight,
    pub shared_gate_weight: *mut KestrelPreparedWeight,
    pub num_experts: u32,
    pub top_k: u32,
    pub moe_intermediate_size: u32,
    pub shared_intermediate_size: u32,
    pub hidden_size: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelSigmoidMulArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub value: KestrelTensorView,
    pub gate: KestrelTensorView,
    pub out: KestrelTensorView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelTopkArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub logits: KestrelTensorView,
    pub out_indices: KestrelTensorView,
    pub out_values: KestrelTensorView,
    pub rows: u32,
    pub vocab: u32,
    pub k: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelHostQuantMatrix {
    pub struct_size: u32,
    pub quant_kind: u32,
    pub rows: u32,
    pub cols: u32,
    pub group_size: u32,
    pub reserved0: u32,
    pub cache_key: u64,
    pub data: *const c_void,
    pub scales: *const c_void,
    pub data_bytes: u64,
    pub scales_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelExpertUpload {
    pub struct_size: u32,
    pub slot: u32,
    pub gate_up: KestrelHostQuantMatrix,
    pub down: KestrelHostQuantMatrix,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMoeRouteArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub hidden: KestrelTensorView,
    pub router_weight: *mut KestrelPreparedWeight,
    pub selected_idx: KestrelTensorView,
    pub selected_prob: KestrelTensorView,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMoeForwardCachedArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub hidden: KestrelTensorView,
    pub out: KestrelTensorView,
    pub selected_idx: KestrelTensorView,
    pub selected_prob: KestrelTensorView,
    pub expert_slots: KestrelTensorView,
    pub shared_gate_up: *mut KestrelPreparedWeight,
    pub shared_down: *mut KestrelPreparedWeight,
    pub shared_gate_weight: *mut KestrelPreparedWeight,
    pub pool: *mut KestrelExpertPool,
    pub num_experts: u32,
    pub top_k: u32,
    pub moe_intermediate_size: u32,
    pub shared_intermediate_size: u32,
    pub hidden_size: u32,
    pub reserved0: u32,
}
