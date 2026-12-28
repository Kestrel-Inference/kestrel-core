// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod affine;
mod convert;
mod fingerprint;
mod fp8;
mod fp8_block;
mod gguf;
mod gguf_quant;
mod hf_quant;
mod mx;
mod nvfp4;
mod reader;
mod rotary;
pub use rotary::rotary_cache_values;

pub use affine::{
    W4_GROUP_SIZE, dequantize_w4_group32, dequantize_w8_per_channel, quantize_w4_group32,
    quantize_w8_per_channel, quantized_code_ties_even,
};
pub use convert::{
    append_f32_le_bytes_to_dtype, checked_f32, convert_tensor_bytes, decode_to_f32,
    dtype_size_bytes, encode_f32_values,
};
pub use fingerprint::SourceFingerprint;
pub use fp8::{
    f32_to_fp8_e4m3, f32_to_fp8_e5m2, fp8_e4m3_to_f32, fp8_e5m2_to_f32, rescale_fp8_e4m3_inplace,
};
pub use fp8_block::{
    dequantize_fp8_block_chunk_f32, dequantize_fp8_block_rows_f32, dequantize_fp8_block_to_f32,
    dequantize_fp8_block_values_f32, fp8_scale_bytes_to_f32, fp8_scale_dims, infer_fp8_block_size,
};
pub use gguf_quant::{
    GgufQuantError, GgufQuantType, dequantize_gguf_quant_f32, gguf_quant_block_info,
};
pub use hf_quant::{
    LinearQuantFormat, LinearQuantKeys, Nvfp4Part, detect_linear_quant,
    linear_effective_global_scale, nvfp4_canonical_from_slices, nvfp4_canonical_scale_overhead,
    nvfp4_concat_rows, nvfp4_packed_expert, nvfp4_select_rows, nvfp4_split_canonical_scales,
};
pub use mx::{MX_BLOCK_ELEMENTS, MxError, MxFormat};
pub use nvfp4::{
    NVFP4_E2M1_LUT, NVFP4_GLOBAL_SCALE_BYTES, NVFP4_GROUP_SIZE, dequantize_nvfp4_canonical_f32,
    dequantize_nvfp4_f32, dequantize_nvfp4_rows_f32, nvfp4_canonical_scales_bytes,
    nvfp4_data_bytes, nvfp4_e2m1_to_f32, nvfp4_effective_global_scale_ct,
    nvfp4_effective_global_scale_modelopt, nvfp4_global_scale_from_canonical, nvfp4_groups_per_row,
    nvfp4_row_dot_f32, nvfp4_scales_bytes, nvfp4_scales_with_global, quantize_nvfp4_canonical,
    split_nvfp4_scales_with_global,
};
pub use reader::{StorageInfo, WeightReader};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: u32,
    pub shape: Vec<u64>,
    pub data_len: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum WeightError {
    #[error("weight I/O error at {path}: {message}")]
    Io { path: String, message: String },
    #[error("invalid weight format at {path}: {message}")]
    InvalidFormat { path: String, message: String },
    #[error("missing weight tensor: {name}")]
    MissingTensor { name: String },
    #[error("unsupported weight dtype {dtype} for {context}")]
    UnsupportedDtype { dtype: u32, context: String },
    #[error("weight shape error: {0}")]
    Shape(String),
    #[error("weight conversion error: {0}")]
    Conversion(String),
}
