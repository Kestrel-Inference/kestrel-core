pub const KESTREL_BACKEND_ABI_MAJOR: u32 = 1;
pub const KESTREL_BACKEND_ABI_MINOR: u32 = 0;
pub const KESTREL_BACKEND_API_SIZE: u32 = 400;
pub const KESTREL_EXTENSION_INFO_SIZE: u32 = 24;
pub const KESTREL_DEVICE_CAPS_VERSION: u32 = 1;
pub const KESTREL_MAX_TENSOR_RANK: u32 = 4;

pub type KestrelStatus = u32;

pub const KESTREL_OK: KestrelStatus = 0;
pub const KESTREL_ERR_INVALID_ARG: KestrelStatus = 1;
pub const KESTREL_ERR_UNSUPPORTED: KestrelStatus = 2;
pub const KESTREL_ERR_OUT_OF_MEMORY: KestrelStatus = 3;
pub const KESTREL_ERR_DEVICE: KestrelStatus = 4;
pub const KESTREL_ERR_CANCELLED: KestrelStatus = 5;
pub const KESTREL_ERR_ABORTED: KestrelStatus = 6;
pub const KESTREL_ERR_INTERNAL: KestrelStatus = 7;
pub const KESTREL_ERR_NOT_FOUND: KestrelStatus = 8;
pub const KESTREL_ERR_BUFFER_TOO_SMALL: KestrelStatus = 9;

pub type KestrelDType = u32;

pub const KESTREL_DTYPE_UNKNOWN: KestrelDType = 0;
pub const KESTREL_DTYPE_F32: KestrelDType = 1;
pub const KESTREL_DTYPE_F16: KestrelDType = 2;
pub const KESTREL_DTYPE_BF16: KestrelDType = 3;
pub const KESTREL_DTYPE_FP8_E4M3: KestrelDType = 4;
pub const KESTREL_DTYPE_FP8_E5M2: KestrelDType = 5;
pub const KESTREL_DTYPE_INT8: KestrelDType = 6;
pub const KESTREL_DTYPE_UINT8: KestrelDType = 7;
pub const KESTREL_DTYPE_INT32: KestrelDType = 8;
pub const KESTREL_DTYPE_UINT32: KestrelDType = 9;
pub const KESTREL_DTYPE_INT64: KestrelDType = 10;
pub const KESTREL_DTYPE_UINT64: KestrelDType = 11;
pub const KESTREL_DTYPE_INT4: KestrelDType = 12;
pub const KESTREL_DTYPE_UINT4: KestrelDType = 13;
pub const KESTREL_DTYPE_NVFP4: KestrelDType = 14;
pub const KESTREL_DTYPE_MXFP4: KestrelDType = 15;
pub const KESTREL_DTYPE_MXFP8: KestrelDType = 16;

pub const fn dtype_bit(dtype: u32) -> u64 {
    1u64 << dtype
}

pub const KESTREL_QUANT_NONE: u32 = 0;
pub const KESTREL_QUANT_PER_TENSOR: u32 = 1;
pub const KESTREL_QUANT_PER_CHANNEL: u32 = 2;
pub const KESTREL_QUANT_PER_GROUP: u32 = 3;
pub const KESTREL_QUANT_BLOCK_SCALED: u32 = 4;
pub const KESTREL_QUANT_GGUF_Q4_0: u32 = 5;
pub const KESTREL_QUANT_GGUF_Q4_1: u32 = 6;
pub const KESTREL_QUANT_GGUF_Q5_0: u32 = 7;
pub const KESTREL_QUANT_GGUF_Q5_1: u32 = 8;
pub const KESTREL_QUANT_GGUF_Q8_0: u32 = 9;
pub const KESTREL_QUANT_GGUF_Q8_1: u32 = 10;
pub const KESTREL_QUANT_GGUF_Q2_K: u32 = 11;
pub const KESTREL_QUANT_GGUF_Q3_K: u32 = 12;
pub const KESTREL_QUANT_GGUF_Q4_K: u32 = 13;
pub const KESTREL_QUANT_GGUF_Q5_K: u32 = 14;
pub const KESTREL_QUANT_GGUF_Q6_K: u32 = 15;
pub const KESTREL_QUANT_GGUF_Q8_K: u32 = 16;
pub const KESTREL_QUANT_GGUF_IQ4_NL: u32 = 17;
pub const KESTREL_QUANT_GGUF_IQ4_XS: u32 = 18;
pub const KESTREL_QUANT_MXFP4: u32 = 19;
pub const KESTREL_QUANT_MXFP8_E4M3: u32 = 20;
pub const KESTREL_QUANT_MXFP8_E5M2: u32 = 21;
pub const KESTREL_QUANT_GGUF_IQ3_XXS: u32 = 22;
pub const KESTREL_QUANT_GGUF_IQ3_S: u32 = 23;
pub const KESTREL_QUANT_GGUF_IQ2_XXS: u32 = 24;
pub const KESTREL_QUANT_GGUF_IQ2_XS: u32 = 25;
pub const KESTREL_QUANT_GGUF_IQ2_S: u32 = 26;
pub const KESTREL_QUANT_GGUF_IQ1_S: u32 = 27;
pub const KESTREL_QUANT_GGUF_IQ1_M: u32 = 28;
pub const KESTREL_QUANT_NVFP4: u32 = 29;

pub const fn quant_bit(kind: u32) -> u64 {
    1u64 << kind
}

pub const KESTREL_QUANT_FLAG_ASYMMETRIC: u32 = 1 << 0;
pub const KESTREL_QUANT_FLAG_ZERO_POINT: u32 = 1 << 1;
pub const KESTREL_QUANT_FLAG_2D_BLOCK: u32 = 1 << 2;

pub const KESTREL_SOURCE_NONE: u32 = 0;
pub const KESTREL_SOURCE_HOST: u32 = 1;
pub const KESTREL_SOURCE_DEVICE: u32 = 2;

pub const KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE: u32 = 1 << 0;

pub const KESTREL_FEATURE_TENSOR_CORE: u64 = 1u64 << 0;
pub const KESTREL_FEATURE_ASYNC_COPY: u64 = 1u64 << 1;
pub const KESTREL_FEATURE_TMA: u64 = 1u64 << 2;
pub const KESTREL_FEATURE_GRAPH: u64 = 1u64 << 3;
pub const KESTREL_FEATURE_P2P: u64 = 1u64 << 4;
pub const KESTREL_FEATURE_UNIFIED_MEMORY: u64 = 1u64 << 5;
pub const KESTREL_FEATURE_COLLECTIVE: u64 = 1u64 << 6;
pub const KESTREL_FEATURE_FP8: u64 = 1u64 << 7;
pub const KESTREL_FEATURE_FP4: u64 = 1u64 << 8;
pub const KESTREL_FEATURE_PINNED_HOST: u64 = 1u64 << 9;

pub const KESTREL_ROPE_FLAG_INTERLEAVED: u32 = 1 << 0;
/// Caller asserts every `positions` entry is `< cos_sin_cache.shape[0]`.
pub const KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED: u32 = 1 << 1;
pub const KESTREL_ROPE_FLAG_SUPPORTED_MASK: u32 =
    KESTREL_ROPE_FLAG_INTERLEAVED | KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED;
/// Caller asserts every non-negative `slot_mapping` entry is
/// `< num_blocks * block_size`.
pub const KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED: u32 = 1 << 1;
pub const KESTREL_KV_WRITE_FLAG_SUPPORTED_MASK: u32 = KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED;
pub const KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED: u32 = 1 << 1;
pub const KESTREL_EMBEDDING_FLAG_SUPPORTED_MASK: u32 = KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED;
pub const KESTREL_ATTENTION_FLAG_CAUSAL: u32 = 1 << 0;
pub const KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED: u32 = 1 << 1;
pub const KESTREL_ATTENTION_FLAG_SUPPORTED_MASK: u32 =
    KESTREL_ATTENTION_FLAG_CAUSAL | KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED;
pub const KESTREL_MOE_FLAG_NORM_TOPK_PROB: u32 = 1 << 0;
pub const KESTREL_TENSOR_FLAG_NONE: u32 = 0;
