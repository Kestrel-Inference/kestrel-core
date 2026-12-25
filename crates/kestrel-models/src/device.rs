// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of_val;

use kestrel_backend::{
    AddArgs, Buffer, Context, EmbeddingArgs, GemmArgs, KvCacheWriteArgs, PagedAttentionArgs,
    PreparedWeight, RmsNormArgs, RopeArgs, SiluAndMulArgs, Stream, TensorView,
};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};

use crate::ModelError;
use crate::error::backend_error;

pub fn to_u64(value: usize, what: &str) -> Result<u64, ModelError> {
    u64::try_from(value).map_err(|_| ModelError::Backend(format!("{what} exceeds u64")))
}

pub fn to_u32(value: u64, what: &str) -> Result<u32, ModelError> {
    u32::try_from(value)
        .map_err(|_| ModelError::InvalidInput(format!("{what} {value} exceeds u32")))
}

pub fn checked_mul(left: u64, right: u64, context: &str) -> Result<u64, ModelError> {
    left.checked_mul(right)
        .ok_or_else(|| ModelError::Backend(format!("{context} overflows u64")))
}

pub fn shape_bytes(shape: &[u64], elem_size: u64) -> Result<u64, ModelError> {
    let elements = shape.iter().try_fold(1u64, |total, &dim| {
        total
            .checked_mul(dim)
            .ok_or_else(|| ModelError::Backend("tensor element count overflows u64".to_string()))
    })?;
    elements
        .checked_mul(elem_size)
        .ok_or_else(|| ModelError::Backend("tensor byte size overflows u64".to_string()))
}

pub fn alloc_shape(ctx: &Context, shape: &[u64], elem_size: u64) -> Result<Buffer, ModelError> {
    let bytes = shape_bytes(shape, elem_size)?;
    ctx.alloc_buffer(bytes).map_err(backend_error)
}

pub fn upload_bytes(ctx: &Context, stream: &Stream, bytes: &[u8]) -> Result<Buffer, ModelError> {
    let len = u64::try_from(bytes.len())
        .map_err(|_| ModelError::Backend("upload byte length exceeds u64".to_string()))?;
    let buffer = ctx.alloc_buffer(len).map_err(backend_error)?;
    if !bytes.is_empty() {
        ctx.copy_h2d(stream, bytes, &buffer, 0)
            .map_err(backend_error)?;
    }
    Ok(buffer)
}

pub fn upload_u32s(ctx: &Context, stream: &Stream, values: &[u32]) -> Result<Buffer, ModelError> {
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for &value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    upload_bytes(ctx, stream, &bytes)
}

pub fn upload_i32s(ctx: &Context, stream: &Stream, values: &[i32]) -> Result<Buffer, ModelError> {
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for &value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    upload_bytes(ctx, stream, &bytes)
}

pub fn f32s_to_ne_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for &value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    bytes
}

/// Bytes per 32-bit metadata word.
pub const WORD_BYTES: usize = 4;

/// Byte size of `count` 32-bit words, checking for overflow.
pub fn word_bytes(count: usize, what: &str) -> Result<u64, ModelError> {
    let bytes = count
        .checked_mul(WORD_BYTES)
        .ok_or_else(|| ModelError::Backend(format!("{what} byte size overflows usize")))?;
    u64::try_from(bytes).map_err(|_| ModelError::Backend(format!("{what} byte size exceeds u64")))
}

/// Allocates a device buffer holding `count` 32-bit words.
pub fn alloc_words(ctx: &Context, count: usize, what: &str) -> Result<Buffer, ModelError> {
    ctx.alloc_buffer(word_bytes(count, what)?)
        .map_err(backend_error)
}

/// Encodes 32-bit word values into `scratch`, reusing its allocation.
pub fn fill_words<T: Copy>(
    scratch: &mut Vec<u8>,
    values: &[T],
    encode: fn(T) -> [u8; WORD_BYTES],
) -> Result<(), ModelError> {
    let bytes = values
        .len()
        .checked_mul(WORD_BYTES)
        .ok_or_else(|| ModelError::Backend("input metadata size overflows".to_string()))?;
    if scratch.capacity() < bytes {
        let missing = bytes - scratch.capacity();
        scratch.try_reserve_exact(missing).map_err(|_| {
            ModelError::Backend("failed to allocate input upload scratch".to_string())
        })?;
    }
    scratch.clear();
    for &value in values {
        scratch.extend_from_slice(&encode(value));
    }
    Ok(())
}

/// Encodes 32-bit word values into `scratch` and uploads them to `dst`.
pub fn copy_words<T: Copy>(
    scratch: &mut Vec<u8>,
    ctx: &Context,
    stream: &Stream,
    values: &[T],
    encode: fn(T) -> [u8; WORD_BYTES],
    dst: &Buffer,
) -> Result<(), ModelError> {
    fill_words(scratch, values, encode)?;
    if scratch.is_empty() {
        return Ok(());
    }
    ctx.copy_h2d(stream, scratch, dst, 0).map_err(backend_error)
}

fn dense_view<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
) -> Result<TensorView<'a>, ModelError> {
    TensorView::dense(buffer, dtype, shape).map_err(backend_error)
}

pub struct LinearOp<'a> {
    pub input: &'a Buffer,
    pub weight: &'a PreparedWeight,
    pub bias: Option<&'a Buffer>,
    pub out: &'a Buffer,
    pub rows: u64,
    pub input_width: u64,
    pub output_width: u64,
}

pub fn gemm(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    op: &LinearOp<'_>,
) -> Result<(), ModelError> {
    gemm_beta(ctx, stream, dtype, op, 0.0)
}

pub fn gemm_beta(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    op: &LinearOp<'_>,
    beta: f32,
) -> Result<(), ModelError> {
    let a = dense_view(op.input, dtype, &[op.rows, op.input_width])?;
    let c = dense_view(op.out, dtype, &[op.rows, op.output_width])?;
    let bias = match op.bias {
        Some(buffer) => Some(dense_view(buffer, dtype, &[op.output_width])?),
        None => None,
    };
    let args = GemmArgs {
        a,
        weight: op.weight,
        c,
        bias,
        alpha: 1.0,
        beta,
    };
    ctx.gemm(stream, &args).map_err(backend_error)
}

pub struct EmbeddingOp<'a> {
    pub weight: &'a PreparedWeight,
    pub token_ids: &'a Buffer,
    pub out: &'a Buffer,
    pub rows: u64,
    pub hidden: u64,
}

pub fn embedding_lookup(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    op: &EmbeddingOp<'_>,
) -> Result<(), ModelError> {
    let token_ids = dense_view(op.token_ids, KESTREL_DTYPE_UINT32, &[op.rows])?;
    let out = dense_view(op.out, dtype, &[op.rows, op.hidden])?;
    let args = EmbeddingArgs {
        weight: op.weight,
        token_ids,
        out,
    };
    ctx.embedding_lookup(stream, &args).map_err(backend_error)
}

pub struct RmsNormOp<'a> {
    pub input: &'a Buffer,
    pub weight: &'a Buffer,
    pub out: &'a Buffer,
    pub rows: u64,
    pub hidden: u64,
    pub eps: f32,
}

pub fn rms_norm(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    op: &RmsNormOp<'_>,
) -> Result<(), ModelError> {
    let shape = [op.rows, op.hidden];
    let input = dense_view(op.input, dtype, &shape)?;
    let weight = dense_view(op.weight, dtype, &[op.hidden])?;
    let out = dense_view(op.out, dtype, &shape)?;
    let args = RmsNormArgs {
        input,
        weight,
        out,
        eps: op.eps,
    };
    ctx.rms_norm(stream, &args).map_err(backend_error)
}

pub struct AddOp<'a> {
    pub a: &'a Buffer,
    pub b: &'a Buffer,
    pub out: &'a Buffer,
    pub rows: u64,
    pub cols: u64,
}

pub fn add(ctx: &Context, stream: &Stream, dtype: u32, op: &AddOp<'_>) -> Result<(), ModelError> {
    let shape = [op.rows, op.cols];
    let a = dense_view(op.a, dtype, &shape)?;
    let b = dense_view(op.b, dtype, &shape)?;
    let out = dense_view(op.out, dtype, &shape)?;
    let args = AddArgs { a, b, out };
    ctx.add(stream, &args).map_err(backend_error)
}

pub struct SiluMulOp<'a> {
    pub input: &'a Buffer,
    pub out: &'a Buffer,
    pub rows: u64,
    pub width: u64,
}

pub fn silu_and_mul(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    op: &SiluMulOp<'_>,
) -> Result<(), ModelError> {
    let input_width = checked_mul(op.width, 2, "silu_and_mul input width")?;
    let input = dense_view(op.input, dtype, &[op.rows, input_width])?;
    let out = dense_view(op.out, dtype, &[op.rows, op.width])?;
    let args = SiluAndMulArgs { input, out };
    ctx.silu_and_mul(stream, &args).map_err(backend_error)
}

pub struct RopeOp<'a> {
    pub q: &'a Buffer,
    pub k: &'a Buffer,
    pub positions: &'a Buffer,
    pub cos_sin_cache: &'a Buffer,
    pub num_tokens: u64,
    pub num_q_heads: u64,
    pub num_kv_heads: u64,
    pub head_dim: u64,
    pub max_context: u64,
    pub rotary_dim: u32,
}

pub fn rope(ctx: &Context, stream: &Stream, dtype: u32, op: &RopeOp<'_>) -> Result<(), ModelError> {
    let q = dense_view(op.q, dtype, &[op.num_tokens, op.num_q_heads, op.head_dim])?;
    let k = dense_view(op.k, dtype, &[op.num_tokens, op.num_kv_heads, op.head_dim])?;
    let positions = dense_view(op.positions, KESTREL_DTYPE_UINT32, &[op.num_tokens])?;
    let cos_sin_cache = dense_view(
        op.cos_sin_cache,
        KESTREL_DTYPE_F32,
        &[op.max_context, op.head_dim],
    )?;
    let args = RopeArgs {
        q,
        k: Some(k),
        positions,
        cos_sin_cache,
        rotary_dim: op.rotary_dim,
        interleaved: false,
    };
    ctx.rope(stream, &args).map_err(backend_error)
}

pub struct KvWriteOp<'a> {
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
    pub k: &'a Buffer,
    pub v: &'a Buffer,
    pub slot_mapping: &'a Buffer,
    pub num_tokens: u64,
    pub num_kv_blocks: u64,
    pub block_size: u64,
    pub num_kv_heads: u64,
    pub head_dim: u64,
}

pub fn kv_cache_write(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    op: &KvWriteOp<'_>,
) -> Result<(), ModelError> {
    let cache_shape = [
        op.num_kv_blocks,
        op.block_size,
        op.num_kv_heads,
        op.head_dim,
    ];
    let token_shape = [op.num_tokens, op.num_kv_heads, op.head_dim];
    let k_cache = dense_view(op.k_cache, dtype, &cache_shape)?;
    let v_cache = dense_view(op.v_cache, dtype, &cache_shape)?;
    let k = dense_view(op.k, dtype, &token_shape)?;
    let v = dense_view(op.v, dtype, &token_shape)?;
    let slot_mapping = dense_view(op.slot_mapping, KESTREL_DTYPE_INT32, &[op.num_tokens])?;
    let args = KvCacheWriteArgs {
        k_cache,
        v_cache,
        k,
        v,
        slot_mapping,
    };
    ctx.kv_cache_write(stream, &args).map_err(backend_error)
}

pub struct AttentionOp<'a> {
    pub q: &'a Buffer,
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
    pub out: &'a Buffer,
    pub block_table: &'a Buffer,
    pub seq_lens: &'a Buffer,
    pub query_lens: Option<&'a Buffer>,
    pub num_tokens: u64,
    pub num_seqs: u64,
    pub max_blocks_per_seq: u64,
    pub num_kv_blocks: u64,
    pub block_size: u64,
    pub num_q_heads: u64,
    pub num_kv_heads: u64,
    pub head_dim: u64,
    pub softmax_scale: f32,
}

pub fn paged_attention(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    op: &AttentionOp<'_>,
) -> Result<(), ModelError> {
    let num_q_heads = to_u32(op.num_q_heads, "num_q_heads")?;
    let num_kv_heads = to_u32(op.num_kv_heads, "num_kv_heads")?;
    let head_dim = to_u32(op.head_dim, "head_dim")?;
    let block_size = to_u32(op.block_size, "block_size")?;
    let cache_shape = [
        op.num_kv_blocks,
        op.block_size,
        op.num_kv_heads,
        op.head_dim,
    ];
    let token_shape = [op.num_tokens, op.num_q_heads, op.head_dim];
    let q = dense_view(op.q, dtype, &token_shape)?;
    let out = dense_view(op.out, dtype, &token_shape)?;
    let k_cache = dense_view(op.k_cache, dtype, &cache_shape)?;
    let v_cache = dense_view(op.v_cache, dtype, &cache_shape)?;
    let block_table = dense_view(
        op.block_table,
        KESTREL_DTYPE_INT32,
        &[op.num_seqs, op.max_blocks_per_seq],
    )?;
    let seq_lens = dense_view(op.seq_lens, KESTREL_DTYPE_UINT32, &[op.num_seqs])?;
    let query_lens = match op.query_lens {
        Some(buffer) => Some(dense_view(buffer, KESTREL_DTYPE_UINT32, &[op.num_seqs])?),
        None => None,
    };
    let args = PagedAttentionArgs {
        q,
        k_cache,
        v_cache,
        out,
        block_table,
        seq_lens,
        query_lens,
        softmax_scale: op.softmax_scale,
        sliding_window: 0,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        causal: true,
    };
    if op.query_lens.is_some() {
        ctx.paged_attention_prefill(stream, &args)
            .map_err(backend_error)
    } else {
        ctx.paged_attention_decode(stream, &args)
            .map_err(backend_error)
    }
}
