// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Context, Stream};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT8,
};
use kestrel_vision_ext::{
    GeluArgs, KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE,
    KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES, LayernormArgs, NormalizePatchifyArgs, Rope2dArgs,
    RowGatherArgs, ScatterEmbedArgs, SpatialMergeArgs, VarlenSdpaArgs, VisionOps,
};

use crate::dtype::encode_i32;
use crate::harness::{
    allocate, allocation_bytes, dense_view, expect_invalid_arg_status, expect_unsupported_status,
    representable_values, upload_bytes, upload_f32,
};

pub(crate) fn verify_validation(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    verify_normalize(ops, ctx, stream, dtype)?;
    verify_activations(ops, ctx, stream, dtype)?;
    verify_attention(ops, ctx, stream, dtype)?;
    verify_patch_indices(ops, ctx, stream, dtype)?;
    Ok(())
}

fn verify_normalize(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let bytes = vec![0u8; 24];
    let src_u8 = upload_bytes(ctx, stream, &bytes)?;
    let dst_float = allocate(ctx, allocation_bytes(&[1, 24], dtype)?)?;
    let dst_int = allocate(ctx, allocation_bytes(&[1, 24], KESTREL_DTYPE_INT32)?)?;
    let args = NormalizePatchifyArgs {
        src: dense_view(&src_u8, KESTREL_DTYPE_UINT8, &[1, 24])?,
        dst: dense_view(&dst_float, dtype, &[1, 24])?,
        mean: [0.5; 3],
        std: [0.5; 3],
        num_patches: 1,
        patch_size: 2,
        temporal_patch_size: 2,
        patch_dim: 24,
        flags: 4,
    };
    expect_invalid_arg_status("normalize_patchify flags", || {
        ops.normalize_patchify(ctx, stream, &args)
    })?;
    let args = NormalizePatchifyArgs {
        src: dense_view(&src_u8, KESTREL_DTYPE_UINT8, &[1, 24])?,
        dst: dense_view(&dst_float, dtype, &[1, 24])?,
        mean: [0.5; 3],
        std: [0.5; 3],
        num_patches: 1,
        patch_size: 2,
        temporal_patch_size: 2,
        patch_dim: 21,
        flags: 0,
    };
    expect_invalid_arg_status("normalize_patchify patch_dim", || {
        ops.normalize_patchify(ctx, stream, &args)
    })?;
    let args = NormalizePatchifyArgs {
        src: dense_view(&src_u8, KESTREL_DTYPE_UINT8, &[1, 24])?,
        dst: dense_view(&dst_int, KESTREL_DTYPE_INT32, &[1, 24])?,
        mean: [0.5; 3],
        std: [0.5; 3],
        num_patches: 1,
        patch_size: 2,
        temporal_patch_size: 2,
        patch_dim: 24,
        flags: 0,
    };
    expect_unsupported_status("normalize_patchify non-float dst", || {
        ops.normalize_patchify(ctx, stream, &args)
    })?;

    Ok(())
}

fn verify_activations(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let ln_input = upload_f32(ctx, stream, &representable_values(1, 8), dtype)?;
    let ln_weight = upload_f32(ctx, stream, &representable_values(2, 4), dtype)?;
    let mismatch_dtype = if dtype == KESTREL_DTYPE_F16 {
        KESTREL_DTYPE_F32
    } else {
        KESTREL_DTYPE_F16
    };
    let ln_bias_mismatch = upload_f32(ctx, stream, &representable_values(3, 4), mismatch_dtype)?;
    let ln_out = allocate(ctx, allocation_bytes(&[2, 4], dtype)?)?;
    let args = LayernormArgs {
        input: dense_view(&ln_input, dtype, &[2, 4])?,
        weight: dense_view(&ln_weight, dtype, &[4])?,
        bias: None,
        out: dense_view(&ln_out, dtype, &[2, 4])?,
        rows: 2,
        cols: 4,
        eps: -1.0,
    };
    expect_invalid_arg_status("layernorm negative eps", || {
        ops.layernorm(ctx, stream, &args)
    })?;
    let args = LayernormArgs {
        input: dense_view(&ln_input, dtype, &[2, 4])?,
        weight: dense_view(&ln_weight, dtype, &[4])?,
        bias: Some(dense_view(&ln_bias_mismatch, mismatch_dtype, &[4])?),
        out: dense_view(&ln_out, dtype, &[2, 4])?,
        rows: 2,
        cols: 4,
        eps: 1e-5,
    };
    expect_invalid_arg_status("layernorm bias dtype mismatch", || {
        ops.layernorm(ctx, stream, &args)
    })?;

    let gelu_input = upload_f32(ctx, stream, &representable_values(4, 4), dtype)?;
    let gelu_out = allocate(ctx, allocation_bytes(&[4], dtype)?)?;
    let args = GeluArgs {
        input: dense_view(&gelu_input, dtype, &[4])?,
        out: dense_view(&gelu_out, dtype, &[4])?,
        count: 4,
        flags: 2,
    };
    expect_invalid_arg_status("gelu flags", || ops.gelu(ctx, stream, &args))?;
    let args = GeluArgs {
        input: dense_view(&gelu_input, dtype, &[4])?,
        out: dense_view(&gelu_out, dtype, &[4])?,
        count: 3,
        flags: 0,
    };
    expect_invalid_arg_status("gelu count", || ops.gelu(ctx, stream, &args))?;
    let gelu_input_int = allocate(ctx, allocation_bytes(&[4], KESTREL_DTYPE_INT32)?)?;
    let args = GeluArgs {
        input: dense_view(&gelu_input_int, KESTREL_DTYPE_INT32, &[4])?,
        out: dense_view(&gelu_out, dtype, &[4])?,
        count: 4,
        flags: 0,
    };
    expect_unsupported_status("gelu non-float", || ops.gelu(ctx, stream, &args))?;

    Ok(())
}

fn verify_attention(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let rope_q = upload_f32(ctx, stream, &representable_values(5, 8), dtype)?;
    let rope_k = upload_f32(ctx, stream, &representable_values(6, 4), dtype)?;
    let rope_cos = upload_f32(ctx, stream, &[1.0f32; 2], KESTREL_DTYPE_F32)?;
    let rope_sin = upload_f32(ctx, stream, &[0.0f32; 2], KESTREL_DTYPE_F32)?;
    let args = Rope2dArgs {
        q: dense_view(&rope_q, dtype, &[2, 4])?,
        k: dense_view(&rope_k, dtype, &[2, 2])?,
        cos: dense_view(&rope_cos, KESTREL_DTYPE_F32, &[2, 1])?,
        sin: dense_view(&rope_sin, KESTREL_DTYPE_F32, &[2, 1])?,
        tokens: 2,
        num_q_heads: 1,
        num_kv_heads: 1,
        head_dim: 2,
        flags: 0,
    };
    expect_invalid_arg_status("rope_2d head_dim", || ops.rope_2d(ctx, stream, &args))?;
    let args = Rope2dArgs {
        q: dense_view(&rope_q, dtype, &[2, 4])?,
        k: dense_view(&rope_q, dtype, &[2, 4])?,
        cos: dense_view(&rope_cos, KESTREL_DTYPE_F32, &[2, 1])?,
        sin: dense_view(&rope_sin, KESTREL_DTYPE_F32, &[2, 1])?,
        tokens: 2,
        num_q_heads: 1,
        num_kv_heads: 1,
        head_dim: 4,
        flags: 0,
    };
    expect_invalid_arg_status("rope_2d q/k overlap", || ops.rope_2d(ctx, stream, &args))?;

    let sdpa_q = upload_f32(ctx, stream, &representable_values(7, 16), dtype)?;
    let sdpa_k = upload_f32(ctx, stream, &representable_values(8, 8), dtype)?;
    let sdpa_v = upload_f32(ctx, stream, &representable_values(9, 8), dtype)?;
    let bad_cu = upload_bytes(ctx, stream, &encode_i32(&[0, 2, 1, 4]))?;
    let good_cu = upload_bytes(ctx, stream, &encode_i32(&[0, 2, 4]))?;
    let sdpa_out = allocate(ctx, allocation_bytes(&[4, 4], dtype)?)?;
    let args = VarlenSdpaArgs {
        q: dense_view(&sdpa_q, dtype, &[4, 4])?,
        k: dense_view(&sdpa_k, dtype, &[4, 2])?,
        v: dense_view(&sdpa_v, dtype, &[4, 2])?,
        out: dense_view(&sdpa_out, dtype, &[4, 4])?,
        cu_seqlens: dense_view(&bad_cu, KESTREL_DTYPE_INT32, &[4])?,
        softmax_scale: 0.5,
        num_seqs: 3,
        num_q_heads: 2,
        num_kv_heads: 1,
        head_dim: 2,
        flags: 0,
    };
    expect_invalid_arg_status("varlen_sdpa cu monotonic", || {
        ops.varlen_sdpa(ctx, stream, &args)
    })?;
    let args = VarlenSdpaArgs {
        q: dense_view(&sdpa_q, dtype, &[4, 4])?,
        k: dense_view(&sdpa_k, dtype, &[4, 2])?,
        v: dense_view(&sdpa_v, dtype, &[4, 2])?,
        out: dense_view(&sdpa_q, dtype, &[4, 4])?,
        cu_seqlens: dense_view(&good_cu, KESTREL_DTYPE_INT32, &[3])?,
        softmax_scale: 0.5,
        num_seqs: 2,
        num_q_heads: 2,
        num_kv_heads: 1,
        head_dim: 2,
        flags: 0,
    };
    expect_invalid_arg_status("varlen_sdpa out alias", || {
        ops.varlen_sdpa(ctx, stream, &args)
    })?;

    Ok(())
}

fn verify_patch_indices(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let merge_input = upload_f32(ctx, stream, &representable_values(10, 24), dtype)?;
    let merge_out = allocate(ctx, allocation_bytes(&[2, 12], dtype)?)?;
    let bad_grid = upload_bytes(ctx, stream, &encode_i32(&[3, 4]))?;
    let good_grid = upload_bytes(ctx, stream, &encode_i32(&[2, 4]))?;
    let merge_cu = upload_bytes(ctx, stream, &encode_i32(&[0, 8]))?;
    let args = SpatialMergeArgs {
        input: dense_view(&merge_input, dtype, &[8, 3])?,
        output: dense_view(&merge_out, dtype, &[2, 12])?,
        grid_hw: dense_view(&bad_grid, KESTREL_DTYPE_INT32, &[1, 2])?,
        cu_seqlens: dense_view(&merge_cu, KESTREL_DTYPE_INT32, &[2])?,
        num_images: 1,
        num_patches: 8,
        hidden_size: 3,
        merge_size: 2,
        flags: 0,
    };
    expect_invalid_arg_status("spatial_merge grid", || {
        ops.spatial_merge(ctx, stream, &args)
    })?;
    let args = SpatialMergeArgs {
        input: dense_view(&merge_input, dtype, &[8, 3])?,
        output: dense_view(&merge_out, dtype, &[4, 6])?,
        grid_hw: dense_view(&good_grid, KESTREL_DTYPE_INT32, &[1, 2])?,
        cu_seqlens: dense_view(&merge_cu, KESTREL_DTYPE_INT32, &[2])?,
        num_images: 1,
        num_patches: 8,
        hidden_size: 3,
        merge_size: 2,
        flags: 0,
    };
    expect_invalid_arg_status("spatial_merge output shape", || {
        ops.spatial_merge(ctx, stream, &args)
    })?;

    let gather_src = upload_f32(ctx, stream, &representable_values(12, 12), dtype)?;
    let gather_dst = allocate(ctx, allocation_bytes(&[2, 3], dtype)?)?;
    let neg_indices = upload_bytes(ctx, stream, &encode_i32(&[1, -1]))?;
    let high_indices = upload_bytes(ctx, stream, &encode_i32(&[4, 0]))?;
    let args = RowGatherArgs {
        src: dense_view(&gather_src, dtype, &[4, 3])?,
        indices: dense_view(&neg_indices, KESTREL_DTYPE_INT32, &[2])?,
        dst: dense_view(&gather_dst, dtype, &[2, 3])?,
        flags: 0,
    };
    expect_invalid_arg_status("row_gather negative", || ops.row_gather(ctx, stream, &args))?;
    let args = RowGatherArgs {
        src: dense_view(&gather_src, dtype, &[4, 3])?,
        indices: dense_view(&high_indices, KESTREL_DTYPE_INT32, &[2])?,
        dst: dense_view(&gather_dst, dtype, &[2, 3])?,
        flags: KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE,
    };
    expect_invalid_arg_status("row_gather out of range", || {
        ops.row_gather(ctx, stream, &args)
    })?;

    let scatter_src = upload_f32(ctx, stream, &representable_values(13, 6), dtype)?;
    let scatter_dst = upload_f32(ctx, stream, &representable_values(14, 12), dtype)?;
    let dup_pos = upload_bytes(ctx, stream, &encode_i32(&[0, 2, 0]))?;
    let high_pos = upload_bytes(ctx, stream, &encode_i32(&[4, 0, 1]))?;
    let args = ScatterEmbedArgs {
        src: dense_view(&scatter_src, dtype, &[3, 2])?,
        positions: dense_view(&dup_pos, KESTREL_DTYPE_INT32, &[3])?,
        dst: dense_view(&scatter_dst, dtype, &[4, 2])?,
        count: 3,
        tokens: 4,
        hidden_size: 2,
        flags: 0,
    };
    expect_invalid_arg_status("scatter_embed duplicate", || {
        ops.scatter_embed(ctx, stream, &args)
    })?;
    let args = ScatterEmbedArgs {
        src: dense_view(&scatter_src, dtype, &[3, 2])?,
        positions: dense_view(&high_pos, KESTREL_DTYPE_INT32, &[3])?,
        dst: dense_view(&scatter_dst, dtype, &[4, 2])?,
        count: 3,
        tokens: 4,
        hidden_size: 2,
        flags: KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES,
    };
    expect_invalid_arg_status("scatter_embed out of range", || {
        ops.scatter_embed(ctx, stream, &args)
    })?;
    Ok(())
}
