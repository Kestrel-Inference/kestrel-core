// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_dim;
use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT8};
use kestrel_vision_ext::{
    GeluArgs, KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE, KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST,
    KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER, KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES,
    KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE, LayernormArgs, NormalizePatchifyArgs,
    Rope2dArgs, RowGatherArgs, ScatterEmbedArgs, SpatialMergeArgs, VarlenSdpaArgs, VisionOps,
};

use crate::checks_vision_validate::verify_validation;
use crate::dtype::encode_i32;
use crate::golden_vision::{
    gelu_golden, layernorm_golden, normalize_patchify_golden, rope_2d_golden, row_gather_golden,
    scatter_embed_golden, spatial_merge_golden, varlen_sdpa_golden,
};
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32, is_unsupported_error,
    open_session, representable_values, run_for_dtypes, skipped_detail, sync, upload_bytes,
    upload_f32,
};

fn verify_normalize_patchify(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let num_patches = 2usize;
    let patch_size = 2usize;
    let temporal = 2usize;
    let patch_dim = temporal * patch_size * patch_size * 3;
    let bytes: Vec<u8> = std::iter::successors(Some(11u8), |byte| Some(byte.wrapping_add(37)))
        .take(num_patches * patch_dim)
        .collect();
    let mean = [0.48145466f32, 0.4578275, 0.40821073];
    let std = [0.26862954f32, 0.261_302_6, 0.275_777_1];
    let src = upload_bytes(ctx, stream, &bytes)?;
    for flags in [
        0u32,
        KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST,
        KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER,
        KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST | KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER,
    ] {
        let dst = allocate(
            ctx,
            allocation_bytes(&[num_patches as u64, patch_dim as u64], dtype)?,
        )?;
        ops.normalize_patchify(
            ctx,
            stream,
            &NormalizePatchifyArgs {
                src: dense_view(
                    &src,
                    KESTREL_DTYPE_UINT8,
                    &[num_patches as u64, patch_dim as u64],
                )?,
                dst: dense_view(&dst, dtype, &[num_patches as u64, patch_dim as u64])?,
                mean,
                std,
                num_patches: fixture_dim(num_patches),
                patch_size: fixture_dim(patch_size),
                temporal_patch_size: fixture_dim(temporal),
                patch_dim: fixture_dim(patch_dim),
                flags,
            },
        )
        .map_err(|error| format!("normalize_patchify flags {flags} failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &dst, dtype)?;
        let expected = normalize_patchify_golden(
            &bytes,
            [num_patches, patch_size, temporal],
            mean,
            std,
            flags,
        );
        compare_close(
            &actual,
            &expected,
            dtype,
            &format!("normalize_patchify flags {flags}"),
        )?;
    }
    Ok(())
}

fn verify_layernorm(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let rows = 3usize;
    let cols = 6usize;
    let eps = 1e-5_f32;
    let input_values = representable_values(3, rows * cols);
    let weight_values = representable_values(5, cols);
    let bias_values = representable_values(7, cols);
    for with_bias in [false, true] {
        let input = upload_f32(ctx, stream, &input_values, dtype)?;
        let weight = upload_f32(ctx, stream, &weight_values, dtype)?;
        let bias = upload_f32(ctx, stream, &bias_values, dtype)?;
        let out = allocate(ctx, allocation_bytes(&[rows as u64, cols as u64], dtype)?)?;
        ops.layernorm(
            ctx,
            stream,
            &LayernormArgs {
                input: dense_view(&input, dtype, &[rows as u64, cols as u64])?,
                weight: dense_view(&weight, dtype, &[cols as u64])?,
                bias: if with_bias {
                    Some(dense_view(&bias, dtype, &[cols as u64])?)
                } else {
                    None
                },
                out: dense_view(&out, dtype, &[rows as u64, cols as u64])?,
                rows: fixture_dim(rows),
                cols: fixture_dim(cols),
                eps,
            },
        )
        .map_err(|error| format!("layernorm bias={with_bias} failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &out, dtype)?;
        let expected = layernorm_golden(
            &input_values,
            &weight_values,
            if with_bias { Some(&bias_values) } else { None },
            rows,
            cols,
            eps,
        );
        compare_close(
            &actual,
            &expected,
            dtype,
            &format!("layernorm bias={with_bias}"),
        )?;
    }
    // Exact in-place alias.
    let inplace = upload_f32(ctx, stream, &input_values, dtype)?;
    let weight = upload_f32(ctx, stream, &weight_values, dtype)?;
    let bias = upload_f32(ctx, stream, &bias_values, dtype)?;
    ops.layernorm(
        ctx,
        stream,
        &LayernormArgs {
            input: dense_view(&inplace, dtype, &[rows as u64, cols as u64])?,
            weight: dense_view(&weight, dtype, &[cols as u64])?,
            bias: Some(dense_view(&bias, dtype, &[cols as u64])?),
            out: dense_view(&inplace, dtype, &[rows as u64, cols as u64])?,
            rows: fixture_dim(rows),
            cols: fixture_dim(cols),
            eps,
        },
    )
    .map_err(|error| format!("layernorm in-place failed: {error}"))?;
    sync(stream)?;
    let actual = download_f32(ctx, stream, &inplace, dtype)?;
    let expected = layernorm_golden(
        &input_values,
        &weight_values,
        Some(&bias_values),
        rows,
        cols,
        eps,
    );
    compare_close(&actual, &expected, dtype, "layernorm in-place")
}

fn verify_gelu(ops: &VisionOps, ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let values = representable_values(9, 12);
    for tanh_approx in [false, true] {
        let flags = if tanh_approx { 1 } else { 0 };
        let input = upload_f32(ctx, stream, &values, dtype)?;
        let out = allocate(ctx, allocation_bytes(&[values.len() as u64], dtype)?)?;
        ops.gelu(
            ctx,
            stream,
            &GeluArgs {
                input: dense_view(&input, dtype, &[values.len() as u64])?,
                out: dense_view(&out, dtype, &[values.len() as u64])?,
                count: fixture_dim(values.len()),
                flags,
            },
        )
        .map_err(|error| format!("gelu tanh={tanh_approx} failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &out, dtype)?;
        let expected = gelu_golden(&values, tanh_approx);
        compare_close(
            &actual,
            &expected,
            dtype,
            &format!("gelu tanh={tanh_approx}"),
        )?;
    }
    Ok(())
}

fn verify_rope_2d(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let tokens = 2usize;
    let q_heads = 2usize;
    let k_heads = 1usize;
    let head_dim = 4usize;
    let half = head_dim / 2;
    let q_values = representable_values(11, tokens * q_heads * head_dim);
    let k_values = representable_values(13, tokens * k_heads * head_dim);
    let cos_values: Vec<f32> = (0..tokens * half)
        .map(|index| ((index * 5 + 1) % 13) as f32 * 0.1 - 0.6)
        .collect();
    let sin_values: Vec<f32> = (0..tokens * half)
        .map(|index| ((index * 3 + 2) % 11) as f32 * 0.1 - 0.5)
        .collect();
    for neox in [false, true] {
        let q = upload_f32(ctx, stream, &q_values, dtype)?;
        let k = upload_f32(ctx, stream, &k_values, dtype)?;
        let cos = upload_f32(ctx, stream, &cos_values, KESTREL_DTYPE_F32)?;
        let sin = upload_f32(ctx, stream, &sin_values, KESTREL_DTYPE_F32)?;
        ops.rope_2d(
            ctx,
            stream,
            &Rope2dArgs {
                q: dense_view(&q, dtype, &[tokens as u64, (q_heads * head_dim) as u64])?,
                k: dense_view(&k, dtype, &[tokens as u64, (k_heads * head_dim) as u64])?,
                cos: dense_view(&cos, KESTREL_DTYPE_F32, &[tokens as u64, half as u64])?,
                sin: dense_view(&sin, KESTREL_DTYPE_F32, &[tokens as u64, half as u64])?,
                tokens: fixture_dim(tokens),
                num_q_heads: fixture_dim(q_heads),
                num_kv_heads: fixture_dim(k_heads),
                head_dim: fixture_dim(head_dim),
                flags: if neox { 1 } else { 0 },
            },
        )
        .map_err(|error| format!("rope_2d neox={neox} failed: {error}"))?;
        sync(stream)?;
        let actual_q = download_f32(ctx, stream, &q, dtype)?;
        let actual_k = download_f32(ctx, stream, &k, dtype)?;
        let (expected_q, expected_k) = rope_2d_golden(
            &q_values,
            &k_values,
            crate::golden_vision::RotaryTables {
                cos: &cos_values,
                sin: &sin_values,
            },
            tokens,
            crate::golden_vision::AttentionHeads {
                num_q_heads: q_heads,
                num_kv_heads: k_heads,
                head_dim,
            },
            neox,
        );
        compare_close(
            &actual_q,
            &expected_q,
            dtype,
            &format!("rope_2d q neox={neox}"),
        )?;
        compare_close(
            &actual_k,
            &expected_k,
            dtype,
            &format!("rope_2d k neox={neox}"),
        )?;
    }
    Ok(())
}

fn verify_varlen_sdpa(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let cu = vec![0i32, 3, 3, 5];
    let total = 5usize;
    let nq = 4usize;
    let nkv = 2usize;
    let head_dim = 4usize;
    let scale = 0.5_f32;
    let q_values = representable_values(17, total * nq * head_dim);
    let k_values = representable_values(19, total * nkv * head_dim);
    let v_values = representable_values(23, total * nkv * head_dim);
    for causal in [false, true] {
        let q = upload_f32(ctx, stream, &q_values, dtype)?;
        let k = upload_f32(ctx, stream, &k_values, dtype)?;
        let v = upload_f32(ctx, stream, &v_values, dtype)?;
        let cu_buffer = upload_bytes(ctx, stream, &encode_i32(&cu))?;
        let out = allocate(
            ctx,
            allocation_bytes(&[total as u64, (nq * head_dim) as u64], dtype)?,
        )?;
        ops.varlen_sdpa(
            ctx,
            stream,
            &VarlenSdpaArgs {
                q: dense_view(&q, dtype, &[total as u64, (nq * head_dim) as u64])?,
                k: dense_view(&k, dtype, &[total as u64, (nkv * head_dim) as u64])?,
                v: dense_view(&v, dtype, &[total as u64, (nkv * head_dim) as u64])?,
                out: dense_view(&out, dtype, &[total as u64, (nq * head_dim) as u64])?,
                cu_seqlens: dense_view(&cu_buffer, KESTREL_DTYPE_INT32, &[cu.len() as u64])?,
                softmax_scale: scale,
                num_seqs: fixture_dim(cu.len() - 1),
                num_q_heads: fixture_dim(nq),
                num_kv_heads: fixture_dim(nkv),
                head_dim: fixture_dim(head_dim),
                flags: if causal { 1 } else { 0 },
            },
        )
        .map_err(|error| format!("varlen_sdpa causal={causal} failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &out, dtype)?;
        let expected = varlen_sdpa_golden(
            crate::golden_vision::AttentionInputs {
                q: &q_values,
                k: &k_values,
                v: &v_values,
            },
            &cu,
            crate::golden_vision::AttentionHeads {
                num_q_heads: nq,
                num_kv_heads: nkv,
                head_dim,
            },
            scale,
            causal,
        );
        compare_close(
            &actual,
            &expected,
            dtype,
            &format!("varlen_sdpa causal={causal}"),
        )?;
    }
    Ok(())
}

fn verify_spatial_merge(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let grids = vec![(4i32, 4i32), (2, 4)];
    let cu = vec![0i32, 16, 24];
    let grid_flat = vec![4i32, 4, 2, 4];
    let num_patches = 24usize;
    let hidden = 3usize;
    let merge = 2usize;
    let m2 = merge * merge;
    let total_merged = num_patches / m2;
    let input_values = representable_values(29, num_patches * hidden);
    let input = upload_f32(ctx, stream, &input_values, dtype)?;
    let grid = upload_bytes(ctx, stream, &encode_i32(&grid_flat))?;
    let cu_buffer = upload_bytes(ctx, stream, &encode_i32(&cu))?;
    for flags in [0u32, KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE] {
        let output = allocate(
            ctx,
            allocation_bytes(&[total_merged as u64, (hidden * m2) as u64], dtype)?,
        )?;
        ops.spatial_merge(
            ctx,
            stream,
            &SpatialMergeArgs {
                input: dense_view(&input, dtype, &[num_patches as u64, hidden as u64])?,
                output: dense_view(&output, dtype, &[total_merged as u64, (hidden * m2) as u64])?,
                grid_hw: dense_view(&grid, KESTREL_DTYPE_INT32, &[2, 2])?,
                cu_seqlens: dense_view(&cu_buffer, KESTREL_DTYPE_INT32, &[3])?,
                num_images: 2,
                num_patches: fixture_dim(num_patches),
                hidden_size: fixture_dim(hidden),
                merge_size: fixture_dim(merge),
                flags,
            },
        )
        .map_err(|error| format!("spatial_merge flags {flags} failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &output, dtype)?;
        let expected = spatial_merge_golden(&input_values, &grids, &cu, hidden, merge, flags);
        compare_close(
            &actual,
            &expected,
            dtype,
            &format!("spatial_merge flags {flags}"),
        )?;
    }
    Ok(())
}

fn verify_row_gather(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let rows = 4usize;
    let cols = 3usize;
    let src_values = representable_values(31, rows * cols);
    let src = upload_f32(ctx, stream, &src_values, dtype)?;
    let cases = [
        (vec![3i32, 0, 2, 1, 0, 3], 0u32),
        (
            vec![1i32, -1, 0, -5],
            KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE,
        ),
    ];
    for (indices, flags) in cases {
        let index_buffer = upload_bytes(ctx, stream, &encode_i32(&indices))?;
        let dst = allocate(
            ctx,
            allocation_bytes(&[indices.len() as u64, cols as u64], dtype)?,
        )?;
        ops.row_gather(
            ctx,
            stream,
            &RowGatherArgs {
                src: dense_view(&src, dtype, &[rows as u64, cols as u64])?,
                indices: dense_view(&index_buffer, KESTREL_DTYPE_INT32, &[indices.len() as u64])?,
                dst: dense_view(&dst, dtype, &[indices.len() as u64, cols as u64])?,
                flags,
            },
        )
        .map_err(|error| format!("row_gather flags {flags} failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &dst, dtype)?;
        let expected = row_gather_golden(
            &src_values,
            &indices,
            rows,
            cols,
            flags & KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE != 0,
        );
        compare_close(
            &actual,
            &expected,
            dtype,
            &format!("row_gather flags {flags}"),
        )?;
    }
    Ok(())
}

fn verify_scatter_embed(
    ops: &VisionOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let tokens = 5usize;
    let hidden = 3usize;
    let count = 3usize;
    let src_values = representable_values(35, count * hidden);
    let dst_init = representable_values(37, tokens * hidden);
    let cases = [
        (vec![1i32, -1, 3], 0u32),
        (
            vec![0i32, 2, 0],
            KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES,
        ),
    ];
    for (positions, flags) in cases {
        let src = upload_f32(ctx, stream, &src_values, dtype)?;
        let pos = upload_bytes(ctx, stream, &encode_i32(&positions))?;
        let dst = upload_f32(ctx, stream, &dst_init, dtype)?;
        ops.scatter_embed(
            ctx,
            stream,
            &ScatterEmbedArgs {
                src: dense_view(&src, dtype, &[count as u64, hidden as u64])?,
                positions: dense_view(&pos, KESTREL_DTYPE_INT32, &[count as u64])?,
                dst: dense_view(&dst, dtype, &[tokens as u64, hidden as u64])?,
                count: fixture_dim(count),
                tokens: fixture_dim(tokens),
                hidden_size: fixture_dim(hidden),
                flags,
            },
        )
        .map_err(|error| format!("scatter_embed flags {flags} failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &dst, dtype)?;
        let expected = scatter_embed_golden(&src_values, &positions, &dst_init, tokens, hidden);
        compare_close(
            &actual,
            &expected,
            dtype,
            &format!("scatter_embed flags {flags}"),
        )?;
    }
    Ok(())
}

pub(crate) fn vision_ops(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let ops = match VisionOps::query(plugin) {
        Ok(ops) => ops,
        Err(error) if is_unsupported_error(&error) => {
            return Ok(skipped_detail(format!(
                "kestrel.vision.ops extension unavailable: {error}"
            )));
        }
        Err(error) => return Err(format!("query kestrel.vision.ops failed: {error}")),
    };
    let (context, stream) = open_session(plugin)?;
    let detail = match run_for_dtypes(dtypes, |dtype| {
        verify_normalize_patchify(&ops, &context, &stream, dtype)?;
        verify_layernorm(&ops, &context, &stream, dtype)?;
        verify_gelu(&ops, &context, &stream, dtype)?;
        verify_rope_2d(&ops, &context, &stream, dtype)?;
        verify_varlen_sdpa(&ops, &context, &stream, dtype)?;
        verify_spatial_merge(&ops, &context, &stream, dtype)?;
        verify_row_gather(&ops, &context, &stream, dtype)?;
        verify_scatter_embed(&ops, &context, &stream, dtype)?;
        verify_validation(&ops, &context, &stream, dtype)
    }) {
        Ok(detail) => detail,
        Err(detail) if detail.contains("skipped: ") => return Ok(detail),
        Err(detail) => return Err(detail),
    };
    Ok(format!(
        "vision normalize_patchify/layernorm/gelu/rope_2d/varlen_sdpa/spatial_merge/row_gather/scatter_embed OK; {detail}"
    ))
}
