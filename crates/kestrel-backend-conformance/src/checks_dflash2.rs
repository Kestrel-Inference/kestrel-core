// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_dim;
use kestrel_backend::{Buffer, Context, Plugin, Stream, TopkArgs};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32};
use kestrel_model_dflash2_ext::{
    Dflash2AttentionArgs, Dflash2ConvArgs, Dflash2Ops, Dflash2SelectorArgs,
};

use crate::dtype::{decode_u32, encode_u32};
use crate::golden_dflash2::{
    Dflash2AttentionGeometry, Dflash2AttentionInputs, Dflash2ConvGeometry, Dflash2SelectorInputs,
    dflash2_attention_golden, dflash2_conv_golden, dflash2_selector_golden, topk_golden,
};
use crate::harness::{
    SKIP_PREFIX, allocate, allocation_bytes, check_u32_equal, compare_close, dense_view,
    download_buffer, download_f32, is_unsupported_error, open_session, prepare_host_weight,
    representable_values, run_for_dtypes, skipped_detail, sync, upload_bytes, upload_f32,
};

fn verify_conv(ops: &Dflash2Ops, ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let tokens = 8usize;
    let hidden = 32usize;
    let group = 16usize;
    let kernel = 2usize;
    let block = 4usize;
    let delta_width = 2 * kernel * (hidden / group);
    let input = representable_values(3, tokens * hidden);
    let delta = representable_values(5, tokens * delta_width);
    let base = representable_values(7, 2 * kernel * hidden);
    let input_buffer = upload_f32(ctx, stream, &input, dtype)?;
    let delta_buffer = upload_f32(ctx, stream, &delta, dtype)?;
    let base_buffer = upload_f32(ctx, stream, &base, dtype)?;
    let out_buffer = ctx
        .alloc_buffer(allocation_bytes(&[tokens as u64, hidden as u64], dtype)?)
        .map_err(|error| format!("alloc dflash2_conv out failed: {error}"))?;
    for side in 0u32..2 {
        let geometry = Dflash2ConvGeometry {
            tokens,
            hidden,
            group_size: group,
            kernel,
            block_size: block,
            side: side as usize,
        };
        let expected = dflash2_conv_golden(&geometry, &input, &delta, &base);
        let base_kernel = if side == 0 {
            dense_view(&base_buffer, dtype, &[2, kernel as u64, hidden as u64])?
        } else {
            dense_view(&base_buffer, dtype, &[(2 * kernel * hidden) as u64])?
        };
        ops.dflash2_conv(
            ctx,
            stream,
            &Dflash2ConvArgs {
                input: dense_view(&input_buffer, dtype, &[tokens as u64, hidden as u64])?,
                delta: dense_view(&delta_buffer, dtype, &[tokens as u64, delta_width as u64])?,
                base_kernel,
                out: dense_view(&out_buffer, dtype, &[tokens as u64, hidden as u64])?,
                hidden_size: fixture_dim(hidden),
                group_size: fixture_dim(group),
                kernel_size: fixture_dim(kernel),
                block_size: fixture_dim(block),
                side,
            },
        )
        .map_err(|error| format!("dflash2_conv side {side} failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
        compare_close(
            &actual,
            &expected,
            dtype,
            &format!("dflash2_conv side {side}"),
        )?;
    }
    Ok(())
}

fn verify_attention(
    ops: &Dflash2Ops,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let geometry = Dflash2AttentionGeometry {
        q_heads: 4,
        kv_heads: 2,
        head_dim: 2,
        ring_size: 8,
        block_size: 2,
        window_left: 3,
    };
    let tokens = geometry.block_size;
    let q = representable_values(11, tokens * geometry.q_heads * geometry.head_dim);
    let cache_len = geometry.ring_size * geometry.kv_heads * geometry.head_dim;
    let k_cache = representable_values(13, cache_len);
    let v_cache = representable_values(17, cache_len);
    let scale = 0.5_f32;
    let q_buffer = upload_f32(ctx, stream, &q, dtype)?;
    let k_buffer = upload_f32(ctx, stream, &k_cache, dtype)?;
    let v_buffer = upload_f32(ctx, stream, &v_cache, dtype)?;
    let out_buffer = ctx
        .alloc_buffer(allocation_bytes(
            &[
                tokens as u64,
                geometry.q_heads as u64,
                geometry.head_dim as u64,
            ],
            dtype,
        )?)
        .map_err(|error| format!("alloc dflash2_attention out failed: {error}"))?;
    for positions in [vec![10u32, 11], vec![1, 2]] {
        let position_buffer = upload_bytes(ctx, stream, &encode_u32(&positions))?;
        let expected = dflash2_attention_golden(
            &geometry,
            &Dflash2AttentionInputs {
                q: &q,
                k_cache: &k_cache,
                v_cache: &v_cache,
                positions: &positions,
                softmax_scale: f64::from(scale),
            },
        );
        ops.dflash2_attention(
            ctx,
            stream,
            &Dflash2AttentionArgs {
                q: dense_view(
                    &q_buffer,
                    dtype,
                    &[
                        tokens as u64,
                        geometry.q_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                k_cache: dense_view(
                    &k_buffer,
                    dtype,
                    &[
                        geometry.ring_size as u64,
                        geometry.kv_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                v_cache: dense_view(
                    &v_buffer,
                    dtype,
                    &[
                        geometry.ring_size as u64,
                        geometry.kv_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                out: dense_view(
                    &out_buffer,
                    dtype,
                    &[
                        tokens as u64,
                        geometry.q_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                positions: dense_view(&position_buffer, KESTREL_DTYPE_UINT32, &[tokens as u64])?,
                softmax_scale: scale,
                window_left: u32::try_from(geometry.window_left)
                    .map_err(|_| "DFlash window exceeds u32")?,
                ring_size: fixture_dim(geometry.ring_size),
                num_q_heads: fixture_dim(geometry.q_heads),
                num_kv_heads: fixture_dim(geometry.kv_heads),
                head_dim: fixture_dim(geometry.head_dim),
                block_size: fixture_dim(geometry.block_size),
            },
        )
        .map_err(|error| format!("dflash2_attention {positions:?} failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
        compare_close(
            &actual,
            &expected,
            dtype,
            &format!("dflash2_attention positions {positions:?}"),
        )?;
    }
    Ok(())
}

fn verify_topk(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let rows = 3usize;
    let vocab = 8usize;
    let k = 3usize;
    let logits = vec![
        0.5, 2.0, 0.5, 2.0, 1.5, -1.0, 1.5, 0.25, // ties: 1/3 for 2.0, 4/6 for 1.5
        -2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, // increasing by id
        0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, // all equal
    ];
    let (expected_indices, _expected_f32, expected_values) = topk_golden(&logits, rows, vocab, k);
    let logits_buffer = upload_f32(ctx, stream, &logits, dtype)?;
    let indices_buffer = ctx
        .alloc_buffer(allocation_bytes(
            &[rows as u64, k as u64],
            KESTREL_DTYPE_UINT32,
        )?)
        .map_err(|error| format!("alloc topk indices failed: {error}"))?;
    let values_buffer = ctx
        .alloc_buffer(allocation_bytes(
            &[rows as u64, k as u64],
            KESTREL_DTYPE_F32,
        )?)
        .map_err(|error| format!("alloc topk values failed: {error}"))?;
    ctx.topk(
        stream,
        &TopkArgs {
            logits: dense_view(&logits_buffer, dtype, &[rows as u64, vocab as u64])?,
            out_indices: dense_view(
                &indices_buffer,
                KESTREL_DTYPE_UINT32,
                &[rows as u64, k as u64],
            )?,
            out_values: Some(dense_view(
                &values_buffer,
                KESTREL_DTYPE_F32,
                &[rows as u64, k as u64],
            )?),
            rows: fixture_dim(rows),
            vocab: fixture_dim(vocab),
            k: fixture_dim(k),
        },
    )
    .map_err(|error| format!("topk failed: {error}"))?;
    sync(stream)?;
    let actual_indices = decode_u32(&download_buffer(ctx, stream, &indices_buffer)?)?;
    check_u32_equal(&actual_indices, &expected_indices, "topk indices")?;
    let actual_values = download_f32(ctx, stream, &values_buffer, KESTREL_DTYPE_F32)?;
    compare_close(
        &actual_values,
        &expected_values,
        KESTREL_DTYPE_F32,
        "topk values",
    )?;

    ctx.topk(
        stream,
        &TopkArgs {
            logits: dense_view(&logits_buffer, dtype, &[rows as u64, vocab as u64])?,
            out_indices: dense_view(
                &indices_buffer,
                KESTREL_DTYPE_UINT32,
                &[rows as u64, k as u64],
            )?,
            out_values: None,
            rows: fixture_dim(rows),
            vocab: fixture_dim(vocab),
            k: fixture_dim(k),
        },
    )
    .map_err(|error| format!("topk optional values failed: {error}"))?;
    sync(stream)?;
    let actual_indices = decode_u32(&download_buffer(ctx, stream, &indices_buffer)?)?;
    check_u32_equal(&actual_indices, &expected_indices, "topk optional indices")?;

    verify_wide_topk(ctx, stream, dtype)
}

fn verify_wide_topk(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let wide_vocab = 248320usize;
    let wide_rows = 2usize;
    let wide_k = 16usize;
    let wide_logits = representable_values(31, wide_rows * wide_vocab);
    let (expected_wide_indices, _, expected_wide_values) =
        topk_golden(&wide_logits, wide_rows, wide_vocab, wide_k);
    let wide_logits_buffer = upload_f32(ctx, stream, &wide_logits, dtype)?;
    let wide_indices_buffer = ctx
        .alloc_buffer(allocation_bytes(
            &[wide_rows as u64, wide_k as u64],
            KESTREL_DTYPE_UINT32,
        )?)
        .map_err(|error| format!("alloc wide topk indices failed: {error}"))?;
    let wide_values_buffer = ctx
        .alloc_buffer(allocation_bytes(
            &[wide_rows as u64, wide_k as u64],
            KESTREL_DTYPE_F32,
        )?)
        .map_err(|error| format!("alloc wide topk values failed: {error}"))?;
    ctx.topk(
        stream,
        &TopkArgs {
            logits: dense_view(
                &wide_logits_buffer,
                dtype,
                &[wide_rows as u64, wide_vocab as u64],
            )?,
            out_indices: dense_view(
                &wide_indices_buffer,
                KESTREL_DTYPE_UINT32,
                &[wide_rows as u64, wide_k as u64],
            )?,
            out_values: Some(dense_view(
                &wide_values_buffer,
                KESTREL_DTYPE_F32,
                &[wide_rows as u64, wide_k as u64],
            )?),
            rows: fixture_dim(wide_rows),
            vocab: fixture_dim(wide_vocab),
            k: fixture_dim(wide_k),
        },
    )
    .map_err(|error| format!("wide topk failed: {error}"))?;
    sync(stream)?;
    let actual_wide_indices = decode_u32(&download_buffer(ctx, stream, &wide_indices_buffer)?)?;
    check_u32_equal(
        &actual_wide_indices,
        &expected_wide_indices,
        "wide topk indices",
    )?;
    let actual_wide_values = download_f32(ctx, stream, &wide_values_buffer, KESTREL_DTYPE_F32)?;
    compare_close(
        &actual_wide_values,
        &expected_wide_values,
        KESTREL_DTYPE_F32,
        "wide topk values",
    )
}

struct SelectorBuffers {
    hidden: Buffer,
    candidates: Buffer,
    unary: Buffer,
    proposals: Buffer,
    out_q: Buffer,
}

fn verify_selector(
    ops: &Dflash2Ops,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let rows = 3usize;
    let topk = 3usize;
    let rank = 2usize;
    let vocab = 5usize;
    let anchor_id = 1usize;
    let hidden = representable_values(21, rows * rank);
    let candidates = vec![0_u32, 1, 2, 2, 3, 4, 4, 1, 0];
    let unary = representable_values(23, rows * topk);
    let pred_values = representable_values(25, vocab * rank);
    let succ_values = representable_values(27, vocab * rank);
    let pred_weight = prepare_host_weight(ctx, dtype, &[vocab as u64, rank as u64], &pred_values)?;
    let succ_weight = prepare_host_weight(ctx, dtype, &[vocab as u64, rank as u64], &succ_values)?;
    let buffers = SelectorBuffers::upload(
        ctx,
        stream,
        dtype,
        [&hidden, &unary],
        &candidates,
        [rows, topk],
    )?;
    let uniforms_values = [0.31_f32, 0.72, 0.13];
    let uniforms_buffer = upload_f32(ctx, stream, &uniforms_values, KESTREL_DTYPE_F32)?;
    let random = Some(uniforms_values.as_slice());
    let cases = [
        (0.0_f32, None, false, "greedy"),
        (1.0_f32, random, true, "sampling"),
        (0.5_f32, random, true, "sampling cold"),
        (1.0_f32, random, false, "sampling optional q"),
    ];
    for (temperature, uniforms, with_q, label) in cases {
        let inputs = Dflash2SelectorInputs {
            hidden_proj: &hidden,
            candidate_ids: &candidates,
            unary_logits: &unary,
            predecessor_codebook: &pred_values,
            successor_codebook: &succ_values,
            uniforms,
            anchor_id,
            temperature,
            rows,
            topk,
            rank,
        };
        let (expected_proposals, expected_q) = dflash2_selector_golden(&inputs);
        ops.dflash2_selector(
            ctx,
            stream,
            &Dflash2SelectorArgs {
                hidden_proj: dense_view(&buffers.hidden, dtype, &[rows as u64, rank as u64])?,
                candidate_ids: dense_view(
                    &buffers.candidates,
                    KESTREL_DTYPE_UINT32,
                    &[rows as u64, topk as u64],
                )?,
                unary_logits: dense_view(
                    &buffers.unary,
                    KESTREL_DTYPE_F32,
                    &[rows as u64, topk as u64],
                )?,
                predecessor_codebook: &pred_weight,
                successor_codebook: &succ_weight,
                out_proposals: dense_view(
                    &buffers.proposals,
                    KESTREL_DTYPE_UINT32,
                    &[rows as u64],
                )?,
                out_q: if with_q {
                    Some(dense_view(
                        &buffers.out_q,
                        KESTREL_DTYPE_F32,
                        &[rows as u64, topk as u64],
                    )?)
                } else {
                    None
                },
                uniforms: if uniforms.is_some() {
                    Some(dense_view(
                        &uniforms_buffer,
                        KESTREL_DTYPE_F32,
                        &[rows as u64],
                    )?)
                } else {
                    None
                },
                anchor_id: fixture_dim(anchor_id),
                temperature,
                rows: fixture_dim(rows),
                topk: fixture_dim(topk),
                rank: fixture_dim(rank),
                vocab: fixture_dim(vocab),
            },
        )
        .map_err(|error| format!("dflash2_selector {label} failed: {error}"))?;
        sync(stream)?;
        let actual_proposals = decode_u32(&download_buffer(ctx, stream, &buffers.proposals)?)?;
        check_u32_equal(
            &actual_proposals,
            &expected_proposals,
            &format!("selector {label} proposals"),
        )?;
        if with_q {
            let actual_q = download_f32(ctx, stream, &buffers.out_q, KESTREL_DTYPE_F32)?;
            let expected_q_f64: Vec<f64> =
                expected_q.iter().map(|&value| f64::from(value)).collect();
            compare_close(
                &actual_q,
                &expected_q_f64,
                KESTREL_DTYPE_F32,
                &format!("selector {label} q"),
            )?;
        }
    }
    Ok(())
}

impl SelectorBuffers {
    fn upload(
        ctx: &Context,
        stream: &Stream,
        dtype: u32,
        [hidden, unary]: [&[f32]; 2],
        candidates: &[u32],
        [rows, topk]: [usize; 2],
    ) -> Result<Self, String> {
        Ok(Self {
            hidden: upload_f32(ctx, stream, hidden, dtype)?,
            candidates: upload_bytes(ctx, stream, &encode_u32(candidates))?,
            unary: upload_f32(ctx, stream, unary, KESTREL_DTYPE_F32)?,
            proposals: ctx
                .alloc_buffer(allocation_bytes(&[rows as u64], KESTREL_DTYPE_UINT32)?)
                .map_err(|error| format!("alloc selector proposals failed: {error}"))?,
            out_q: ctx
                .alloc_buffer(allocation_bytes(
                    &[rows as u64, topk as u64],
                    KESTREL_DTYPE_F32,
                )?)
                .map_err(|error| format!("alloc selector out_q failed: {error}"))?,
        })
    }
}

fn topk_available(ctx: &Context, stream: &Stream, dtype: u32) -> Result<bool, String> {
    let logits_buffer = allocate(ctx, allocation_bytes(&[0, 1], dtype)?)?;
    let indices_buffer = allocate(ctx, allocation_bytes(&[0, 1], KESTREL_DTYPE_UINT32)?)?;
    let logits = dense_view(&logits_buffer, dtype, &[0, 1])?;
    let out_indices = dense_view(&indices_buffer, KESTREL_DTYPE_UINT32, &[0, 1])?;
    match ctx.topk(
        stream,
        &TopkArgs {
            logits,
            out_indices,
            out_values: None,
            rows: 0,
            vocab: 1,
            k: 1,
        },
    ) {
        Ok(()) => Ok(true),
        Err(error) if is_unsupported_error(&error) => Ok(false),
        Err(error) => Err(format!("topk probe failed: {error}")),
    }
}

pub(crate) fn dflash2_ops(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let ops = match Dflash2Ops::query(plugin) {
        Ok(ops) => ops,
        Err(error) if is_unsupported_error(&error) => {
            return Ok(skipped_detail(format!(
                "dflash2.ops extension unavailable: {error}"
            )));
        }
        Err(error) => return Err(format!("query dflash2.ops failed: {error}")),
    };
    let (context, stream) = open_session(plugin)?;
    let topk_present = dtypes
        .first()
        .copied()
        .map(|dtype| topk_available(&context, &stream, dtype))
        .transpose()?
        .unwrap_or(false);
    let detail = match run_for_dtypes(dtypes, |dtype| {
        verify_conv(&ops, &context, &stream, dtype)?;
        verify_attention(&ops, &context, &stream, dtype)?;
        if topk_present {
            verify_topk(&context, &stream, dtype)?;
        }
        verify_selector(&ops, &context, &stream, dtype)
    }) {
        Ok(detail) => detail,
        Err(detail) if detail.contains(SKIP_PREFIX) => return Ok(detail),
        Err(detail) => return Err(detail),
    };
    let topk_detail = if topk_present {
        "topk"
    } else {
        "topk skipped: topk core op unavailable"
    };
    Ok(format!(
        "dflash2 conv/attention + {topk_detail} + selector greedy/sampling OK; {detail}"
    ))
}
