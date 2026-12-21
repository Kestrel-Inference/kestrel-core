// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_dim;
use kestrel_backend::{
    Context, ExpertPool, ExpertPoolLayout, HostQuantKind, HostQuantMatrix, MoeForwardCachedArgs,
    MoeRouteArgs, Plugin, Stream, TensorView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32, KESTREL_QUANT_BLOCK_SCALED,
    KESTREL_QUANT_PER_CHANNEL,
};

use crate::checks_expert_pool_aux::verify_pool_and_cached;
use crate::checks_expert_pool_util::prepare_dense;
use crate::dtype::{decode_u32, encode_u32};
use crate::golden_expert_pool::{dense_values, moe_route_golden, quant_matrix};
use crate::harness::{
    allocate, allocation_bytes, alternative_float_dtype, check_f32_tolerance, check_u32_equal,
    dense_view, download_buffer, download_f32, expect_client_invalid_argument, open_session,
    run_for_dtypes, skipped_detail, sync, upload_bytes, upload_f32,
};

fn verify_route(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let tokens = 3usize;
    let hidden = 8usize;
    let experts = 3usize;
    let top_k = 2usize;
    let hidden_values: Vec<f32> = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // e0, then tie e1/e2 -> e1
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, // e2, then tie e0/e1 -> e0
        1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, // three-way tie -> e0, e1
    ];
    let mut router_values = vec![0.0f32; experts * hidden];
    for expert in 0..experts {
        router_values[expert * hidden + expert] = 1.0;
    }
    let router = prepare_dense(ctx, dtype, experts, hidden, &router_values)?;
    let hidden_buffer = upload_f32(ctx, stream, &hidden_values, dtype)?;
    let idx_buffer = allocate(
        ctx,
        allocation_bytes(&[tokens as u64, top_k as u64], KESTREL_DTYPE_UINT32)?,
    )?;
    let prob_buffer = allocate(
        ctx,
        allocation_bytes(&[tokens as u64, top_k as u64], KESTREL_DTYPE_F32)?,
    )?;

    for norm_topk in [false, true] {
        let label = format!("moe_route norm={norm_topk}");
        ctx.moe_route(
            stream,
            &kestrel_backend::MoeRouteArgs {
                hidden: dense_view(&hidden_buffer, dtype, &[tokens as u64, hidden as u64])?,
                router_weight: &router,
                selected_idx: dense_view(
                    &idx_buffer,
                    KESTREL_DTYPE_UINT32,
                    &[tokens as u64, top_k as u64],
                )?,
                selected_prob: dense_view(
                    &prob_buffer,
                    KESTREL_DTYPE_F32,
                    &[tokens as u64, top_k as u64],
                )?,
                num_experts: fixture_dim(experts),
                top_k: fixture_dim(top_k),
                hidden_size: fixture_dim(hidden),
                norm_topk_prob: norm_topk,
            },
        )
        .map_err(|error| format!("{label} failed: {error}"))?;
        sync(stream)?;
        let actual_idx = decode_u32(&download_buffer(ctx, stream, &idx_buffer)?)?;
        let actual_prob = download_f32(ctx, stream, &prob_buffer, KESTREL_DTYPE_F32)?;
        let expected = moe_route_golden(
            &hidden_values,
            [tokens, hidden],
            &router_values,
            experts,
            top_k,
            norm_topk,
        )?;
        check_u32_equal(&actual_idx, &expected.indices, &format!("{label} indices"))?;
        let expected_probs: Vec<f64> = expected
            .probs
            .iter()
            .map(|&value| f64::from(value))
            .collect();
        check_f32_tolerance(
            &actual_prob,
            &expected_probs,
            1e-4,
            1e-4,
            &format!("{label} probabilities"),
        )?;
    }

    let empty_hidden = upload_f32(ctx, stream, &[], dtype)?;
    let empty_idx = upload_bytes(ctx, stream, &encode_u32(&[]))?;
    let empty_prob = upload_f32(ctx, stream, &[], KESTREL_DTYPE_F32)?;
    ctx.moe_route(
        stream,
        &kestrel_backend::MoeRouteArgs {
            hidden: dense_view(&empty_hidden, dtype, &[0, hidden as u64])?,
            router_weight: &router,
            selected_idx: dense_view(&empty_idx, KESTREL_DTYPE_UINT32, &[0, top_k as u64])?,
            selected_prob: dense_view(&empty_prob, KESTREL_DTYPE_F32, &[0, top_k as u64])?,
            num_experts: fixture_dim(experts),
            top_k: fixture_dim(top_k),
            hidden_size: fixture_dim(hidden),
            norm_topk_prob: false,
        },
    )
    .map_err(|error| format!("moe_route zero tokens failed: {error}"))?;
    sync(stream)
}

fn verify_validation(
    plugin: &Plugin,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let layout = ExpertPoolLayout {
        gate_up_rows: 4,
        gate_up_cols: 4,
        down_rows: 4,
        down_cols: 2,
        quant_kind: HostQuantKind::W8PerChannel,
    };
    verify_layout(ctx, layout)?;
    let pool = ctx
        .create_expert_pool(1, layout)
        .map_err(|error| format!("create validation pool failed: {error}"))?;
    verify_upload(ctx, stream, &pool, layout)?;
    let foreign_ctx = plugin
        .open_context(0)
        .map_err(|error| format!("open foreign context failed: {error}"))?;
    let foreign_stream = foreign_ctx
        .create_stream()
        .map_err(|error| format!("create foreign stream failed: {error}"))?;
    let foreign_pool = foreign_ctx
        .create_expert_pool(1, layout)
        .map_err(|error| format!("create foreign pool failed: {error}"))?;
    verify_route_errors(ctx, stream, &foreign_stream, dtype)?;
    verify_cached_errors(ctx, stream, dtype, &pool, &foreign_pool)
}

fn verify_layout(ctx: &Context, layout: ExpertPoolLayout) -> Result<(), String> {
    for (bad_name, layout_value) in [
        (
            "create pool zero gate_up_rows",
            ExpertPoolLayout {
                gate_up_rows: 0,
                ..layout
            },
        ),
        (
            "create pool zero gate_up_cols",
            ExpertPoolLayout {
                gate_up_cols: 0,
                ..layout
            },
        ),
        (
            "create pool zero down_rows",
            ExpertPoolLayout {
                down_rows: 0,
                ..layout
            },
        ),
        (
            "create pool zero down_cols",
            ExpertPoolLayout {
                down_cols: 0,
                ..layout
            },
        ),
    ] {
        expect_client_invalid_argument(bad_name, ctx.create_expert_pool(1, layout_value))?;
    }
    let w4_bad_gate = ExpertPoolLayout {
        gate_up_rows: 4,
        gate_up_cols: 16,
        down_rows: 4,
        down_cols: 32,
        quant_kind: HostQuantKind::W4Group32,
    };
    expect_client_invalid_argument(
        "create W4 pool misaligned gate_up_cols",
        ctx.create_expert_pool(1, w4_bad_gate),
    )?;
    let w4_bad_down = ExpertPoolLayout {
        gate_up_rows: 4,
        gate_up_cols: 32,
        down_rows: 4,
        down_cols: 16,
        quant_kind: HostQuantKind::W4Group32,
    };
    expect_client_invalid_argument(
        "create W4 pool misaligned down_cols",
        ctx.create_expert_pool(1, w4_bad_down),
    )?;

    Ok(())
}

fn verify_upload(
    ctx: &Context,
    stream: &Stream,
    pool: &ExpertPool,
    layout: ExpertPoolLayout,
) -> Result<(), String> {
    let gate = quant_matrix(KESTREL_QUANT_PER_CHANNEL, 4, 4, 701)?;
    let down = quant_matrix(KESTREL_QUANT_PER_CHANNEL, 4, 2, 702)?;
    let good_gate = HostQuantMatrix {
        kind: HostQuantKind::W8PerChannel,
        rows: 4,
        cols: 4,
        cache_key: 1,
        data: &gate.data,
        scales: &gate.scales,
    };
    let good_down = HostQuantMatrix {
        kind: HostQuantKind::W8PerChannel,
        rows: 4,
        cols: 2,
        cache_key: 2,
        data: &down.data,
        scales: &down.scales,
    };
    expect_client_invalid_argument(
        "upload slot out of range",
        pool.upload(stream, 1, &good_gate, &good_down),
    )?;
    let bad_kind = HostQuantMatrix {
        kind: HostQuantKind::W4Group32,
        ..good_gate
    };
    expect_client_invalid_argument(
        "upload kind mismatch",
        pool.upload(stream, 0, &bad_kind, &good_down),
    )?;
    let bad_rows = HostQuantMatrix {
        rows: 5,
        ..good_gate
    };
    expect_client_invalid_argument(
        "upload shape mismatch",
        pool.upload(stream, 0, &bad_rows, &good_down),
    )?;
    let short_gate_data = HostQuantMatrix {
        data: &gate.data[..gate.data.len() - 1],
        ..good_gate
    };
    expect_client_invalid_argument(
        "upload short data",
        pool.upload(stream, 0, &short_gate_data, &good_down),
    )?;
    let short_down_scales = HostQuantMatrix {
        scales: &down.scales[..down.scales.len() - 1],
        ..good_down
    };
    expect_client_invalid_argument(
        "upload short scales",
        pool.upload(stream, 0, &good_gate, &short_down_scales),
    )?;
    let zero_pool = ctx
        .create_expert_pool(0, layout)
        .map_err(|error| format!("create zero-slot validation pool failed: {error}"))?;
    expect_client_invalid_argument(
        "upload into zero-slot pool",
        zero_pool.upload(stream, 0, &good_gate, &good_down),
    )?;

    Ok(())
}

fn verify_route_errors(
    ctx: &Context,
    stream: &Stream,
    foreign_stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    // moe_route facade validation paths.
    let hidden = 4usize;
    let experts = 3usize;
    let top_k = 2usize;
    let hidden_values = vec![1.0f32, 0.0, 0.0, 0.0];
    let mut router_values = vec![0.0f32; experts * hidden];
    for expert in 0..experts {
        router_values[expert * hidden + expert] = 1.0;
    }
    let router = prepare_dense(ctx, dtype, experts, hidden, &router_values)?;
    let hidden_buffer = upload_f32(ctx, stream, &hidden_values, dtype)?;
    let idx_buffer = allocate(
        ctx,
        allocation_bytes(&[1, top_k as u64], KESTREL_DTYPE_UINT32)?,
    )?;
    let prob_buffer = allocate(
        ctx,
        allocation_bytes(&[1, top_k as u64], KESTREL_DTYPE_F32)?,
    )?;
    let ok_hidden = || -> Result<TensorView<'_>, String> {
        dense_view(&hidden_buffer, dtype, &[1, hidden as u64])
    };
    let ok_idx = || -> Result<TensorView<'_>, String> {
        dense_view(&idx_buffer, KESTREL_DTYPE_UINT32, &[1, top_k as u64])
    };
    let ok_prob = || -> Result<TensorView<'_>, String> {
        dense_view(&prob_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64])
    };
    let valid = || -> Result<_, String> {
        Ok(MoeRouteArgs {
            hidden: ok_hidden()?,
            router_weight: &router,
            selected_idx: ok_idx()?,
            selected_prob: ok_prob()?,
            num_experts: fixture_dim(experts),
            top_k: fixture_dim(top_k),
            hidden_size: fixture_dim(hidden),
            norm_topk_prob: false,
        })
    };
    check_route_dims(ctx, stream, valid)?;
    expect_client_invalid_argument(
        "route wrong hidden shape",
        ctx.moe_route(
            stream,
            &MoeRouteArgs {
                hidden: dense_view(&hidden_buffer, dtype, &[1, 3])?,
                ..valid()?
            },
        ),
    )?;
    let uint32_hidden = upload_bytes(ctx, stream, &encode_u32(&[0, 1, 2, 3]))?;
    expect_client_invalid_argument(
        "route non-float hidden dtype",
        ctx.moe_route(
            stream,
            &MoeRouteArgs {
                hidden: dense_view(&uint32_hidden, KESTREL_DTYPE_UINT32, &[1, hidden as u64])?,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "route wrong selected_idx dtype",
        ctx.moe_route(
            stream,
            &MoeRouteArgs {
                selected_idx: dense_view(&idx_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64])?,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "route wrong selected_prob dtype",
        ctx.moe_route(
            stream,
            &MoeRouteArgs {
                selected_prob: dense_view(&prob_buffer, KESTREL_DTYPE_F16, &[1, top_k as u64])?,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "route wrong selected_idx shape",
        ctx.moe_route(
            stream,
            &MoeRouteArgs {
                selected_idx: dense_view(&idx_buffer, KESTREL_DTYPE_UINT32, &[1, 1])?,
                ..valid()?
            },
        ),
    )?;
    let short_router = prepare_dense(ctx, dtype, 2, hidden, &router_values[..2 * hidden])?;
    expect_client_invalid_argument(
        "route router_weight shape mismatch",
        ctx.moe_route(
            stream,
            &MoeRouteArgs {
                router_weight: &short_router,
                ..valid()?
            },
        ),
    )?;

    expect_client_invalid_argument(
        "route foreign stream",
        ctx.moe_route(foreign_stream, &valid()?),
    )?;
    Ok(())
}

fn check_route_dims<'a>(
    ctx: &Context,
    stream: &Stream,
    valid: impl Fn() -> Result<MoeRouteArgs<'a>, String>,
) -> Result<(), String> {
    let args = valid()?;
    for (label, num_experts, top_k_value, hidden_size) in [
        ("route zero num_experts", 0, args.top_k, args.hidden_size),
        ("route zero top_k", args.num_experts, 0, args.hidden_size),
        (
            "route top_k above num_experts",
            args.num_experts,
            4,
            args.hidden_size,
        ),
        ("route zero hidden_size", args.num_experts, args.top_k, 0),
    ] {
        expect_client_invalid_argument(
            label,
            ctx.moe_route(
                stream,
                &MoeRouteArgs {
                    num_experts,
                    top_k: top_k_value,
                    hidden_size,
                    ..valid()?
                },
            ),
        )?;
    }
    Ok(())
}

fn verify_cached_errors(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    pool: &ExpertPool,
    foreign_pool: &ExpertPool,
) -> Result<(), String> {
    let hidden = 4usize;
    let experts = 3usize;
    let top_k = 2usize;
    let hidden_values = vec![1.0f32, 0.0, 0.0, 0.0];
    let hidden_buffer = upload_f32(ctx, stream, &hidden_values, dtype)?;
    let ok_hidden = || -> Result<TensorView<'_>, String> {
        dense_view(&hidden_buffer, dtype, &[1, hidden as u64])
    };
    // moe_forward_cached facade validation paths.
    let out_buffer = allocate(ctx, allocation_bytes(&[1, hidden as u64], dtype)?)?;
    let alt_dtype = alternative_float_dtype(dtype)?;
    let alt_out_buffer = allocate(ctx, allocation_bytes(&[1, hidden as u64], alt_dtype)?)?;
    let idx_values = [1u32, 0u32];
    let prob_values = [0.5f32, 0.5f32];
    let selected_idx_buffer = upload_bytes(ctx, stream, &encode_u32(&idx_values))?;
    let selected_prob_buffer = upload_f32(ctx, stream, &prob_values, KESTREL_DTYPE_F32)?;
    let missing_slots = upload_bytes(ctx, stream, &encode_u32(&[u32::MAX, u32::MAX, u32::MAX]))?;
    let ok_out = || -> Result<TensorView<'_>, String> {
        dense_view(&out_buffer, dtype, &[1, hidden as u64])
    };
    let ok_sel_idx = || -> Result<TensorView<'_>, String> {
        dense_view(
            &selected_idx_buffer,
            KESTREL_DTYPE_UINT32,
            &[1, top_k as u64],
        )
    };
    let ok_sel_prob = || -> Result<TensorView<'_>, String> {
        dense_view(&selected_prob_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64])
    };
    let ok_slots = || -> Result<TensorView<'_>, String> {
        dense_view(&missing_slots, KESTREL_DTYPE_UINT32, &[experts as u64])
    };
    let valid = || -> Result<_, String> {
        Ok(MoeForwardCachedArgs {
            hidden: ok_hidden()?,
            out: ok_out()?,
            selected_idx: ok_sel_idx()?,
            selected_prob: ok_sel_prob()?,
            expert_slots: ok_slots()?,
            pool,
            shared_gate_up: None,
            shared_down: None,
            shared_gate_weight: None,
            moe_intermediate_size: 2,
            shared_intermediate_size: 0,
            num_experts: fixture_dim(experts),
            top_k: fixture_dim(top_k),
            hidden_size: fixture_dim(hidden),
        })
    };
    check_shared_experts(ctx, stream, dtype, valid)?;
    expect_client_invalid_argument(
        "cached out aliases hidden",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                out: ok_hidden()?,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "cached out dtype mismatch",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                out: dense_view(&alt_out_buffer, alt_dtype, &[1, hidden as u64])?,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "cached wrong expert_slots shape",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                expert_slots: dense_view(&missing_slots, KESTREL_DTYPE_UINT32, &[2])?,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "cached wrong selected_idx shape",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                selected_idx: dense_view(&selected_idx_buffer, KESTREL_DTYPE_UINT32, &[1, 1])?,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "cached wrong selected_prob shape",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                selected_prob: dense_view(&selected_prob_buffer, KESTREL_DTYPE_F32, &[1, 1])?,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "cached zero intermediate",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                moe_intermediate_size: 0,
                ..valid()?
            },
        ),
    )?;
    check_cached_pools(ctx, stream, valid, foreign_pool)
}

fn check_shared_experts<'a>(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    valid: impl Fn() -> Result<MoeForwardCachedArgs<'a>, String>,
) -> Result<(), String> {
    let hidden = 4usize;
    let shared_intermediate = 2usize;
    let shared_up_values = dense_values(2 * shared_intermediate, hidden, 401);
    let shared_down_values = dense_values(hidden, shared_intermediate, 402);
    let shared_gate_values = dense_values(1, hidden, 403);
    let shared_up = prepare_dense(
        ctx,
        dtype,
        2 * shared_intermediate,
        hidden,
        &shared_up_values,
    )?;
    let shared_down = prepare_dense(ctx, dtype, hidden, shared_intermediate, &shared_down_values)?;
    let shared_gate = prepare_dense(ctx, dtype, 1, hidden, &shared_gate_values)?;

    expect_client_invalid_argument(
        "cached unpaired shared_gate_up",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                shared_gate_up: Some(&shared_up),
                shared_intermediate_size: 2,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "cached unpaired shared_down",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                shared_down: Some(&shared_down),
                shared_intermediate_size: 2,
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "cached shared_gate_weight without shared weights",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                shared_gate_weight: Some(&shared_gate),
                ..valid()?
            },
        ),
    )?;
    expect_client_invalid_argument(
        "cached zero shared_intermediate with shared weights",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                shared_gate_up: Some(&shared_up),
                shared_down: Some(&shared_down),
                ..valid()?
            },
        ),
    )?;
    Ok(())
}

fn check_cached_pools<'a>(
    ctx: &Context,
    stream: &Stream,
    valid: impl Fn() -> Result<MoeForwardCachedArgs<'a>, String>,
    foreign_pool: &ExpertPool,
) -> Result<(), String> {
    let mismatch_pool = ctx
        .create_expert_pool(
            1,
            ExpertPoolLayout {
                gate_up_rows: 2,
                gate_up_cols: 4,
                down_rows: 4,
                down_cols: 1,
                quant_kind: HostQuantKind::W8PerChannel,
            },
        )
        .map_err(|error| format!("create mismatch pool failed: {error}"))?;
    expect_client_invalid_argument(
        "cached pool layout mismatch",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                pool: &mismatch_pool,
                ..valid()?
            },
        ),
    )?;

    expect_client_invalid_argument(
        "cached foreign-context pool",
        ctx.moe_forward_cached(
            stream,
            &MoeForwardCachedArgs {
                pool: foreign_pool,
                ..valid()?
            },
        ),
    )?;
    Ok(())
}

mod probe;
use probe::probe_optional_expert_pool_ops;

pub(crate) fn expert_pool_ops(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let caps = plugin
        .device_caps(0)
        .map_err(|error| format!("device_caps(0) failed: {error}"))?;
    if !caps.supports_quant(KESTREL_QUANT_BLOCK_SCALED)
        || !caps.supports_quant(KESTREL_QUANT_PER_CHANNEL)
    {
        return Ok(skipped_detail(
            "device 0 quant_mask lacks canonical W4/W8 support required by expert_pool_ops",
        ));
    }
    let dtype = dtypes
        .first()
        .copied()
        .ok_or_else(|| String::from("no supported test dtype"))?;
    let (context, stream) = open_session(plugin)?;
    if !probe_optional_expert_pool_ops(&context, &stream, dtype)? {
        return Ok(skipped_detail(
            "optional moe/pool core op pointers are unavailable",
        ));
    }
    let detail = run_for_dtypes(dtypes, |dtype| {
        verify_route(&context, &stream, dtype)?;
        verify_pool_and_cached(&context, &stream, dtype, HostQuantKind::W4Group32)?;
        verify_pool_and_cached(&context, &stream, dtype, HostQuantKind::W8PerChannel)?;
        verify_validation(plugin, &context, &stream, dtype)
    })?;
    Ok(format!(
        "expert pool create/upload/destroy + moe_route(norm) + moe_forward_cached W4/W8 missing-slot/shared/zero-token + validation OK; {detail}"
    ))
}
