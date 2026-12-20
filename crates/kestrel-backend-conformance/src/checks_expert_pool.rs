// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    BackendError, Context, ExpertPool, ExpertPoolLayout, HostQuantKind, HostQuantMatrix, Plugin,
    PreparedWeight, Stream, TensorView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32, KESTREL_QUANT_BLOCK_SCALED,
    KESTREL_QUANT_PER_CHANNEL,
};

use crate::checks_expert_pool_aux::verify_pool_and_cached;
use crate::checks_expert_pool_util::{cached_with, prepare_dense, route_with};
use crate::dtype::{decode_u32, encode_u32};
use crate::golden_expert_pool::{dense_values, moe_route_golden, quant_matrix};
use crate::harness::{
    allocate, allocation_bytes, alternative_float_dtype, check_f32_tolerance, check_u32_equal,
    dense_view, download_buffer, download_f32, expect_client_invalid_argument,
    is_unsupported_error, open_session, run_for_dtypes, skipped_detail, sync, upload_bytes,
    upload_f32,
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
        route_with(
            ctx,
            stream,
            dense_view(&hidden_buffer, dtype, &[tokens as u64, hidden as u64])?,
            &router,
            dense_view(
                &idx_buffer,
                KESTREL_DTYPE_UINT32,
                &[tokens as u64, top_k as u64],
            )?,
            dense_view(
                &prob_buffer,
                KESTREL_DTYPE_F32,
                &[tokens as u64, top_k as u64],
            )?,
            experts as u32,
            top_k as u32,
            hidden as u32,
            norm_topk,
        )
        .map_err(|error| format!("{label} failed: {error}"))?;
        sync(stream)?;
        let actual_idx = decode_u32(&download_buffer(ctx, stream, &idx_buffer)?)?;
        let actual_prob = download_f32(ctx, stream, &prob_buffer, KESTREL_DTYPE_F32)?;
        let expected = moe_route_golden(
            &hidden_values,
            tokens,
            hidden,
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
    route_with(
        ctx,
        stream,
        dense_view(&empty_hidden, dtype, &[0, hidden as u64])?,
        &router,
        dense_view(&empty_idx, KESTREL_DTYPE_UINT32, &[0, top_k as u64])?,
        dense_view(&empty_prob, KESTREL_DTYPE_F32, &[0, top_k as u64])?,
        experts as u32,
        top_k as u32,
        hidden as u32,
        false,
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

    let pool = ctx
        .create_expert_pool(1, layout)
        .map_err(|error| format!("create validation pool failed: {error}"))?;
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
    for (label, num_experts, top_k_value, hidden_size) in [
        ("route zero num_experts", 0, top_k as u32, hidden as u32),
        ("route zero top_k", experts as u32, 0, hidden as u32),
        (
            "route top_k above num_experts",
            experts as u32,
            4,
            hidden as u32,
        ),
        ("route zero hidden_size", experts as u32, top_k as u32, 0),
    ] {
        expect_client_invalid_argument(
            label,
            route_with(
                ctx,
                stream,
                ok_hidden()?,
                &router,
                ok_idx()?,
                ok_prob()?,
                num_experts,
                top_k_value,
                hidden_size,
                false,
            ),
        )?;
    }
    expect_client_invalid_argument(
        "route wrong hidden shape",
        route_with(
            ctx,
            stream,
            dense_view(&hidden_buffer, dtype, &[1, 3])?,
            &router,
            ok_idx()?,
            ok_prob()?,
            experts as u32,
            top_k as u32,
            hidden as u32,
            false,
        ),
    )?;
    let uint32_hidden = upload_bytes(ctx, stream, &encode_u32(&[0, 1, 2, 3]))?;
    expect_client_invalid_argument(
        "route non-float hidden dtype",
        route_with(
            ctx,
            stream,
            dense_view(&uint32_hidden, KESTREL_DTYPE_UINT32, &[1, hidden as u64])?,
            &router,
            ok_idx()?,
            ok_prob()?,
            experts as u32,
            top_k as u32,
            hidden as u32,
            false,
        ),
    )?;
    expect_client_invalid_argument(
        "route wrong selected_idx dtype",
        route_with(
            ctx,
            stream,
            ok_hidden()?,
            &router,
            dense_view(&idx_buffer, KESTREL_DTYPE_F32, &[1, top_k as u64])?,
            ok_prob()?,
            experts as u32,
            top_k as u32,
            hidden as u32,
            false,
        ),
    )?;
    expect_client_invalid_argument(
        "route wrong selected_prob dtype",
        route_with(
            ctx,
            stream,
            ok_hidden()?,
            &router,
            ok_idx()?,
            dense_view(&prob_buffer, KESTREL_DTYPE_F16, &[1, top_k as u64])?,
            experts as u32,
            top_k as u32,
            hidden as u32,
            false,
        ),
    )?;
    expect_client_invalid_argument(
        "route wrong selected_idx shape",
        route_with(
            ctx,
            stream,
            ok_hidden()?,
            &router,
            dense_view(&idx_buffer, KESTREL_DTYPE_UINT32, &[1, 1])?,
            ok_prob()?,
            experts as u32,
            top_k as u32,
            hidden as u32,
            false,
        ),
    )?;
    let short_router = prepare_dense(ctx, dtype, 2, hidden, &router_values[..2 * hidden])?;
    expect_client_invalid_argument(
        "route router_weight shape mismatch",
        route_with(
            ctx,
            stream,
            ok_hidden()?,
            &short_router,
            ok_idx()?,
            ok_prob()?,
            experts as u32,
            top_k as u32,
            hidden as u32,
            false,
        ),
    )?;

    // moe_forward_cached facade validation paths.
    let out_buffer = allocate(ctx, allocation_bytes(&[1, hidden as u64], dtype)?)?;
    let alt_dtype = alternative_float_dtype(dtype)?;
    let alt_out_buffer = allocate(ctx, allocation_bytes(&[1, hidden as u64], alt_dtype)?)?;
    let idx_values = [1u32, 0u32];
    let prob_values = [0.5f32, 0.5f32];
    let selected_idx_buffer = upload_bytes(ctx, stream, &encode_u32(&idx_values))?;
    let selected_prob_buffer = upload_f32(ctx, stream, &prob_values, KESTREL_DTYPE_F32)?;
    let missing_slots = upload_bytes(ctx, stream, &encode_u32(&[u32::MAX, u32::MAX, u32::MAX]))?;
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

    let call_cached = |hidden_view: TensorView<'_>,
                       out_view: TensorView<'_>,
                       sel_idx_view: TensorView<'_>,
                       sel_prob_view: TensorView<'_>,
                       slots_view: TensorView<'_>,
                       use_pool: &ExpertPool,
                       up: Option<&PreparedWeight>,
                       down_w: Option<&PreparedWeight>,
                       gate_w: Option<&PreparedWeight>,
                       intermediate: u32,
                       shared_inter: u32|
     -> Result<(), BackendError> {
        cached_with(
            ctx,
            stream,
            hidden_view,
            out_view,
            sel_idx_view,
            sel_prob_view,
            slots_view,
            use_pool,
            up,
            down_w,
            gate_w,
            experts as u32,
            top_k as u32,
            intermediate,
            shared_inter,
            hidden as u32,
        )
    };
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

    expect_client_invalid_argument(
        "cached unpaired shared_gate_up",
        call_cached(
            ok_hidden()?,
            ok_out()?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            ok_slots()?,
            &pool,
            Some(&shared_up),
            None,
            None,
            2,
            2,
        ),
    )?;
    expect_client_invalid_argument(
        "cached unpaired shared_down",
        call_cached(
            ok_hidden()?,
            ok_out()?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            ok_slots()?,
            &pool,
            None,
            Some(&shared_down),
            None,
            2,
            2,
        ),
    )?;
    expect_client_invalid_argument(
        "cached shared_gate_weight without shared weights",
        call_cached(
            ok_hidden()?,
            ok_out()?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            ok_slots()?,
            &pool,
            None,
            None,
            Some(&shared_gate),
            2,
            0,
        ),
    )?;
    expect_client_invalid_argument(
        "cached out aliases hidden",
        call_cached(
            ok_hidden()?,
            ok_hidden()?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            ok_slots()?,
            &pool,
            None,
            None,
            None,
            2,
            0,
        ),
    )?;
    expect_client_invalid_argument(
        "cached out dtype mismatch",
        call_cached(
            ok_hidden()?,
            dense_view(&alt_out_buffer, alt_dtype, &[1, hidden as u64])?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            ok_slots()?,
            &pool,
            None,
            None,
            None,
            2,
            0,
        ),
    )?;
    expect_client_invalid_argument(
        "cached wrong expert_slots shape",
        call_cached(
            ok_hidden()?,
            ok_out()?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            dense_view(&missing_slots, KESTREL_DTYPE_UINT32, &[2])?,
            &pool,
            None,
            None,
            None,
            2,
            0,
        ),
    )?;
    expect_client_invalid_argument(
        "cached wrong selected_idx shape",
        call_cached(
            ok_hidden()?,
            ok_out()?,
            dense_view(&selected_idx_buffer, KESTREL_DTYPE_UINT32, &[1, 1])?,
            ok_sel_prob()?,
            ok_slots()?,
            &pool,
            None,
            None,
            None,
            2,
            0,
        ),
    )?;
    expect_client_invalid_argument(
        "cached wrong selected_prob shape",
        call_cached(
            ok_hidden()?,
            ok_out()?,
            ok_sel_idx()?,
            dense_view(&selected_prob_buffer, KESTREL_DTYPE_F32, &[1, 1])?,
            ok_slots()?,
            &pool,
            None,
            None,
            None,
            2,
            0,
        ),
    )?;
    expect_client_invalid_argument(
        "cached zero intermediate",
        call_cached(
            ok_hidden()?,
            ok_out()?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            ok_slots()?,
            &pool,
            None,
            None,
            None,
            0,
            0,
        ),
    )?;
    expect_client_invalid_argument(
        "cached zero shared_intermediate with shared weights",
        call_cached(
            ok_hidden()?,
            ok_out()?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            ok_slots()?,
            &pool,
            Some(&shared_up),
            Some(&shared_down),
            None,
            2,
            0,
        ),
    )?;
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
        call_cached(
            ok_hidden()?,
            ok_out()?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            ok_slots()?,
            &mismatch_pool,
            None,
            None,
            None,
            2,
            0,
        ),
    )?;

    let foreign_ctx = plugin
        .open_context(0)
        .map_err(|error| format!("open foreign context failed: {error}"))?;
    let foreign_stream = foreign_ctx
        .create_stream()
        .map_err(|error| format!("create foreign stream failed: {error}"))?;
    let foreign_pool = foreign_ctx
        .create_expert_pool(1, layout)
        .map_err(|error| format!("create foreign pool failed: {error}"))?;
    expect_client_invalid_argument(
        "cached foreign-context pool",
        call_cached(
            ok_hidden()?,
            ok_out()?,
            ok_sel_idx()?,
            ok_sel_prob()?,
            ok_slots()?,
            &foreign_pool,
            None,
            None,
            None,
            2,
            0,
        ),
    )?;
    expect_client_invalid_argument(
        "route foreign stream",
        route_with(
            ctx,
            &foreign_stream,
            ok_hidden()?,
            &router,
            ok_idx()?,
            ok_prob()?,
            experts as u32,
            top_k as u32,
            hidden as u32,
            false,
        ),
    )?;
    drop(foreign_pool);
    drop(foreign_stream);
    drop(foreign_ctx);
    drop(mismatch_pool);
    drop(pool);
    drop(zero_pool);
    Ok(())
}

fn probe_optional_expert_pool_ops(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<bool, String> {
    let layout = ExpertPoolLayout {
        gate_up_rows: 2,
        gate_up_cols: 1,
        down_rows: 1,
        down_cols: 1,
        quant_kind: HostQuantKind::W8PerChannel,
    };
    let pool = match ctx.create_expert_pool(0, layout) {
        Ok(pool) => pool,
        Err(error) if is_unsupported_error(&error) => return Ok(false),
        Err(error) => {
            return Err(format!(
                "expert_pool probe expert_pool_create failed: {error}"
            ));
        }
    };
    let router = prepare_dense(ctx, dtype, 1, 1, &[1.0])?;
    let hidden_buffer = allocate(ctx, allocation_bytes(&[0, 1], dtype)?)?;
    let indices_buffer = allocate(ctx, allocation_bytes(&[0, 1], KESTREL_DTYPE_UINT32)?)?;
    let probs_buffer = allocate(ctx, allocation_bytes(&[0, 1], KESTREL_DTYPE_F32)?)?;
    match route_with(
        ctx,
        stream,
        dense_view(&hidden_buffer, dtype, &[0, 1])?,
        &router,
        dense_view(&indices_buffer, KESTREL_DTYPE_UINT32, &[0, 1])?,
        dense_view(&probs_buffer, KESTREL_DTYPE_F32, &[0, 1])?,
        1,
        1,
        1,
        false,
    ) {
        Ok(()) => {}
        Err(error) if is_unsupported_error(&error) => return Ok(false),
        Err(error) => return Err(format!("expert_pool probe moe_route failed: {error}")),
    }
    let out_buffer = allocate(ctx, allocation_bytes(&[0, 1], dtype)?)?;
    let slots_buffer = upload_bytes(ctx, stream, &encode_u32(&[u32::MAX]))?;
    match cached_with(
        ctx,
        stream,
        dense_view(&hidden_buffer, dtype, &[0, 1])?,
        dense_view(&out_buffer, dtype, &[0, 1])?,
        dense_view(&indices_buffer, KESTREL_DTYPE_UINT32, &[0, 1])?,
        dense_view(&probs_buffer, KESTREL_DTYPE_F32, &[0, 1])?,
        dense_view(&slots_buffer, KESTREL_DTYPE_UINT32, &[1])?,
        &pool,
        None,
        None,
        None,
        1,
        1,
        1,
        1,
        1,
    ) {
        Ok(()) => {}
        Err(error) if is_unsupported_error(&error) => return Ok(false),
        Err(error) => {
            return Err(format!(
                "expert_pool probe moe_forward_cached failed: {error}"
            ));
        }
    }
    Ok(true)
}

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
