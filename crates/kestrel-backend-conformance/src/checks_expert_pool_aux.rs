// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_dim;
use kestrel_backend::{Context, ExpertPoolLayout, HostQuantKind, HostQuantMatrix, Stream};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32};

use crate::checks_expert_pool_util::{abi_quant_kind, cached_with, prepare_dense, route_with};
use crate::dtype::{decode_u32, encode_u32};
use crate::golden_expert_pool::{
    QuantMatrix, SharedGolden, dense_values, moe_forward_cached_golden, moe_route_golden,
    quant_matrix,
};
use crate::harness::{
    allocate, allocation_bytes, check_f32_tolerance, check_u32_equal, compare_close, dense_view,
    download_buffer, download_f32, sync, upload_bytes, upload_f32,
};

struct PoolGeometry {
    hidden: usize,
    intermediate: usize,
    shared_intermediate: usize,
    experts: usize,
    top_k: usize,
    tokens: usize,
    max_slots: usize,
}

fn pool_geometry(kind: HostQuantKind) -> PoolGeometry {
    match kind {
        HostQuantKind::W4Group32 => PoolGeometry {
            hidden: 32,
            intermediate: 32,
            shared_intermediate: 32,
            experts: 3,
            top_k: 2,
            tokens: 2,
            max_slots: 2,
        },
        HostQuantKind::W8PerChannel => PoolGeometry {
            hidden: 4,
            intermediate: 2,
            shared_intermediate: 2,
            experts: 3,
            top_k: 2,
            tokens: 2,
            max_slots: 2,
        },
        _ => PoolGeometry {
            hidden: 32,
            intermediate: 32,
            shared_intermediate: 32,
            experts: 3,
            top_k: 2,
            tokens: 2,
            max_slots: 2,
        },
    }
}

fn pool_layout(geometry: &PoolGeometry, kind: HostQuantKind) -> ExpertPoolLayout {
    ExpertPoolLayout {
        gate_up_rows: fixture_dim(2 * geometry.intermediate),
        gate_up_cols: fixture_dim(geometry.hidden),
        down_rows: fixture_dim(geometry.hidden),
        down_cols: fixture_dim(geometry.intermediate),
        quant_kind: kind,
    }
}

fn quant_expert_matrices(
    geometry: &PoolGeometry,
    kind: HostQuantKind,
) -> Result<(Vec<QuantMatrix>, Vec<QuantMatrix>), String> {
    let code = abi_quant_kind(kind);
    let mut gates = Vec::with_capacity(geometry.experts);
    let mut downs = Vec::with_capacity(geometry.experts);
    for expert in 0..geometry.experts {
        gates.push(quant_matrix(
            code,
            fixture_dim(2 * geometry.intermediate),
            fixture_dim(geometry.hidden),
            100 + expert,
        )?);
        downs.push(quant_matrix(
            code,
            fixture_dim(geometry.hidden),
            fixture_dim(geometry.intermediate),
            200 + expert,
        )?);
    }
    Ok((gates, downs))
}

pub(crate) fn verify_pool_and_cached(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    kind: HostQuantKind,
) -> Result<(), String> {
    let geometry = pool_geometry(kind);
    let PoolGeometry {
        hidden,
        intermediate,
        shared_intermediate,
        experts,
        top_k,
        tokens,
        max_slots,
    } = pool_geometry(kind);
    let layout = pool_layout(&geometry, kind);
    let pool = ctx
        .create_expert_pool(fixture_dim(max_slots), layout)
        .map_err(|error| format!("{:?} create_expert_pool failed: {error}", kind))?;
    let (gates, downs) = quant_expert_matrices(&geometry, kind)?;

    // Slot 0 holds expert 0, slot 1 holds expert 2; expert 1 is missing so its
    // selection must be skipped (UINT32_MAX).
    for (expert, slot) in [(0usize, 0u32), (2usize, 1u32)] {
        let gate_desc = HostQuantMatrix {
            kind,
            rows: fixture_dim(2 * intermediate),
            cols: fixture_dim(hidden),
            cache_key: 1_000 + expert as u64,
            data: &gates[expert].data,
            scales: &gates[expert].scales,
        };
        let down_desc = HostQuantMatrix {
            kind,
            rows: fixture_dim(hidden),
            cols: fixture_dim(intermediate),
            cache_key: 2_000 + expert as u64,
            data: &downs[expert].data,
            scales: &downs[expert].scales,
        };
        pool.upload(stream, slot, &gate_desc, &down_desc)
            .map_err(|error| format!("{:?} upload expert {expert} failed: {error}", kind))?;
    }

    let mut router_values = vec![0.0f32; experts * hidden];
    for expert in 0..experts {
        router_values[expert * hidden + expert] = 1.0;
    }
    let router = prepare_dense(ctx, dtype, experts, hidden, &router_values)?;
    let mut hidden_values = vec![0.0f32; tokens * hidden];
    hidden_values[1] = 2.0; // token 0 -> expert 1 (missing) then expert 0
    hidden_values[hidden + 2] = 2.0; // token 1 -> expert 2 (slot 1) then expert 0
    let hidden_buffer = upload_f32(ctx, stream, &hidden_values, dtype)?;
    let idx_buffer = allocate(
        ctx,
        allocation_bytes(&[tokens as u64, top_k as u64], KESTREL_DTYPE_UINT32)?,
    )?;
    let prob_buffer = allocate(
        ctx,
        allocation_bytes(&[tokens as u64, top_k as u64], KESTREL_DTYPE_F32)?,
    )?;
    let slot_map = [0u32, u32::MAX, 1u32];
    let slots_buffer = upload_bytes(ctx, stream, &encode_u32(&slot_map))?;
    let golden_slots: Vec<Option<(&[f32], &[f32])>> = vec![
        Some((gates[0].values.as_slice(), downs[0].values.as_slice())),
        Some((gates[2].values.as_slice(), downs[2].values.as_slice())),
    ];

    for mode in 0..=2u8 {
        let shared_gate_up_values = dense_values(2 * shared_intermediate, hidden, 301);
        let shared_down_values = dense_values(hidden, shared_intermediate, 302);
        let shared_gate_weight_values = dense_values(1, hidden, 303);
        let (shared_gate_up, shared_down, shared_gate_weight) = if mode == 0 {
            (None, None, None)
        } else {
            let up = prepare_dense(
                ctx,
                dtype,
                2 * shared_intermediate,
                hidden,
                &shared_gate_up_values,
            )?;
            let down = prepare_dense(ctx, dtype, hidden, shared_intermediate, &shared_down_values)?;
            let gate = if mode == 2 {
                Some(prepare_dense(
                    ctx,
                    dtype,
                    1,
                    hidden,
                    &shared_gate_weight_values,
                )?)
            } else {
                None
            };
            (Some(up), Some(down), gate)
        };
        let shared_golden = (mode > 0).then_some(SharedGolden {
            gate_up: &shared_gate_up_values,
            down: &shared_down_values,
            gate_weight: (mode == 2).then_some(shared_gate_weight_values.as_slice()),
            intermediate: shared_intermediate,
        });

        for norm_topk in [false, true] {
            let label = format!("{:?} shared mode {mode} norm {norm_topk}", kind);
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
                fixture_dim(experts),
                fixture_dim(top_k),
                fixture_dim(hidden),
                norm_topk,
            )
            .map_err(|error| format!("{label} route failed: {error}"))?;
            sync(stream)?;
            let actual_idx = decode_u32(&download_buffer(ctx, stream, &idx_buffer)?)?;
            let actual_prob = download_f32(ctx, stream, &prob_buffer, KESTREL_DTYPE_F32)?;
            let expected_route = moe_route_golden(
                &hidden_values,
                tokens,
                hidden,
                &router_values,
                experts,
                top_k,
                norm_topk,
            )?;
            check_u32_equal(
                &actual_idx,
                &expected_route.indices,
                &format!("{label} route indices"),
            )?;
            let expected_probs: Vec<f64> = expected_route
                .probs
                .iter()
                .map(|&value| f64::from(value))
                .collect();
            check_f32_tolerance(
                &actual_prob,
                &expected_probs,
                1e-4,
                1e-4,
                &format!("{label} route probabilities"),
            )?;

            let out_buffer = upload_f32(ctx, stream, &vec![0.25_f32; tokens * hidden], dtype)?;
            cached_with(
                ctx,
                stream,
                dense_view(&hidden_buffer, dtype, &[tokens as u64, hidden as u64])?,
                dense_view(&out_buffer, dtype, &[tokens as u64, hidden as u64])?,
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
                dense_view(&slots_buffer, KESTREL_DTYPE_UINT32, &[experts as u64])?,
                &pool,
                shared_gate_up.as_ref(),
                shared_down.as_ref(),
                shared_gate_weight.as_ref(),
                fixture_dim(experts),
                fixture_dim(top_k),
                fixture_dim(intermediate),
                if mode > 0 {
                    fixture_dim(shared_intermediate)
                } else {
                    0
                },
                fixture_dim(hidden),
            )
            .map_err(|error| format!("{label} cached forward failed: {error}"))?;
            sync(stream)?;
            let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
            let expected = moe_forward_cached_golden(
                &hidden_values,
                tokens,
                hidden,
                intermediate,
                top_k,
                &expected_route.indices,
                &expected_route.probs,
                &slot_map,
                &golden_slots,
                shared_golden.as_ref(),
            )?;
            compare_close(&actual, &expected, dtype, &format!("{label} output"))?;

            if mode == 0 && !norm_topk {
                // Prove the missing expert slot contributes nothing: compare
                // against a hypothetical full pool containing expert 1.
                let full_slots: Vec<Option<(&[f32], &[f32])>> = vec![
                    Some((gates[0].values.as_slice(), downs[0].values.as_slice())),
                    Some((gates[1].values.as_slice(), downs[1].values.as_slice())),
                    Some((gates[2].values.as_slice(), downs[2].values.as_slice())),
                ];
                let full_expected = moe_forward_cached_golden(
                    &hidden_values,
                    tokens,
                    hidden,
                    intermediate,
                    top_k,
                    &expected_route.indices,
                    &expected_route.probs,
                    &[0u32, 2, 1],
                    &full_slots,
                    None,
                )?;
                assert!(
                    expected
                        .iter()
                        .zip(full_expected.iter())
                        .any(|(present, full)| (present - full).abs() > 1e-3),
                    "{label}: missing-slot golden must differ from full-pool golden"
                );
            }
        }
    }

    // Zero tokens succeeds without touching the output views.
    let empty_hidden = upload_f32(ctx, stream, &[], dtype)?;
    let empty_out = allocate(ctx, allocation_bytes(&[0, hidden as u64], dtype)?)?;
    let empty_idx = upload_bytes(ctx, stream, &encode_u32(&[]))?;
    let empty_prob = upload_f32(ctx, stream, &[], KESTREL_DTYPE_F32)?;
    cached_with(
        ctx,
        stream,
        dense_view(&empty_hidden, dtype, &[0, hidden as u64])?,
        dense_view(&empty_out, dtype, &[0, hidden as u64])?,
        dense_view(&empty_idx, KESTREL_DTYPE_UINT32, &[0, top_k as u64])?,
        dense_view(&empty_prob, KESTREL_DTYPE_F32, &[0, top_k as u64])?,
        dense_view(&slots_buffer, KESTREL_DTYPE_UINT32, &[experts as u64])?,
        &pool,
        None,
        None,
        None,
        fixture_dim(experts),
        fixture_dim(top_k),
        fixture_dim(intermediate),
        0,
        fixture_dim(hidden),
    )
    .map_err(|error| format!("{:?} cached forward zero tokens failed: {error}", kind))?;
    sync(stream)?;

    // A zero-slot pool with every expert mapped to UINT32_MAX produces zeros.
    let empty_pool = ctx
        .create_expert_pool(0, layout)
        .map_err(|error| format!("{:?} create zero-slot pool failed: {error}", kind))?;
    let all_missing = vec![u32::MAX; experts];
    let missing_slots = upload_bytes(ctx, stream, &encode_u32(&all_missing))?;
    let idx_values = vec![0u32; tokens * top_k];
    let prob_values = vec![0.5f32; tokens * top_k];
    let idx_buffer = upload_bytes(ctx, stream, &encode_u32(&idx_values))?;
    let prob_buffer = upload_f32(ctx, stream, &prob_values, KESTREL_DTYPE_F32)?;
    let out_buffer = upload_f32(ctx, stream, &vec![0.5_f32; tokens * hidden], dtype)?;
    cached_with(
        ctx,
        stream,
        dense_view(&hidden_buffer, dtype, &[tokens as u64, hidden as u64])?,
        dense_view(&out_buffer, dtype, &[tokens as u64, hidden as u64])?,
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
        dense_view(&missing_slots, KESTREL_DTYPE_UINT32, &[experts as u64])?,
        &empty_pool,
        None,
        None,
        None,
        fixture_dim(experts),
        fixture_dim(top_k),
        fixture_dim(intermediate),
        0,
        fixture_dim(hidden),
    )
    .map_err(|error| format!("{:?} zero-slot pool forward failed: {error}", kind))?;
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    check_f32_tolerance(
        &actual,
        &vec![0.0f64; tokens * hidden],
        1e-6,
        1e-6,
        &format!("{:?} zero-slot pool zeros", kind),
    )?;
    drop(pool);
    drop(empty_pool);
    Ok(())
}
