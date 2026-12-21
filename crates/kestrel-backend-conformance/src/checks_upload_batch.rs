// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_dim;
use kestrel_backend::{
    Context, ExpertPool, ExpertPoolLayout, ExpertUpload, HostQuantKind, HostQuantMatrix, Plugin,
    Stream,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32, KESTREL_QUANT_BLOCK_SCALED, KESTREL_QUANT_PER_CHANNEL,
};

use crate::dtype::encode_u32;
use crate::golden_expert_pool::{
    QuantMatrix, dense_values, moe_forward_cached_golden, quant_matrix,
};
use crate::golden_native_quant::{self, REPRESENTATIVE_KINDS, kind_label};
use crate::harness::{
    allocate, allocation_bytes, check_f32_tolerance, compare_close, dense_view, download_f32,
    expect_client_invalid_argument, is_unsupported_error, open_session, run_for_dtypes,
    skipped_detail, sync, upload_bytes, upload_f32,
};

#[derive(Clone, Copy)]
struct UploadInputs<'a> {
    dtype: u32,
    geometry: &'a CanonGeometry,
    hidden_buffer: &'a kestrel_backend::Buffer,
    hidden_values: &'a [f32],
}

struct RoutingResult<'a> {
    idx_values: &'a [u32],
    prob_values: &'a [f32],
    slot_values: &'a [u32],
    golden_slots: &'a [Option<(&'a [f32], &'a [f32])>],
}

struct CanonGeometry {
    hidden: usize,
    intermediate: usize,
    experts: usize,
    top_k: usize,
    tokens: usize,
    max_slots: usize,
}

fn canonical_geometry(kind: HostQuantKind) -> CanonGeometry {
    match kind {
        HostQuantKind::W8PerChannel => CanonGeometry {
            hidden: 4,
            intermediate: 2,
            experts: 2,
            top_k: 1,
            tokens: 2,
            max_slots: 2,
        },
        _ => CanonGeometry {
            hidden: 32,
            intermediate: 32,
            experts: 2,
            top_k: 1,
            tokens: 2,
            max_slots: 2,
        },
    }
}

fn canonical_layout(geometry: &CanonGeometry, kind: HostQuantKind) -> ExpertPoolLayout {
    ExpertPoolLayout {
        gate_up_rows: fixture_dim(2 * geometry.intermediate),
        gate_up_cols: fixture_dim(geometry.hidden),
        down_rows: fixture_dim(geometry.hidden),
        down_cols: fixture_dim(geometry.intermediate),
        quant_kind: kind,
    }
}

fn canonical_matrices(
    geometry: &CanonGeometry,
    kind: HostQuantKind,
) -> Result<(Vec<QuantMatrix>, Vec<QuantMatrix>), String> {
    let code = kind.abi_quant_kind();
    let mut gates = Vec::with_capacity(geometry.experts);
    let mut downs = Vec::with_capacity(geometry.experts);
    for expert in 0..geometry.experts {
        gates.push(quant_matrix(
            code,
            fixture_dim(2 * geometry.intermediate),
            fixture_dim(geometry.hidden),
            500 + expert * 7,
        )?);
        downs.push(quant_matrix(
            code,
            fixture_dim(geometry.hidden),
            fixture_dim(geometry.intermediate),
            700 + expert * 11,
        )?);
    }
    Ok((gates, downs))
}

fn matrix_descriptor<'a>(
    kind: HostQuantKind,
    rows: usize,
    cols: usize,
    cache_key: u64,
    matrix: &'a QuantMatrix,
) -> HostQuantMatrix<'a> {
    HostQuantMatrix {
        kind,
        rows: fixture_dim(rows),
        cols: fixture_dim(cols),
        cache_key,
        data: &matrix.data,
        scales: &matrix.scales,
    }
}

fn run_cached(
    ctx: &Context,
    stream: &Stream,
    inputs: UploadInputs<'_>,
    pool: &ExpertPool,
    route: RoutingResult<'_>,
    label: &str,
) -> Result<Vec<f32>, String> {
    let UploadInputs {
        dtype,
        geometry,
        hidden_buffer,
        hidden_values,
    } = inputs;
    let RoutingResult {
        idx_values,
        prob_values,
        slot_values,
        golden_slots,
    } = route;

    let slots_buffer = upload_bytes(ctx, stream, &encode_u32(slot_values))?;
    let out_shape = [geometry.tokens as u64, geometry.hidden as u64];
    let out_buffer = allocate(ctx, allocation_bytes(&out_shape, dtype)?)?;
    let idx_shape = [geometry.tokens as u64, geometry.top_k as u64];
    let idx_buffer = upload_bytes(ctx, stream, &encode_u32(idx_values))?;
    let prob_buffer = upload_f32(ctx, stream, prob_values, KESTREL_DTYPE_F32)?;
    let hidden_shape = [geometry.tokens as u64, geometry.hidden as u64];
    ctx.moe_forward_cached(
        stream,
        &kestrel_backend::MoeForwardCachedArgs {
            hidden: dense_view(hidden_buffer, dtype, &hidden_shape)?,
            out: dense_view(&out_buffer, dtype, &out_shape)?,
            selected_idx: dense_view(&idx_buffer, KESTREL_DTYPE_UINT32, &idx_shape)?,
            selected_prob: dense_view(&prob_buffer, KESTREL_DTYPE_F32, &idx_shape)?,
            expert_slots: dense_view(
                &slots_buffer,
                KESTREL_DTYPE_UINT32,
                &[geometry.experts as u64],
            )?,
            pool,
            shared_gate_up: None,
            shared_down: None,
            shared_gate_weight: None,
            num_experts: fixture_dim(geometry.experts),
            top_k: fixture_dim(geometry.top_k),
            moe_intermediate_size: fixture_dim(geometry.intermediate),
            shared_intermediate_size: 0,
            hidden_size: fixture_dim(geometry.hidden),
        },
    )
    .map_err(|error| format!("{label} cached forward failed: {error}"))?;
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    let expected = moe_forward_cached_golden(
        hidden_values,
        geometry.tokens,
        geometry.hidden,
        crate::golden_expert_pool::CachedExperts {
            intermediate: geometry.intermediate,
            slots: golden_slots,
            shared: None,
        },
        crate::golden_expert_pool::CachedRouting {
            selected_idx: idx_values,
            selected_prob: prob_values,
            expert_slots: slot_values,
            top_k: geometry.top_k,
        },
    )?;
    compare_close(&actual, &expected, dtype, label)?;
    Ok(actual)
}

fn verify_canonical_batch(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    kind: HostQuantKind,
) -> Result<(), String> {
    let geometry = canonical_geometry(kind);
    let layout = canonical_layout(&geometry, kind);
    let (gates, downs) = canonical_matrices(&geometry, kind)?;
    let single = ctx
        .create_expert_pool(fixture_dim(geometry.max_slots), layout)
        .map_err(|error| format!("{kind:?} single pool create failed: {error}"))?;
    let batch = ctx
        .create_expert_pool(fixture_dim(geometry.max_slots), layout)
        .map_err(|error| format!("{kind:?} batch pool create failed: {error}"))?;
    let gate_rows = 2 * geometry.intermediate;
    let down_rows = geometry.hidden;
    let gate_desc = |expert: usize| {
        matrix_descriptor(
            kind,
            gate_rows,
            geometry.hidden,
            1_000 + expert as u64,
            &gates[expert],
        )
    };
    let down_desc = |expert: usize| {
        matrix_descriptor(
            kind,
            down_rows,
            geometry.intermediate,
            2_000 + expert as u64,
            &downs[expert],
        )
    };
    for expert in 0..2 {
        single
            .upload(
                stream,
                fixture_dim(expert),
                &gate_desc(expert),
                &down_desc(expert),
            )
            .map_err(|error| format!("{kind:?} single upload slot {expert} failed: {error}"))?;
    }
    batch
        .upload_batch(
            stream,
            &[
                ExpertUpload {
                    slot: 1,
                    gate_up: gate_desc(1),
                    down: down_desc(1),
                },
                ExpertUpload {
                    slot: 0,
                    gate_up: gate_desc(0),
                    down: down_desc(0),
                },
            ],
        )
        .map_err(|error| format!("{kind:?} batch upload failed: {error}"))?;
    batch
        .upload_batch(stream, &[])
        .map_err(|error| format!("{kind:?} zero-count batch failed: {error}"))?;

    // Duplicate slot and invalid matrix batches must fail without modifying slots.
    let duplicate = [
        ExpertUpload {
            slot: 0,
            gate_up: gate_desc(1),
            down: down_desc(1),
        },
        ExpertUpload {
            slot: 0,
            gate_up: gate_desc(0),
            down: down_desc(0),
        },
    ];
    expect_client_invalid_argument(
        &format!("{kind:?} duplicate slot batch"),
        batch.upload_batch(stream, &duplicate),
    )?;
    let invalid_desc = HostQuantMatrix {
        rows: fixture_dim(gate_rows) + 1,
        ..gate_desc(0)
    };
    expect_client_invalid_argument(
        &format!("{kind:?} invalid entry batch"),
        batch.upload_batch(
            stream,
            &[
                ExpertUpload {
                    slot: 0,
                    gate_up: gate_desc(1),
                    down: down_desc(1),
                },
                ExpertUpload {
                    slot: 1,
                    gate_up: invalid_desc,
                    down: down_desc(0),
                },
            ],
        ),
    )?;

    let hidden_values = dense_values(geometry.tokens, geometry.hidden, 901);
    let hidden_buffer = upload_f32(ctx, stream, &hidden_values, dtype)?;
    let golden_slots: Vec<Option<(&[f32], &[f32])>> = (0..2)
        .map(|slot| Some((gates[slot].values.as_slice(), downs[slot].values.as_slice())))
        .collect();
    compare_uploads(
        ctx,
        stream,
        UploadInputs {
            dtype,
            geometry: &geometry,
            hidden_buffer: &hidden_buffer,
            hidden_values: &hidden_values,
        },
        [&single, &batch],
        &golden_slots,
        &format!("{kind:?}"),
    )
}

fn compare_uploads(
    ctx: &Context,
    stream: &Stream,
    inputs: UploadInputs<'_>,
    pools: [&ExpertPool; 2],
    golden_slots: &[Option<(&[f32], &[f32])>],
    kind: &str,
) -> Result<(), String> {
    let [single, batch] = pools;
    let idx_values = [0u32, 1u32];
    let prob_values = [0.5f32, 0.75];
    for slot_map in [[0u32, u32::MAX], [0u32, 1u32]] {
        let label = format!("{kind} slots {slot_map:?}");
        let single_out = run_cached(
            ctx,
            stream,
            inputs,
            single,
            RoutingResult {
                idx_values: &idx_values,
                prob_values: &prob_values,
                slot_values: &slot_map,
                golden_slots,
            },
            &format!("{label} single"),
        )?;
        let batch_out = run_cached(
            ctx,
            stream,
            inputs,
            batch,
            RoutingResult {
                idx_values: &idx_values,
                prob_values: &prob_values,
                slot_values: &slot_map,
                golden_slots,
            },
            &format!("{label} batch"),
        )?;
        let single_expected: Vec<f64> = single_out.iter().map(|&value| f64::from(value)).collect();
        check_f32_tolerance(
            &batch_out,
            &single_expected,
            1e-5,
            1e-5,
            &format!("{label} batch vs single"),
        )?;
    }
    Ok(())
}

fn native_descriptor<'a>(
    kind: HostQuantKind,
    rows: usize,
    cols: usize,
    cache_key: u64,
    data: &'a [u8],
) -> Result<HostQuantMatrix<'a>, String> {
    HostQuantMatrix::native(kind, fixture_dim(rows), fixture_dim(cols), cache_key, data)
        .map_err(|error| format!("native descriptor failed: {error}"))
}

fn verify_native_batch(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    kind: u32,
) -> Result<(), String> {
    let (block_elements, _) = golden_native_quant::block_info(kind)?;
    let hidden = block_elements;
    let intermediate = block_elements;
    let geometry = CanonGeometry {
        hidden,
        intermediate,
        experts: 2,
        top_k: 1,
        tokens: 2,
        max_slots: 2,
    };
    let host_kind = HostQuantKind::from_abi_quant_kind(kind)
        .ok_or_else(|| format!("missing HostQuantKind for {kind}"))?;
    let layout = canonical_layout(&geometry, host_kind);
    let seed = 1300 + kind as usize * 10;
    let gate0 = golden_native_quant::fixture(kind, 2 * intermediate, hidden, seed)?;
    let down0 = golden_native_quant::fixture(kind, hidden, intermediate, seed + 1)?;
    let gate1 = golden_native_quant::fixture(kind, 2 * intermediate, hidden, seed + 2)?;
    let down1 = golden_native_quant::fixture(kind, hidden, intermediate, seed + 3)?;
    let single = ctx
        .create_expert_pool(fixture_dim(geometry.max_slots), layout)
        .map_err(|error| format!("{} single pool create failed: {error}", kind_label(kind)))?;
    let batch = ctx
        .create_expert_pool(fixture_dim(geometry.max_slots), layout)
        .map_err(|error| format!("{} batch pool create failed: {error}", kind_label(kind)))?;
    let gate_rows = 2 * intermediate;
    let down_rows = hidden;
    let gate0_desc = || native_descriptor(host_kind, gate_rows, hidden, 10, &gate0.data);
    let down0_desc = || native_descriptor(host_kind, down_rows, intermediate, 11, &down0.data);
    let gate1_desc = || native_descriptor(host_kind, gate_rows, hidden, 12, &gate1.data);
    let down1_desc = || native_descriptor(host_kind, down_rows, intermediate, 13, &down1.data);
    single
        .upload(stream, 0, &gate0_desc()?, &down0_desc()?)
        .map_err(|error| format!("{} single upload slot 0 failed: {error}", kind_label(kind)))?;
    single
        .upload(stream, 1, &gate1_desc()?, &down1_desc()?)
        .map_err(|error| format!("{} single upload slot 1 failed: {error}", kind_label(kind)))?;
    batch
        .upload_batch(
            stream,
            &[
                ExpertUpload {
                    slot: 1,
                    gate_up: gate1_desc()?,
                    down: down1_desc()?,
                },
                ExpertUpload {
                    slot: 0,
                    gate_up: gate0_desc()?,
                    down: down0_desc()?,
                },
            ],
        )
        .map_err(|error| format!("{} batch upload failed: {error}", kind_label(kind)))?;
    batch
        .upload_batch(stream, &[])
        .map_err(|error| format!("{} zero-count batch failed: {error}", kind_label(kind)))?;
    let duplicate = [
        ExpertUpload {
            slot: 0,
            gate_up: gate1_desc()?,
            down: down1_desc()?,
        },
        ExpertUpload {
            slot: 0,
            gate_up: gate0_desc()?,
            down: down0_desc()?,
        },
    ];
    expect_client_invalid_argument(
        &format!("{} duplicate slot batch", kind_label(kind)),
        batch.upload_batch(stream, &duplicate),
    )?;
    let hidden_values = dense_values(geometry.tokens, geometry.hidden, seed + 7);
    let hidden_buffer = upload_f32(ctx, stream, &hidden_values, dtype)?;
    let golden_slots: Vec<Option<(&[f32], &[f32])>> = vec![
        Some((gate0.values.as_slice(), down0.values.as_slice())),
        Some((gate1.values.as_slice(), down1.values.as_slice())),
    ];
    compare_uploads(
        ctx,
        stream,
        UploadInputs {
            dtype,
            geometry: &geometry,
            hidden_buffer: &hidden_buffer,
            hidden_values: &hidden_values,
        },
        [&single, &batch],
        &golden_slots,
        &format!("native {}", kind_label(kind)),
    )
}

fn probe_batch_api(ctx: &Context, stream: &Stream) -> Result<bool, String> {
    let layout = ExpertPoolLayout {
        gate_up_rows: 4,
        gate_up_cols: 4,
        down_rows: 4,
        down_cols: 2,
        quant_kind: HostQuantKind::W8PerChannel,
    };
    let pool = match ctx.create_expert_pool(1, layout) {
        Ok(pool) => pool,
        Err(error) if is_unsupported_error(&error) => return Ok(false),
        Err(error) => return Err(format!("upload_batch probe create failed: {error}")),
    };
    let gate = quant_matrix(HostQuantKind::W8PerChannel.abi_quant_kind(), 4, 4, 41)?;
    let down = quant_matrix(HostQuantKind::W8PerChannel.abi_quant_kind(), 4, 2, 42)?;
    let gate_desc = matrix_descriptor(HostQuantKind::W8PerChannel, 4, 4, 1, &gate);
    let down_desc = matrix_descriptor(HostQuantKind::W8PerChannel, 4, 2, 2, &down);
    match pool.upload_batch(
        stream,
        &[ExpertUpload {
            slot: 0,
            gate_up: gate_desc,
            down: down_desc,
        }],
    ) {
        Ok(()) => Ok(true),
        Err(error) if is_unsupported_error(&error) => Ok(false),
        Err(error) => Err(format!("upload_batch probe failed: {error}")),
    }
}

pub(crate) fn upload_batch(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let caps = plugin
        .device_caps(0)
        .map_err(|error| format!("device_caps(0) failed: {error}"))?;
    if !caps.supports_quant(KESTREL_QUANT_BLOCK_SCALED)
        || !caps.supports_quant(KESTREL_QUANT_PER_CHANNEL)
    {
        return Ok(skipped_detail(
            "device 0 quant_mask lacks canonical W4/W8 support required by upload_batch",
        ));
    }
    let (context, stream) = open_session(plugin)?;
    if !probe_batch_api(&context, &stream)? {
        return Ok(skipped_detail(
            "optional expert_pool_upload_batch vtable entry is unavailable",
        ));
    }
    let mut advertised_native = Vec::new();
    for &kind in &REPRESENTATIVE_KINDS {
        if caps.supports_quant(kind) {
            advertised_native.push(kind);
        }
    }
    let detail = run_for_dtypes(dtypes, |dtype| {
        verify_canonical_batch(&context, &stream, dtype, HostQuantKind::W4Group32)?;
        verify_canonical_batch(&context, &stream, dtype, HostQuantKind::W8PerChannel)?;
        for &kind in &advertised_native {
            verify_native_batch(&context, &stream, dtype, kind)?;
        }
        Ok(())
    })?;
    let nvfp4_detail = crate::checks_nvfp4::upload_batch(plugin, dtypes)?;
    let labels: Vec<&str> = advertised_native
        .iter()
        .map(|&kind| kind_label(kind))
        .collect();
    let mut output = format!(
        "batch expert upload (W4/W8/native {}, zero-count, duplicate/all-or-nothing validation, missing-slot cached forward) OK; {detail}",
        labels.join(", ")
    );
    if let Some(extra) = nvfp4_detail {
        output.push_str("; ");
        output.push_str(&extra);
    }
    Ok(output)
}
