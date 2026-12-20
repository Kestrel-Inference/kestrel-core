// SPDX-License-Identifier: Apache-2.0

//! NVFP4 conformance checks, invoked from the native_quant and
//! expert_upload_batch checks when the plugin advertises KESTREL_QUANT_NVFP4.

use crate::harness::fixture_dim;
use kestrel_backend::{
    Context, ExpertPoolLayout, ExpertUpload, HostQuantKind, HostQuantMatrix, Plugin,
    PreparedWeight, Stream, WeightView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32, KESTREL_QUANT_NVFP4,
    KestrelQuantSchema,
};

use crate::checks_expert_pool_util::cached_with;
use crate::dtype::encode_u32;
use crate::golden::{self, GemmGolden};
use crate::golden_expert_pool::{SharedGolden, dense_values, moe_forward_cached_golden};
use crate::golden_native_quant::{NVFP4_GROUP_ELEMENTS, kind_label, nvfp4_fixture};
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32,
    expect_client_invalid_argument, open_session, representable_values, run_for_dtypes, sync,
    upload_bytes, upload_f32,
};

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn check_gemm(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    prepared: &PreparedWeight,
    weight_values: &[f32],
    a_values: &[f32],
    m: usize,
    n: usize,
    k: usize,
    label: &str,
) -> Result<(), String> {
    let expected = golden::gemm(&GemmGolden {
        a: a_values,
        weight: weight_values,
        c_init: None,
        bias: None,
        m,
        n,
        k,
        alpha: 1.0,
        beta: 0.0,
    })?;
    let a_shape = [m as u64, k as u64];
    let c_shape = [m as u64, n as u64];
    let a_buffer = upload_f32(ctx, stream, a_values, dtype)?;
    let c_buffer = allocate(ctx, allocation_bytes(&c_shape, dtype)?)?;
    {
        let a_view = dense_view(&a_buffer, dtype, &a_shape)?;
        let c_view = dense_view(&c_buffer, dtype, &c_shape)?;
        ctx.gemm(
            stream,
            &kestrel_backend::GemmArgs {
                a: a_view,
                weight: prepared,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
        .map_err(|error| format!("{label} gemm failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &c_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, label)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn check_embedding(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    prepared: &PreparedWeight,
    weight_values: &[f32],
    tokens: &[u32],
    vocab: usize,
    hidden: usize,
    label: &str,
) -> Result<(), String> {
    let token_buffer = upload_bytes(ctx, stream, &encode_u32(tokens))?;
    let out_shape = [tokens.len() as u64, hidden as u64];
    let out_buffer = allocate(ctx, allocation_bytes(&out_shape, dtype)?)?;
    {
        let token_view = dense_view(&token_buffer, KESTREL_DTYPE_UINT32, &[tokens.len() as u64])?;
        let out_view = dense_view(&out_buffer, dtype, &out_shape)?;
        ctx.embedding_lookup(
            stream,
            &kestrel_backend::EmbeddingArgs {
                weight: prepared,
                token_ids: token_view,
                out: out_view,
            },
        )
        .map_err(|error| format!("{label} embedding_lookup failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    let mut expected = Vec::with_capacity(tokens.len() * hidden);
    for &token in tokens {
        let row = usize::try_from(token).map_err(|_| format!("{label} token exceeds usize"))?;
        let start = row
            .checked_mul(hidden)
            .ok_or_else(|| format!("{label} token offset overflows"))?;
        let end = start
            .checked_add(hidden)
            .ok_or_else(|| format!("{label} token range overflows"))?;
        let row_values = weight_values
            .get(start..end)
            .ok_or_else(|| format!("{label} row {row} unavailable for vocab {vocab}"))?;
        expected.extend(row_values.iter().map(|&value| f64::from(value)));
    }
    compare_close(&actual, &expected, dtype, label)
}

fn verify_weight(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let rows = 2usize;
    let cols = 2 * NVFP4_GROUP_ELEMENTS;
    let fixture = nvfp4_fixture(rows, cols, 100 + KESTREL_QUANT_NVFP4 as usize)?;
    let shape = [rows as u64, cols as u64];
    let view = WeightView::host_nvfp4(&shape, &fixture.data, &fixture.scales)
        .map_err(|error| format!("NVFP4 view failed: {error}"))?;
    let prepared = ctx
        .prepare_weight(&view)
        .map_err(|error| format!("NVFP4 prepare_weight failed: {error}"))?;
    let a_values = representable_values(1, rows * cols);
    check_gemm(
        ctx,
        stream,
        dtype,
        &prepared,
        &fixture.values,
        &a_values,
        rows,
        rows,
        cols,
        "NVFP4 gemm",
    )?;
    let a_values2 = representable_values(3, rows * cols);
    check_gemm(
        ctx,
        stream,
        dtype,
        &prepared,
        &fixture.values,
        &a_values2,
        rows,
        rows,
        cols,
        "NVFP4 gemm varied input",
    )?;
    check_embedding(
        ctx,
        stream,
        dtype,
        &prepared,
        &fixture.values,
        &[1, 0, 1],
        rows,
        cols,
        "NVFP4 embedding",
    )
}

fn verify_pool(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    batch_upload: bool,
) -> Result<(), String> {
    let hidden = NVFP4_GROUP_ELEMENTS;
    let intermediate = NVFP4_GROUP_ELEMENTS;
    let shared_intermediate = NVFP4_GROUP_ELEMENTS;
    let experts = 2usize;
    let top_k = 1usize;
    let tokens = 2usize;
    let max_slots = 2usize;
    let seed = 500 + KESTREL_QUANT_NVFP4 as usize * 10;
    let gate0 = nvfp4_fixture(2 * intermediate, hidden, seed)?;
    let down0 = nvfp4_fixture(hidden, intermediate, seed + 1)?;
    let gate1 = nvfp4_fixture(2 * intermediate, hidden, seed + 2)?;
    let down1 = nvfp4_fixture(hidden, intermediate, seed + 3)?;
    let shared_up = nvfp4_fixture(2 * shared_intermediate, hidden, seed + 4)?;
    let shared_down = nvfp4_fixture(hidden, shared_intermediate, seed + 5)?;
    let shared_gate = nvfp4_fixture(1, hidden, seed + 6)?;
    let kind = HostQuantKind::Nvfp4;
    let layout = ExpertPoolLayout {
        gate_up_rows: fixture_dim(2 * intermediate),
        gate_up_cols: fixture_dim(hidden),
        down_rows: fixture_dim(hidden),
        down_cols: fixture_dim(intermediate),
        quant_kind: kind,
    };
    let pool = ctx
        .create_expert_pool(fixture_dim(max_slots), layout)
        .map_err(|error| format!("NVFP4 create_expert_pool failed: {error}"))?;
    let gate0_desc = HostQuantMatrix::nvfp4(
        fixture_dim(2 * intermediate),
        fixture_dim(hidden),
        0,
        &gate0.data,
        &gate0.scales,
    )
    .map_err(|error| format!("NVFP4 gate0 descriptor: {error}"))?;
    let down0_desc = HostQuantMatrix::nvfp4(
        fixture_dim(hidden),
        fixture_dim(intermediate),
        100,
        &down0.data,
        &down0.scales,
    )
    .map_err(|error| format!("NVFP4 down0 descriptor: {error}"))?;
    let gate1_desc = HostQuantMatrix::nvfp4(
        fixture_dim(2 * intermediate),
        fixture_dim(hidden),
        1,
        &gate1.data,
        &gate1.scales,
    )
    .map_err(|error| format!("NVFP4 gate1 descriptor: {error}"))?;
    let down1_desc = HostQuantMatrix::nvfp4(
        fixture_dim(hidden),
        fixture_dim(intermediate),
        101,
        &down1.data,
        &down1.scales,
    )
    .map_err(|error| format!("NVFP4 down1 descriptor: {error}"))?;
    if batch_upload {
        pool.upload_batch(
            stream,
            &[
                ExpertUpload {
                    slot: 1,
                    gate_up: gate1_desc,
                    down: down1_desc,
                },
                ExpertUpload {
                    slot: 0,
                    gate_up: gate0_desc,
                    down: down0_desc,
                },
            ],
        )
        .map_err(|error| format!("NVFP4 upload_batch failed: {error}"))?;
        let duplicate = [
            ExpertUpload {
                slot: 0,
                gate_up: gate1_desc,
                down: down1_desc,
            },
            ExpertUpload {
                slot: 0,
                gate_up: gate0_desc,
                down: down0_desc,
            },
        ];
        expect_client_invalid_argument(
            "NVFP4 duplicate slot batch",
            pool.upload_batch(stream, &duplicate),
        )?;
    } else {
        for (slot, gate, down) in [
            (0u32, &gate0_desc, &down0_desc),
            (1, &gate1_desc, &down1_desc),
        ] {
            pool.upload(stream, slot, gate, down)
                .map_err(|error| format!("NVFP4 upload slot {slot} failed: {error}"))?;
        }
    }
    let prepare_nvfp4 = |rows: usize,
                         cols: usize,
                         fixture: &crate::golden_native_quant::Nvfp4Fixture|
     -> Result<PreparedWeight, String> {
        let shape = [rows as u64, cols as u64];
        let view = WeightView::host_nvfp4(&shape, &fixture.data, &fixture.scales)
            .map_err(|error| format!("NVFP4 weight view failed: {error}"))?;
        ctx.prepare_weight(&view)
            .map_err(|error| format!("NVFP4 weight prepare failed: {error}"))
    };
    let shared_up_weight = prepare_nvfp4(2 * shared_intermediate, hidden, &shared_up)?;
    let shared_down_weight = prepare_nvfp4(hidden, shared_intermediate, &shared_down)?;
    let shared_gate_weight = prepare_nvfp4(1, hidden, &shared_gate)?;

    let hidden_values = dense_values(tokens, hidden, seed + 7);
    let hidden_buffer = upload_f32(ctx, stream, &hidden_values, dtype)?;
    let idx_values = [0u32, 1u32];
    let prob_values = [0.5f32, 0.75f32];
    let slot_values = [0u32, 1u32];
    let idx_buffer = upload_bytes(ctx, stream, &encode_u32(&idx_values))?;
    let prob_buffer = upload_f32(ctx, stream, &prob_values, KESTREL_DTYPE_F32)?;
    let slots_buffer = upload_bytes(ctx, stream, &encode_u32(&slot_values))?;
    let slot_refs: Vec<Option<(&[f32], &[f32])>> = vec![
        Some((gate0.values.as_slice(), down0.values.as_slice())),
        Some((gate1.values.as_slice(), down1.values.as_slice())),
    ];
    for shared_mode in [0u8, 2u8] {
        let label = format!("NVFP4 cached shared {shared_mode}");
        let out_buffer = allocate(
            ctx,
            allocation_bytes(&[tokens as u64, hidden as u64], dtype)?,
        )?;
        let (up, down_w, gate_w) = if shared_mode > 0 {
            (
                Some(&shared_up_weight),
                Some(&shared_down_weight),
                Some(&shared_gate_weight),
            )
        } else {
            (None, None, None)
        };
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
            up,
            down_w,
            gate_w,
            fixture_dim(experts),
            fixture_dim(top_k),
            fixture_dim(intermediate),
            if shared_mode > 0 {
                fixture_dim(shared_intermediate)
            } else {
                0
            },
            fixture_dim(hidden),
        )
        .map_err(|error| format!("{label} forward failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
        let shared_golden = (shared_mode > 0).then_some(SharedGolden {
            gate_up: &shared_up.values,
            down: &shared_down.values,
            gate_weight: Some(&shared_gate.values),
            intermediate: shared_intermediate,
        });
        let expected = moe_forward_cached_golden(
            &hidden_values,
            tokens,
            hidden,
            intermediate,
            top_k,
            &idx_values,
            &prob_values,
            &slot_values,
            &slot_refs,
            shared_golden.as_ref(),
        )?;
        compare_close(&actual, &expected, dtype, &label)?;
    }
    Ok(())
}

fn verify_negative_validation(ctx: &Context, stream: &Stream) -> Result<(), String> {
    let rows = 2usize;
    let cols = NVFP4_GROUP_ELEMENTS;
    let fixture = nvfp4_fixture(rows, cols, 77)?;
    let shape = [rows as u64, cols as u64];
    expect_client_invalid_argument(
        "NVFP4 short data",
        WeightView::host_nvfp4(
            &shape,
            &fixture.data[..fixture.data.len() - 1],
            &fixture.scales,
        )
        .map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "NVFP4 misaligned cols",
        WeightView::host_nvfp4(
            &[rows as u64, (cols - 1) as u64],
            &fixture.data,
            &fixture.scales,
        )
        .map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "NVFP4 short scales",
        WeightView::host_nvfp4(
            &shape,
            &fixture.data,
            &fixture.scales[..fixture.scales.len() - 1],
        )
        .map(|_| ()),
    )?;
    let mut bad_global = fixture.scales.clone();
    let tail = bad_global.len() - 4;
    bad_global[tail..].copy_from_slice(&f32::NAN.to_le_bytes());
    expect_client_invalid_argument(
        "NVFP4 non-finite global scale",
        WeightView::host_nvfp4(&shape, &fixture.data, &bad_global).map(|_| ()),
    )?;
    bad_global[tail..].copy_from_slice(&0.0f32.to_le_bytes());
    expect_client_invalid_argument(
        "NVFP4 zero global scale",
        WeightView::host_nvfp4(&shape, &fixture.data, &bad_global).map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "NVFP4 host matrix short scales",
        HostQuantMatrix::nvfp4(
            fixture_dim(rows),
            fixture_dim(cols),
            1,
            &fixture.data,
            &fixture.scales[..fixture.scales.len() - 1],
        )
        .map(|_| ()),
    )?;

    let view = WeightView::host_nvfp4(&shape, &fixture.data, &fixture.scales)
        .map_err(|error| format!("NVFP4 negative base view: {error}"))?;
    let bad_schema = KestrelQuantSchema {
        struct_size: kestrel_backend_abi::abi_size::<KestrelQuantSchema>(),
        kind: KESTREL_QUANT_NVFP4,
        storage_dtype: KESTREL_DTYPE_F32,
        scale_dtype: KESTREL_DTYPE_F16,
        zero_point_dtype: KESTREL_DTYPE_UINT32,
        group_size: 32,
        flags: 1,
        reserved0: 0,
    };
    expect_client_invalid_argument(
        "NVFP4 schema validation",
        view.with_quant(bad_schema).map(|_| ()),
    )?;

    let bad_layout = ExpertPoolLayout {
        gate_up_rows: 4,
        gate_up_cols: fixture_dim(cols - 1),
        down_rows: 2,
        down_cols: fixture_dim(cols),
        quant_kind: HostQuantKind::Nvfp4,
    };
    expect_client_invalid_argument(
        "NVFP4 pool misaligned cols",
        ctx.create_expert_pool(1, bad_layout).map(|_| ()),
    )?;

    // A pool upload with a malformed scales tail must fail closed.
    let layout = ExpertPoolLayout {
        gate_up_rows: fixture_dim(2 * cols),
        gate_up_cols: fixture_dim(cols),
        down_rows: fixture_dim(cols),
        down_cols: fixture_dim(cols),
        quant_kind: HostQuantKind::Nvfp4,
    };
    let pool = ctx
        .create_expert_pool(1, layout)
        .map_err(|error| format!("NVFP4 validation pool create: {error}"))?;
    let gate_fixture = nvfp4_fixture(2 * cols, cols, 88)?;
    let down_fixture = nvfp4_fixture(cols, cols, 89)?;
    let gate = HostQuantMatrix::nvfp4(
        fixture_dim(2 * cols),
        fixture_dim(cols),
        1,
        &gate_fixture.data,
        &gate_fixture.scales,
    )
    .map_err(|error| format!("NVFP4 validation gate: {error}"))?;
    let down = HostQuantMatrix::nvfp4(
        fixture_dim(cols),
        fixture_dim(cols),
        2,
        &down_fixture.data,
        &down_fixture.scales,
    )
    .map_err(|error| format!("NVFP4 validation down: {error}"))?;
    let short_scales = HostQuantMatrix {
        scales: &gate_fixture.scales[..gate_fixture.scales.len() - 1],
        ..gate
    };
    expect_client_invalid_argument(
        "NVFP4 upload short scales",
        pool.upload(stream, 0, &short_scales, &down),
    )?;
    let wrong_kind = HostQuantMatrix {
        kind: HostQuantKind::W4Group32,
        ..gate
    };
    expect_client_invalid_argument(
        "NVFP4 upload kind mismatch",
        pool.upload(stream, 0, &wrong_kind, &down),
    )?;
    // A valid upload still works after rejected ones (slot untouched).
    pool.upload(stream, 0, &gate, &down)
        .map_err(|error| format!("NVFP4 valid upload after failures: {error}"))?;
    Ok(())
}

pub(crate) fn native_quant(plugin: &Plugin, dtypes: &[u32]) -> Result<Option<String>, String> {
    let caps = plugin
        .device_caps(0)
        .map_err(|error| format!("device_caps(0) failed: {error}"))?;
    if !caps.supports_quant(KESTREL_QUANT_NVFP4) {
        return Ok(None);
    }
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| {
        verify_weight(&context, &stream, dtype)?;
        verify_pool(&context, &stream, dtype, false)
    })?;
    verify_negative_validation(&context, &stream)?;
    Ok(Some(format!(
        "NVFP4 [{}] prepare/gemm/embedding + expert pool upload/cached forward + validation; {detail}",
        kind_label(KESTREL_QUANT_NVFP4)
    )))
}

pub(crate) fn upload_batch(plugin: &Plugin, dtypes: &[u32]) -> Result<Option<String>, String> {
    let caps = plugin
        .device_caps(0)
        .map_err(|error| format!("device_caps(0) failed: {error}"))?;
    if !caps.supports_quant(KESTREL_QUANT_NVFP4) {
        return Ok(None);
    }
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| verify_pool(&context, &stream, dtype, true))?;
    Ok(Some(format!("NVFP4 batch upload/cached forward; {detail}")))
}
