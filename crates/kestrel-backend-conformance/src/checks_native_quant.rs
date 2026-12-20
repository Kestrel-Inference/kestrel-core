// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_dim;
use kestrel_backend::{
    Context, ExpertPoolLayout, HostQuantKind, HostQuantMatrix, Plugin, PreparedWeight, Stream,
    WeightDataSource, WeightView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT8, KESTREL_DTYPE_UINT8,
    KESTREL_DTYPE_UINT32, KESTREL_DTYPE_UNKNOWN, KESTREL_QUANT_FLAG_ASYMMETRIC,
    KESTREL_QUANT_PER_TENSOR, KestrelQuantSchema,
};

use crate::checks_expert_pool_util::cached_with;
use crate::dtype::encode_u32;
use crate::golden::{self, GemmGolden};
use crate::golden_expert_pool::{SharedGolden, dense_values, moe_forward_cached_golden};
use crate::golden_native_quant::{self, REPRESENTATIVE_KINDS, kind_label};
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32,
    expect_client_invalid_argument, expect_unsupported_status, open_session, representable_values,
    run_for_dtypes, skipped_detail, sync, upload_bytes, upload_f32,
};

pub(crate) fn native_quant(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let caps = plugin
        .device_caps(0)
        .map_err(|error| format!("device_caps(0) failed: {error}"))?;
    let advertised: Vec<u32> = REPRESENTATIVE_KINDS
        .iter()
        .copied()
        .filter(|&kind| caps.supports_quant(kind))
        .collect();
    let nvfp4_detail = crate::checks_nvfp4::native_quant(plugin, dtypes)?;
    if advertised.is_empty() {
        return match nvfp4_detail {
            Some(detail) => Ok(detail),
            None => Ok(skipped_detail(
                "device 0 quant_mask advertises no representative native GGUF/MX/NVFP4 quant kinds",
            )),
        };
    }
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| {
        for &kind in &advertised {
            verify_native_weight_gemm_embedding(&context, &stream, dtype, kind)?;
            verify_native_pool_cached(&context, &stream, dtype, kind)?;
        }
        Ok(())
    })?;
    verify_negative_validation(&context, &stream, advertised[0])?;
    let labels: Vec<&str> = advertised.iter().map(|&kind| kind_label(kind)).collect();
    let mut output = format!(
        "native GGUF/MX prepare/gemm/embedding + expert pool upload/cached forward + validation [{}]; {detail}",
        labels.join(", ")
    );
    if let Some(extra) = nvfp4_detail {
        output.push_str("; ");
        output.push_str(&extra);
    }
    Ok(output)
}

struct NativeGemmExpectation<'a> {
    weight_values: &'a [f32],
    a_values: &'a [f32],
    c_init: Option<&'a [f32]>,
    bias: Option<&'a [f32]>,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
}

fn check_gemm(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    prepared: &PreparedWeight,
    expectation: &NativeGemmExpectation<'_>,
    label: &str,
) -> Result<(), String> {
    let expected = golden::gemm(&GemmGolden {
        a: expectation.a_values,
        weight: expectation.weight_values,
        c_init: if expectation.beta != 0.0 {
            expectation.c_init
        } else {
            None
        },
        bias: expectation.bias,
        m: expectation.m,
        n: expectation.n,
        k: expectation.k,
        alpha: expectation.alpha as f64,
        beta: expectation.beta as f64,
    })?;
    let a_shape = [expectation.m as u64, expectation.k as u64];
    let c_shape = [expectation.m as u64, expectation.n as u64];
    let a_buffer = upload_f32(ctx, stream, expectation.a_values, dtype)?;
    let c_buffer = match expectation.c_init {
        Some(values) if expectation.beta != 0.0 => upload_f32(ctx, stream, values, dtype)?,
        _ => allocate(ctx, allocation_bytes(&c_shape, dtype)?)?,
    };
    let bias_buffer = match expectation.bias {
        Some(values) => Some(upload_f32(ctx, stream, values, dtype)?),
        None => None,
    };
    {
        let a_view = dense_view(&a_buffer, dtype, &a_shape)?;
        let c_view = dense_view(&c_buffer, dtype, &c_shape)?;
        let bias_view = match bias_buffer.as_ref() {
            Some(buffer) => Some(dense_view(buffer, dtype, &[expectation.n as u64])?),
            None => None,
        };
        ctx.gemm(
            stream,
            &kestrel_backend::GemmArgs {
                a: a_view,
                weight: prepared,
                c: c_view,
                bias: bias_view,
                alpha: expectation.alpha,
                beta: expectation.beta,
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
        let row =
            usize::try_from(token).map_err(|_| format!("{label} token {token} exceeds usize"))?;
        if row >= vocab {
            return Err(format!("{label} token {row} >= vocab {vocab}"));
        }
        let start = row * hidden;
        let end = start + hidden;
        let values = weight_values
            .get(start..end)
            .ok_or_else(|| format!("{label} dequantized row {row} unavailable"))?;
        expected.extend(values.iter().map(|&value| value as f64));
    }
    compare_close(&actual, &expected, dtype, label)
}

fn verify_native_weight_gemm_embedding(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    kind: u32,
) -> Result<(), String> {
    let (block_elements, _) = golden_native_quant::block_info(kind)?;
    let rows = 2usize;
    let cols = 2 * block_elements;
    let native = golden_native_quant::fixture(kind, rows, cols, 100 + kind as usize)?;
    let host_kind = HostQuantKind::from_abi_quant_kind(kind)
        .ok_or_else(|| format!("missing HostQuantKind for {kind}"))?;
    let shape = [rows as u64, cols as u64];
    let view = WeightView::host_native_quant(host_kind, &shape, &native.data)
        .map_err(|error| format!("{} native view failed: {error}", kind_label(kind)))?;
    let prepared = ctx
        .prepare_weight(&view)
        .map_err(|error| format!("{} prepare_weight failed: {error}", kind_label(kind)))?;

    let a_values = representable_values(1, rows * cols);
    check_gemm(
        ctx,
        stream,
        dtype,
        &prepared,
        &NativeGemmExpectation {
            weight_values: &native.values,
            a_values: &a_values,
            c_init: None,
            bias: None,
            m: rows,
            n: 2,
            k: cols,
            alpha: 1.0,
            beta: 0.0,
        },
        &format!("native {} gemm", kind_label(kind)),
    )?;
    let a_values2 = representable_values(3, rows * cols);
    let c_init = representable_values(5, rows * 2);
    let bias = [0.5f32, -0.25];
    check_gemm(
        ctx,
        stream,
        dtype,
        &prepared,
        &NativeGemmExpectation {
            weight_values: &native.values,
            a_values: &a_values2,
            c_init: Some(&c_init),
            bias: Some(&bias),
            m: rows,
            n: 2,
            k: cols,
            alpha: 0.5,
            beta: 0.5,
        },
        &format!("native {} gemm alpha/beta/bias", kind_label(kind)),
    )?;
    check_embedding(
        ctx,
        stream,
        dtype,
        &prepared,
        &native.values,
        &[1, 0, 1],
        rows,
        cols,
        &format!("native {} embedding", kind_label(kind)),
    )
}

fn verify_native_pool_cached(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    kind: u32,
) -> Result<(), String> {
    let (block_elements, _) = golden_native_quant::block_info(kind)?;
    let hidden = block_elements;
    let intermediate = block_elements;
    let shared_intermediate = block_elements;
    let experts = 2usize;
    let top_k = 1usize;
    let tokens = 2usize;
    let max_slots = 2usize;
    let host_kind = HostQuantKind::from_abi_quant_kind(kind)
        .ok_or_else(|| format!("missing HostQuantKind for {kind}"))?;
    let seed = 500 + kind as usize * 10;
    let gate0 = golden_native_quant::fixture(kind, 2 * intermediate, hidden, seed)?;
    let down0 = golden_native_quant::fixture(kind, hidden, intermediate, seed + 1)?;
    let gate1 = golden_native_quant::fixture(kind, 2 * intermediate, hidden, seed + 2)?;
    let down1 = golden_native_quant::fixture(kind, hidden, intermediate, seed + 3)?;
    let shared_up = golden_native_quant::fixture(kind, 2 * shared_intermediate, hidden, seed + 4)?;
    let shared_down = golden_native_quant::fixture(kind, hidden, shared_intermediate, seed + 5)?;
    let shared_gate = golden_native_quant::fixture(kind, 1, hidden, seed + 6)?;

    let layout = ExpertPoolLayout {
        gate_up_rows: fixture_dim(2 * intermediate),
        gate_up_cols: fixture_dim(hidden),
        down_rows: fixture_dim(hidden),
        down_cols: fixture_dim(intermediate),
        quant_kind: host_kind,
    };
    let pool = ctx
        .create_expert_pool(fixture_dim(max_slots), layout)
        .map_err(|error| format!("{} create_expert_pool failed: {error}", kind_label(kind)))?;
    for (slot, gate, down) in [(0u32, &gate0, &down0), (1u32, &gate1, &down1)] {
        let gate_desc = HostQuantMatrix::native(
            host_kind,
            fixture_dim(gate.rows),
            fixture_dim(gate.cols),
            u64::from(slot),
            &gate.data,
        )
        .map_err(|error| format!("{} gate descriptor: {error}", kind_label(kind)))?;
        let down_desc = HostQuantMatrix::native(
            host_kind,
            fixture_dim(down.rows),
            fixture_dim(down.cols),
            100 + u64::from(slot),
            &down.data,
        )
        .map_err(|error| format!("{} down descriptor: {error}", kind_label(kind)))?;
        pool.upload(stream, slot, &gate_desc, &down_desc)
            .map_err(|error| format!("{} upload slot {slot} failed: {error}", kind_label(kind)))?;
    }
    let shape_up = [(2 * shared_intermediate) as u64, hidden as u64];
    let view_up = WeightView::host_native_quant(host_kind, &shape_up, &shared_up.data)
        .map_err(|error| format!("{} shared up view: {error}", kind_label(kind)))?;
    let shared_up_weight = ctx
        .prepare_weight(&view_up)
        .map_err(|error| format!("{} shared up prepare: {error}", kind_label(kind)))?;
    let shape_down = [hidden as u64, shared_intermediate as u64];
    let view_down = WeightView::host_native_quant(host_kind, &shape_down, &shared_down.data)
        .map_err(|error| format!("{} shared down view: {error}", kind_label(kind)))?;
    let shared_down_weight = ctx
        .prepare_weight(&view_down)
        .map_err(|error| format!("{} shared down prepare: {error}", kind_label(kind)))?;
    let shape_gate = [1u64, hidden as u64];
    let view_gate = WeightView::host_native_quant(host_kind, &shape_gate, &shared_gate.data)
        .map_err(|error| format!("{} shared gate view: {error}", kind_label(kind)))?;
    let shared_gate_weight = ctx
        .prepare_weight(&view_gate)
        .map_err(|error| format!("{} shared gate prepare: {error}", kind_label(kind)))?;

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
        let label = format!("native {} cached shared {shared_mode}", kind_label(kind));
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

fn verify_negative_validation(ctx: &Context, stream: &Stream, kind: u32) -> Result<(), String> {
    let host_kind = HostQuantKind::from_abi_quant_kind(kind)
        .ok_or_else(|| format!("missing HostQuantKind for {kind}"))?;
    let (block_elements, _) = golden_native_quant::block_info(kind)?;
    let rows = 2usize;
    let cols = block_elements;
    let native = golden_native_quant::fixture(kind, rows, cols, 77)?;
    let shape = [rows as u64, cols as u64];

    expect_client_invalid_argument(
        "native weight short data",
        WeightView::host_native_quant(host_kind, &shape, &native.data[..native.data.len() - 1])
            .map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "native weight misaligned cols",
        WeightView::host_native_quant(host_kind, &[rows as u64, (cols - 1) as u64], &native.data)
            .map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "native weight zero rows",
        WeightView::host_native_quant(host_kind, &[0, cols as u64], &native.data).map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "native weight zero cols",
        WeightView::host_native_quant(host_kind, &[rows as u64, 0], &native.data).map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "native weight non-native kind",
        WeightView::host_native_quant(HostQuantKind::W4Group32, &shape, &native.data).map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "native matrix short data",
        HostQuantMatrix::native(
            host_kind,
            fixture_dim(rows),
            fixture_dim(cols),
            1,
            &native.data[..native.data.len() - 1],
        )
        .map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "native matrix misaligned cols",
        HostQuantMatrix::native(
            host_kind,
            fixture_dim(rows),
            fixture_dim(cols - 1),
            1,
            &native.data,
        )
        .map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "native matrix non-native kind",
        HostQuantMatrix::native(
            HostQuantKind::W8PerChannel,
            fixture_dim(rows),
            fixture_dim(cols),
            1,
            &native.data,
        )
        .map(|_| ()),
    )?;
    let bad_layout = ExpertPoolLayout {
        gate_up_rows: 4,
        gate_up_cols: fixture_dim(cols - 1),
        down_rows: 2,
        down_cols: fixture_dim(cols),
        quant_kind: host_kind,
    };
    expect_client_invalid_argument(
        "native pool misaligned cols",
        ctx.create_expert_pool(1, bad_layout).map(|_| ()),
    )?;

    let base = KestrelQuantSchema {
        struct_size: kestrel_backend_abi::abi_size::<KestrelQuantSchema>(),
        kind,
        storage_dtype: KESTREL_DTYPE_UINT8,
        scale_dtype: KESTREL_DTYPE_UNKNOWN,
        zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
        group_size: fixture_dim(cols),
        flags: 0,
        reserved0: 0,
    };
    let wrong_group = if block_elements == 32 { 64 } else { 32 };
    let bad_schemas = [
        (
            "native schema storage dtype",
            KestrelQuantSchema {
                storage_dtype: KESTREL_DTYPE_INT8,
                ..base
            },
        ),
        (
            "native schema scale dtype",
            KestrelQuantSchema {
                scale_dtype: KESTREL_DTYPE_F16,
                ..base
            },
        ),
        (
            "native schema zero point dtype",
            KestrelQuantSchema {
                zero_point_dtype: KESTREL_DTYPE_UINT8,
                ..base
            },
        ),
        (
            "native schema group size",
            KestrelQuantSchema {
                group_size: wrong_group,
                ..base
            },
        ),
        (
            "native schema flags",
            KestrelQuantSchema {
                flags: KESTREL_QUANT_FLAG_ASYMMETRIC,
                ..base
            },
        ),
        (
            "native schema reserved0",
            KestrelQuantSchema {
                reserved0: 1,
                ..base
            },
        ),
        (
            "native schema other kind",
            KestrelQuantSchema {
                kind: KESTREL_QUANT_PER_TENSOR,
                ..base
            },
        ),
    ];
    for (label, schema) in bad_schemas {
        let bad_view = WeightView::host_native_quant(host_kind, &shape, &native.data)
            .map_err(|error| format!("{label} view: {error}"))?
            .with_quant(schema)
            .map_err(|error| format!("{label} schema: {error}"))?;
        expect_unsupported_status(label, || ctx.prepare_weight(&bad_view).map(|_| ()))?;
    }
    let small_schema = KestrelQuantSchema {
        struct_size: 4,
        ..base
    };
    expect_client_invalid_argument(
        "native schema small struct_size",
        WeightView::host_native_quant(host_kind, &shape, &native.data)
            .map_err(|error| format!("small schema view: {error}"))?
            .with_quant(small_schema)
            .map(|_| ()),
    )?;
    let one_byte = [1u8];
    let scales_view = WeightView::host_native_quant(host_kind, &shape, &native.data)
        .map_err(|error| format!("scales view: {error}"))?
        .with_scales(WeightDataSource::Host(&one_byte))
        .map_err(|error| format!("scales attach: {error}"))?;
    expect_unsupported_status("native weight scales present", || {
        ctx.prepare_weight(&scales_view).map(|_| ())
    })?;
    let zp_view = WeightView::host_native_quant(host_kind, &shape, &native.data)
        .map_err(|error| format!("zero points view: {error}"))?
        .with_zero_points(WeightDataSource::Host(&one_byte))
        .map_err(|error| format!("zero points attach: {error}"))?;
    expect_unsupported_status("native weight zero points present", || {
        ctx.prepare_weight(&zp_view).map(|_| ())
    })?;

    let layout = ExpertPoolLayout {
        gate_up_rows: fixture_dim(2 * cols),
        gate_up_cols: fixture_dim(cols),
        down_rows: fixture_dim(cols),
        down_cols: fixture_dim(cols),
        quant_kind: host_kind,
    };
    let pool = ctx
        .create_expert_pool(1, layout)
        .map_err(|error| format!("native validation pool create: {error}"))?;
    let gate_native = golden_native_quant::fixture(kind, 2 * cols, cols, 88)?;
    let down_native = golden_native_quant::fixture(kind, cols, cols, 89)?;
    let gate = HostQuantMatrix::native(
        host_kind,
        fixture_dim(2 * cols),
        fixture_dim(cols),
        1,
        &gate_native.data,
    )
    .map_err(|error| format!("native validation gate: {error}"))?;
    let down = HostQuantMatrix::native(
        host_kind,
        fixture_dim(cols),
        fixture_dim(cols),
        2,
        &down_native.data,
    )
    .map_err(|error| format!("native validation down: {error}"))?;
    let short_gate = HostQuantMatrix {
        data: &gate_native.data[..gate_native.data.len() - 1],
        ..gate
    };
    expect_client_invalid_argument(
        "native upload short data",
        pool.upload(stream, 0, &short_gate, &down),
    )?;
    let bad_scales = HostQuantMatrix {
        scales: &one_byte,
        ..gate
    };
    expect_client_invalid_argument(
        "native upload non-empty scales",
        pool.upload(stream, 0, &bad_scales, &down),
    )?;
    let wrong_kind = HostQuantMatrix {
        kind: HostQuantKind::W4Group32,
        ..gate
    };
    expect_client_invalid_argument(
        "native upload kind mismatch",
        pool.upload(stream, 0, &wrong_kind, &down),
    )?;
    let wrong_shape = HostQuantMatrix {
        rows: gate.rows + 1,
        ..gate
    };
    expect_client_invalid_argument(
        "native upload shape mismatch",
        pool.upload(stream, 0, &wrong_shape, &down),
    )?;
    expect_client_invalid_argument(
        "native upload slot out of range",
        pool.upload(stream, 1, &gate, &down),
    )?;
    pool.upload(stream, 0, &gate, &down)
        .map_err(|error| format!("native valid upload failed: {error}"))?;
    Ok(())
}
