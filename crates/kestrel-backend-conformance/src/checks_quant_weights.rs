// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    BackendError, Context, EmbeddingArgs, GemmArgs, Plugin, PreparedWeight, Stream,
    WeightDataSource, WeightView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT4, KESTREL_DTYPE_INT8,
    KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_DTYPE_UNKNOWN, KESTREL_QUANT_BLOCK_SCALED,
    KESTREL_QUANT_FLAG_ASYMMETRIC, KESTREL_QUANT_PER_CHANNEL, KESTREL_QUANT_PER_GROUP,
    KESTREL_QUANT_PER_TENSOR, KestrelQuantSchema,
};

use crate::checks_quant_qwen4;
use crate::dtype::encode_u32;
use crate::golden::{self, GemmGolden};
use crate::golden_quant;
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32,
    expect_client_invalid_argument, expect_invalid_or_unsupported_status, is_unsupported_error,
    open_session, representable_values, run_for_dtypes, skipped_detail, sync, upload_bytes,
    upload_f32,
};
use kestrel_model_qwen4_ext::Qwen4Ops;

#[derive(Clone, Copy)]
struct QuantFixture<'a> {
    dtype: u32,
    shape: &'a [u64],
    data: &'a [u8],
    schema: Option<KestrelQuantSchema>,
    scales: Option<&'a [u8]>,
    zero_points: Option<&'a [u8]>,
}

const W4_SHAPE: [u64; 2] = [2, 64];
const W4_DATA: [u8; 64] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF,
    0xFF, 0xEE, 0xDD, 0xCC, 0xBB, 0xAA, 0x99, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x00,
    0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78, 0x78,
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
];
// F16 little-endian scales: [0.5, 0.25, 0.0, -0.5].
const W4_SCALE_BYTES: [u8; 8] = [0x00, 0x38, 0x00, 0x34, 0x00, 0x00, 0x00, 0xB8];

const W8_SHAPE: [u64; 2] = [3, 4];
const W8_DATA: [u8; 12] = [
    0x01, 0xFF, 0x02, 0xFE, 0x80, 0x7F, 0x00, 0xF8, 0x03, 0xFC, 0x05, 0xFA,
];
// F16 little-endian per-row scales: [0.5, 0.25, 0.0].
const W8_SCALE_BYTES: [u8; 6] = [0x00, 0x38, 0x00, 0x34, 0x00, 0x00];

pub(crate) fn quant_weights(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let caps = plugin
        .device_caps(0)
        .map_err(|error| format!("device_caps(0) failed: {error}"))?;
    let block_scaled = caps.supports_quant(KESTREL_QUANT_BLOCK_SCALED);
    let per_channel = caps.supports_quant(KESTREL_QUANT_PER_CHANNEL);
    if !block_scaled && !per_channel {
        return Ok(skipped_detail(
            "device 0 quant_mask advertises neither KESTREL_QUANT_BLOCK_SCALED nor KESTREL_QUANT_PER_CHANNEL",
        ));
    }
    let (context, stream) = open_session(plugin)?;
    let qwen4_ops = match Qwen4Ops::query(plugin) {
        Ok(ops) => Some(ops),
        Err(error) if is_unsupported_error(&error) => None,
        Err(error) => return Err(format!("query qwen4.ops failed: {error}")),
    };
    let detail = run_for_dtypes(dtypes, |dtype| {
        run_quant_dtype(
            &context,
            &stream,
            dtype,
            block_scaled,
            per_channel,
            qwen4_ops.as_ref(),
        )
    })?;
    let source_dtype = dtypes
        .first()
        .copied()
        .ok_or_else(|| String::from("no supported test dtype"))?;
    verify_device_weight_sources(&context, &stream, source_dtype, block_scaled, per_channel)?;
    verify_invalid_quantized_views(&context)?;
    let mut formats = Vec::new();
    if block_scaled {
        formats.push("block_scaled_int4");
    }
    if per_channel {
        formats.push("per_channel_int8");
    }
    let qwen4_detail = if per_channel {
        if qwen4_ops.is_some() {
            " + quantized qwen4 ops (hyper/moe/ple_embedded)"
        } else {
            "; quantized qwen4 ops skipped: qwen4.ops extension unavailable"
        }
    } else {
        ""
    };
    Ok(format!(
        "canonical v1.0 {} prepare/gemm(alpha+beta+bias)+embedding + device sources + invalid quant views rejected{qwen4_detail}; {detail}",
        formats.join(" + ")
    ))
}

fn run_quant_dtype(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    block_scaled: bool,
    per_channel: bool,
    qwen4_ops: Option<&Qwen4Ops>,
) -> Result<(), String> {
    if block_scaled {
        verify_block_scaled(ctx, stream, dtype)?;
    }
    if per_channel {
        verify_per_channel(ctx, stream, dtype)?;
        if let Some(ops) = qwen4_ops {
            checks_quant_qwen4::verify_quantized_qwen4_ops(ctx, stream, dtype, ops)?;
        }
    }
    Ok(())
}

fn prepare_block_scaled(
    ctx: &Context,
    data: &[u8],
    scales: &[u8],
) -> Result<PreparedWeight, String> {
    let view = WeightView::host_block_scaled_int4(
        &W4_SHAPE,
        data,
        scales,
        u32::try_from(golden_quant::INT4_GROUP_SIZE).map_err(|_| "INT4 group exceeds u32")?,
    )
    .map_err(|error| format!("WeightView::host_block_scaled_int4 failed: {error}"))?;
    ctx.prepare_weight(&view)
        .map_err(|error| format!("prepare_weight(block_scaled_int4) failed: {error}"))
}

fn prepare_per_channel(
    ctx: &Context,
    data: &[u8],
    scales: &[u8],
) -> Result<PreparedWeight, String> {
    let view = WeightView::host_per_channel_int8(&W8_SHAPE, data, scales)
        .map_err(|error| format!("WeightView::host_per_channel_int8 failed: {error}"))?;
    ctx.prepare_weight(&view)
        .map_err(|error| format!("prepare_weight(per_channel_int8) failed: {error}"))
}

struct GemmExpectation<'a> {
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
    expectation: &GemmExpectation<'_>,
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
            &GemmArgs {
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

struct EmbeddingExpectation<'a> {
    weight_values: &'a [f32],
    vocab: usize,
    hidden: usize,
    tokens: &'a [u32],
}

fn check_embedding(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    prepared: &PreparedWeight,
    expectation: &EmbeddingExpectation<'_>,
    label: &str,
) -> Result<(), String> {
    let EmbeddingExpectation {
        weight_values,
        vocab,
        hidden,
        tokens,
    } = *expectation;
    let token_buffer = upload_bytes(ctx, stream, &encode_u32(tokens))?;
    let out_shape = [tokens.len() as u64, hidden as u64];
    let out_buffer = allocate(ctx, allocation_bytes(&out_shape, dtype)?)?;
    {
        let token_view = dense_view(&token_buffer, KESTREL_DTYPE_UINT32, &[tokens.len() as u64])?;
        let out_view = dense_view(&out_buffer, dtype, &out_shape)?;
        ctx.embedding_lookup(
            stream,
            &EmbeddingArgs {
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

fn verify_block_scaled(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let prepared = prepare_block_scaled(ctx, &W4_DATA, &W4_SCALE_BYTES)?;
    let weight_values =
        golden_quant::decode_block_scaled_int4(&W4_SHAPE, &W4_DATA, &W4_SCALE_BYTES)?;
    let a_values = representable_values(1, 2 * 64);
    let c_init = representable_values(7, 2 * 2);
    let bias = [0.5f32, -0.25];
    check_gemm(
        ctx,
        stream,
        dtype,
        &prepared,
        &GemmExpectation {
            weight_values: &weight_values,
            a_values: &a_values,
            c_init: None,
            bias: None,
            m: 2,
            n: 2,
            k: 64,
            alpha: 1.0,
            beta: 0.0,
        },
        "quant block_scaled gemm no-bias",
    )?;
    check_gemm(
        ctx,
        stream,
        dtype,
        &prepared,
        &GemmExpectation {
            weight_values: &weight_values,
            a_values: &a_values,
            c_init: Some(&c_init),
            bias: Some(&bias),
            m: 2,
            n: 2,
            k: 64,
            alpha: 0.5,
            beta: 0.5,
        },
        "quant block_scaled gemm alpha/beta/bias",
    )?;
    check_embedding(
        ctx,
        stream,
        dtype,
        &prepared,
        &EmbeddingExpectation {
            weight_values: &weight_values,
            vocab: 2,
            hidden: 64,
            tokens: &[1, 0, 1],
        },
        "quant block_scaled embedding",
    )
}

fn verify_per_channel(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let prepared = prepare_per_channel(ctx, &W8_DATA, &W8_SCALE_BYTES)?;
    let weight_values =
        golden_quant::decode_per_channel_int8(&W8_SHAPE, &W8_DATA, &W8_SCALE_BYTES)?;
    let a_values = representable_values(2, 2 * 4);
    let c_init = representable_values(9, 2 * 3);
    let bias = [0.5f32, -0.25, 1.0];
    check_gemm(
        ctx,
        stream,
        dtype,
        &prepared,
        &GemmExpectation {
            weight_values: &weight_values,
            a_values: &a_values,
            c_init: None,
            bias: None,
            m: 2,
            n: 3,
            k: 4,
            alpha: 1.0,
            beta: 0.0,
        },
        "quant per_channel gemm no-bias",
    )?;
    check_gemm(
        ctx,
        stream,
        dtype,
        &prepared,
        &GemmExpectation {
            weight_values: &weight_values,
            a_values: &a_values,
            c_init: Some(&c_init),
            bias: Some(&bias),
            m: 2,
            n: 3,
            k: 4,
            alpha: 0.5,
            beta: 0.5,
        },
        "quant per_channel gemm alpha/beta/bias",
    )?;
    check_embedding(
        ctx,
        stream,
        dtype,
        &prepared,
        &EmbeddingExpectation {
            weight_values: &weight_values,
            vocab: 3,
            hidden: 4,
            tokens: &[2, 0, 1, 2],
        },
        "quant per_channel embedding",
    )
}

fn verify_device_weight_sources(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    block_scaled: bool,
    per_channel: bool,
) -> Result<(), String> {
    if per_channel {
        let weight_values =
            golden_quant::decode_per_channel_int8(&W8_SHAPE, &W8_DATA, &W8_SCALE_BYTES)?;
        let data_buffer = upload_bytes(ctx, stream, &W8_DATA)?;
        let scale_buffer = upload_bytes(ctx, stream, &W8_SCALE_BYTES)?;
        let view = WeightView::quantized(
            KESTREL_QUANT_PER_CHANNEL,
            0,
            &W8_SHAPE,
            WeightDataSource::Device {
                buffer: &data_buffer,
                byte_offset: 0,
                byte_length: W8_DATA.len() as u64,
            },
            WeightDataSource::Device {
                buffer: &scale_buffer,
                byte_offset: 0,
                byte_length: W8_SCALE_BYTES.len() as u64,
            },
            None,
        )
        .map_err(|error| format!("WeightView::quantized(per_channel device) failed: {error}"))?;
        let prepared = ctx
            .prepare_weight(&view)
            .map_err(|error| format!("device-source per_channel prepare_weight failed: {error}"))?;
        let a_values = representable_values(2, 2 * 4);
        check_gemm(
            ctx,
            stream,
            dtype,
            &prepared,
            &GemmExpectation {
                weight_values: &weight_values,
                a_values: &a_values,
                c_init: None,
                bias: None,
                m: 2,
                n: 3,
                k: 4,
                alpha: 1.0,
                beta: 0.0,
            },
            "device-source per_channel gemm",
        )?;
    }
    if block_scaled {
        let weight_values =
            golden_quant::decode_block_scaled_int4(&W4_SHAPE, &W4_DATA, &W4_SCALE_BYTES)?;
        let data_buffer = upload_bytes(ctx, stream, &W4_DATA)?;
        let scale_buffer = upload_bytes(ctx, stream, &W4_SCALE_BYTES)?;
        let view = WeightView::quantized(
            KESTREL_QUANT_BLOCK_SCALED,
            u32::try_from(golden_quant::INT4_GROUP_SIZE).map_err(|_| "INT4 group exceeds u32")?,
            &W4_SHAPE,
            WeightDataSource::Device {
                buffer: &data_buffer,
                byte_offset: 0,
                byte_length: W4_DATA.len() as u64,
            },
            WeightDataSource::Device {
                buffer: &scale_buffer,
                byte_offset: 0,
                byte_length: W4_SCALE_BYTES.len() as u64,
            },
            None,
        )
        .map_err(|error| format!("WeightView::quantized(block_scaled device) failed: {error}"))?;
        let prepared = ctx.prepare_weight(&view).map_err(|error| {
            format!("device-source block_scaled prepare_weight failed: {error}")
        })?;
        let a_values = representable_values(1, 2 * 64);
        check_gemm(
            ctx,
            stream,
            dtype,
            &prepared,
            &GemmExpectation {
                weight_values: &weight_values,
                a_values: &a_values,
                c_init: None,
                bias: None,
                m: 2,
                n: 2,
                k: 64,
                alpha: 1.0,
                beta: 0.0,
            },
            "device-source block_scaled gemm",
        )?;
    }
    Ok(())
}

fn quant_schema(kind: u32, storage_dtype: u32, group_size: u32) -> KestrelQuantSchema {
    KestrelQuantSchema {
        struct_size: kestrel_backend_abi::abi_size::<KestrelQuantSchema>(),
        kind,
        storage_dtype,
        scale_dtype: KESTREL_DTYPE_F16,
        zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
        group_size,
        flags: 0,
        reserved0: 0,
    }
}

impl QuantFixture<'_> {
    fn prepare(self, ctx: &Context) -> Result<(), BackendError> {
        let QuantFixture {
            dtype,
            shape,
            data,
            schema,
            scales,
            zero_points,
        } = self;

        let mut view = WeightView::host(dtype, shape, data)?;
        if let Some(schema) = schema {
            view = view.with_quant(schema)?;
        }
        if let Some(scales) = scales {
            view = view.with_scales(WeightDataSource::Host(scales))?;
        }
        if let Some(zero_points) = zero_points {
            view = view.with_zero_points(WeightDataSource::Host(zero_points))?;
        }
        ctx.prepare_weight(&view).map(|_| ())
    }
}

fn expect_rejected_custom(
    label: &str,
    ctx: &Context,
    fixture: QuantFixture<'_>,
) -> Result<(), String> {
    expect_invalid_or_unsupported_status(label, || fixture.prepare(ctx))
}

fn verify_invalid_quantized_views(ctx: &Context) -> Result<(), String> {
    let per_data = [0u8; 12];
    let per_scales = [0u8; 6];
    let per = quant_schema(KESTREL_QUANT_PER_CHANNEL, KESTREL_DTYPE_INT8, 0);
    let shape = [3u64, 4];
    let valid = QuantFixture {
        dtype: KESTREL_DTYPE_INT8,
        shape: &shape,
        data: &per_data,
        schema: Some(per),
        scales: Some(&per_scales),
        zero_points: None,
    };

    verify_packed_lengths()?;
    expect_rejected_custom(
        "quantized kind PER_TENSOR",
        ctx,
        QuantFixture {
            schema: Some(quant_schema(
                KESTREL_QUANT_PER_TENSOR,
                KESTREL_DTYPE_INT8,
                0,
            )),

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized kind PER_GROUP",
        ctx,
        QuantFixture {
            schema: Some(quant_schema(KESTREL_QUANT_PER_GROUP, KESTREL_DTYPE_INT8, 0)),

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized per_channel group_size=32",
        ctx,
        QuantFixture {
            schema: Some(quant_schema(
                KESTREL_QUANT_PER_CHANNEL,
                KESTREL_DTYPE_INT8,
                32,
            )),

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized storage_dtype F32",
        ctx,
        QuantFixture {
            schema: Some(quant_schema(
                KESTREL_QUANT_PER_CHANNEL,
                KESTREL_DTYPE_F32,
                0,
            )),

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized scale_dtype F32",
        ctx,
        QuantFixture {
            schema: Some(KestrelQuantSchema {
                scale_dtype: KESTREL_DTYPE_F32,
                ..per
            }),

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized zero_point_dtype UINT8",
        ctx,
        QuantFixture {
            schema: Some(KestrelQuantSchema {
                zero_point_dtype: KESTREL_DTYPE_UINT8,
                ..per
            }),

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized asymmetric flags",
        ctx,
        QuantFixture {
            schema: Some(KestrelQuantSchema {
                flags: KESTREL_QUANT_FLAG_ASYMMETRIC,
                ..per
            }),

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized reserved0=1",
        ctx,
        QuantFixture {
            schema: Some(KestrelQuantSchema {
                reserved0: 1,
                ..per
            }),

            ..valid
        },
    )?;
    let long_scales = [0u8; 8];
    let zero_points = [0u8; 1];
    verify_quantized_buffers(ctx, valid, &per_scales, &long_scales, &zero_points)
}

fn verify_packed_lengths() -> Result<(), String> {
    expect_client_invalid_argument(
        "host_block_scaled_int4 group_size=16",
        WeightView::host_block_scaled_int4(&W4_SHAPE, &W4_DATA, &W4_SCALE_BYTES, 16).map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "host_block_scaled_int4 short data",
        WeightView::host_block_scaled_int4(
            &W4_SHAPE,
            &W4_DATA[..63],
            &W4_SCALE_BYTES,
            u32::try_from(golden_quant::INT4_GROUP_SIZE).map_err(|_| "INT4 group exceeds u32")?,
        )
        .map(|_| ()),
    )?;
    expect_client_invalid_argument(
        "host_per_channel_int8 short scales",
        WeightView::host_per_channel_int8(&W8_SHAPE, &W8_DATA, &W8_SCALE_BYTES[..5]).map(|_| ()),
    )?;

    Ok(())
}

fn verify_quantized_buffers(
    ctx: &Context,
    valid: QuantFixture<'_>,
    per_scales: &[u8],
    long_scales: &[u8],
    zero_points: &[u8],
) -> Result<(), String> {
    expect_rejected_custom(
        "quantized view dtype UINT8",
        ctx,
        QuantFixture {
            dtype: KESTREL_DTYPE_UINT8,

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized missing scales",
        ctx,
        QuantFixture {
            scales: None,

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized short scales",
        ctx,
        QuantFixture {
            scales: Some(&per_scales[..4]),

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized long scales",
        ctx,
        QuantFixture {
            scales: Some(long_scales),

            ..valid
        },
    )?;
    expect_rejected_custom(
        "quantized zero_points present",
        ctx,
        QuantFixture {
            zero_points: Some(zero_points),
            ..valid
        },
    )?;
    expect_rejected_custom(
        "block_scaled schema on INT8 host view",
        ctx,
        QuantFixture {
            schema: Some(quant_schema(
                KESTREL_QUANT_BLOCK_SCALED,
                KESTREL_DTYPE_INT4,
                32,
            )),

            ..valid
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_built_quant_vectors_decode_to_exact_values() {
        let w4 = golden_quant::decode_block_scaled_int4(&W4_SHAPE, &W4_DATA, &W4_SCALE_BYTES)
            .expect("decode block scaled");
        assert_eq!(w4.len(), 128);
        assert_eq!(&w4[0..8], &[0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5]);
        assert_eq!(
            &w4[16..24],
            &[-4.0, -4.0, -3.5, -3.5, -3.0, -3.0, -2.5, -2.5]
        );
        assert_eq!(
            &w4[24..32],
            &[-2.0, -2.0, -1.5, -1.5, -1.0, -1.0, -0.5, -0.5]
        );
        assert_eq!(&w4[32..36], &[-0.25, -0.25, -0.5, -0.5]);
        assert_eq!(&w4[46..50], &[-2.0, -2.0, 1.75, 1.75]);
        assert_eq!(&w4[60..64], &[0.25, 0.25, 0.0, 0.0]);
        let zero_group = &w4[64..96];
        assert!(zero_group.iter().all(|&value| value == 0.0));
        assert_eq!(&w4[96..104], &[0.0, -0.5, 0.0, -0.5, 0.0, -0.5, 0.0, -0.5]);

        let w8 = golden_quant::decode_per_channel_int8(&W8_SHAPE, &W8_DATA, &W8_SCALE_BYTES)
            .expect("decode per channel");
        assert_eq!(w8.len(), 12);
        assert_eq!(&w8[0..4], &[0.5, -0.5, 1.0, -1.0]);
        assert_eq!(&w8[4..8], &[-32.0, 31.75, 0.0, -2.0]);
        assert_eq!(&w8[8..12], &[0.0, 0.0, 0.0, 0.0]);
    }
}
