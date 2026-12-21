// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    AddArgs, BackendError, Buffer, Context, Plugin, Stream, TensorView, WeightDataSource,
    WeightView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT8, KESTREL_QUANT_BLOCK_SCALED,
    KESTREL_QUANT_FLAG_ASYMMETRIC, KESTREL_QUANT_PER_CHANNEL, KESTREL_QUANT_PER_GROUP,
    KESTREL_QUANT_PER_TENSOR, KestrelQuantSchema, quant_schema_plain,
};

use crate::dtype::{dtype_label, encode_f32};
use crate::golden;
use crate::harness::{
    allocate, allocation_bytes, check_total_supported, compare_close, download_f32,
    expect_client_invalid_argument, expect_unsupported_status, open_session, sync, upload_f32,
};

struct AddBuffers<'a> {
    a: &'a Buffer,
    b: &'a Buffer,
    out: &'a Buffer,
}

const VALUES: [f32; 4] = [0.5, -1.0, 1.5, -0.25];
const OTHER: [f32; 4] = [-0.5, 1.0, 0.25, 0.75];

fn quant_schema(kind: u32, dtype: u32) -> KestrelQuantSchema {
    KestrelQuantSchema {
        struct_size: kestrel_backend_abi::abi_size::<KestrelQuantSchema>(),
        kind,
        storage_dtype: dtype,
        scale_dtype: KESTREL_DTYPE_F32,
        zero_point_dtype: KESTREL_DTYPE_UINT8,
        group_size: 32,
        flags: KESTREL_QUANT_FLAG_ASYMMETRIC,
        reserved0: 0,
    }
}

pub(crate) fn quant_metadata(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let dtype = check_total_supported(dtypes)?;
    let a = upload_f32(&context, &stream, &VALUES, dtype)?;
    let b = upload_f32(&context, &stream, &OTHER, dtype)?;
    let out = allocate(&context, allocation_bytes(&[2, 2], dtype)?)?;
    let weight_bytes = encode_f32(&VALUES, dtype)?;

    verify_invalid_quant_struct_size(&a, &weight_bytes, dtype)?;
    verify_quant_none_passthrough(
        &context,
        &stream,
        AddBuffers {
            a: &a,
            b: &b,
            out: &out,
        },
        &weight_bytes,
        dtype,
    )?;
    verify_unsupported_quant_kinds(
        &context,
        &stream,
        AddBuffers {
            a: &a,
            b: &b,
            out: &out,
        },
        &weight_bytes,
        dtype,
    )?;
    verify_unsupported_weight_sources(&context, &weight_bytes, dtype)?;
    Ok(format!(
        "quant struct_size rejected; quant NONE passthrough OK; 4 quant kinds + weight quant/scales/zero_points -> UNSUPPORTED ({})",
        dtype_label(dtype)
    ))
}

fn verify_invalid_quant_struct_size(
    a: &Buffer,
    weight_bytes: &[u8],
    dtype: u32,
) -> Result<(), String> {
    let small = KestrelQuantSchema {
        struct_size: 4,
        ..quant_schema_plain(dtype)
    };
    let tensor = TensorView::dense(a, dtype, &[2, 2]).and_then(|view| view.with_quant(small));
    expect_client_invalid_argument("TensorView quant struct_size=4", tensor)?;
    let tensor_zero = TensorView::dense(a, dtype, &[2, 2]).and_then(|view| {
        view.with_quant(KestrelQuantSchema {
            struct_size: 0,
            ..small
        })
    });
    expect_client_invalid_argument("TensorView quant struct_size=0", tensor_zero)?;
    let weight =
        WeightView::host(dtype, &[2, 2], weight_bytes).and_then(|view| view.with_quant(small));
    expect_client_invalid_argument("WeightView quant struct_size=4", weight)
}

fn verify_quant_none_passthrough(
    context: &Context,
    stream: &Stream,
    buffers: AddBuffers<'_>,
    weight_bytes: &[u8],
    dtype: u32,
) -> Result<(), String> {
    let AddBuffers { a, b, out } = buffers;

    let plain = quant_schema_plain(dtype);
    {
        let a_view = TensorView::dense(a, dtype, &[2, 2])
            .map_err(|error| format!("quant none a: {error}"))?
            .with_quant(plain)
            .map_err(|error| format!("quant none a schema: {error}"))?;
        let b_view = TensorView::dense(b, dtype, &[2, 2])
            .map_err(|error| format!("quant none b: {error}"))?;
        let out_view = TensorView::dense(out, dtype, &[2, 2])
            .map_err(|error| format!("quant none out: {error}"))?;
        context
            .add(
                stream,
                &AddArgs {
                    a: a_view,
                    b: b_view,
                    out: out_view,
                },
            )
            .map_err(|error| format!("quant none add failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(context, stream, out, dtype)?;
    let expected = golden::add(&VALUES, &OTHER)?;
    compare_close(&actual, &expected, dtype, "quant none add out")?;

    let weight_view = WeightView::host(dtype, &[2, 2], weight_bytes)
        .map_err(|error| format!("quant none weight view: {error}"))?
        .with_quant(plain)
        .map_err(|error| format!("quant none weight schema: {error}"))?;
    context
        .prepare_weight(&weight_view)
        .map_err(|error| format!("quant none prepare_weight failed: {error}"))?;
    Ok(())
}

fn run_add_quant(
    context: &Context,
    stream: &Stream,
    buffers: AddBuffers<'_>,
    dtype: u32,
    schema: KestrelQuantSchema,
) -> Result<(), BackendError> {
    let AddBuffers { a, b, out } = buffers;

    let a_view = TensorView::dense(a, dtype, &[2, 2])?.with_quant(schema)?;
    let b_view = TensorView::dense(b, dtype, &[2, 2])?;
    let out_view = TensorView::dense(out, dtype, &[2, 2])?;
    context.add(
        stream,
        &AddArgs {
            a: a_view,
            b: b_view,
            out: out_view,
        },
    )
}

fn verify_unsupported_quant_kinds(
    context: &Context,
    stream: &Stream,
    buffers: AddBuffers<'_>,
    weight_bytes: &[u8],
    dtype: u32,
) -> Result<(), String> {
    let AddBuffers { a, b, out } = buffers;

    for kind in [
        KESTREL_QUANT_PER_TENSOR,
        KESTREL_QUANT_PER_CHANNEL,
        KESTREL_QUANT_PER_GROUP,
        KESTREL_QUANT_BLOCK_SCALED,
    ] {
        let schema = quant_schema(kind, dtype);
        expect_unsupported_status(&format!("tensor view quant kind {kind}"), || {
            run_add_quant(context, stream, AddBuffers { a, b, out }, dtype, schema)
        })?;
        expect_unsupported_status(&format!("weight view quant kind {kind}"), || {
            let view = WeightView::host(dtype, &[2, 2], weight_bytes)?.with_quant(schema)?;
            context.prepare_weight(&view).map(|_| ())
        })?;
    }
    Ok(())
}

fn verify_unsupported_weight_sources(
    context: &Context,
    weight_bytes: &[u8],
    dtype: u32,
) -> Result<(), String> {
    expect_unsupported_status("weight scales present", || {
        let view = WeightView::host(dtype, &[2, 2], weight_bytes)?
            .with_scales(WeightDataSource::Host(&[]))?;
        context.prepare_weight(&view).map(|_| ())
    })?;
    expect_unsupported_status("weight zero_points present", || {
        let view = WeightView::host(dtype, &[2, 2], weight_bytes)?
            .with_zero_points(WeightDataSource::Host(&[]))?;
        context.prepare_weight(&view).map(|_| ())
    })
}
