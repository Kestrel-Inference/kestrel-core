// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    AddArgs, BackendError, Context, EmbeddingArgs, GemmArgs, KvCacheWriteArgs, Plugin, RmsNormArgs,
    RopeArgs, SiluAndMulArgs, Stream, TensorView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32, KESTREL_ERR_INVALID_ARG,
    KESTREL_ERR_OUT_OF_MEMORY,
};

use crate::checks_errors_ops;
use crate::dtype::{dtype_label, encode_i32, encode_u32};
use crate::harness::{
    alternative_float_dtype, check_total_supported, expect_client_invalid_argument,
    expect_invalid_arg_status, expect_unsupported_status, is_abi_error_code, open_session,
    prepare_host_weight, upload_bytes, upload_zero_bytes,
};

pub(crate) fn error_paths(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let device_count = plugin.metadata().device_count;
    expect_client_invalid_argument("device_caps out of range", plugin.device_caps(device_count))?;
    expect_client_invalid_argument(
        "open_context out of range",
        plugin.open_context(device_count),
    )?;
    let dtype = check_total_supported(dtypes)?;
    let (context, stream) = open_session(plugin)?;
    verify_copy_bounds(&context, &stream)?;
    verify_cross_context(plugin, &context, &stream, dtype)?;
    verify_embedding(&context, &stream, dtype)?;
    verify_rms_norm(&context, &stream, dtype)?;
    verify_add(&context, &stream, dtype)?;
    verify_silu_and_mul(&context, &stream, dtype)?;
    verify_rope(&context, &stream, dtype)?;
    verify_kv_cache_write(&context, &stream, dtype)?;
    checks_errors_ops::verify_attention(&context, &stream, dtype)?;
    checks_errors_ops::verify_gemm(&context, &stream, dtype)?;
    checks_errors_ops::verify_argmax(&context, &stream, dtype)?;
    checks_errors_ops::verify_sample(&context, &stream, dtype)?;
    checks_errors_ops::verify_prepare_weight(&context, &stream, dtype)?;
    Ok(format!(
        "device index + copy bounds/cross-context + all op categories rejected with ABI errors ({})",
        dtype_label(dtype)
    ))
}

fn verify_copy_bounds(ctx: &Context, stream: &Stream) -> Result<(), String> {
    let buffer = upload_zero_bytes(ctx, stream, 8)?;
    let mut small_out = [0u8; 4];
    expect_client_invalid_argument(
        "copy_h2d exceeds buffer",
        ctx.copy_h2d(stream, &[1u8, 2, 3], &buffer, 6),
    )?;
    expect_client_invalid_argument(
        "copy_d2h exceeds buffer",
        ctx.copy_d2h(stream, &buffer, 6, &mut small_out),
    )?;
    expect_client_invalid_argument(
        "copy_d2d offset overflow",
        ctx.copy_d2d(stream, &buffer, u64::MAX, &buffer, 0, 1),
    )?;
    expect_client_invalid_argument(
        "memset_bytes exceeds buffer",
        ctx.memset_bytes(stream, &buffer, 4, 0xAA, 5),
    )?;
    expect_client_invalid_argument(
        "pinned_host exceeds slice limit",
        ctx.alloc_pinned_host(u64::MAX),
    )?;
    for attempt in 0..2 {
        match ctx.alloc_buffer(u64::MAX) {
            Err(BackendError::Status { code, .. })
                if is_abi_error_code(code)
                    && matches!(code, KESTREL_ERR_OUT_OF_MEMORY | KESTREL_ERR_INVALID_ARG) => {}
            Err(BackendError::Status { code, name, .. }) => {
                return Err(format!(
                    "alloc_buffer(u64::MAX) attempt {}: unexpected status {code} ({name})",
                    attempt + 1
                ));
            }
            Err(other) => {
                return Err(format!(
                    "alloc_buffer(u64::MAX) attempt {}: expected OUT_OF_MEMORY or INVALID_ARG status, got {other}",
                    attempt + 1
                ));
            }
            Ok(_) => {
                return Err(format!(
                    "alloc_buffer(u64::MAX) attempt {}: unexpectedly succeeded",
                    attempt + 1
                ));
            }
        }
    }
    Ok(())
}

fn verify_cross_context(
    plugin: &Plugin,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let (other_ctx, other_stream) = open_session(plugin)?;
    let own_buffer = upload_zero_bytes(ctx, stream, 32)?;
    let other_buffer = upload_zero_bytes(&other_ctx, &other_stream, 32)?;
    let stream_result = ctx.copy_h2d(&other_stream, &[1u8; 4], &own_buffer, 0);
    expect_client_invalid_argument("copy_h2d foreign stream", stream_result)?;
    let buffer_result = ctx.copy_h2d(stream, &[1u8; 4], &other_buffer, 0);
    expect_client_invalid_argument("copy_h2d foreign buffer", buffer_result)?;

    let event = ctx
        .create_event()
        .map_err(|error| format!("cross-context event create failed: {error}"))?;
    let foreign_event = other_ctx
        .create_event()
        .map_err(|error| format!("cross-context foreign event create failed: {error}"))?;
    let wait_result = stream.wait_event(&foreign_event);
    expect_client_invalid_argument("wait_event foreign event", wait_result)?;
    let record_result = event.record(&other_stream);
    expect_client_invalid_argument("event_record foreign stream", record_result)?;

    let foreign_view_buffer = upload_zero_bytes(&other_ctx, &other_stream, 32)?;
    let own_a = upload_zero_bytes(ctx, stream, 32)?;
    let own_b = upload_zero_bytes(ctx, stream, 32)?;
    let own_out = upload_zero_bytes(ctx, stream, 32)?;
    let add_result = (|| -> Result<(), BackendError> {
        let a_view = TensorView::dense(&own_a, dtype, &[2, 2])?;
        let b_view = TensorView::dense(&own_b, dtype, &[2, 2])?;
        let foreign_view = TensorView::dense(&foreign_view_buffer, dtype, &[2, 2])?;
        ctx.add(
            stream,
            &AddArgs {
                a: a_view,
                b: b_view,
                out: foreign_view,
            },
        )
    })();
    expect_client_invalid_argument("add foreign tensor view", add_result)?;

    let foreign_weight = prepare_host_weight(&other_ctx, dtype, &[2, 2], &[0.0f32; 4])?;
    let gemm_result = (|| -> Result<(), BackendError> {
        let a_view = TensorView::dense(&own_a, dtype, &[2, 2])?;
        let c_view = TensorView::dense(&own_out, dtype, &[2, 2])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &foreign_weight,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
    })();
    expect_client_invalid_argument("gemm foreign prepared weight", gemm_result)
}

fn verify_embedding(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let other = alternative_float_dtype(dtype)?;
    let weight = prepare_host_weight(ctx, dtype, &[2, 2], &[0.0f32; 4])?;
    let tokens = upload_bytes(ctx, stream, &encode_u32(&[0]))?;
    let tokens_oor = upload_bytes(ctx, stream, &encode_u32(&[2]))?;
    let tokens_f32 = upload_zero_bytes(ctx, stream, 4)?;
    let out = upload_zero_bytes(ctx, stream, 32)?;
    let out_other = upload_zero_bytes(ctx, stream, 32)?;
    let out_wrong_shape = upload_zero_bytes(ctx, stream, 32)?;
    let out_rank1 = upload_zero_bytes(ctx, stream, 32)?;

    expect_invalid_arg_status("embedding token dtype F32", || {
        let token_view = TensorView::dense(&tokens_f32, KESTREL_DTYPE_F32, &[1])?;
        let out_view = TensorView::dense(&out, dtype, &[1, 2])?;
        ctx.embedding_lookup(
            stream,
            &EmbeddingArgs {
                weight: &weight,
                token_ids: token_view,
                out: out_view,
            },
        )
    })?;
    expect_invalid_arg_status("embedding token out of range", || {
        let token_view = TensorView::dense(&tokens_oor, KESTREL_DTYPE_UINT32, &[1])?;
        let out_view = TensorView::dense(&out, dtype, &[1, 2])?;
        ctx.embedding_lookup(
            stream,
            &EmbeddingArgs {
                weight: &weight,
                token_ids: token_view,
                out: out_view,
            },
        )
    })?;
    expect_invalid_arg_status("embedding out dtype mismatch", || {
        let token_view = TensorView::dense(&tokens, KESTREL_DTYPE_UINT32, &[1])?;
        let out_view = TensorView::dense(&out_other, other, &[1, 2])?;
        ctx.embedding_lookup(
            stream,
            &EmbeddingArgs {
                weight: &weight,
                token_ids: token_view,
                out: out_view,
            },
        )
    })?;
    expect_invalid_arg_status("embedding out hidden mismatch", || {
        let token_view = TensorView::dense(&tokens, KESTREL_DTYPE_UINT32, &[1])?;
        let out_view = TensorView::dense(&out_wrong_shape, dtype, &[1, 3])?;
        ctx.embedding_lookup(
            stream,
            &EmbeddingArgs {
                weight: &weight,
                token_ids: token_view,
                out: out_view,
            },
        )
    })?;
    expect_invalid_arg_status("embedding out rank 1", || {
        let token_view = TensorView::dense(&tokens, KESTREL_DTYPE_UINT32, &[1])?;
        let out_view = TensorView::dense(&out_rank1, dtype, &[2])?;
        ctx.embedding_lookup(
            stream,
            &EmbeddingArgs {
                weight: &weight,
                token_ids: token_view,
                out: out_view,
            },
        )
    })
}

fn verify_rms_norm(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let other = alternative_float_dtype(dtype)?;
    let input = upload_zero_bytes(ctx, stream, 32)?;
    let weight = upload_zero_bytes(ctx, stream, 32)?;
    let weight_other = upload_zero_bytes(ctx, stream, 32)?;
    let weight_three = upload_zero_bytes(ctx, stream, 32)?;
    let out = upload_zero_bytes(ctx, stream, 32)?;
    let input_i32 = upload_zero_bytes(ctx, stream, 32)?;
    let input_rank1 = upload_zero_bytes(ctx, stream, 32)?;

    for (label, eps) in [
        ("rms_norm eps=-1.0", -1.0f32),
        ("rms_norm eps=NaN", f32::NAN),
    ] {
        expect_invalid_arg_status(label, || {
            let input_view = TensorView::dense(&input, dtype, &[1, 2])?;
            let weight_view = TensorView::dense(&weight, dtype, &[2])?;
            let out_view = TensorView::dense(&out, dtype, &[1, 2])?;
            ctx.rms_norm(
                stream,
                &RmsNormArgs {
                    input: input_view,
                    weight: weight_view,
                    out: out_view,
                    eps,
                },
            )
        })?;
    }
    expect_invalid_arg_status("rms_norm weight dtype mismatch", || {
        let input_view = TensorView::dense(&input, dtype, &[1, 2])?;
        let weight_view = TensorView::dense(&weight_other, other, &[2])?;
        let out_view = TensorView::dense(&out, dtype, &[1, 2])?;
        ctx.rms_norm(
            stream,
            &RmsNormArgs {
                input: input_view,
                weight: weight_view,
                out: out_view,
                eps: 1e-5,
            },
        )
    })?;
    expect_invalid_arg_status("rms_norm hidden mismatch", || {
        let input_view = TensorView::dense(&input, dtype, &[1, 2])?;
        let weight_view = TensorView::dense(&weight_three, dtype, &[3])?;
        let out_view = TensorView::dense(&out, dtype, &[1, 2])?;
        ctx.rms_norm(
            stream,
            &RmsNormArgs {
                input: input_view,
                weight: weight_view,
                out: out_view,
                eps: 1e-5,
            },
        )
    })?;
    expect_invalid_arg_status("rms_norm input rank 1", || {
        let input_view = TensorView::dense(&input_rank1, dtype, &[2])?;
        let weight_view = TensorView::dense(&weight, dtype, &[2])?;
        let out_view = TensorView::dense(&out, dtype, &[1, 2])?;
        ctx.rms_norm(
            stream,
            &RmsNormArgs {
                input: input_view,
                weight: weight_view,
                out: out_view,
                eps: 1e-5,
            },
        )
    })?;
    expect_unsupported_status("rms_norm input I32", || {
        let input_view = TensorView::dense(&input_i32, KESTREL_DTYPE_INT32, &[1, 2])?;
        let weight_view = TensorView::dense(&weight, dtype, &[2])?;
        let out_view = TensorView::dense(&out, dtype, &[1, 2])?;
        ctx.rms_norm(
            stream,
            &RmsNormArgs {
                input: input_view,
                weight: weight_view,
                out: out_view,
                eps: 1e-5,
            },
        )
    })
}

fn verify_add(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let other = alternative_float_dtype(dtype)?;
    let a = upload_zero_bytes(ctx, stream, 32)?;
    let b = upload_zero_bytes(ctx, stream, 32)?;
    let b_other = upload_zero_bytes(ctx, stream, 32)?;
    let out = upload_zero_bytes(ctx, stream, 48)?;
    let a_i32 = upload_zero_bytes(ctx, stream, 32)?;

    expect_invalid_arg_status("add shape mismatch", || {
        let a_view = TensorView::dense(&a, dtype, &[2, 2])?;
        let b_view = TensorView::dense(&b, dtype, &[2, 2])?;
        let out_view = TensorView::dense(&out, dtype, &[2, 3])?;
        ctx.add(
            stream,
            &AddArgs {
                a: a_view,
                b: b_view,
                out: out_view,
            },
        )
    })?;
    expect_invalid_arg_status("add dtype mismatch", || {
        let a_view = TensorView::dense(&a, dtype, &[2, 2])?;
        let b_view = TensorView::dense(&b_other, other, &[2, 2])?;
        let out_view = TensorView::dense(&out, dtype, &[2, 2])?;
        ctx.add(
            stream,
            &AddArgs {
                a: a_view,
                b: b_view,
                out: out_view,
            },
        )
    })?;
    expect_unsupported_status("add I32 input", || {
        let a_view = TensorView::dense(&a_i32, KESTREL_DTYPE_INT32, &[2, 2])?;
        let b_view = TensorView::dense(&b, dtype, &[2, 2])?;
        let out_view = TensorView::dense(&out, dtype, &[2, 2])?;
        ctx.add(
            stream,
            &AddArgs {
                a: a_view,
                b: b_view,
                out: out_view,
            },
        )
    })
}

fn verify_silu_and_mul(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let other = alternative_float_dtype(dtype)?;
    let input = upload_zero_bytes(ctx, stream, 64)?;
    let input_other = upload_zero_bytes(ctx, stream, 64)?;
    let out = upload_zero_bytes(ctx, stream, 48)?;
    let out_i32 = upload_zero_bytes(ctx, stream, 48)?;

    expect_invalid_arg_status("silu width mismatch", || {
        let input_view = TensorView::dense(&input, dtype, &[2, 4])?;
        let out_view = TensorView::dense(&out, dtype, &[2, 3])?;
        ctx.silu_and_mul(
            stream,
            &SiluAndMulArgs {
                input: input_view,
                out: out_view,
            },
        )
    })?;
    expect_invalid_arg_status("silu input dtype mismatch", || {
        let input_view = TensorView::dense(&input_other, other, &[2, 4])?;
        let out_view = TensorView::dense(&out, dtype, &[2, 2])?;
        ctx.silu_and_mul(
            stream,
            &SiluAndMulArgs {
                input: input_view,
                out: out_view,
            },
        )
    })?;
    expect_invalid_arg_status("silu input rank 3", || {
        let input_view = TensorView::dense(&input, dtype, &[2, 2, 2])?;
        let out_view = TensorView::dense(&out, dtype, &[2, 2])?;
        ctx.silu_and_mul(
            stream,
            &SiluAndMulArgs {
                input: input_view,
                out: out_view,
            },
        )
    })?;
    expect_unsupported_status("silu I32 out", || {
        let input_view = TensorView::dense(&input, dtype, &[2, 4])?;
        let out_view = TensorView::dense(&out_i32, KESTREL_DTYPE_INT32, &[2, 2])?;
        ctx.silu_and_mul(
            stream,
            &SiluAndMulArgs {
                input: input_view,
                out: out_view,
            },
        )
    })
}

fn verify_rope(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let other = alternative_float_dtype(dtype)?;
    let q = upload_zero_bytes(ctx, stream, 64)?;
    let positions = upload_bytes(ctx, stream, &encode_u32(&[0, 1]))?;
    let positions_oor = upload_bytes(ctx, stream, &encode_u32(&[0, 4]))?;
    let positions_f32 = upload_zero_bytes(ctx, stream, 8)?;
    let cache = upload_zero_bytes(ctx, stream, 64)?;
    let k_other = upload_zero_bytes(ctx, stream, 32)?;
    let k_wrong_shape = upload_zero_bytes(ctx, stream, 32)?;
    let q_i32 = upload_zero_bytes(ctx, stream, 64)?;

    expect_invalid_arg_status("rope position out of range", || {
        let q_view = TensorView::dense(&q, dtype, &[2, 2, 4])?;
        let positions_view = TensorView::dense(&positions_oor, KESTREL_DTYPE_UINT32, &[2])?;
        let cache_view = TensorView::dense(&cache, KESTREL_DTYPE_F32, &[4, 4])?;
        ctx.rope(
            stream,
            &RopeArgs {
                q: q_view,
                k: None,
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: 4,
                interleaved: false,
            },
        )
    })?;
    expect_invalid_arg_status("rope positions dtype F32", || {
        let q_view = TensorView::dense(&q, dtype, &[2, 2, 4])?;
        let positions_view = TensorView::dense(&positions_f32, KESTREL_DTYPE_F32, &[2])?;
        let cache_view = TensorView::dense(&cache, KESTREL_DTYPE_F32, &[4, 4])?;
        ctx.rope(
            stream,
            &RopeArgs {
                q: q_view,
                k: None,
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: 4,
                interleaved: false,
            },
        )
    })?;
    expect_invalid_arg_status("rope q rank 2", || {
        let q_view = TensorView::dense(&q, dtype, &[4, 4])?;
        let positions_view = TensorView::dense(&positions, KESTREL_DTYPE_UINT32, &[2])?;
        let cache_view = TensorView::dense(&cache, KESTREL_DTYPE_F32, &[4, 4])?;
        ctx.rope(
            stream,
            &RopeArgs {
                q: q_view,
                k: None,
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: 4,
                interleaved: false,
            },
        )
    })?;
    expect_invalid_arg_status("rope rotary_dim odd", || {
        let q_view = TensorView::dense(&q, dtype, &[2, 2, 4])?;
        let positions_view = TensorView::dense(&positions, KESTREL_DTYPE_UINT32, &[2])?;
        let cache_view = TensorView::dense(&cache, KESTREL_DTYPE_F32, &[4, 4])?;
        ctx.rope(
            stream,
            &RopeArgs {
                q: q_view,
                k: None,
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: 3,
                interleaved: false,
            },
        )
    })?;
    expect_invalid_arg_status("rope cache column mismatch", || {
        let q_view = TensorView::dense(&q, dtype, &[2, 2, 4])?;
        let positions_view = TensorView::dense(&positions, KESTREL_DTYPE_UINT32, &[2])?;
        let cache_view = TensorView::dense(&cache, KESTREL_DTYPE_F32, &[4, 3])?;
        ctx.rope(
            stream,
            &RopeArgs {
                q: q_view,
                k: None,
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: 4,
                interleaved: false,
            },
        )
    })?;
    expect_invalid_arg_status("rope k dtype mismatch", || {
        let q_view = TensorView::dense(&q, dtype, &[2, 2, 4])?;
        let k_view = TensorView::dense(&k_other, other, &[2, 1, 4])?;
        let positions_view = TensorView::dense(&positions, KESTREL_DTYPE_UINT32, &[2])?;
        let cache_view = TensorView::dense(&cache, KESTREL_DTYPE_F32, &[4, 4])?;
        ctx.rope(
            stream,
            &RopeArgs {
                q: q_view,
                k: Some(k_view),
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: 4,
                interleaved: false,
            },
        )
    })?;
    expect_invalid_arg_status("rope k token mismatch", || {
        let q_view = TensorView::dense(&q, dtype, &[2, 2, 4])?;
        let k_view = TensorView::dense(&k_wrong_shape, dtype, &[1, 1, 4])?;
        let positions_view = TensorView::dense(&positions, KESTREL_DTYPE_UINT32, &[2])?;
        let cache_view = TensorView::dense(&cache, KESTREL_DTYPE_F32, &[4, 4])?;
        ctx.rope(
            stream,
            &RopeArgs {
                q: q_view,
                k: Some(k_view),
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: 4,
                interleaved: false,
            },
        )
    })?;
    expect_unsupported_status("rope q I32", || {
        let q_view = TensorView::dense(&q_i32, KESTREL_DTYPE_INT32, &[2, 2, 4])?;
        let positions_view = TensorView::dense(&positions, KESTREL_DTYPE_UINT32, &[2])?;
        let cache_view = TensorView::dense(&cache, KESTREL_DTYPE_F32, &[4, 4])?;
        ctx.rope(
            stream,
            &RopeArgs {
                q: q_view,
                k: None,
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: 4,
                interleaved: false,
            },
        )
    })
}

fn verify_kv_cache_write(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let other = alternative_float_dtype(dtype)?;
    let cache = upload_zero_bytes(ctx, stream, 32)?;
    let k = upload_zero_bytes(ctx, stream, 16)?;
    let v = upload_zero_bytes(ctx, stream, 16)?;
    let k_other = upload_zero_bytes(ctx, stream, 16)?;
    let slots = upload_bytes(ctx, stream, &encode_i32(&[0]))?;
    let slots_oor = upload_bytes(ctx, stream, &encode_i32(&[4]))?;
    let slots_two = upload_bytes(ctx, stream, &encode_i32(&[0, 1]))?;
    let slots_u32 = upload_bytes(ctx, stream, &encode_u32(&[0]))?;
    let cache_i32 = upload_zero_bytes(ctx, stream, 32)?;

    expect_invalid_arg_status("kv slot out of range", || {
        let k_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let v_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let k_view = TensorView::dense(&k, dtype, &[1, 1, 2])?;
        let v_view = TensorView::dense(&v, dtype, &[1, 1, 2])?;
        let slots_view = TensorView::dense(&slots_oor, KESTREL_DTYPE_INT32, &[1])?;
        ctx.kv_cache_write(
            stream,
            &KvCacheWriteArgs {
                k_cache,
                v_cache,
                k: k_view,
                v: v_view,
                slot_mapping: slots_view,
            },
        )
    })?;
    expect_invalid_arg_status("kv slot_mapping dtype UINT32", || {
        let k_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let v_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let k_view = TensorView::dense(&k, dtype, &[1, 1, 2])?;
        let v_view = TensorView::dense(&v, dtype, &[1, 1, 2])?;
        let slots_view = TensorView::dense(&slots_u32, KESTREL_DTYPE_UINT32, &[1])?;
        ctx.kv_cache_write(
            stream,
            &KvCacheWriteArgs {
                k_cache,
                v_cache,
                k: k_view,
                v: v_view,
                slot_mapping: slots_view,
            },
        )
    })?;
    expect_invalid_arg_status("kv k dtype mismatch", || {
        let k_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let v_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let k_view = TensorView::dense(&k_other, other, &[1, 1, 2])?;
        let v_view = TensorView::dense(&v, dtype, &[1, 1, 2])?;
        let slots_view = TensorView::dense(&slots, KESTREL_DTYPE_INT32, &[1])?;
        ctx.kv_cache_write(
            stream,
            &KvCacheWriteArgs {
                k_cache,
                v_cache,
                k: k_view,
                v: v_view,
                slot_mapping: slots_view,
            },
        )
    })?;
    expect_invalid_arg_status("kv token count mismatch", || {
        let k_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let v_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let k_view = TensorView::dense(&k, dtype, &[1, 1, 2])?;
        let v_view = TensorView::dense(&v, dtype, &[1, 1, 2])?;
        let slots_view = TensorView::dense(&slots_two, KESTREL_DTYPE_INT32, &[2])?;
        ctx.kv_cache_write(
            stream,
            &KvCacheWriteArgs {
                k_cache,
                v_cache,
                k: k_view,
                v: v_view,
                slot_mapping: slots_view,
            },
        )
    })?;
    expect_invalid_arg_status("kv cache rank 3", || {
        let k_cache = TensorView::dense(&cache, dtype, &[2, 2, 2])?;
        let v_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let k_view = TensorView::dense(&k, dtype, &[1, 1, 2])?;
        let v_view = TensorView::dense(&v, dtype, &[1, 1, 2])?;
        let slots_view = TensorView::dense(&slots, KESTREL_DTYPE_INT32, &[1])?;
        ctx.kv_cache_write(
            stream,
            &KvCacheWriteArgs {
                k_cache,
                v_cache,
                k: k_view,
                v: v_view,
                slot_mapping: slots_view,
            },
        )
    })?;
    expect_unsupported_status("kv cache I32", || {
        let k_cache = TensorView::dense(&cache_i32, KESTREL_DTYPE_INT32, &[2, 2, 1, 2])?;
        let v_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let k_view = TensorView::dense(&k, dtype, &[1, 1, 2])?;
        let v_view = TensorView::dense(&v, dtype, &[1, 1, 2])?;
        let slots_view = TensorView::dense(&slots, KESTREL_DTYPE_INT32, &[1])?;
        ctx.kv_cache_write(
            stream,
            &KvCacheWriteArgs {
                k_cache,
                v_cache,
                k: k_view,
                v: v_view,
                slot_mapping: slots_view,
            },
        )
    })
}
