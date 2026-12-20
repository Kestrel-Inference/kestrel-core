// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    ArgmaxArgs, BackendError, Buffer, Context, GemmArgs, PagedAttentionArgs, SampleArgs, Stream,
    TensorView, WeightView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32,
};

use crate::dtype::{encode_i32, encode_u32};
use crate::harness::{
    alternative_float_dtype, dense_view, expect_client_invalid_argument, expect_invalid_arg_status,
    expect_unsupported_status, prepare_host_weight, upload_bytes, upload_zero_bytes,
};

#[derive(Clone, Copy)]
struct AttentionInputs<'a> {
    q: &'a Buffer,
    out: &'a Buffer,
    cache: &'a Buffer,
    block: &'a Buffer,
    seq: &'a Buffer,
    query: Option<&'a Buffer>,
}

#[derive(Clone, Copy)]
struct AttentionParams {
    q_dtype: u32,
    out_dtype: u32,
    cache_dtype: u32,
    block_dtype: u32,
    seq_dtype: u32,
    query_dtype: u32,
    num_q: u32,
    num_kv: u32,
    scale: f32,
}

fn base_attention_params(dtype: u32) -> AttentionParams {
    AttentionParams {
        q_dtype: dtype,
        out_dtype: dtype,
        cache_dtype: dtype,
        block_dtype: KESTREL_DTYPE_INT32,
        seq_dtype: KESTREL_DTYPE_UINT32,
        query_dtype: KESTREL_DTYPE_UINT32,
        num_q: 1,
        num_kv: 1,
        scale: 1.0,
    }
}

fn run_attention(
    ctx: &Context,
    stream: &Stream,
    prefill: bool,
    inputs: &AttentionInputs<'_>,
    params: &AttentionParams,
) -> Result<(), BackendError> {
    let q = TensorView::dense(inputs.q, params.q_dtype, &[1, 1, 2])?;
    let k_cache = TensorView::dense(inputs.cache, params.cache_dtype, &[2, 2, 1, 2])?;
    let v_cache = TensorView::dense(inputs.cache, params.cache_dtype, &[2, 2, 1, 2])?;
    let out = TensorView::dense(inputs.out, params.out_dtype, &[1, 1, 2])?;
    let block_table = TensorView::dense(inputs.block, params.block_dtype, &[1, 1])?;
    let seq_lens = TensorView::dense(inputs.seq, params.seq_dtype, &[1])?;
    let query_lens = match inputs.query {
        Some(buffer) => Some(TensorView::dense(buffer, params.query_dtype, &[1])?),
        None => None,
    };
    let args = PagedAttentionArgs {
        q,
        k_cache,
        v_cache,
        out,
        block_table,
        seq_lens,
        query_lens,
        softmax_scale: params.scale,
        sliding_window: 0,
        num_q_heads: params.num_q,
        num_kv_heads: params.num_kv,
        head_dim: 2,
        block_size: 2,
        causal: true,
    };
    if prefill {
        ctx.paged_attention_prefill(stream, &args)
    } else {
        ctx.paged_attention_decode(stream, &args)
    }
}

pub(crate) fn verify_attention(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let q = upload_zero_bytes(ctx, stream, 32)?;
    let out = upload_zero_bytes(ctx, stream, 32)?;
    let cache = upload_zero_bytes(ctx, stream, 32)?;
    let block_ok = upload_bytes(ctx, stream, &encode_i32(&[0]))?;
    let block_oor = upload_bytes(ctx, stream, &encode_i32(&[2]))?;
    let block_neg = upload_bytes(ctx, stream, &encode_i32(&[-1]))?;
    let seq_ok = upload_bytes(ctx, stream, &encode_u32(&[2]))?;
    let seq_zero = upload_bytes(ctx, stream, &encode_u32(&[0]))?;
    let query_ok = upload_bytes(ctx, stream, &encode_u32(&[1]))?;
    let query_two = upload_bytes(ctx, stream, &encode_u32(&[2]))?;
    let query_f32 = upload_zero_bytes(ctx, stream, 8)?;
    let params = base_attention_params(dtype);
    let base = AttentionInputs {
        q: &q,
        out: &out,
        cache: &cache,
        block: &block_ok,
        seq: &seq_ok,
        query: Some(&query_ok),
    };

    for (label, block) in [
        ("attention block out of range", &block_oor),
        ("attention block negative", &block_neg),
    ] {
        let inputs = AttentionInputs { block, ..base };
        expect_invalid_arg_status(label, || {
            run_attention(ctx, stream, false, &inputs, &params)
        })?;
    }
    let bad_block_dtype = AttentionParams {
        block_dtype: KESTREL_DTYPE_UINT32,
        ..params
    };
    expect_invalid_arg_status("attention block_table dtype UINT32", || {
        run_attention(ctx, stream, false, &base, &bad_block_dtype)
    })?;
    let bad_seq_dtype = AttentionParams {
        seq_dtype: KESTREL_DTYPE_INT32,
        ..params
    };
    expect_invalid_arg_status("attention seq_lens dtype INT32", || {
        run_attention(ctx, stream, false, &base, &bad_seq_dtype)
    })?;
    let missing_query = AttentionInputs {
        query: None,
        ..base
    };
    expect_invalid_arg_status("attention prefill missing query_lens", || {
        run_attention(ctx, stream, true, &missing_query, &params)
    })?;
    let bad_query_dtype = AttentionParams {
        query_dtype: KESTREL_DTYPE_F32,
        ..params
    };
    let query_f32_inputs = AttentionInputs {
        query: Some(&query_f32),
        ..base
    };
    expect_invalid_arg_status("attention prefill query_lens dtype F32", || {
        run_attention(ctx, stream, true, &query_f32_inputs, &bad_query_dtype)
    })?;
    let query_two_inputs = AttentionInputs {
        query: Some(&query_two),
        ..base
    };
    expect_invalid_arg_status("attention prefill query_lens sum mismatch", || {
        run_attention(ctx, stream, true, &query_two_inputs, &params)
    })?;
    let bad_heads = AttentionParams {
        num_q: 1,
        num_kv: 2,
        ..params
    };
    expect_invalid_arg_status("attention head divisibility", || {
        run_attention(ctx, stream, false, &base, &bad_heads)
    })?;
    let bad_scale = AttentionParams {
        scale: f32::NAN,
        ..params
    };
    expect_invalid_arg_status("attention softmax_scale NaN", || {
        run_attention(ctx, stream, false, &base, &bad_scale)
    })?;
    let overlap = AttentionInputs { out: &q, ..base };
    expect_invalid_arg_status("attention q/out overlap", || {
        run_attention(ctx, stream, false, &overlap, &params)
    })?;
    let zero_seq = AttentionInputs {
        seq: &seq_zero,
        ..base
    };
    expect_invalid_arg_status("attention decode seq_len zero", || {
        run_attention(ctx, stream, false, &zero_seq, &params)
    })?;
    let int_q = AttentionParams {
        q_dtype: KESTREL_DTYPE_INT32,
        ..params
    };
    expect_unsupported_status("attention q I32", || {
        run_attention(ctx, stream, false, &base, &int_q)
    })?;

    expect_invalid_arg_status("attention k_cache rank 3", || {
        let q_view = TensorView::dense(&q, dtype, &[1, 2, 2])?;
        let k_cache = TensorView::dense(&cache, dtype, &[2, 2, 2])?;
        let v_cache = TensorView::dense(&cache, dtype, &[2, 2, 1, 2])?;
        let out_view = TensorView::dense(&out, dtype, &[1, 2, 2])?;
        let block_table = TensorView::dense(&block_ok, KESTREL_DTYPE_INT32, &[1, 1])?;
        let seq_lens = TensorView::dense(&seq_ok, KESTREL_DTYPE_UINT32, &[1])?;
        ctx.paged_attention_decode(
            stream,
            &PagedAttentionArgs {
                q: q_view,
                k_cache,
                v_cache,
                out: out_view,
                block_table,
                seq_lens,
                query_lens: None,
                softmax_scale: 1.0,
                sliding_window: 0,
                num_q_heads: 1,
                num_kv_heads: 1,
                head_dim: 2,
                block_size: 2,
                causal: true,
            },
        )
    })
}

pub(crate) fn verify_gemm(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let other = alternative_float_dtype(dtype)?;
    let weight = prepare_host_weight(ctx, dtype, &[2, 2], &[0.0f32; 4])?;
    let a = upload_zero_bytes(ctx, stream, 32)?;
    let c = upload_zero_bytes(ctx, stream, 32)?;
    let c_other = upload_zero_bytes(ctx, stream, 32)?;
    let bias = upload_zero_bytes(ctx, stream, 32)?;
    let bias_other = upload_zero_bytes(ctx, stream, 32)?;
    let a_i32 = upload_zero_bytes(ctx, stream, 32)?;

    expect_invalid_arg_status("gemm K mismatch", || {
        let a_view = TensorView::dense(&a, dtype, &[2, 3])?;
        let c_view = TensorView::dense(&c, dtype, &[2, 2])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &weight,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
    })?;
    expect_invalid_arg_status("gemm c shape mismatch", || {
        let a_view = TensorView::dense(&a, dtype, &[2, 2])?;
        let c_view = TensorView::dense(&c, dtype, &[1, 4])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &weight,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
    })?;
    expect_invalid_arg_status("gemm c rank 1", || {
        let a_view = TensorView::dense(&a, dtype, &[2, 2])?;
        let c_view = TensorView::dense(&c, dtype, &[4])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &weight,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
    })?;
    expect_invalid_arg_status("gemm bias length mismatch", || {
        let a_view = TensorView::dense(&a, dtype, &[2, 2])?;
        let c_view = TensorView::dense(&c, dtype, &[2, 2])?;
        let bias_view = TensorView::dense(&bias, dtype, &[3])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &weight,
                c: c_view,
                bias: Some(bias_view),
                alpha: 1.0,
                beta: 0.0,
            },
        )
    })?;
    expect_invalid_arg_status("gemm bias rank 2", || {
        let a_view = TensorView::dense(&a, dtype, &[2, 2])?;
        let c_view = TensorView::dense(&c, dtype, &[2, 2])?;
        let bias_view = TensorView::dense(&bias, dtype, &[1, 2])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &weight,
                c: c_view,
                bias: Some(bias_view),
                alpha: 1.0,
                beta: 0.0,
            },
        )
    })?;
    for (label, alpha, beta) in [
        ("gemm alpha NaN", f32::NAN, 0.0),
        ("gemm beta infinite", 1.0, f32::INFINITY),
    ] {
        expect_invalid_arg_status(label, || {
            let a_view = TensorView::dense(&a, dtype, &[2, 2])?;
            let c_view = TensorView::dense(&c, dtype, &[2, 2])?;
            ctx.gemm(
                stream,
                &GemmArgs {
                    a: a_view,
                    weight: &weight,
                    c: c_view,
                    bias: None,
                    alpha,
                    beta,
                },
            )
        })?;
    }
    expect_invalid_arg_status("gemm c dtype mismatch", || {
        let a_view = TensorView::dense(&a, dtype, &[2, 2])?;
        let c_view = TensorView::dense(&c_other, other, &[2, 2])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &weight,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
    })?;
    expect_invalid_arg_status("gemm bias dtype mismatch", || {
        let a_view = TensorView::dense(&a, dtype, &[2, 2])?;
        let c_view = TensorView::dense(&c, dtype, &[2, 2])?;
        let bias_view = TensorView::dense(&bias_other, other, &[2])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &weight,
                c: c_view,
                bias: Some(bias_view),
                alpha: 1.0,
                beta: 0.0,
            },
        )
    })?;
    expect_unsupported_status("gemm I32 a", || {
        let a_view = TensorView::dense(&a_i32, KESTREL_DTYPE_INT32, &[2, 2])?;
        let c_view = TensorView::dense(&c, dtype, &[2, 2])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &weight,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
    })
}

pub(crate) fn verify_argmax(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let logits = upload_zero_bytes(ctx, stream, 32)?;
    let logits_i32 = upload_zero_bytes(ctx, stream, 32)?;
    let out_indices = upload_zero_bytes(ctx, stream, 32)?;
    let out_indices_f32 = upload_zero_bytes(ctx, stream, 32)?;
    let out_indices_three = upload_zero_bytes(ctx, stream, 32)?;
    let out_values = upload_zero_bytes(ctx, stream, 32)?;
    let out_values_f16 = upload_zero_bytes(ctx, stream, 32)?;
    let out_values_three = upload_zero_bytes(ctx, stream, 32)?;

    expect_invalid_arg_status("argmax logits rank 1", || {
        let logits_view = TensorView::dense(&logits, dtype, &[6])?;
        let indices_view = TensorView::dense(&out_indices, KESTREL_DTYPE_UINT32, &[2])?;
        let values_view = TensorView::dense(&out_values, KESTREL_DTYPE_F32, &[2])?;
        ctx.argmax(
            stream,
            &ArgmaxArgs {
                logits: logits_view,
                out_indices: indices_view,
                out_values: Some(values_view),
            },
        )
    })?;
    expect_invalid_arg_status("argmax out_indices dtype F32", || {
        let logits_view = TensorView::dense(&logits, dtype, &[2, 3])?;
        let indices_view = TensorView::dense(&out_indices_f32, KESTREL_DTYPE_F32, &[2])?;
        let values_view = TensorView::dense(&out_values, KESTREL_DTYPE_F32, &[2])?;
        ctx.argmax(
            stream,
            &ArgmaxArgs {
                logits: logits_view,
                out_indices: indices_view,
                out_values: Some(values_view),
            },
        )
    })?;
    expect_invalid_arg_status("argmax out_indices length mismatch", || {
        let logits_view = TensorView::dense(&logits, dtype, &[2, 3])?;
        let indices_view = TensorView::dense(&out_indices_three, KESTREL_DTYPE_UINT32, &[3])?;
        let values_view = TensorView::dense(&out_values, KESTREL_DTYPE_F32, &[2])?;
        ctx.argmax(
            stream,
            &ArgmaxArgs {
                logits: logits_view,
                out_indices: indices_view,
                out_values: Some(values_view),
            },
        )
    })?;
    expect_invalid_arg_status("argmax out_values dtype F16", || {
        let logits_view = TensorView::dense(&logits, dtype, &[2, 3])?;
        let indices_view = TensorView::dense(&out_indices, KESTREL_DTYPE_UINT32, &[2])?;
        let values_view = TensorView::dense(&out_values_f16, KESTREL_DTYPE_F16, &[2])?;
        ctx.argmax(
            stream,
            &ArgmaxArgs {
                logits: logits_view,
                out_indices: indices_view,
                out_values: Some(values_view),
            },
        )
    })?;
    expect_invalid_arg_status("argmax out_values length mismatch", || {
        let logits_view = TensorView::dense(&logits, dtype, &[2, 3])?;
        let indices_view = TensorView::dense(&out_indices, KESTREL_DTYPE_UINT32, &[2])?;
        let values_view = TensorView::dense(&out_values_three, KESTREL_DTYPE_F32, &[3])?;
        ctx.argmax(
            stream,
            &ArgmaxArgs {
                logits: logits_view,
                out_indices: indices_view,
                out_values: Some(values_view),
            },
        )
    })?;
    expect_unsupported_status("argmax I32 logits", || {
        let logits_view = TensorView::dense(&logits_i32, KESTREL_DTYPE_INT32, &[2, 3])?;
        let indices_view = TensorView::dense(&out_indices, KESTREL_DTYPE_UINT32, &[2])?;
        ctx.argmax(
            stream,
            &ArgmaxArgs {
                logits: logits_view,
                out_indices: indices_view,
                out_values: None,
            },
        )
    })
}

struct SampleBuffers<'a> {
    logits: &'a Buffer,
    out: &'a Buffer,
}

struct SampleParams<'a> {
    logits_dtype: u32,
    out_dtype: u32,
    temperatures: &'a [f32],
    top_p: &'a [f32],
    top_k: &'a [u32],
    seeds: &'a [u64],
    min_p: &'a [f32],
}

fn run_sample(
    ctx: &Context,
    stream: &Stream,
    buffers: &SampleBuffers<'_>,
    params: &SampleParams<'_>,
) -> Result<(), BackendError> {
    let logits = TensorView::dense(buffers.logits, params.logits_dtype, &[1, 2])?;
    let out_tokens = TensorView::dense(buffers.out, params.out_dtype, &[1])?;
    ctx.sample(
        stream,
        &SampleArgs {
            logits,
            out_tokens,
            temperatures: params.temperatures,
            top_p: params.top_p,
            top_k: params.top_k,
            seeds: params.seeds,
            min_p: params.min_p,
        },
    )
}

pub(crate) fn verify_sample(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let logits = upload_zero_bytes(ctx, stream, 16)?;
    let logits_i32 = upload_zero_bytes(ctx, stream, 16)?;
    let out_tokens = upload_zero_bytes(ctx, stream, 16)?;
    let out_tokens_f32 = upload_zero_bytes(ctx, stream, 16)?;
    let out_tokens_two = upload_zero_bytes(ctx, stream, 16)?;
    let buffers = SampleBuffers {
        logits: &logits,
        out: &out_tokens,
    };
    let temperatures = [0.0f32];
    let top_p = [1.0f32];
    let top_k = [0u32];
    let seeds = [1u64];
    let min_p = [0.0f32];

    let negative = [-0.5f32];
    let nan = [f32::NAN];
    let infinite = [f32::INFINITY];
    let zero_p = [0.0f32];
    let large_p = [1.5f32];
    let cases: [(&str, &[f32], &[f32]); 6] = [
        ("sample temperature negative", &negative, &top_p),
        ("sample temperature NaN", &nan, &top_p),
        ("sample temperature infinite", &infinite, &top_p),
        ("sample top_p zero", &temperatures, &zero_p),
        ("sample top_p above one", &temperatures, &large_p),
        ("sample top_p NaN", &temperatures, &nan),
    ];
    for (label, case_temperatures, case_top_p) in cases {
        let params = SampleParams {
            logits_dtype: dtype,
            out_dtype: KESTREL_DTYPE_UINT32,
            temperatures: case_temperatures,
            top_p: case_top_p,
            top_k: &top_k,
            seeds: &seeds,
            min_p: &min_p,
        };
        expect_invalid_arg_status(label, || run_sample(ctx, stream, &buffers, &params))?;
    }
    let negative_min_p = [-0.1f32];
    let above_one_min_p = [1.5f32];
    let nan_min_p = [f32::NAN];
    let infinite_min_p = [f32::INFINITY];
    for (label, case_min_p) in [
        ("sample min_p negative", &negative_min_p[..]),
        ("sample min_p above one", &above_one_min_p[..]),
        ("sample min_p NaN", &nan_min_p[..]),
        ("sample min_p infinite", &infinite_min_p[..]),
    ] {
        let params = SampleParams {
            logits_dtype: dtype,
            out_dtype: KESTREL_DTYPE_UINT32,
            temperatures: &temperatures,
            top_p: &top_p,
            top_k: &top_k,
            seeds: &seeds,
            min_p: case_min_p,
        };
        expect_invalid_arg_status(label, || run_sample(ctx, stream, &buffers, &params))?;
    }
    let bad_out_dtype = SampleBuffers {
        logits: &logits,
        out: &out_tokens_f32,
    };
    let bad_out_params = SampleParams {
        logits_dtype: dtype,
        out_dtype: KESTREL_DTYPE_F32,
        temperatures: &temperatures,
        top_p: &top_p,
        top_k: &top_k,
        seeds: &seeds,
        min_p: &min_p,
    };
    expect_invalid_arg_status("sample out_tokens dtype F32", || {
        run_sample(ctx, stream, &bad_out_dtype, &bad_out_params)
    })?;
    let int_logits = SampleBuffers {
        logits: &logits_i32,
        out: &out_tokens,
    };
    let int_logits_params = SampleParams {
        logits_dtype: KESTREL_DTYPE_INT32,
        out_dtype: KESTREL_DTYPE_UINT32,
        temperatures: &temperatures,
        top_p: &top_p,
        top_k: &top_k,
        seeds: &seeds,
        min_p: &min_p,
    };
    expect_unsupported_status("sample I32 logits", || {
        run_sample(ctx, stream, &int_logits, &int_logits_params)
    })?;

    let rank1_logits = dense_view(&logits, dtype, &[2])?;
    let indices_view = dense_view(&out_tokens, KESTREL_DTYPE_UINT32, &[1])?;
    let rank_result = ctx.sample(
        stream,
        &SampleArgs {
            logits: rank1_logits,
            out_tokens: indices_view,
            temperatures: &temperatures,
            top_p: &top_p,
            top_k: &top_k,
            seeds: &seeds,
            min_p: &min_p,
        },
    );
    expect_client_invalid_argument("sample logits rank 1", rank_result)?;

    let logits_view = dense_view(&logits, dtype, &[1, 2])?;
    let tokens_two = dense_view(&out_tokens_two, KESTREL_DTYPE_UINT32, &[2])?;
    let rows_result = ctx.sample(
        stream,
        &SampleArgs {
            logits: logits_view,
            out_tokens: tokens_two,
            temperatures: &temperatures,
            top_p: &top_p,
            top_k: &top_k,
            seeds: &seeds,
            min_p: &min_p,
        },
    );
    expect_client_invalid_argument("sample out_tokens rows mismatch", rows_result)?;

    let logits_view = dense_view(&logits, dtype, &[1, 2])?;
    let out_view = dense_view(&out_tokens, KESTREL_DTYPE_UINT32, &[1])?;
    let arrays = [0.0f32, 0.0];
    let array_result = ctx.sample(
        stream,
        &SampleArgs {
            logits: logits_view,
            out_tokens: out_view,
            temperatures: &arrays,
            top_p: &top_p,
            top_k: &top_k,
            seeds: &seeds,
            min_p: &min_p,
        },
    );
    expect_client_invalid_argument("sample host array length mismatch", array_result)?;

    let logits_view = dense_view(&logits, dtype, &[1, 2])?;
    let out_view = dense_view(&out_tokens, KESTREL_DTYPE_UINT32, &[1])?;
    let short_min_p = [0.0f32; 2];
    let min_p_result = ctx.sample(
        stream,
        &SampleArgs {
            logits: logits_view,
            out_tokens: out_view,
            temperatures: &temperatures,
            top_p: &top_p,
            top_k: &top_k,
            seeds: &seeds,
            min_p: &short_min_p,
        },
    );
    expect_client_invalid_argument("sample min_p array length mismatch", min_p_result)
}

pub(crate) fn verify_prepare_weight(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let int_bytes = encode_i32(&[0, 0, 0, 0]);
    expect_unsupported_status("prepare_weight I32", || {
        let view = WeightView::host(KESTREL_DTYPE_INT32, &[2, 2], &int_bytes)?;
        ctx.prepare_weight(&view).map(|_| ())
    })?;
    let short_host = [0u8; 4];
    expect_client_invalid_argument(
        "prepare_weight host byte length mismatch",
        WeightView::host(dtype, &[2, 2], &short_host).map(|_| ()),
    )?;
    let buffer = upload_zero_bytes(ctx, stream, 32)?;
    let device_short = WeightView::device(dtype, &[2, 2], &buffer, 0, 4);
    expect_client_invalid_argument(
        "prepare_weight device byte length mismatch",
        device_short.map(|_| ()),
    )
}
