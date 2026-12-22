// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_len;
use kestrel_backend::{ArgmaxArgs, Context, GemmArgs, KvCacheWriteArgs, Plugin, RopeArgs, Stream};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};

use crate::dtype::{decode_f32, decode_u32, encode_i32, encode_u32};
use crate::golden::{self, GemmGolden, KvCacheWriteGolden, RopeGolden};
use crate::harness::{
    allocate, allocation_bytes, check_f32_tolerance, check_u32_equal, compare_close, dense_view,
    download_buffer, download_f32, open_session, prepare_host_weight, representable_values,
    run_for_dtypes, sync, upload_bytes, upload_f32,
};

mod sampling;
pub(crate) use sampling::sample;

const ROPE_TOKENS: u64 = 2;
const ROPE_Q_HEADS: u64 = 2;
const ROPE_KV_HEADS: u64 = 1;
const ROPE_HEAD_DIM: u64 = 4;
const ROPE_ROTARY_DIM: u32 = 4;
const ROPE_CACHE_ROWS: u64 = 8;
const ROPE_POSITIONS: [u32; 2] = [1, 7];
const ROPE_Q: [f32; 16] = [
    0.25, -0.5, 1.0, -1.5, 0.75, 1.25, -0.25, 0.5, 2.0, -0.75, 1.5, -1.0, -1.25, 0.5, 0.75, -2.0,
];
const ROPE_K: [f32; 8] = [0.5, -1.0, 1.25, -0.5, 1.5, 0.25, -0.75, 1.0];
const ROPE_CACHE: [f32; 32] = [
    1.0, 0.75, 0.0, 0.25, 0.5, -0.25, 0.125, 0.75, 0.75, 0.5, -0.25, 0.125, 0.25, 1.0, 0.5, -0.5,
    -0.25, 0.75, 0.5, 0.125, 0.5, -0.5, 0.25, 0.75, 0.125, 0.25, 0.75, -0.25, 0.75, -0.25, 0.125,
    0.5,
];

const KV_CACHE_SHAPE: [u64; 4] = [2, 4, 1, 4];
const KV_ELEMS: usize = 32;
const KV_K: [f32; 12] = [
    0.5, -1.0, 1.5, -0.5, 1.25, 0.75, -0.25, 2.0, -1.5, 0.25, 0.5, -1.0,
];
const KV_V: [f32; 12] = [
    -0.25, 1.0, -0.5, 0.75, 0.5, -1.25, 1.5, -0.75, 2.0, -0.5, 0.25, 1.0,
];
const KV_SLOTS: [i32; 3] = [5, -1, 0];

const GEMM_M: usize = 3;
const GEMM_N: usize = 4;
const GEMM_K: usize = 5;
const GEMM_BIAS: [f32; 4] = [0.5, -0.25, 1.0, -0.75];

const ARGMAX_ROWS: usize = 3;
const ARGMAX_VOCAB: usize = 5;
const ARGMAX_LOGITS: [f32; 15] = [
    1.0,
    2.0,
    2.0,
    0.5,
    -1.0,
    f32::NAN,
    0.25,
    f32::NAN,
    -1.0,
    0.5,
    f32::NAN,
    f32::NAN,
    f32::NAN,
    f32::NAN,
    f32::NAN,
];

pub(crate) fn rope(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_rope_dtype(&context, &stream, dtype))?;
    Ok(format!(
        "tokens=2 nq=2 nkv=1 hd=4 rotary=4 split-half + interleaved + k=None OK; {detail}"
    ))
}

fn run_rope_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    for (interleaved, prevalidated) in [(false, false), (true, false), (false, true), (true, true)]
    {
        let q_buffer = upload_f32(ctx, stream, &ROPE_Q, dtype)?;
        let k_buffer = upload_f32(ctx, stream, &ROPE_K, dtype)?;
        let positions_buffer = upload_bytes(ctx, stream, &encode_u32(&ROPE_POSITIONS))?;
        let cache_buffer = upload_f32(ctx, stream, &ROPE_CACHE, KESTREL_DTYPE_F32)?;
        {
            let q_view = dense_view(
                &q_buffer,
                dtype,
                &[ROPE_TOKENS, ROPE_Q_HEADS, ROPE_HEAD_DIM],
            )?;
            let k_view = dense_view(
                &k_buffer,
                dtype,
                &[ROPE_TOKENS, ROPE_KV_HEADS, ROPE_HEAD_DIM],
            )?;
            let positions_view =
                dense_view(&positions_buffer, KESTREL_DTYPE_UINT32, &[ROPE_TOKENS])?;
            let cache_view = dense_view(
                &cache_buffer,
                KESTREL_DTYPE_F32,
                &[ROPE_CACHE_ROWS, ROPE_ROTARY_DIM as u64],
            )?;
            let args = RopeArgs {
                q: q_view,
                k: Some(k_view),
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: ROPE_ROTARY_DIM,
                interleaved,
            };
            let result = if prevalidated {
                ctx.rope_prevalidated(stream, &args)
            } else {
                ctx.rope(stream, &args)
            };
            result.map_err(|error| {
                format!(
                    "rope(interleaved={interleaved}, prevalidated={prevalidated}) failed: {error}"
                )
            })?;
        }
        sync(stream)?;
        let q_actual = download_f32(ctx, stream, &q_buffer, dtype)?;
        let k_actual = download_f32(ctx, stream, &k_buffer, dtype)?;
        let mode = if interleaved {
            "interleaved"
        } else {
            "split-half"
        };
        let q_expected = golden::rope(&RopeGolden {
            values: &ROPE_Q,
            tokens: fixture_len(ROPE_TOKENS),
            heads: fixture_len(ROPE_Q_HEADS),
            head_dim: fixture_len(ROPE_HEAD_DIM),
            rotary_dim: ROPE_ROTARY_DIM as usize,
            positions: &ROPE_POSITIONS,
            cache: &ROPE_CACHE,
            interleaved,
        })?;
        compare_close(&q_actual, &q_expected, dtype, &format!("rope q {mode}"))?;
        let k_expected = golden::rope(&RopeGolden {
            values: &ROPE_K,
            tokens: fixture_len(ROPE_TOKENS),
            heads: fixture_len(ROPE_KV_HEADS),
            head_dim: fixture_len(ROPE_HEAD_DIM),
            rotary_dim: ROPE_ROTARY_DIM as usize,
            positions: &ROPE_POSITIONS,
            cache: &ROPE_CACHE,
            interleaved,
        })?;
        compare_close(&k_actual, &k_expected, dtype, &format!("rope k {mode}"))?;
    }

    let q_buffer = upload_f32(ctx, stream, &ROPE_Q, dtype)?;
    let positions_buffer = upload_bytes(ctx, stream, &encode_u32(&ROPE_POSITIONS))?;
    let cache_buffer = upload_f32(ctx, stream, &ROPE_CACHE, KESTREL_DTYPE_F32)?;
    {
        let q_view = dense_view(
            &q_buffer,
            dtype,
            &[ROPE_TOKENS, ROPE_Q_HEADS, ROPE_HEAD_DIM],
        )?;
        let positions_view = dense_view(&positions_buffer, KESTREL_DTYPE_UINT32, &[ROPE_TOKENS])?;
        let cache_view = dense_view(
            &cache_buffer,
            KESTREL_DTYPE_F32,
            &[ROPE_CACHE_ROWS, ROPE_ROTARY_DIM as u64],
        )?;
        ctx.rope(
            stream,
            &RopeArgs {
                q: q_view,
                k: None,
                positions: positions_view,
                cos_sin_cache: cache_view,
                rotary_dim: ROPE_ROTARY_DIM,
                interleaved: false,
            },
        )
        .map_err(|error| format!("rope(k=None) failed: {error}"))?;
    }
    sync(stream)?;
    let q_actual = download_f32(ctx, stream, &q_buffer, dtype)?;
    let q_expected = golden::rope(&RopeGolden {
        values: &ROPE_Q,
        tokens: fixture_len(ROPE_TOKENS),
        heads: fixture_len(ROPE_Q_HEADS),
        head_dim: fixture_len(ROPE_HEAD_DIM),
        rotary_dim: ROPE_ROTARY_DIM as usize,
        positions: &ROPE_POSITIONS,
        cache: &ROPE_CACHE,
        interleaved: false,
    })?;
    compare_close(&q_actual, &q_expected, dtype, "rope q k=None")?;
    Ok(())
}

pub(crate) fn kv_cache_write(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_kv_cache_dtype(&context, &stream, dtype))?;
    Ok(format!("cache=[2,4,1,4] slots=[5,-1,0] OK; {detail}"))
}

fn run_kv_cache_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let zeros = vec![0.0f32; KV_ELEMS];
    let k_cache_buffer = upload_f32(ctx, stream, &zeros, dtype)?;
    let v_cache_buffer = upload_f32(ctx, stream, &zeros, dtype)?;
    let k_buffer = upload_f32(ctx, stream, &KV_K, dtype)?;
    let v_buffer = upload_f32(ctx, stream, &KV_V, dtype)?;
    let slots_buffer = upload_bytes(ctx, stream, &encode_i32(&KV_SLOTS))?;
    {
        let k_cache_view = dense_view(&k_cache_buffer, dtype, &KV_CACHE_SHAPE)?;
        let v_cache_view = dense_view(&v_cache_buffer, dtype, &KV_CACHE_SHAPE)?;
        let k_view = dense_view(&k_buffer, dtype, &[3, 1, 4])?;
        let v_view = dense_view(&v_buffer, dtype, &[3, 1, 4])?;
        let slots_view = dense_view(&slots_buffer, KESTREL_DTYPE_INT32, &[3])?;
        ctx.kv_cache_write(
            stream,
            &KvCacheWriteArgs {
                k_cache: k_cache_view,
                v_cache: v_cache_view,
                k: k_view,
                v: v_view,
                slot_mapping: slots_view,
            },
        )
        .map_err(|error| format!("kv_cache_write failed: {error}"))?;
    }
    sync(stream)?;
    let actual_k = download_f32(ctx, stream, &k_cache_buffer, dtype)?;
    let actual_v = download_f32(ctx, stream, &v_cache_buffer, dtype)?;
    let mut expected_k = vec![0.0f32; KV_ELEMS];
    let mut expected_v = vec![0.0f32; KV_ELEMS];
    {
        let mut golden_input = KvCacheWriteGolden {
            k_cache: &mut expected_k,
            v_cache: &mut expected_v,
            k: &KV_K,
            v: &KV_V,
            slot_mapping: &KV_SLOTS,
            num_blocks: fixture_len(KV_CACHE_SHAPE[0]),
            block_size: fixture_len(KV_CACHE_SHAPE[1]),
            num_kv_heads: fixture_len(KV_CACHE_SHAPE[2]),
            head_dim: fixture_len(KV_CACHE_SHAPE[3]),
        };
        golden::kv_cache_write(&mut golden_input)?;
    }
    let expected_k_f64: Vec<f64> = expected_k.iter().map(|&value| value as f64).collect();
    let expected_v_f64: Vec<f64> = expected_v.iter().map(|&value| value as f64).collect();
    compare_close(&actual_k, &expected_k_f64, dtype, "kv_cache_write k_cache")?;
    compare_close(&actual_v, &expected_v_f64, dtype, "kv_cache_write v_cache")?;

    let k_cache_pre = upload_f32(ctx, stream, &zeros, dtype)?;
    let v_cache_pre = upload_f32(ctx, stream, &zeros, dtype)?;
    {
        let k_cache_view = dense_view(&k_cache_pre, dtype, &KV_CACHE_SHAPE)?;
        let v_cache_view = dense_view(&v_cache_pre, dtype, &KV_CACHE_SHAPE)?;
        let k_view = dense_view(&k_buffer, dtype, &[3, 1, 4])?;
        let v_view = dense_view(&v_buffer, dtype, &[3, 1, 4])?;
        let slots_view = dense_view(&slots_buffer, KESTREL_DTYPE_INT32, &[3])?;
        ctx.kv_cache_write_prevalidated(
            stream,
            &KvCacheWriteArgs {
                k_cache: k_cache_view,
                v_cache: v_cache_view,
                k: k_view,
                v: v_view,
                slot_mapping: slots_view,
            },
        )
        .map_err(|error| format!("kv_cache_write_prevalidated failed: {error}"))?;
    }
    sync(stream)?;
    compare_close(
        &download_f32(ctx, stream, &k_cache_pre, dtype)?,
        &expected_k_f64,
        dtype,
        "kv_cache_write_prevalidated k_cache",
    )?;
    compare_close(
        &download_f32(ctx, stream, &v_cache_pre, dtype)?,
        &expected_v_f64,
        dtype,
        "kv_cache_write_prevalidated v_cache",
    )?;
    Ok(())
}

pub(crate) fn gemm(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_gemm_dtype(&context, &stream, dtype))?;
    Ok(format!(
        "M=3,N=4,K=5 no-bias + alpha/beta/bias + M=0 + M=1,N=1,K=1 OK; {detail}"
    ))
}

fn run_gemm_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let a_values = representable_values(1, GEMM_M * GEMM_K);
    let weight_values = representable_values(4, GEMM_N * GEMM_K);
    let c_values = representable_values(7, GEMM_M * GEMM_N);
    let prepared =
        prepare_host_weight(ctx, dtype, &[GEMM_N as u64, GEMM_K as u64], &weight_values)?;
    let a_shape = [GEMM_M as u64, GEMM_K as u64];
    let c_shape = [GEMM_M as u64, GEMM_N as u64];

    let a_buffer = upload_f32(ctx, stream, &a_values, dtype)?;
    let c_buffer = allocate(ctx, allocation_bytes(&c_shape, dtype)?)?;
    {
        let a_view = dense_view(&a_buffer, dtype, &a_shape)?;
        let c_view = dense_view(&c_buffer, dtype, &c_shape)?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &prepared,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
        .map_err(|error| format!("gemm no-bias failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &c_buffer, dtype)?;
    let expected = golden::gemm(&GemmGolden {
        a: &a_values,
        weight: &weight_values,
        c_init: None,
        bias: None,
        m: GEMM_M,
        n: GEMM_N,
        k: GEMM_K,
        alpha: 1.0,
        beta: 0.0,
    })?;
    compare_close(&actual, &expected, dtype, "gemm no-bias out")?;

    let a2_buffer = upload_f32(ctx, stream, &a_values, dtype)?;
    let c2_buffer = upload_f32(ctx, stream, &c_values, dtype)?;
    let bias_buffer = upload_f32(ctx, stream, &GEMM_BIAS, dtype)?;
    {
        let a_view = dense_view(&a2_buffer, dtype, &a_shape)?;
        let c_view = dense_view(&c2_buffer, dtype, &c_shape)?;
        let bias_view = dense_view(&bias_buffer, dtype, &[GEMM_N as u64])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &prepared,
                c: c_view,
                bias: Some(bias_view),
                alpha: 0.5,
                beta: 0.5,
            },
        )
        .map_err(|error| format!("gemm alpha/beta/bias failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &c2_buffer, dtype)?;
    let expected = golden::gemm(&GemmGolden {
        a: &a_values,
        weight: &weight_values,
        c_init: Some(&c_values),
        bias: Some(&GEMM_BIAS),
        m: GEMM_M,
        n: GEMM_N,
        k: GEMM_K,
        alpha: 0.5,
        beta: 0.5,
    })?;
    compare_close(&actual, &expected, dtype, "gemm alpha/beta/bias out")?;

    let empty_a = upload_bytes(ctx, stream, &[])?;
    let empty_c = allocate(ctx, 0)?;
    {
        let a_view = dense_view(&empty_a, dtype, &[0, GEMM_K as u64])?;
        let c_view = dense_view(&empty_c, dtype, &[0, GEMM_N as u64])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &prepared,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
        .map_err(|error| format!("gemm M=0 failed: {error}"))?;
    }
    sync(stream)?;

    verify_scalar_gemm(ctx, stream, dtype)
}

fn verify_scalar_gemm(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let weight_one = [2.0f32];
    let a_one = [-1.5f32];
    let prepared_one = prepare_host_weight(ctx, dtype, &[1, 1], &weight_one)?;
    let a_one_buffer = upload_f32(ctx, stream, &a_one, dtype)?;
    let c_one_buffer = allocate(ctx, allocation_bytes(&[1, 1], dtype)?)?;
    {
        let a_view = dense_view(&a_one_buffer, dtype, &[1, 1])?;
        let c_view = dense_view(&c_one_buffer, dtype, &[1, 1])?;
        ctx.gemm(
            stream,
            &GemmArgs {
                a: a_view,
                weight: &prepared_one,
                c: c_view,
                bias: None,
                alpha: 1.0,
                beta: 0.0,
            },
        )
        .map_err(|error| format!("gemm 1x1x1 failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &c_one_buffer, dtype)?;
    let expected = golden::gemm(&GemmGolden {
        a: &a_one,
        weight: &weight_one,
        c_init: None,
        bias: None,
        m: 1,
        n: 1,
        k: 1,
        alpha: 1.0,
        beta: 0.0,
    })?;
    compare_close(&actual, &expected, dtype, "gemm 1x1x1 out")?;
    Ok(())
}

pub(crate) fn argmax(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_argmax_dtype(&context, &stream, dtype))?;
    Ok(format!("rows=3 vocab=5 values + values=None OK; {detail}"))
}

fn run_argmax_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let expected_rows = golden::argmax_rows(&ARGMAX_LOGITS, ARGMAX_ROWS, ARGMAX_VOCAB)?;
    let expected_indices: Vec<u32> = expected_rows.iter().map(|&(index, _)| index).collect();
    let expected_values: Vec<f64> = expected_rows
        .iter()
        .map(|&(_, value)| value as f64)
        .collect();
    let logits_buffer = upload_f32(ctx, stream, &ARGMAX_LOGITS, dtype)?;
    let out_indices_buffer = allocate(
        ctx,
        allocation_bytes(&[ARGMAX_ROWS as u64], KESTREL_DTYPE_UINT32)?,
    )?;
    let out_values_buffer = allocate(
        ctx,
        allocation_bytes(&[ARGMAX_ROWS as u64], KESTREL_DTYPE_F32)?,
    )?;
    {
        let logits_view = dense_view(
            &logits_buffer,
            dtype,
            &[ARGMAX_ROWS as u64, ARGMAX_VOCAB as u64],
        )?;
        let indices_view = dense_view(
            &out_indices_buffer,
            KESTREL_DTYPE_UINT32,
            &[ARGMAX_ROWS as u64],
        )?;
        let values_view = dense_view(&out_values_buffer, KESTREL_DTYPE_F32, &[ARGMAX_ROWS as u64])?;
        ctx.argmax(
            stream,
            &ArgmaxArgs {
                logits: logits_view,
                out_indices: indices_view,
                out_values: Some(values_view),
            },
        )
        .map_err(|error| format!("argmax failed: {error}"))?;
    }
    sync(stream)?;
    let actual_indices = decode_u32(&download_buffer(ctx, stream, &out_indices_buffer)?)?;
    let actual_values = decode_f32(
        &download_buffer(ctx, stream, &out_values_buffer)?,
        KESTREL_DTYPE_F32,
    )?;
    check_u32_equal(&actual_indices, &expected_indices, "argmax out_indices")?;
    check_f32_tolerance(
        &actual_values,
        &expected_values,
        1e-6,
        1e-6,
        "argmax out_values",
    )?;

    let indices_only_buffer = allocate(
        ctx,
        allocation_bytes(&[ARGMAX_ROWS as u64], KESTREL_DTYPE_UINT32)?,
    )?;
    {
        let logits_view = dense_view(
            &logits_buffer,
            dtype,
            &[ARGMAX_ROWS as u64, ARGMAX_VOCAB as u64],
        )?;
        let indices_view = dense_view(
            &indices_only_buffer,
            KESTREL_DTYPE_UINT32,
            &[ARGMAX_ROWS as u64],
        )?;
        ctx.argmax(
            stream,
            &ArgmaxArgs {
                logits: logits_view,
                out_indices: indices_view,
                out_values: None,
            },
        )
        .map_err(|error| format!("argmax(values=None) failed: {error}"))?;
    }
    sync(stream)?;
    let actual_indices = decode_u32(&download_buffer(ctx, stream, &indices_only_buffer)?)?;
    check_u32_equal(
        &actual_indices,
        &expected_indices,
        "argmax out_indices (values=None)",
    )?;
    Ok(())
}
