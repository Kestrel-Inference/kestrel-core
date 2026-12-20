// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_len;
use kestrel_backend::{
    ArgmaxArgs, Context, GemmArgs, KvCacheWriteArgs, Plugin, RopeArgs, SampleArgs, Stream,
};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};

use crate::dtype::{decode_f32, decode_u32, encode_i32, encode_u32};
use crate::golden::{self, GemmGolden, KvCacheWriteGolden, RopeGolden};
use crate::harness::{
    allocate, allocation_bytes, check_f32_tolerance, check_u32_equal, compare_close, dense_view,
    download_buffer, download_f32, open_session, prepare_host_weight, representable_values,
    run_for_dtypes, sync, upload_bytes, upload_f32,
};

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

const SAMPLE_ROWS: usize = 4;
const SAMPLE_VOCAB: usize = 4;
const SAMPLE_LOGITS: [f32; 16] = [
    0.5, 1.0, 1.0, 0.0, 0.25, 2.0, 1.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.25, 1.0, 1.5, 0.5,
];
const SAMPLE_TEMPERATURES: [f32; 4] = [0.0, 1.0, 1.0, 1.0];
const SAMPLE_TOP_P: [f32; 4] = [1.0, 1.0, 0.5, 1.0];
const SAMPLE_TOP_K: [u32; 4] = [0, 1, 0, 2];
const SAMPLE_SEEDS: [u64; 4] = [1, 1, 7, 42];
const SAMPLE_SEEDS_ALT: [u64; 4] = [1, 1, 7, 43];
const SAMPLE_MIN_P: [f32; 4] = [0.0; 4];
const SAMPLE_LARGE_MIN_P: [f32; SAMPLE_LARGE_ROWS] = [0.0; SAMPLE_LARGE_ROWS];

const SAMPLE_LARGE_VOCAB: usize = 1024;
const SAMPLE_LARGE_ROWS: usize = 4;
const SAMPLE_LARGE_TEMPERATURES: [f32; SAMPLE_LARGE_ROWS] = [0.0, 1.0, 1.0, 0.7];
const SAMPLE_LARGE_TOP_P: [f32; SAMPLE_LARGE_ROWS] = [1.0, 1.0, 0.8, 0.9];
const SAMPLE_LARGE_TOP_K: [u32; SAMPLE_LARGE_ROWS] = [0, 5, 0, 20];
const SAMPLE_LARGE_SEEDS: [u64; SAMPLE_LARGE_ROWS] = [11, 22, 33, 44];

pub(crate) fn rope(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_rope_dtype(&context, &stream, dtype))?;
    Ok(format!(
        "tokens=2 nq=2 nkv=1 hd=4 rotary=4 split-half + interleaved + k=None OK; {detail}"
    ))
}

fn run_rope_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    for interleaved in [false, true] {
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
            ctx.rope(
                stream,
                &RopeArgs {
                    q: q_view,
                    k: Some(k_view),
                    positions: positions_view,
                    cos_sin_cache: cache_view,
                    rotary_dim: ROPE_ROTARY_DIM,
                    interleaved,
                },
            )
            .map_err(|error| format!("rope(interleaved={interleaved}) failed: {error}"))?;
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

pub(crate) fn sample(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_sample_dtype(&context, &stream, dtype))?;
    Ok(format!(
        "greedy/top-k/top-p/min-p/determinism/seed invariant OK; {detail}"
    ))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn sample_tokens(
    ctx: &Context,
    stream: &Stream,
    logits_buffer: &kestrel_backend::Buffer,
    dtype: u32,
    rows: usize,
    vocab: usize,
    temperatures: &[f32],
    top_p: &[f32],
    top_k: &[u32],
    seeds: &[u64],
    min_p: &[f32],
) -> Result<Vec<u32>, String> {
    let out_buffer = allocate(ctx, allocation_bytes(&[rows as u64], KESTREL_DTYPE_UINT32)?)?;
    {
        let logits_view = dense_view(logits_buffer, dtype, &[rows as u64, vocab as u64])?;
        let out_view = dense_view(&out_buffer, KESTREL_DTYPE_UINT32, &[rows as u64])?;
        ctx.sample(
            stream,
            &SampleArgs {
                logits: logits_view,
                out_tokens: out_view,
                temperatures,
                top_p,
                top_k,
                seeds,
                min_p,
            },
        )
        .map_err(|error| format!("sample failed: {error}"))?;
    }
    sync(stream)?;
    decode_u32(&download_buffer(ctx, stream, &out_buffer)?)
}

fn validate_sample_tokens(tokens: &[u32], greedy: [u32; 3], label: &str) -> Result<(), String> {
    if tokens.len() != SAMPLE_ROWS {
        return Err(format!(
            "{label}: expected {SAMPLE_ROWS} tokens, got {}",
            tokens.len()
        ));
    }
    let leading = tokens
        .get(0..3)
        .ok_or_else(|| format!("{label}: missing greedy rows"))?;
    if leading != greedy.as_slice() {
        return Err(format!(
            "{label}: greedy rows mismatch: actual {leading:?}, expected {greedy:?}"
        ));
    }
    let last = *tokens
        .get(3)
        .ok_or_else(|| format!("{label}: missing stochastic row"))?;
    if !matches!(last, 1 | 2) {
        return Err(format!(
            "{label}: stochastic row token {last} not in {{1, 2}}"
        ));
    }
    Ok(())
}

fn run_sample_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let mut greedy = [0u32; 3];
    for (row_index, slot) in greedy.iter_mut().enumerate() {
        let start = row_index
            .checked_mul(SAMPLE_VOCAB)
            .ok_or_else(|| String::from("sample logits row offset overflows"))?;
        let end = start
            .checked_add(SAMPLE_VOCAB)
            .ok_or_else(|| String::from("sample logits row end overflows"))?;
        let row = SAMPLE_LOGITS
            .get(start..end)
            .ok_or_else(|| format!("sample logits row {row_index} unavailable"))?;
        *slot = golden::greedy_index(row)?;
    }
    let logits_buffer = upload_f32(ctx, stream, &SAMPLE_LOGITS, dtype)?;
    let first = sample_tokens(
        ctx,
        stream,
        &logits_buffer,
        dtype,
        SAMPLE_ROWS,
        SAMPLE_VOCAB,
        &SAMPLE_TEMPERATURES,
        &SAMPLE_TOP_P,
        &SAMPLE_TOP_K,
        &SAMPLE_SEEDS,
        &SAMPLE_MIN_P,
    )?;
    validate_sample_tokens(&first, greedy, "sample call 1")?;
    let second = sample_tokens(
        ctx,
        stream,
        &logits_buffer,
        dtype,
        SAMPLE_ROWS,
        SAMPLE_VOCAB,
        &SAMPLE_TEMPERATURES,
        &SAMPLE_TOP_P,
        &SAMPLE_TOP_K,
        &SAMPLE_SEEDS,
        &SAMPLE_MIN_P,
    )?;
    validate_sample_tokens(&second, greedy, "sample call 2")?;
    check_u32_equal(&first, &second, "sample determinism")?;
    let alternate = sample_tokens(
        ctx,
        stream,
        &logits_buffer,
        dtype,
        SAMPLE_ROWS,
        SAMPLE_VOCAB,
        &SAMPLE_TEMPERATURES,
        &SAMPLE_TOP_P,
        &SAMPLE_TOP_K,
        &SAMPLE_SEEDS_ALT,
        &SAMPLE_MIN_P,
    )?;
    validate_sample_tokens(&alternate, greedy, "sample seed=43")?;
    run_sample_min_p(ctx, stream, dtype)?;
    run_large_sample(ctx, stream, dtype)?;
    Ok(())
}

fn run_sample_min_p(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let rows = 6usize;
    let vocab = 5usize;
    let logits = [
        2.0,
        2.0,
        1.0,
        f32::NEG_INFINITY,
        f32::NAN,
        2.0,
        2.0,
        1.0,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0,
        2.0,
        0.5,
        f32::NAN,
        -1.0,
        1.0,
        2.0,
        2.0,
        0.0,
        -1.0,
        2.0,
        2.0,
        1.0,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0,
        0.2f32.ln(),
        0.1f32.ln(),
        0.05f32.ln(),
        f32::NAN,
    ];
    let temperatures = [1.0f32, 1.0, 1.0, 0.0, 1.0, 1.0];
    let top_p = [1.0f32, 1.0, 1.0, 1.0, 1.0, 0.8];
    let top_k = [0u32, 0, 0, 0, 1, 0];
    let seeds = [0u64, 1, 2, 3, 4, 5];
    let min_p = [0.5f32, 1.0, 1.0, 1.0, 1.0, 0.15];
    let logits_buffer = upload_f32(ctx, stream, &logits, dtype)?;
    let tokens = sample_tokens(
        ctx,
        stream,
        &logits_buffer,
        dtype,
        rows,
        vocab,
        &temperatures,
        &top_p,
        &top_k,
        &seeds,
        &min_p,
    )?;
    if tokens.len() != rows {
        return Err(format!(
            "sample min_p expected {rows} tokens, got {}",
            tokens.len()
        ));
    }
    if tokens[0] > 1 {
        return Err(format!(
            "sample min_p=0.5 kept filtered token {}",
            tokens[0]
        ));
    }
    if tokens[1] > 1 {
        return Err(format!(
            "sample min_p=1.0 kept filtered token {}",
            tokens[1]
        ));
    }
    if tokens[2] != 1 {
        return Err(format!(
            "sample min_p=1.0 dropped the unique max token: got {}",
            tokens[2]
        ));
    }
    if tokens[3] != 1 {
        return Err(format!(
            "sample greedy T=0 ignored min_p incorrectly: got {}",
            tokens[3]
        ));
    }
    if tokens[4] != 0 {
        return Err(format!(
            "sample min_p+top_k tie cutoff expected token 0, got {}",
            tokens[4]
        ));
    }
    if tokens[5] != 0 {
        return Err(format!(
            "sample min_p+top_p survival expected token 0, got {}",
            tokens[5]
        ));
    }
    Ok(())
}

fn large_sample_logits() -> Vec<f32> {
    let mut logits = Vec::with_capacity(SAMPLE_LARGE_ROWS * SAMPLE_LARGE_VOCAB);
    for row in 0..SAMPLE_LARGE_ROWS {
        for token in 0..SAMPLE_LARGE_VOCAB {
            let raw = ((token * 37 + row * 101) % 101) as f32;
            logits.push((raw - 50.0) * 0.0625);
        }
    }
    logits
}

fn run_large_sample(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let logits = large_sample_logits();
    let logits_buffer = upload_f32(ctx, stream, &logits, dtype)?;
    let first = sample_tokens(
        ctx,
        stream,
        &logits_buffer,
        dtype,
        SAMPLE_LARGE_ROWS,
        SAMPLE_LARGE_VOCAB,
        &SAMPLE_LARGE_TEMPERATURES,
        &SAMPLE_LARGE_TOP_P,
        &SAMPLE_LARGE_TOP_K,
        &SAMPLE_LARGE_SEEDS,
        &SAMPLE_LARGE_MIN_P,
    )?;
    let greedy_row = logits
        .get(..SAMPLE_LARGE_VOCAB)
        .ok_or_else(|| String::from("sample large greedy row unavailable"))?;
    let greedy = golden::greedy_index(greedy_row)?;
    let first_token = *first
        .first()
        .ok_or_else(|| String::from("sample large output missing greedy row"))?;
    if first_token != greedy {
        return Err(format!(
            "sample vocab=1024 greedy mismatch: actual {first_token}, expected {greedy}"
        ));
    }
    for (row_index, &token) in first.iter().enumerate() {
        if token as usize >= SAMPLE_LARGE_VOCAB {
            return Err(format!(
                "sample vocab=1024 row {row_index} token {token} out of range"
            ));
        }
    }
    let second = sample_tokens(
        ctx,
        stream,
        &logits_buffer,
        dtype,
        SAMPLE_LARGE_ROWS,
        SAMPLE_LARGE_VOCAB,
        &SAMPLE_LARGE_TEMPERATURES,
        &SAMPLE_LARGE_TOP_P,
        &SAMPLE_LARGE_TOP_K,
        &SAMPLE_LARGE_SEEDS,
        &SAMPLE_LARGE_MIN_P,
    )?;
    check_u32_equal(&first, &second, "sample vocab=1024 determinism")?;
    Ok(())
}
