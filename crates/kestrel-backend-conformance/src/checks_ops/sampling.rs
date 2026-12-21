// SPDX-License-Identifier: Apache-2.0

use super::*;
use kestrel_backend::SampleArgs;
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

struct SamplingRows<'a> {
    temperatures: &'a [f32],
    top_p: &'a [f32],
    top_k: &'a [u32],
    seeds: &'a [u64],
    min_p: &'a [f32],
}

pub(crate) fn sample(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_sample_dtype(&context, &stream, dtype))?;
    Ok(format!(
        "greedy/top-k/top-p/min-p/determinism/seed invariant OK; {detail}"
    ))
}

fn sample_tokens(
    ctx: &Context,
    stream: &Stream,
    logits_buffer: &kestrel_backend::Buffer,
    dtype: u32,
    [rows, vocab]: [usize; 2],
    params: SamplingRows<'_>,
) -> Result<Vec<u32>, String> {
    let SamplingRows {
        temperatures,
        top_p,
        top_k,
        seeds,
        min_p,
    } = params;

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
        [SAMPLE_ROWS, SAMPLE_VOCAB],
        SamplingRows {
            temperatures: &SAMPLE_TEMPERATURES,
            top_p: &SAMPLE_TOP_P,
            top_k: &SAMPLE_TOP_K,
            seeds: &SAMPLE_SEEDS,
            min_p: &SAMPLE_MIN_P,
        },
    )?;
    validate_sample_tokens(&first, greedy, "sample call 1")?;
    let second = sample_tokens(
        ctx,
        stream,
        &logits_buffer,
        dtype,
        [SAMPLE_ROWS, SAMPLE_VOCAB],
        SamplingRows {
            temperatures: &SAMPLE_TEMPERATURES,
            top_p: &SAMPLE_TOP_P,
            top_k: &SAMPLE_TOP_K,
            seeds: &SAMPLE_SEEDS,
            min_p: &SAMPLE_MIN_P,
        },
    )?;
    validate_sample_tokens(&second, greedy, "sample call 2")?;
    check_u32_equal(&first, &second, "sample determinism")?;
    let alternate = sample_tokens(
        ctx,
        stream,
        &logits_buffer,
        dtype,
        [SAMPLE_ROWS, SAMPLE_VOCAB],
        SamplingRows {
            temperatures: &SAMPLE_TEMPERATURES,
            top_p: &SAMPLE_TOP_P,
            top_k: &SAMPLE_TOP_K,
            seeds: &SAMPLE_SEEDS_ALT,
            min_p: &SAMPLE_MIN_P,
        },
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
        [rows, vocab],
        SamplingRows {
            temperatures: &temperatures,
            top_p: &top_p,
            top_k: &top_k,
            seeds: &seeds,
            min_p: &min_p,
        },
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
        [SAMPLE_LARGE_ROWS, SAMPLE_LARGE_VOCAB],
        SamplingRows {
            temperatures: &SAMPLE_LARGE_TEMPERATURES,
            top_p: &SAMPLE_LARGE_TOP_P,
            top_k: &SAMPLE_LARGE_TOP_K,
            seeds: &SAMPLE_LARGE_SEEDS,
            min_p: &SAMPLE_LARGE_MIN_P,
        },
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
        [SAMPLE_LARGE_ROWS, SAMPLE_LARGE_VOCAB],
        SamplingRows {
            temperatures: &SAMPLE_LARGE_TEMPERATURES,
            top_p: &SAMPLE_LARGE_TOP_P,
            top_k: &SAMPLE_LARGE_TOP_K,
            seeds: &SAMPLE_LARGE_SEEDS,
            min_p: &SAMPLE_LARGE_MIN_P,
        },
    )?;
    check_u32_equal(&first, &second, "sample vocab=1024 determinism")?;
    Ok(())
}
