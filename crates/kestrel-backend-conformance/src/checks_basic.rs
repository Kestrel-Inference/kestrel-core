// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_len;
use kestrel_backend::{
    AddArgs, Context, EmbeddingArgs, Plugin, RmsNormArgs, SiluAndMulArgs, Stream,
};
use kestrel_backend_abi::KESTREL_DTYPE_UINT32;

use crate::dtype::encode_u32;
use crate::golden;
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32, open_session,
    prepare_host_weight, run_for_dtypes, sync, upload_bytes, upload_f32,
};

const EMBED_VOCAB: u64 = 6;
const EMBED_HIDDEN: u64 = 4;
const EMBED_WEIGHT: [f32; 24] = [
    0.25, -0.5, 1.0, -1.5, -1.0, 0.75, 2.0, -0.25, 1.25, -1.25, 0.5, 0.0, 0.5, -0.75, -2.0, 1.5,
    -0.25, 1.0, 1.25, -0.5, 0.0, -1.0, 0.75, 2.0,
];
const EMBED_TOKENS: [u32; 4] = [0, 3, 5, 1];

const RMS_ROWS: u64 = 2;
const RMS_HIDDEN: u64 = 4;
const RMS_INPUT: [f32; 8] = [0.5, -1.0, 1.5, -0.25, -1.25, 0.75, 0.25, 2.0];
const RMS_WEIGHT: [f32; 4] = [1.0, 0.5, 1.5, 2.0];
const RMS_EPS: f32 = 1e-5;

const ADD_SHAPE: [u64; 2] = [2, 3];
const ADD_A: [f32; 6] = [0.5, -1.0, 1.5, -0.25, 2.0, 0.75];
const ADD_B: [f32; 6] = [-0.5, 1.25, -1.5, 0.25, -0.75, 1.0];

const SILU_ROWS: u64 = 2;
const SILU_WIDTH: u64 = 3;
const SILU_INPUT_WIDTH: u64 = 6;
const SILU_INPUT: [f32; 12] = [
    0.5, -1.0, 1.5, 1.0, 0.5, -0.75, -0.5, 2.0, 0.75, -1.25, 0.25, 1.5,
];

pub(crate) fn embedding_lookup(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| {
        run_embedding_lookup_dtype(&context, &stream, dtype)
    })?;
    Ok(format!(
        "vocab=6 hidden=4 tokens=4 + empty tokens OK; {detail}"
    ))
}

fn run_embedding_lookup_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let prepared = prepare_host_weight(ctx, dtype, &[EMBED_VOCAB, EMBED_HIDDEN], &EMBED_WEIGHT)?;
    let token_buffer = upload_bytes(ctx, stream, &encode_u32(&EMBED_TOKENS))?;
    let out_buffer = allocate(
        ctx,
        allocation_bytes(&[EMBED_TOKENS.len() as u64, EMBED_HIDDEN], dtype)?,
    )?;
    {
        let token_view = dense_view(
            &token_buffer,
            KESTREL_DTYPE_UINT32,
            &[EMBED_TOKENS.len() as u64],
        )?;
        let out_view = dense_view(
            &out_buffer,
            dtype,
            &[EMBED_TOKENS.len() as u64, EMBED_HIDDEN],
        )?;
        ctx.embedding_lookup(
            stream,
            &EmbeddingArgs {
                weight: &prepared,
                token_ids: token_view,
                out: out_view,
            },
        )
        .map_err(|error| format!("embedding_lookup failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    let mut expected = Vec::with_capacity(EMBED_TOKENS.len() * fixture_len(EMBED_HIDDEN));
    for &token in &EMBED_TOKENS {
        let token_usize =
            usize::try_from(token).map_err(|_| format!("embedding token {token} exceeds usize"))?;
        let start = token_usize
            .checked_mul(fixture_len(EMBED_HIDDEN))
            .ok_or_else(|| String::from("embedding row offset overflows"))?;
        let end = start
            .checked_add(fixture_len(EMBED_HIDDEN))
            .ok_or_else(|| String::from("embedding row end overflows"))?;
        let row = EMBED_WEIGHT
            .get(start..end)
            .ok_or_else(|| format!("embedding weight row for token {token} unavailable"))?;
        expected.extend(row.iter().map(|&value| value as f64));
    }
    compare_close(&actual, &expected, dtype, "embedding_lookup out")?;

    let empty_tokens = upload_bytes(ctx, stream, &encode_u32(&[]))?;
    let empty_out = allocate(ctx, allocation_bytes(&[0, EMBED_HIDDEN], dtype)?)?;
    {
        let token_view = dense_view(&empty_tokens, KESTREL_DTYPE_UINT32, &[0])?;
        let out_view = dense_view(&empty_out, dtype, &[0, EMBED_HIDDEN])?;
        ctx.embedding_lookup(
            stream,
            &EmbeddingArgs {
                weight: &prepared,
                token_ids: token_view,
                out: out_view,
            },
        )
        .map_err(|error| format!("embedding_lookup empty tokens failed: {error}"))?;
    }
    sync(stream)?;
    Ok(())
}

pub(crate) fn rms_norm(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_rms_norm_dtype(&context, &stream, dtype))?;
    Ok(format!(
        "rows=2 hidden=4 eps=1e-5 separate + in-place OK; {detail}"
    ))
}

fn run_rms_norm_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let expected = golden::rms_norm(
        &RMS_INPUT,
        &RMS_WEIGHT,
        fixture_len(RMS_ROWS),
        fixture_len(RMS_HIDDEN),
        RMS_EPS,
    )?;
    let weight_buffer = upload_f32(ctx, stream, &RMS_WEIGHT, dtype)?;
    let input_buffer = upload_f32(ctx, stream, &RMS_INPUT, dtype)?;
    let out_buffer = allocate(ctx, allocation_bytes(&[RMS_ROWS, RMS_HIDDEN], dtype)?)?;
    {
        let input_view = dense_view(&input_buffer, dtype, &[RMS_ROWS, RMS_HIDDEN])?;
        let weight_view = dense_view(&weight_buffer, dtype, &[RMS_HIDDEN])?;
        let out_view = dense_view(&out_buffer, dtype, &[RMS_ROWS, RMS_HIDDEN])?;
        ctx.rms_norm(
            stream,
            &RmsNormArgs {
                input: input_view,
                weight: weight_view,
                out: out_view,
                eps: RMS_EPS,
            },
        )
        .map_err(|error| format!("rms_norm separate failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, "rms_norm separate out")?;

    let in_place_buffer = upload_f32(ctx, stream, &RMS_INPUT, dtype)?;
    {
        let input_view = dense_view(&in_place_buffer, dtype, &[RMS_ROWS, RMS_HIDDEN])?;
        let weight_view = dense_view(&weight_buffer, dtype, &[RMS_HIDDEN])?;
        let out_view = dense_view(&in_place_buffer, dtype, &[RMS_ROWS, RMS_HIDDEN])?;
        ctx.rms_norm(
            stream,
            &RmsNormArgs {
                input: input_view,
                weight: weight_view,
                out: out_view,
                eps: RMS_EPS,
            },
        )
        .map_err(|error| format!("rms_norm in-place failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &in_place_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, "rms_norm in-place")?;
    Ok(())
}

pub(crate) fn add(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_add_dtype(&context, &stream, dtype))?;
    Ok(format!("shape=[2,3] separate + alias OK; {detail}"))
}

fn run_add_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let expected = golden::add(&ADD_A, &ADD_B)?;
    let a_buffer = upload_f32(ctx, stream, &ADD_A, dtype)?;
    let b_buffer = upload_f32(ctx, stream, &ADD_B, dtype)?;
    let out_buffer = allocate(ctx, allocation_bytes(&ADD_SHAPE, dtype)?)?;
    {
        let a_view = dense_view(&a_buffer, dtype, &ADD_SHAPE)?;
        let b_view = dense_view(&b_buffer, dtype, &ADD_SHAPE)?;
        let out_view = dense_view(&out_buffer, dtype, &ADD_SHAPE)?;
        ctx.add(
            stream,
            &AddArgs {
                a: a_view,
                b: b_view,
                out: out_view,
            },
        )
        .map_err(|error| format!("add separate failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, "add out")?;

    let alias_a = upload_f32(ctx, stream, &ADD_A, dtype)?;
    let alias_b = upload_f32(ctx, stream, &ADD_B, dtype)?;
    {
        let a_view = dense_view(&alias_a, dtype, &ADD_SHAPE)?;
        let b_view = dense_view(&alias_b, dtype, &ADD_SHAPE)?;
        let out_view = dense_view(&alias_a, dtype, &ADD_SHAPE)?;
        ctx.add(
            stream,
            &AddArgs {
                a: a_view,
                b: b_view,
                out: out_view,
            },
        )
        .map_err(|error| format!("add alias failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &alias_a, dtype)?;
    compare_close(&actual, &expected, dtype, "add alias out")?;
    Ok(())
}

pub(crate) fn silu_and_mul(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| run_silu_dtype(&context, &stream, dtype))?;
    Ok(format!("shape=[2,6]->[2,3] OK; {detail}"))
}

fn run_silu_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let expected =
        golden::silu_and_mul(&SILU_INPUT, fixture_len(SILU_ROWS), fixture_len(SILU_WIDTH))?;
    let input_buffer = upload_f32(ctx, stream, &SILU_INPUT, dtype)?;
    let out_buffer = allocate(ctx, allocation_bytes(&[SILU_ROWS, SILU_WIDTH], dtype)?)?;
    {
        let input_view = dense_view(&input_buffer, dtype, &[SILU_ROWS, SILU_INPUT_WIDTH])?;
        let out_view = dense_view(&out_buffer, dtype, &[SILU_ROWS, SILU_WIDTH])?;
        ctx.silu_and_mul(
            stream,
            &SiluAndMulArgs {
                input: input_view,
                out: out_view,
            },
        )
        .map_err(|error| format!("silu_and_mul failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, "silu_and_mul out")?;
    Ok(())
}
