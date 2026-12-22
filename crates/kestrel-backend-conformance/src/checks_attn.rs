// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_dim;
use kestrel_backend::{Buffer, Context, KvCacheWriteArgs, PagedAttentionArgs, Plugin, Stream};
use kestrel_backend_abi::{KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};

use crate::dtype::{encode_f32, encode_i32, encode_u32};
use crate::golden::{self, KvCacheWriteGolden};
use crate::golden_attn::{self, PagedAttentionGolden};
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32, open_session,
    representable_values, run_for_dtypes, sync, upload_bytes, upload_f32,
};

const BLOCK_SIZE: usize = 4;
const NUM_BLOCKS: usize = 4;
const NUM_KV_HEADS: usize = 1;
const NUM_Q_HEADS: usize = 2;
const HEAD_DIM: usize = 4;
const MAX_BLOCKS_PER_SEQ: usize = 2;
const NUM_SEQS: usize = 2;
const CACHE_ELEMS: usize = NUM_BLOCKS * BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM;
const CACHE_SHAPE: [u64; 4] = [
    NUM_BLOCKS as u64,
    BLOCK_SIZE as u64,
    NUM_KV_HEADS as u64,
    HEAD_DIM as u64,
];
const BLOCK_TABLE: [i32; NUM_SEQS * MAX_BLOCKS_PER_SEQ] = [0, 1, 2, 0];
const PREFILL_SEQ_LENS: [u32; NUM_SEQS] = [5, 3];
const PREFILL_QUERY_LENS: [u32; NUM_SEQS] = [5, 3];
const PREFILL_TOKENS: usize = 8;
const PREFILL_SLOTS: [i32; PREFILL_TOKENS] = [0, 1, 2, 3, 4, 8, 9, 10];
const PREFILL_KV_ELEMS: usize = PREFILL_TOKENS * NUM_KV_HEADS * HEAD_DIM;
const PREFILL_Q_ELEMS: usize = PREFILL_TOKENS * NUM_Q_HEADS * HEAD_DIM;
const DECODE_SEQ_LENS: [u32; NUM_SEQS] = [6, 4];
const DECODE_TOKENS: usize = 2;
const DECODE_SLOTS: [i32; DECODE_TOKENS] = [5, 11];
const DECODE_KV_ELEMS: usize = DECODE_TOKENS * NUM_KV_HEADS * HEAD_DIM;
const DECODE_Q_ELEMS: usize = DECODE_TOKENS * NUM_Q_HEADS * HEAD_DIM;

pub(crate) fn paged_attention(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| {
        run_paged_attention_dtype(&context, &stream, dtype)
    })?;
    Ok(format!(
        "prefill seq_lens=[5,3] + decode seq_lens=[6,4] + sliding_window=2 OK; {detail}"
    ))
}

fn softmax_scale() -> f32 {
    1.0f32 / (HEAD_DIM as f32).sqrt()
}

struct KvPipeline<'a> {
    ctx: &'a Context,
    stream: &'a Stream,
    dtype: u32,
    k_cache: &'a Buffer,
    v_cache: &'a Buffer,
    golden_k_cache: Vec<f32>,
    golden_v_cache: Vec<f32>,
}

impl KvPipeline<'_> {
    fn write_kv(&mut self, k: &[f32], v: &[f32], slots: &[i32], label: &str) -> Result<(), String> {
        let k_buffer = upload_f32(self.ctx, self.stream, k, self.dtype)?;
        let v_buffer = upload_f32(self.ctx, self.stream, v, self.dtype)?;
        let slots_buffer = upload_bytes(self.ctx, self.stream, &encode_i32(slots))?;
        {
            let kv_shape = [slots.len() as u64, NUM_KV_HEADS as u64, HEAD_DIM as u64];
            let k_cache_view = dense_view(self.k_cache, self.dtype, &CACHE_SHAPE)?;
            let v_cache_view = dense_view(self.v_cache, self.dtype, &CACHE_SHAPE)?;
            let k_view = dense_view(&k_buffer, self.dtype, &kv_shape)?;
            let v_view = dense_view(&v_buffer, self.dtype, &kv_shape)?;
            let slots_view = dense_view(&slots_buffer, KESTREL_DTYPE_INT32, &[slots.len() as u64])?;
            self.ctx
                .kv_cache_write(
                    self.stream,
                    &KvCacheWriteArgs {
                        k_cache: k_cache_view,
                        v_cache: v_cache_view,
                        k: k_view,
                        v: v_view,
                        slot_mapping: slots_view,
                    },
                )
                .map_err(|error| format!("{label} kv_cache_write failed: {error}"))?;
        }
        sync(self.stream)?;
        let mut golden_input = KvCacheWriteGolden {
            k_cache: &mut self.golden_k_cache,
            v_cache: &mut self.golden_v_cache,
            k,
            v,
            slot_mapping: slots,
            num_blocks: NUM_BLOCKS,
            block_size: BLOCK_SIZE,
            num_kv_heads: NUM_KV_HEADS,
            head_dim: HEAD_DIM,
        };
        golden::kv_cache_write(&mut golden_input)
    }
}

struct AttentionCall<'a> {
    ctx: &'a Context,
    stream: &'a Stream,
    dtype: u32,
    k_cache: &'a Buffer,
    v_cache: &'a Buffer,
    block_table: &'a Buffer,
    q_buffer: &'a Buffer,
    tokens: usize,
    seq_lens: &'a [u32],
    query_lens: Option<&'a [u32]>,
    sliding_window: i32,
    decode: bool,
    prevalidated: bool,
    label: &'a str,
}

fn run_attention_call(call: &AttentionCall<'_>) -> Result<Vec<f32>, String> {
    let q_shape = [call.tokens as u64, NUM_Q_HEADS as u64, HEAD_DIM as u64];
    let out_buffer = allocate(call.ctx, allocation_bytes(&q_shape, call.dtype)?)?;
    let seq_lens_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.seq_lens))?;
    let query_lens_buffer = match call.query_lens {
        Some(lens) => Some(upload_bytes(call.ctx, call.stream, &encode_u32(lens))?),
        None => None,
    };
    {
        let q_view = dense_view(call.q_buffer, call.dtype, &q_shape)?;
        let k_cache_view = dense_view(call.k_cache, call.dtype, &CACHE_SHAPE)?;
        let v_cache_view = dense_view(call.v_cache, call.dtype, &CACHE_SHAPE)?;
        let out_view = dense_view(&out_buffer, call.dtype, &q_shape)?;
        let block_table_view = dense_view(
            call.block_table,
            KESTREL_DTYPE_INT32,
            &[NUM_SEQS as u64, MAX_BLOCKS_PER_SEQ as u64],
        )?;
        let seq_lens_view = dense_view(&seq_lens_buffer, KESTREL_DTYPE_UINT32, &[NUM_SEQS as u64])?;
        let query_lens_view = match query_lens_buffer.as_ref() {
            Some(buffer) => Some(dense_view(
                buffer,
                KESTREL_DTYPE_UINT32,
                &[NUM_SEQS as u64],
            )?),
            None => None,
        };
        let args = PagedAttentionArgs {
            q: q_view,
            k_cache: k_cache_view,
            v_cache: v_cache_view,
            out: out_view,
            block_table: block_table_view,
            seq_lens: seq_lens_view,
            query_lens: query_lens_view,
            softmax_scale: softmax_scale(),
            sliding_window: call.sliding_window,
            num_q_heads: fixture_dim(NUM_Q_HEADS),
            num_kv_heads: fixture_dim(NUM_KV_HEADS),
            head_dim: fixture_dim(HEAD_DIM),
            block_size: fixture_dim(BLOCK_SIZE),
            causal: true,
        };
        let result = match (call.decode, call.prevalidated) {
            (true, true) => call
                .ctx
                .paged_attention_decode_prevalidated(call.stream, &args),
            (true, false) => call.ctx.paged_attention_decode(call.stream, &args),
            (false, true) => call
                .ctx
                .paged_attention_prefill_prevalidated(call.stream, &args),
            (false, false) => call.ctx.paged_attention_prefill(call.stream, &args),
        };
        result.map_err(|error| format!("{} failed: {error}", call.label))?;
    }
    sync(call.stream)?;
    download_f32(call.ctx, call.stream, &out_buffer, call.dtype)
}

fn expected_attention(
    q: &[f32],
    pipeline: &KvPipeline<'_>,
    seq_lens: &[u32],
    query_lens: Option<&[u32]>,
    sliding_window: Option<usize>,
) -> Result<Vec<f64>, String> {
    golden_attn::paged_attention(&PagedAttentionGolden {
        q,
        k_cache: &pipeline.golden_k_cache,
        v_cache: &pipeline.golden_v_cache,
        block_table: &BLOCK_TABLE,
        seq_lens,
        query_lens,
        num_q_heads: NUM_Q_HEADS,
        num_kv_heads: NUM_KV_HEADS,
        head_dim: HEAD_DIM,
        block_size: BLOCK_SIZE,
        softmax_scale: softmax_scale() as f64,
        causal: true,
        sliding_window,
    })
}

fn run_paged_attention_dtype(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let zeros = [0.0f32; CACHE_ELEMS];
    let zero_bytes = encode_f32(&zeros, dtype)?;
    let k_cache_buffer = upload_bytes(ctx, stream, &zero_bytes)?;
    let v_cache_buffer = upload_bytes(ctx, stream, &zero_bytes)?;
    let block_table_buffer = upload_bytes(ctx, stream, &encode_i32(&BLOCK_TABLE))?;
    let mut pipeline = KvPipeline {
        ctx,
        stream,
        dtype,
        k_cache: &k_cache_buffer,
        v_cache: &v_cache_buffer,
        golden_k_cache: vec![0.0f32; CACHE_ELEMS],
        golden_v_cache: vec![0.0f32; CACHE_ELEMS],
    };

    let prefill_k = representable_values(2, PREFILL_KV_ELEMS);
    let prefill_v = representable_values(5, PREFILL_KV_ELEMS);
    pipeline.write_kv(&prefill_k, &prefill_v, &PREFILL_SLOTS, "prefill")?;
    let prefill_q = representable_values(9, PREFILL_Q_ELEMS);
    let prefill_q_buffer = upload_f32(ctx, stream, &prefill_q, dtype)?;
    let expected = expected_attention(
        &prefill_q,
        &pipeline,
        &PREFILL_SEQ_LENS,
        Some(&PREFILL_QUERY_LENS),
        None,
    )?;
    for (prevalidated, label) in [
        (false, "paged_attention_prefill"),
        (true, "paged_attention_prefill_prevalidated"),
    ] {
        let actual = run_attention_call(&AttentionCall {
            ctx,
            stream,
            dtype,
            k_cache: &k_cache_buffer,
            v_cache: &v_cache_buffer,
            block_table: &block_table_buffer,
            q_buffer: &prefill_q_buffer,
            tokens: PREFILL_TOKENS,
            seq_lens: &PREFILL_SEQ_LENS,
            query_lens: Some(&PREFILL_QUERY_LENS),
            sliding_window: 0,
            decode: false,
            prevalidated,
            label,
        })?;
        compare_close(&actual, &expected, dtype, &format!("{label} out"))?;
    }

    let decode_k = representable_values(11, DECODE_KV_ELEMS);
    let decode_v = representable_values(13, DECODE_KV_ELEMS);
    pipeline.write_kv(&decode_k, &decode_v, &DECODE_SLOTS, "decode")?;
    let decode_q = representable_values(17, DECODE_Q_ELEMS);
    let decode_q_buffer = upload_f32(ctx, stream, &decode_q, dtype)?;
    let expected = expected_attention(&decode_q, &pipeline, &DECODE_SEQ_LENS, None, None)?;
    for (prevalidated, label) in [
        (false, "paged_attention_decode"),
        (true, "paged_attention_decode_prevalidated"),
    ] {
        let actual = run_attention_call(&AttentionCall {
            ctx,
            stream,
            dtype,
            k_cache: &k_cache_buffer,
            v_cache: &v_cache_buffer,
            block_table: &block_table_buffer,
            q_buffer: &decode_q_buffer,
            tokens: DECODE_TOKENS,
            seq_lens: &DECODE_SEQ_LENS,
            query_lens: None,
            sliding_window: 0,
            decode: true,
            prevalidated,
            label,
        })?;
        compare_close(&actual, &expected, dtype, &format!("{label} out"))?;
    }

    let actual = run_attention_call(&AttentionCall {
        ctx,
        stream,
        dtype,
        k_cache: &k_cache_buffer,
        v_cache: &v_cache_buffer,
        block_table: &block_table_buffer,
        q_buffer: &decode_q_buffer,
        tokens: DECODE_TOKENS,
        seq_lens: &DECODE_SEQ_LENS,
        query_lens: None,
        sliding_window: 2,
        decode: true,
        prevalidated: false,
        label: "paged_attention_decode sliding_window=2",
    })?;
    let expected = expected_attention(&decode_q, &pipeline, &DECODE_SEQ_LENS, None, Some(2))?;
    compare_close(
        &actual,
        &expected,
        dtype,
        "paged_attention_decode sliding_window=2 out",
    )?;
    Ok(())
}
