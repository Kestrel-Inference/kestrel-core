// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_dim;
use kestrel_backend::{Buffer, Context, Plugin, Stream};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};
use kestrel_model_qwen4_ext::{QsaAttentionArgs, QsaIndexerArgs, Qwen4QsaOps};

use crate::dtype::{decode_u32, encode_i32, encode_u32};
use crate::golden_qsa::{
    AttentionGeometry, AttentionInputs, IndexerGeometry, IndexerInputs, IndexerState,
    qsa_attention_golden, qsa_indexer_golden,
};
use crate::harness::{
    allocation_bytes, compare_close, dense_view, download_buffer, download_f32,
    is_unsupported_error, open_session, representable_values, run_for_dtypes, skipped_detail, sync,
    upload_bytes, upload_f32,
};

const EPS: f32 = 1e-5;

fn decode_i32(bytes: &[u8]) -> Result<Vec<i32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "i32 bytes length {} is not divisible by 4",
            bytes.len()
        ));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    Ok(chunks
        .iter()
        .map(|chunk| i32::from_ne_bytes(*chunk))
        .collect())
}

fn rope_cache(max_positions: usize, rotary_dim: usize, step: f32) -> Vec<f32> {
    let half = rotary_dim / 2;
    let mut cache = vec![0.0_f32; max_positions * rotary_dim];
    for position in 0..max_positions {
        let angle = position as f32 * step;
        for pair in 0..half {
            cache[position * rotary_dim + pair] = angle.cos();
            cache[position * rotary_dim + half + pair] = angle.sin();
        }
    }
    cache
}

struct IndexerStateBuffers {
    pooled: Buffer,
    tail: Buffer,
    tail_pos: Buffer,
}

impl IndexerStateBuffers {
    fn new(
        ctx: &Context,
        stream: &Stream,
        dtype: u32,
        geometry: &IndexerGeometry,
    ) -> Result<Self, String> {
        let pooled_len =
            geometry.num_slots * geometry.max_groups * geometry.kv_heads * geometry.head_dim;
        let tail_len =
            geometry.num_slots * geometry.compress_ratio * geometry.kv_heads * geometry.head_dim;
        Ok(Self {
            pooled: upload_f32(ctx, stream, &vec![0.0; pooled_len], dtype)?,
            tail: upload_f32(ctx, stream, &vec![0.0; tail_len], dtype)?,
            tail_pos: upload_bytes(ctx, stream, &encode_u32(&vec![0; geometry.num_slots]))?,
        })
    }
}

struct IndexerCall<'a> {
    q: &'a [f32],
    k_raw: &'a [f32],
    k_norm: &'a [f32],
    cache: &'a [f32],
    positions: &'a [u32],
    seq_slots: &'a [u32],
    seq_lens: &'a [u32],
    query_lens: &'a [u32],
}

struct IndexerResult {
    selected: Vec<i32>,
    pooled: Vec<f32>,
    tail: Vec<f32>,
    tail_pos: Vec<u32>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
fn run_indexer_call(
    ops: &Qwen4QsaOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    geometry: &IndexerGeometry,
    state: &IndexerStateBuffers,
    call: &IndexerCall<'_>,
) -> Result<IndexerResult, String> {
    let tokens = (call.q.len() / (geometry.num_heads * geometry.head_dim)) as u64;
    let num_seqs = call.seq_slots.len() as u64;
    let max_positions = (call.cache.len() / geometry.rotary_dim) as u64;
    let width = geometry.selected_width() as u64;
    let q_buffer = upload_f32(ctx, stream, call.q, dtype)?;
    let k_buffer = upload_f32(ctx, stream, call.k_raw, dtype)?;
    let norm_buffer = upload_f32(ctx, stream, call.k_norm, dtype)?;
    let cache_buffer = upload_f32(ctx, stream, call.cache, KESTREL_DTYPE_F32)?;
    let positions_buffer = upload_bytes(ctx, stream, &encode_u32(call.positions))?;
    let seq_slots_buffer = upload_bytes(ctx, stream, &encode_u32(call.seq_slots))?;
    let seq_lens_buffer = upload_bytes(ctx, stream, &encode_u32(call.seq_lens))?;
    let query_lens_buffer = upload_bytes(ctx, stream, &encode_u32(call.query_lens))?;
    let selected_buffer = ctx
        .alloc_buffer(allocation_bytes(&[tokens, width], KESTREL_DTYPE_INT32)?)
        .map_err(|error| format!("alloc selected failed: {error}"))?;
    {
        ops.qsa_indexer(
            ctx,
            stream,
            &QsaIndexerArgs {
                q: dense_view(
                    &q_buffer,
                    dtype,
                    &[tokens, geometry.num_heads as u64, geometry.head_dim as u64],
                )?,
                k_raw: dense_view(
                    &k_buffer,
                    dtype,
                    &[tokens, geometry.kv_heads as u64, geometry.head_dim as u64],
                )?,
                k_norm: dense_view(&norm_buffer, dtype, &[geometry.head_dim as u64])?,
                positions: dense_view(&positions_buffer, KESTREL_DTYPE_UINT32, &[tokens])?,
                cos_sin_cache: dense_view(
                    &cache_buffer,
                    KESTREL_DTYPE_F32,
                    &[max_positions, geometry.rotary_dim as u64],
                )?,
                seq_slots: dense_view(&seq_slots_buffer, KESTREL_DTYPE_UINT32, &[num_seqs])?,
                seq_lens: dense_view(&seq_lens_buffer, KESTREL_DTYPE_UINT32, &[num_seqs])?,
                query_lens: dense_view(&query_lens_buffer, KESTREL_DTYPE_UINT32, &[num_seqs])?,
                pooled_keys: dense_view(
                    &state.pooled,
                    dtype,
                    &[
                        geometry.num_slots as u64,
                        geometry.max_groups as u64,
                        geometry.kv_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                tail_keys: dense_view(
                    &state.tail,
                    dtype,
                    &[
                        geometry.num_slots as u64,
                        geometry.compress_ratio as u64,
                        geometry.kv_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                tail_group_start_pos: dense_view(
                    &state.tail_pos,
                    KESTREL_DTYPE_UINT32,
                    &[geometry.num_slots as u64],
                )?,
                selected_out: dense_view(&selected_buffer, KESTREL_DTYPE_INT32, &[tokens, width])?,
                eps: EPS,
                rotary_dim: fixture_dim(geometry.rotary_dim),
                num_heads: fixture_dim(geometry.num_heads),
                kv_heads: fixture_dim(geometry.kv_heads),
                head_dim: fixture_dim(geometry.head_dim),
                compress_ratio: fixture_dim(geometry.compress_ratio),
                budget: fixture_dim(geometry.budget),
                interleaved: false,
            },
        )
        .map_err(|error| format!("qsa_indexer failed: {error}"))?;
    }
    sync(stream)?;
    let selected_bytes = download_buffer(ctx, stream, &selected_buffer)?;
    let selected = decode_i32(&selected_bytes)?;
    let pooled = download_f32(ctx, stream, &state.pooled, dtype)?;
    let tail = download_f32(ctx, stream, &state.tail, dtype)?;
    let tail_pos_bytes = download_buffer(ctx, stream, &state.tail_pos)?;
    let tail_pos = decode_u32(&tail_pos_bytes)?;
    Ok(IndexerResult {
        selected,
        pooled,
        tail,
        tail_pos,
    })
}

fn check_indexer_result(
    result: &IndexerResult,
    expected_selected: &[i32],
    expected_pooled: &[f64],
    expected_tail: &[f64],
    expected_tail_pos: &[u32],
    dtype: u32,
    label: &str,
) -> Result<(), String> {
    if result.selected != expected_selected {
        return Err(format!(
            "{label}: selected mismatch actual={:?} expected={:?}",
            result.selected, expected_selected
        ));
    }
    compare_close(
        &result.pooled,
        expected_pooled,
        dtype,
        &format!("{label} pooled state"),
    )?;
    compare_close(
        &result.tail,
        expected_tail,
        dtype,
        &format!("{label} tail state"),
    )?;
    if result.tail_pos != expected_tail_pos {
        return Err(format!(
            "{label}: tail_pos mismatch actual={:?} expected={:?}",
            result.tail_pos, expected_tail_pos
        ));
    }
    Ok(())
}

fn verify_indexer_state_and_rope(
    ops: &Qwen4QsaOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let geometry = IndexerGeometry {
        num_heads: 2,
        kv_heads: 1,
        head_dim: 2,
        rotary_dim: 2,
        compress_ratio: 2,
        budget: 4,
        max_groups: 4,
        num_slots: 2,
    };
    let norm = [1.25_f32, 0.75];
    let cache = rope_cache(8, 2, 0.3);
    let q = vec![0.0_f32; 8 * 2 * 2];
    let k_raw = representable_values(9, 8 * 2);
    let positions: Vec<u32> = (0..8).collect();
    let state = IndexerStateBuffers::new(ctx, stream, dtype, &geometry)?;
    let mut golden = IndexerState::new(&geometry);

    let first = IndexerCall {
        q: &q[..5 * 4],
        k_raw: &k_raw[..5 * 2],
        k_norm: &norm,
        cache: &cache,
        positions: &positions[..5],
        seq_slots: &[0],
        seq_lens: &[5],
        query_lens: &[5],
    };
    let mut golden_inputs = IndexerInputs {
        q: first.q,
        k_raw: first.k_raw,
        k_norm: first.k_norm,
        positions: first.positions,
        cache: first.cache,
        seq_slots: first.seq_slots,
        seq_lens: first.seq_lens,
        query_lens: first.query_lens,
        eps: f64::from(EPS),
    };
    let expected1 = qsa_indexer_golden(&geometry, &mut golden, &golden_inputs);
    let result1 = run_indexer_call(ops, ctx, stream, dtype, &geometry, &state, &first)?;
    let pooled1: Vec<f64> = golden.pooled.to_vec();
    let tail1: Vec<f64> = golden.tail.to_vec();
    check_indexer_result(
        &result1,
        &expected1,
        &pooled1,
        &tail1,
        &golden.tail_pos,
        dtype,
        "indexer chunk 1",
    )?;

    let second = IndexerCall {
        q: &q[5 * 4..],
        k_raw: &k_raw[5 * 2..],
        k_norm: &norm,
        cache: &cache,
        positions: &positions[5..],
        seq_slots: &[0],
        seq_lens: &[8],
        query_lens: &[3],
    };
    golden_inputs.q = second.q;
    golden_inputs.k_raw = second.k_raw;
    golden_inputs.positions = second.positions;
    golden_inputs.seq_lens = second.seq_lens;
    golden_inputs.query_lens = second.query_lens;
    let expected2 = qsa_indexer_golden(&geometry, &mut golden, &golden_inputs);
    let result2 = run_indexer_call(ops, ctx, stream, dtype, &geometry, &state, &second)?;
    let pooled2 = golden.pooled.clone();
    let tail2 = golden.tail.clone();
    check_indexer_result(
        &result2,
        &expected2,
        &pooled2,
        &tail2,
        &golden.tail_pos,
        dtype,
        "indexer chunk 2",
    )?;

    let one_shot_state = IndexerStateBuffers::new(ctx, stream, dtype, &geometry)?;
    let mut golden_one_shot = IndexerState::new(&geometry);
    let one_shot = IndexerCall {
        q: &q,
        k_raw: &k_raw,
        k_norm: &norm,
        cache: &cache,
        positions: &positions,
        seq_slots: &[0],
        seq_lens: &[8],
        query_lens: &[8],
    };
    let golden_inputs_one_shot = IndexerInputs {
        q: one_shot.q,
        k_raw: one_shot.k_raw,
        k_norm: one_shot.k_norm,
        positions: one_shot.positions,
        cache: one_shot.cache,
        seq_slots: one_shot.seq_slots,
        seq_lens: one_shot.seq_lens,
        query_lens: one_shot.query_lens,
        eps: f64::from(EPS),
    };
    let expected_one_shot =
        qsa_indexer_golden(&geometry, &mut golden_one_shot, &golden_inputs_one_shot);
    let result_one_shot = run_indexer_call(
        ops,
        ctx,
        stream,
        dtype,
        &geometry,
        &one_shot_state,
        &one_shot,
    )?;
    let mut chunked_selected = result1.selected;
    chunked_selected.extend_from_slice(&result2.selected);
    if result_one_shot.selected != chunked_selected {
        return Err(format!(
            "indexer one-shot vs chunked selected mismatch: {:?} vs {:?}",
            result_one_shot.selected, chunked_selected
        ));
    }
    check_indexer_result(
        &result_one_shot,
        &expected_one_shot,
        &golden_one_shot.pooled,
        &golden_one_shot.tail,
        &golden_one_shot.tail_pos,
        dtype,
        "indexer one-shot",
    )
}

fn verify_indexer_scores_and_packing(
    ops: &Qwen4QsaOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let geometry = IndexerGeometry {
        num_heads: 2,
        kv_heads: 1,
        head_dim: 2,
        rotary_dim: 2,
        compress_ratio: 2,
        budget: 2,
        max_groups: 4,
        num_slots: 2,
    };
    let norm = [1.0_f32, 1.5];
    let cache = rope_cache(6, 2, 0.0);
    let tokens = 11usize;
    let q: Vec<f32> = (0..tokens).flat_map(|_| [1.0_f32, 0.0, 1.0, 0.0]).collect();
    let zero = [0.0_f32, 0.0];
    let one = [1.0_f32, 1.0];
    let mut k_raw = Vec::new();
    for pattern in [
        zero,
        zero, // seq0 group0: zeros
        one,
        one, // seq0 group1: ones
        one,
        one, // seq0 group2: ones (ties group1; lower id wins)
        one,
        one, // seq1 group0: ones
        zero,
        zero,            // seq1 group1: zeros
        [0.5_f32, -0.5], // seq1 tail
    ] {
        k_raw.extend_from_slice(&pattern);
    }
    let positions: Vec<u32> = (0..6).chain(0..5).collect();
    let state = IndexerStateBuffers::new(ctx, stream, dtype, &geometry)?;
    let mut golden = IndexerState::new(&geometry);
    let call = IndexerCall {
        q: &q,
        k_raw: &k_raw,
        k_norm: &norm,
        cache: &cache,
        positions: &positions,
        seq_slots: &[0, 1],
        seq_lens: &[6, 5],
        query_lens: &[6, 5],
    };
    let golden_inputs = IndexerInputs {
        q: call.q,
        k_raw: call.k_raw,
        k_norm: call.k_norm,
        positions: call.positions,
        cache: call.cache,
        seq_slots: call.seq_slots,
        seq_lens: call.seq_lens,
        query_lens: call.query_lens,
        eps: f64::from(EPS),
    };
    let expected = qsa_indexer_golden(&geometry, &mut golden, &golden_inputs);
    let result = run_indexer_call(ops, ctx, stream, dtype, &geometry, &state, &call)?;
    check_indexer_result(
        &result,
        &expected,
        &golden.pooled,
        &golden.tail,
        &golden.tail_pos,
        dtype,
        "indexer scores/packed",
    )
}

fn verify_attention(
    ops: &Qwen4QsaOps,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let geometry = AttentionGeometry {
        q_heads: 4,
        kv_heads: 2,
        head_dim: 2,
        block_size: 2,
        num_blocks: 4,
        max_blocks: 2,
        num_seqs: 2,
    };
    let tokens = 4usize;
    let selected_width = 4usize;
    let q = representable_values(11, tokens * geometry.q_heads * geometry.head_dim);
    let cache_len =
        geometry.num_blocks * geometry.block_size * geometry.kv_heads * geometry.head_dim;
    let k_cache = representable_values(13, cache_len);
    let v_cache = representable_values(17, cache_len);
    let block_table = [0_i32, 1, 2, 3];
    let seq_lens = [3_u32, 2];
    let query_lens = [3_u32, 1];
    let selected = [
        0_i32, -1, -1, -1, // seq0 pos0: single valid
        0, 1, 7, -1, // seq0 pos1: valid 0,1; 7 ignored
        -1, -1, -1, -1, // seq0 pos2: empty selection -> zero
        1, 0, -1, -1, // seq1 pos1: valid 1,0
    ];
    let scale = 0.5_f32;
    let expected = qsa_attention_golden(
        &geometry,
        &AttentionInputs {
            q: &q,
            k_cache: &k_cache,
            v_cache: &v_cache,
            block_table: &block_table,
            seq_lens: &seq_lens,
            query_lens: &query_lens,
            selected: &selected,
            selected_width,
            scale: f64::from(scale),
        },
    );
    let q_buffer = upload_f32(ctx, stream, &q, dtype)?;
    let k_buffer = upload_f32(ctx, stream, &k_cache, dtype)?;
    let v_buffer = upload_f32(ctx, stream, &v_cache, dtype)?;
    let block_buffer = upload_bytes(ctx, stream, &encode_i32(&block_table))?;
    let seq_buffer = upload_bytes(ctx, stream, &encode_u32(&seq_lens))?;
    let query_buffer = upload_bytes(ctx, stream, &encode_u32(&query_lens))?;
    let selected_buffer = upload_bytes(ctx, stream, &encode_i32(&selected))?;
    let out_buffer = ctx
        .alloc_buffer(allocation_bytes(
            &[
                tokens as u64,
                geometry.q_heads as u64,
                geometry.head_dim as u64,
            ],
            dtype,
        )?)
        .map_err(|error| format!("alloc qsa attention out failed: {error}"))?;
    {
        ops.qsa_attention(
            ctx,
            stream,
            &QsaAttentionArgs {
                q: dense_view(
                    &q_buffer,
                    dtype,
                    &[
                        tokens as u64,
                        geometry.q_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                k_cache: dense_view(
                    &k_buffer,
                    dtype,
                    &[
                        geometry.num_blocks as u64,
                        geometry.block_size as u64,
                        geometry.kv_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                v_cache: dense_view(
                    &v_buffer,
                    dtype,
                    &[
                        geometry.num_blocks as u64,
                        geometry.block_size as u64,
                        geometry.kv_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                out: dense_view(
                    &out_buffer,
                    dtype,
                    &[
                        tokens as u64,
                        geometry.q_heads as u64,
                        geometry.head_dim as u64,
                    ],
                )?,
                block_table: dense_view(
                    &block_buffer,
                    KESTREL_DTYPE_INT32,
                    &[geometry.num_seqs as u64, geometry.max_blocks as u64],
                )?,
                seq_lens: dense_view(
                    &seq_buffer,
                    KESTREL_DTYPE_UINT32,
                    &[geometry.num_seqs as u64],
                )?,
                query_lens: dense_view(
                    &query_buffer,
                    KESTREL_DTYPE_UINT32,
                    &[geometry.num_seqs as u64],
                )?,
                selected_indices: dense_view(
                    &selected_buffer,
                    KESTREL_DTYPE_INT32,
                    &[tokens as u64, selected_width as u64],
                )?,
                softmax_scale: scale,
                num_q_heads: fixture_dim(geometry.q_heads),
                num_kv_heads: fixture_dim(geometry.kv_heads),
                head_dim: fixture_dim(geometry.head_dim),
                block_size: fixture_dim(geometry.block_size),
            },
        )
        .map_err(|error| format!("qsa_attention failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, "qsa_attention out")
}

pub(crate) fn qsa_ops(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let ops = match Qwen4QsaOps::query(plugin) {
        Ok(ops) => ops,
        Err(error) if is_unsupported_error(&error) => {
            return Ok(skipped_detail(format!(
                "qwen4.qsa.ops extension unavailable: {error}"
            )));
        }
        Err(error) => return Err(format!("query qwen4.qsa.ops failed: {error}")),
    };
    let (context, stream) = open_session(plugin)?;
    let detail = run_for_dtypes(dtypes, |dtype| {
        verify_indexer_state_and_rope(&ops, &context, &stream, dtype)?;
        verify_indexer_scores_and_packing(&ops, &context, &stream, dtype)?;
        verify_attention(&ops, &context, &stream, dtype)
    })?;
    Ok(format!(
        "qsa_indexer state/pooling/rope/chunking + qsa_attention OK; {detail}"
    ))
}
