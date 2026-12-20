// SPDX-License-Identifier: Apache-2.0

//! 1M-context QSA indexer selection check: a genuine 1,048,576-token context
//! (262,144 compressed groups) with two query tokens whose selected positions
//! must exactly match a CPU brute-force golden, including tie-breaking to the
//! lower group id, newly completed tail-group selection, tail slots, and -1
//! padding. This catches shared-memory/wave truncation bugs around the previous
//! ~41,904-token cap while keeping memory bounded (head_dim 64, 1 KV head, F32).

mod common;

use kestrel_backend::{Buffer, Context, Plugin, Stream, TensorView};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};
use kestrel_model_qwen4_ext::{QsaIndexerArgs, Qwen4QsaOps};

const NUM_HEADS: usize = 1;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 64;
const ROTARY_DIM: usize = 2;
const RATIO: usize = 4;
const BUDGET: usize = 8;
const WIDTH: usize = BUDGET + RATIO - 1;
const MAX_GROUPS: usize = 262_144;
const MAX_POSITIONS: usize = 1_048_576;
const TOKENS: usize = 2;
const SEQ_LEN: usize = 1_048_576;
const QUERY_LEN: usize = 2;
const PRIOR_TOTAL: usize = SEQ_LEN - QUERY_LEN;
const EPS: f32 = 1e-5;
const PREV_TAIL: usize = PRIOR_TOTAL % RATIO;
const TAIL_GROUP_START_POS: usize = SEQ_LEN - TOKENS - PREV_TAIL;

fn float_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn decode_i32(bytes: &[u8]) -> Vec<i32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

fn upload(ctx: &Context, stream: &Stream, bytes: &[u8]) -> Buffer {
    let buffer = ctx
        .alloc_buffer(bytes.len() as u64)
        .unwrap_or_else(|error| panic!("alloc {} bytes: {error}", bytes.len()));
    if !bytes.is_empty() {
        ctx.copy_h2d(stream, bytes, &buffer, 0)
            .unwrap_or_else(|error| panic!("copy_h2d {} bytes: {error}", bytes.len()));
    }
    buffer
}

fn dense<'a>(buffer: &'a Buffer, dtype: u32, shape: &[u64]) -> TensorView<'a> {
    TensorView::dense(buffer, dtype, shape).expect("valid dense tensor view")
}

struct GoldenResult {
    selected: Vec<i32>,
    computed_group_row: Vec<f32>,
}

/// Independent brute-force CPU golden for the 1M-context scenario. Scans every
/// complete group for both tokens, recomputes the tail-completed group's pooled
/// key with RMSNorm + RoPE, and applies lower-id tie-breaking.
fn golden_select() -> GoldenResult {
    let mut pooled = vec![0.0f32; MAX_GROUPS * KV_HEADS * HEAD_DIM];
    let mut set_row = |group: usize, value: f32| {
        let start = group * KV_HEADS * HEAD_DIM;
        pooled[start..start + KV_HEADS * HEAD_DIM].fill(value);
    };
    set_row(0, 0.5);
    set_row(1, 0.5);
    set_row(500, 0.5);
    set_row(262_142, 0.75);

    // All raw keys in the tail and query tokens are 4.0, k_norm is 1.0 and the
    // cos/sin cache is identity, so the newly completed group normalizes to
    // 4 / sqrt(16 + eps) ~= 0.9999997 on every dimension.
    let mut work_tail = vec![0.0f64; RATIO * KV_HEADS * HEAD_DIM];
    for member in 0..PREV_TAIL {
        for dim in 0..KV_HEADS * HEAD_DIM {
            work_tail[member * KV_HEADS * HEAD_DIM + dim] = 4.0;
        }
    }
    let mut tail_count = PREV_TAIL;
    let q_value = 1.0f64;
    let k_norm_value = 1.0f64;
    let inv_sqrt_d = 1.0 / (HEAD_DIM as f64).sqrt();

    let mut selected = vec![-1i32; TOKENS * WIDTH];
    let mut computed_group_row = vec![0.0f32; KV_HEADS * HEAD_DIM];
    for token in 0..TOKENS {
        let rank = PRIOR_TOTAL + token;
        for dim in 0..KV_HEADS * HEAD_DIM {
            work_tail[tail_count * KV_HEADS * HEAD_DIM + dim] = 4.0;
        }
        tail_count += 1;
        if tail_count == RATIO {
            let group = (rank + 1) / RATIO - 1;
            let mut mean = [0.0f32; HEAD_DIM];
            let mut sum_squares = 0.0f64;
            for (dim, mean_value) in mean.iter_mut().enumerate() {
                let mut sum = 0.0f64;
                for member in 0..RATIO {
                    let index = (member * KV_HEADS) * HEAD_DIM + dim;
                    sum += work_tail[index];
                }
                let rounded = (sum / RATIO as f64) as f32;
                *mean_value = rounded;
                sum_squares += f64::from(rounded) * f64::from(rounded);
            }
            let inv_scale = 1.0 / ((sum_squares / HEAD_DIM as f64) + f64::from(EPS)).sqrt();
            let mut normed = [0.0f32; HEAD_DIM];
            for dim in 0..HEAD_DIM {
                let value = f64::from(mean[dim]) * inv_scale * k_norm_value;
                normed[dim] = value as f32;
            }
            // Identity RoPE cache: [cos = 1, sin = 0] at group_start_pos.
            let half = ROTARY_DIM / 2;
            let mut row = normed;
            for pair in 0..half {
                let first = pair;
                let second = pair + half;
                let x1 = f64::from(normed[first]);
                let x2 = f64::from(normed[second]);
                let cos = 1.0f64;
                let sin = 0.0f64;
                row[first] = (x1 * cos - x2 * sin) as f32;
                row[second] = (x2 * cos + x1 * sin) as f32;
            }
            let base = group * KV_HEADS * HEAD_DIM;
            pooled[base..base + KV_HEADS * HEAD_DIM].copy_from_slice(&row);
            if group == MAX_GROUPS - 1 {
                computed_group_row.copy_from_slice(&row);
            }
            tail_count = 0;
        }

        let complete = (rank + 1) / RATIO;
        let mut scores = vec![0.0f64; complete];
        for (group, score) in scores.iter_mut().enumerate() {
            let base = group * KV_HEADS * HEAD_DIM;
            let mut rectified = 0.0f64;
            for head in 0..NUM_HEADS {
                let kvh = head / (NUM_HEADS / KV_HEADS);
                let mut dot = 0.0f64;
                for dim in 0..HEAD_DIM {
                    dot += q_value * f64::from(pooled[base + kvh * HEAD_DIM + dim]);
                }
                if dot > 0.0 {
                    rectified += dot;
                }
            }
            *score = rectified * inv_sqrt_d;
        }
        let groups_used = (BUDGET / RATIO).min(complete);
        let mut used = vec![false; complete];
        let mut picks = Vec::with_capacity(groups_used);
        for _ in 0..groups_used {
            let mut best: Option<usize> = None;
            for (group, &score) in scores.iter().enumerate() {
                if used[group] {
                    continue;
                }
                let take = match best {
                    None => true,
                    Some(current) => {
                        score > scores[current] || (score == scores[current] && group < current)
                    }
                };
                if take {
                    best = Some(group);
                }
            }
            let chosen = best.expect("a group must be available");
            used[chosen] = true;
            picks.push(chosen);
        }
        let row = &mut selected[token * WIDTH..(token + 1) * WIDTH];
        let mut position = 0usize;
        for group in picks {
            for member in 0..RATIO {
                if position < BUDGET {
                    row[position] = (group * RATIO + member) as i32;
                }
                position += 1;
            }
        }
        let tail_base = complete * RATIO;
        let current_count = rank + 1;
        for offset in 0..(RATIO - 1) {
            let target = BUDGET + offset;
            let tail_rank = tail_base + offset;
            if target < WIDTH && tail_rank < current_count {
                row[target] = tail_rank as i32;
            }
        }
    }
    GoldenResult {
        selected,
        computed_group_row,
    }
}

#[test]
#[ignore = "requires built plugin cdylib and ~200MB host RAM; run conformance with the NVIDIA plugin"]
fn qsa_1m_context_selection_matches_cpu_golden() {
    let plugin_path = common::resolve_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built plugin cdylib not found at {}",
        plugin_path.display()
    );
    let plugin = Plugin::load(&plugin_path)
        .unwrap_or_else(|error| panic!("load {}: {error}", plugin_path.display()));
    let qsa = Qwen4QsaOps::query(&plugin).expect("qwen4.qsa.ops extension");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");

    // Pre-filled pooled state: groups 0, 1, 500 tie at score 4.0 (lower id
    // wins); group 262142 scores 6.0 (only reachable past the old 41,904 cap).
    let mut pooled_bytes = vec![0u8; MAX_GROUPS * KV_HEADS * HEAD_DIM * 4];
    let mut set_row = |group: usize, value: f32| {
        let start = group * KV_HEADS * HEAD_DIM * 4;
        let encoded = value.to_le_bytes();
        for dim in 0..KV_HEADS * HEAD_DIM {
            pooled_bytes[start + dim * 4..start + dim * 4 + 4].copy_from_slice(&encoded);
        }
    };
    set_row(0, 0.5);
    set_row(1, 0.5);
    set_row(500, 0.5);
    set_row(262_142, 0.75);

    // Identity RoPE cache covering all 1,048,576 positions.
    let mut cache_bytes = vec![0u8; MAX_POSITIONS * ROTARY_DIM * 4];
    let one = 1.0f32.to_le_bytes();
    for chunk in cache_bytes.as_chunks_mut::<{ ROTARY_DIM * 4 }>().0 {
        chunk[..4].copy_from_slice(&one);
        chunk[4..8].fill(0);
    }

    let q_values = vec![1.0f32; TOKENS * NUM_HEADS * HEAD_DIM];
    let k_raw_values = vec![4.0f32; TOKENS * KV_HEADS * HEAD_DIM];
    let k_norm_values = vec![1.0f32; HEAD_DIM];
    let mut tail_values = vec![0.0f32; RATIO * KV_HEADS * HEAD_DIM];
    for member in 0..PREV_TAIL {
        tail_values[member * KV_HEADS * HEAD_DIM..(member + 1) * KV_HEADS * HEAD_DIM].fill(4.0);
    }

    let pooled_buffer = upload(&ctx, &stream, &pooled_bytes);
    drop(pooled_bytes);
    let cache_buffer = upload(&ctx, &stream, &cache_bytes);
    drop(cache_bytes);
    let q_buffer = upload(&ctx, &stream, &float_bytes(&q_values));
    let k_raw_buffer = upload(&ctx, &stream, &float_bytes(&k_raw_values));
    let k_norm_buffer = upload(&ctx, &stream, &float_bytes(&k_norm_values));
    let tail_buffer = upload(&ctx, &stream, &float_bytes(&tail_values));
    let positions = [SEQ_LEN as u32 - 2, SEQ_LEN as u32 - 1];
    let positions_buffer = upload(&ctx, &stream, &u32_bytes(&positions));
    let seq_slots_buffer = upload(&ctx, &stream, &u32_bytes(&[0u32]));
    let seq_lens_buffer = upload(&ctx, &stream, &u32_bytes(&[SEQ_LEN as u32]));
    let query_lens_buffer = upload(&ctx, &stream, &u32_bytes(&[QUERY_LEN as u32]));
    let tail_pos_buffer = upload(&ctx, &stream, &u32_bytes(&[TAIL_GROUP_START_POS as u32]));
    let selected_buffer = ctx
        .alloc_buffer((TOKENS * WIDTH * 4) as u64)
        .expect("alloc selected output");

    qsa.qsa_indexer(
        &ctx,
        &stream,
        &QsaIndexerArgs {
            q: dense(
                &q_buffer,
                KESTREL_DTYPE_F32,
                &[TOKENS as u64, NUM_HEADS as u64, HEAD_DIM as u64],
            ),
            k_raw: dense(
                &k_raw_buffer,
                KESTREL_DTYPE_F32,
                &[TOKENS as u64, KV_HEADS as u64, HEAD_DIM as u64],
            ),
            k_norm: dense(&k_norm_buffer, KESTREL_DTYPE_F32, &[HEAD_DIM as u64]),
            positions: dense(&positions_buffer, KESTREL_DTYPE_UINT32, &[TOKENS as u64]),
            cos_sin_cache: dense(
                &cache_buffer,
                KESTREL_DTYPE_F32,
                &[MAX_POSITIONS as u64, ROTARY_DIM as u64],
            ),
            seq_slots: dense(&seq_slots_buffer, KESTREL_DTYPE_UINT32, &[1]),
            seq_lens: dense(&seq_lens_buffer, KESTREL_DTYPE_UINT32, &[1]),
            query_lens: dense(&query_lens_buffer, KESTREL_DTYPE_UINT32, &[1]),
            pooled_keys: dense(
                &pooled_buffer,
                KESTREL_DTYPE_F32,
                &[1, MAX_GROUPS as u64, KV_HEADS as u64, HEAD_DIM as u64],
            ),
            tail_keys: dense(
                &tail_buffer,
                KESTREL_DTYPE_F32,
                &[1, RATIO as u64, KV_HEADS as u64, HEAD_DIM as u64],
            ),
            tail_group_start_pos: dense(&tail_pos_buffer, KESTREL_DTYPE_UINT32, &[1]),
            selected_out: dense(
                &selected_buffer,
                KESTREL_DTYPE_INT32,
                &[TOKENS as u64, WIDTH as u64],
            ),
            eps: EPS,
            rotary_dim: ROTARY_DIM as u32,
            num_heads: NUM_HEADS as u32,
            kv_heads: KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            compress_ratio: RATIO as u32,
            budget: BUDGET as u32,
            interleaved: false,
        },
    )
    .expect("1M context qsa_indexer");
    stream.sync().expect("sync after qsa_indexer");

    let mut selected_bytes = vec![0u8; TOKENS * WIDTH * 4];
    ctx.copy_d2h(&stream, &selected_buffer, 0, &mut selected_bytes)
        .expect("copy selected output");
    stream.sync().expect("sync selected output");
    let actual = decode_i32(&selected_bytes);

    let expected_manual: Vec<i32> = vec![
        1_048_568, 1_048_569, 1_048_570, 1_048_571, 0, 1, 2, 3, 1_048_572, 1_048_573, 1_048_574,
        1_048_572, 1_048_573, 1_048_574, 1_048_575, 1_048_568, 1_048_569, 1_048_570, 1_048_571, -1,
        -1, -1,
    ];
    assert_eq!(
        actual, expected_manual,
        "1M selection must match explicit tie/tail/padding expectation"
    );
    let golden = golden_select();
    assert_eq!(
        actual, golden.selected,
        "1M selection must match CPU brute-force golden"
    );

    // The tail-completed group 262,143 must hold the RMSNorm'd pooled key.
    let row_offset = ((MAX_GROUPS - 1) * KV_HEADS * HEAD_DIM * 4) as u64;
    let mut row_bytes = vec![0u8; KV_HEADS * HEAD_DIM * 4];
    ctx.copy_d2h(&stream, &pooled_buffer, row_offset, &mut row_bytes)
        .expect("copy pooled row 262143");
    stream.sync().expect("sync pooled row");
    let actual_row = decode_f32(&row_bytes);
    for (dim, (&got, &want)) in actual_row
        .iter()
        .zip(golden.computed_group_row.iter())
        .enumerate()
    {
        assert!(
            (f64::from(got) - f64::from(want)).abs() <= 1e-5,
            "pooled group 262143 dim {dim}: got {got}, want {want}"
        );
    }
}
