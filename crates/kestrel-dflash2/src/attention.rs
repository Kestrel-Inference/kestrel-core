// SPDX-License-Identifier: Apache-2.0

use crate::config::DraftConfig;
use crate::ops::{apply_rope, dot, linear, rmsnorm};
use crate::weights::AttentionWeights;

#[derive(Debug, Clone, PartialEq)]
pub struct AttentionTrace {
    pub q_after_rope: Vec<f32>,
    pub k_context_after_rope: Vec<f32>,
    pub v_context: Vec<f32>,
    pub k_block_after_rope: Vec<f32>,
    pub v_block: Vec<f32>,
    pub weights: Vec<f32>,
}

pub(crate) struct AttentionArgs<'a> {
    pub x: &'a [f32],
    pub rows: usize,
    pub block_positions: &'a [i64],
    pub context_active: &'a [usize],
    pub context_active_rows: &'a [f32],
    pub context_positions: &'a [i64],
    pub capture_trace: bool,
}

struct TokenVectors<'a> {
    context_active: &'a [f32],
    block: &'a [f32],
    num_kv_heads: usize,
    head_dim: usize,
}

struct VisibleSet<'a> {
    active_context: &'a [(usize, usize)],
    blocks: &'a [usize],
    zero_context_count: usize,
}

struct ExpWeights<'a> {
    active: &'a [f32],
    blocks: &'a [f32],
    inverse_sum: f32,
}

pub(crate) fn gqa_attention(
    config: &DraftConfig,
    weights: &AttentionWeights,
    args: AttentionArgs<'_>,
) -> (Vec<f32>, Option<AttentionTrace>) {
    let hidden = config.hidden_size;
    let head_dim = config.head_dim;
    let num_heads = config.num_attention_heads;
    let num_kv_heads = config.num_key_value_heads;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let rows = args.rows;
    let context_len = args.context_positions.len();

    let q_raw = linear(args.x, rows, hidden, &weights.q_proj, q_dim);
    let mut q = rmsnorm(
        &q_raw,
        rows * num_heads,
        head_dim,
        &weights.q_norm,
        config.rms_norm_eps,
    );
    apply_rope(
        &mut q,
        rows,
        num_heads,
        head_dim,
        config.rope_theta,
        args.block_positions,
    );

    let k_block_raw = linear(args.x, rows, hidden, &weights.k_proj, kv_dim);
    let mut k_block = rmsnorm(
        &k_block_raw,
        rows * num_kv_heads,
        head_dim,
        &weights.k_norm,
        config.rms_norm_eps,
    );
    apply_rope(
        &mut k_block,
        rows,
        num_kv_heads,
        head_dim,
        config.rope_theta,
        args.block_positions,
    );
    let v_block = linear(args.x, rows, hidden, &weights.v_proj, kv_dim);

    let (k_context_active, v_context_active) = project_context_keys(
        args.context_active_rows,
        args.context_active,
        args.context_positions,
        config,
        weights,
    );

    let mut k_context_full = Vec::new();
    let mut v_context_full = Vec::new();
    if args.capture_trace {
        k_context_full = vec![0.0; context_len * kv_dim];
        v_context_full = vec![0.0; context_len * kv_dim];
        for (slot, &context_row) in args.context_active.iter().enumerate() {
            let source = &k_context_active[slot * kv_dim..(slot + 1) * kv_dim];
            k_context_full[context_row * kv_dim..(context_row + 1) * kv_dim]
                .copy_from_slice(source);
            let source = &v_context_active[slot * kv_dim..(slot + 1) * kv_dim];
            v_context_full[context_row * kv_dim..(context_row + 1) * kv_dim]
                .copy_from_slice(source);
        }
    }

    let keys = TokenVectors {
        context_active: &k_context_active,
        block: &k_block,
        num_kv_heads,
        head_dim,
    };
    let values = TokenVectors {
        context_active: &v_context_active,
        block: &v_block,
        num_kv_heads,
        head_dim,
    };
    let (attention_concat, probability_trace) = attend_block(config, &args, &q, keys, values);
    let output = linear(&attention_concat, rows, q_dim, &weights.o_proj, hidden);
    let trace = if args.capture_trace {
        Some(AttentionTrace {
            q_after_rope: q,
            k_context_after_rope: k_context_full,
            v_context: v_context_full,
            k_block_after_rope: k_block,
            v_block,
            weights: probability_trace.unwrap_or_default(),
        })
    } else {
        None
    };
    (output, trace)
}

fn attend_block(
    config: &DraftConfig,
    args: &AttentionArgs<'_>,
    q: &[f32],
    keys: TokenVectors<'_>,
    values: TokenVectors<'_>,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let head_dim = config.head_dim;
    let num_heads = config.num_attention_heads;
    let num_kv_heads = config.num_key_value_heads;
    let repeats = num_heads / num_kv_heads;
    let q_dim = config.q_dim();
    let rows = args.rows;
    let context_len = args.context_positions.len();
    let mut active_slot = vec![None; context_len];
    for (slot, &context_row) in args.context_active.iter().enumerate() {
        active_slot[context_row] = Some(slot);
    }

    let scale = (head_dim as f64).powf(-0.5) as f32;
    let mut attention_concat = vec![0.0f32; rows * q_dim];
    let mut probability_trace = if args.capture_trace {
        Some(vec![0.0f32; rows * num_heads * (context_len + rows)])
    } else {
        None
    };

    for query_row in 0..rows {
        let query_position = args.block_positions[query_row];
        let visible_blocks = visible_block_rows(query_row, args.block_positions, config);
        let (visible_active, visible_zero_rows, zero_context_count) = visible_context_rows(
            query_position,
            args.context_positions,
            &active_slot,
            config.sliding_window,
            args.capture_trace,
        );
        let visible = VisibleSet {
            active_context: &visible_active,
            blocks: &visible_blocks,
            zero_context_count,
        };

        for head in 0..num_heads {
            let kv_head = head / repeats;
            let q_offset = (query_row * num_heads + head) * head_dim;
            let query = &q[q_offset..q_offset + head_dim];
            let (mut scores_active, mut scores_block, max_score) =
                score_visible_keys(query, kv_head, scale, &visible, &keys);
            let mut sum_exp = 0.0f32;
            if zero_context_count > 0 {
                sum_exp += zero_context_count as f32 * (0.0f32 - max_score).exp();
            }
            for score in &mut scores_active {
                *score = (*score - max_score).exp();
                sum_exp += *score;
            }
            for score in &mut scores_block {
                *score = (*score - max_score).exp();
                sum_exp += *score;
            }
            let inverse_sum = 1.0 / sum_exp;
            let mut numerator = vec![0.0f32; head_dim];
            accumulate_values(
                &mut numerator,
                &visible,
                &ExpWeights {
                    active: &scores_active,
                    blocks: &scores_block,
                    inverse_sum,
                },
                &values,
                kv_head,
            );
            attention_concat[q_offset..q_offset + head_dim].copy_from_slice(&numerator);

            if let Some(trace) = probability_trace.as_mut() {
                let base = (query_row * num_heads + head) * (context_len + rows);
                for (index, &(_, context_row)) in visible_active.iter().enumerate() {
                    trace[base + context_row] = scores_active[index] * inverse_sum;
                }
                if zero_context_count > 0 {
                    let zero_probability = (0.0f32 - max_score).exp() * inverse_sum;
                    for &context_row in &visible_zero_rows {
                        trace[base + context_row] = zero_probability;
                    }
                }
                for (index, &block_row) in visible_blocks.iter().enumerate() {
                    trace[base + context_len + block_row] = scores_block[index] * inverse_sum;
                }
            }
        }
    }

    (attention_concat, probability_trace)
}

fn project_context_keys(
    active_rows: &[f32],
    active_row_indices: &[usize],
    context_positions: &[i64],
    config: &DraftConfig,
    weights: &AttentionWeights,
) -> (Vec<f32>, Vec<f32>) {
    let active_count = active_row_indices.len();
    if active_count == 0 {
        return (Vec::new(), Vec::new());
    }
    let hidden = config.hidden_size;
    let head_dim = config.head_dim;
    let num_kv_heads = config.num_key_value_heads;
    let kv_dim = config.kv_dim();
    let k_raw = linear(active_rows, active_count, hidden, &weights.k_proj, kv_dim);
    let mut k_active = rmsnorm(
        &k_raw,
        active_count * num_kv_heads,
        head_dim,
        &weights.k_norm,
        config.rms_norm_eps,
    );
    let active_positions: Vec<i64> = active_row_indices
        .iter()
        .map(|&context_row| context_positions[context_row])
        .collect();
    apply_rope(
        &mut k_active,
        active_count,
        num_kv_heads,
        head_dim,
        config.rope_theta,
        &active_positions,
    );
    let v_active = linear(active_rows, active_count, hidden, &weights.v_proj, kv_dim);
    (k_active, v_active)
}

fn is_visible(query_position: i64, key_position: i64, sliding_window: usize) -> bool {
    let difference = (query_position as i128) - (key_position as i128);
    difference >= 0 && difference < sliding_window as i128
}

fn visible_block_rows(
    query_row: usize,
    block_positions: &[i64],
    config: &DraftConfig,
) -> Vec<usize> {
    let query_position = block_positions[query_row];
    block_positions
        .iter()
        .enumerate()
        .filter_map(|(row, &position)| {
            (is_visible(query_position, position, config.sliding_window)
                || (!config.is_causal && position > query_position))
                .then_some(row)
        })
        .collect()
}

fn visible_context_rows(
    query_position: i64,
    context_positions: &[i64],
    active_slot: &[Option<usize>],
    sliding_window: usize,
    capture_trace: bool,
) -> (Vec<(usize, usize)>, Vec<usize>, usize) {
    let mut visible_active = Vec::new();
    let mut visible_zero_rows = Vec::new();
    let mut zero_count = 0usize;
    for (context_row, &position) in context_positions.iter().enumerate() {
        if !is_visible(query_position, position, sliding_window) {
            continue;
        }
        match active_slot[context_row] {
            Some(slot) => visible_active.push((slot, context_row)),
            None => {
                zero_count += 1;
                if capture_trace {
                    visible_zero_rows.push(context_row);
                }
            }
        }
    }
    (visible_active, visible_zero_rows, zero_count)
}

fn score_visible_keys(
    query: &[f32],
    kv_head: usize,
    scale: f32,
    visible: &VisibleSet<'_>,
    keys: &TokenVectors<'_>,
) -> (Vec<f32>, Vec<f32>, f32) {
    let mut scores_active = vec![0.0f32; visible.active_context.len()];
    let mut scores_block = vec![0.0f32; visible.blocks.len()];
    let mut max_score = f32::NEG_INFINITY;
    for (index, &(slot, _)) in visible.active_context.iter().enumerate() {
        let offset = (slot * keys.num_kv_heads + kv_head) * keys.head_dim;
        let score = dot(query, &keys.context_active[offset..offset + keys.head_dim]) * scale;
        scores_active[index] = score;
        if score > max_score {
            max_score = score;
        }
    }
    for (index, &block_row) in visible.blocks.iter().enumerate() {
        let offset = (block_row * keys.num_kv_heads + kv_head) * keys.head_dim;
        let score = dot(query, &keys.block[offset..offset + keys.head_dim]) * scale;
        scores_block[index] = score;
        if score > max_score {
            max_score = score;
        }
    }
    if visible.zero_context_count > 0 && 0.0 > max_score {
        max_score = 0.0;
    }
    (scores_active, scores_block, max_score)
}

fn accumulate_values(
    numerator: &mut [f32],
    visible: &VisibleSet<'_>,
    weights: &ExpWeights<'_>,
    values: &TokenVectors<'_>,
    kv_head: usize,
) {
    for (index, &(slot, _)) in visible.active_context.iter().enumerate() {
        let weight = weights.active[index] * weights.inverse_sum;
        let offset = (slot * values.num_kv_heads + kv_head) * values.head_dim;
        let value = &values.context_active[offset..offset + values.head_dim];
        for dimension in 0..values.head_dim {
            numerator[dimension] += weight * value[dimension];
        }
    }
    for (index, &block_row) in visible.blocks.iter().enumerate() {
        let weight = weights.blocks[index] * weights.inverse_sum;
        let offset = (block_row * values.num_kv_heads + kv_head) * values.head_dim;
        let value = &values.block[offset..offset + values.head_dim];
        for dimension in 0..values.head_dim {
            numerator[dimension] += weight * value[dimension];
        }
    }
}
