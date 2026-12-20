// SPDX-License-Identifier: Apache-2.0

//! CPU golden reference for the QSA indexer and sparse paged attention.

pub(crate) struct IndexerGeometry {
    pub(crate) num_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) rotary_dim: usize,
    pub(crate) compress_ratio: usize,
    pub(crate) budget: usize,
    pub(crate) max_groups: usize,
    pub(crate) num_slots: usize,
}

impl IndexerGeometry {
    pub(crate) fn selected_width(&self) -> usize {
        self.budget + self.compress_ratio - 1
    }
}

pub(crate) struct IndexerState {
    pub(crate) pooled: Vec<f64>,
    pub(crate) tail: Vec<f64>,
    pub(crate) tail_pos: Vec<u32>,
}

impl IndexerState {
    pub(crate) fn new(geometry: &IndexerGeometry) -> Self {
        let pooled_len =
            geometry.num_slots * geometry.max_groups * geometry.kv_heads * geometry.head_dim;
        let tail_len =
            geometry.num_slots * geometry.compress_ratio * geometry.kv_heads * geometry.head_dim;
        Self {
            pooled: vec![0.0; pooled_len],
            tail: vec![0.0; tail_len],
            tail_pos: vec![0; geometry.num_slots],
        }
    }
}

pub(crate) struct IndexerInputs<'a> {
    pub(crate) q: &'a [f32],
    pub(crate) k_raw: &'a [f32],
    pub(crate) k_norm: &'a [f32],
    pub(crate) positions: &'a [u32],
    pub(crate) cache: &'a [f32],
    pub(crate) seq_slots: &'a [u32],
    pub(crate) seq_lens: &'a [u32],
    pub(crate) query_lens: &'a [u32],
    pub(crate) eps: f64,
}

fn pooled_key_golden(
    geometry: &IndexerGeometry,
    raw: &[f64],
    k_norm: &[f32],
    eps: f64,
    first_pos: usize,
    cache: &[f32],
) -> Vec<f64> {
    let d = geometry.head_dim;
    let r = geometry.compress_ratio;
    let half = geometry.rotary_dim / 2;
    let mut out = vec![0.0; geometry.kv_heads * d];
    for kvh in 0..geometry.kv_heads {
        let mut mean = vec![0.0; d];
        let mut sum_squares = 0.0;
        for dim in 0..d {
            let mut sum = 0.0;
            for member in 0..r {
                sum += raw[(member * geometry.kv_heads + kvh) * d + dim];
            }
            mean[dim] = sum / r as f64;
            sum_squares += mean[dim] * mean[dim];
        }
        let inv_scale = 1.0 / (sum_squares / d as f64 + eps).sqrt();
        let mut normed = vec![0.0; d];
        for dim in 0..d {
            normed[dim] = mean[dim] * inv_scale * f64::from(k_norm[dim]);
        }
        let base = kvh * d;
        out[base..base + d].copy_from_slice(&normed[..d]);
        let cache_row = first_pos * geometry.rotary_dim;
        for pair in 0..half {
            let (first, second) = (pair, pair + half);
            let cos = f64::from(cache[cache_row + pair]);
            let sin = f64::from(cache[cache_row + half + pair]);
            let x1 = normed[first];
            let x2 = normed[second];
            out[base + first] = x1 * cos - x2 * sin;
            out[base + second] = x2 * cos + x1 * sin;
        }
    }
    out
}

pub(crate) fn qsa_indexer_golden(
    geometry: &IndexerGeometry,
    state: &mut IndexerState,
    inputs: &IndexerInputs<'_>,
) -> Vec<i32> {
    let tokens = inputs.q.len() / (geometry.num_heads * geometry.head_dim);
    let width = geometry.selected_width();
    let mut selected = vec![-1_i32; tokens * width];
    let d = geometry.head_dim;
    let nkv = geometry.kv_heads;
    let nh = geometry.num_heads;
    let r = geometry.compress_ratio;
    let group_size = nh / nkv;
    let group_budget = geometry.budget / r;
    let mut token_start = 0usize;
    for seq in 0..inputs.seq_lens.len() {
        let slot = inputs.seq_slots[seq] as usize;
        let seq_len = inputs.seq_lens[seq] as usize;
        let query_len = inputs.query_lens[seq] as usize;
        let prior_total = seq_len - query_len;
        let prev_tail = prior_total % r;
        let mut work_tail = vec![0.0; r * nkv * d];
        for member in 0..prev_tail {
            for kvh in 0..nkv {
                let src = ((slot * r + member) * nkv + kvh) * d;
                let dst = (member * nkv + kvh) * d;
                work_tail[dst..dst + d].copy_from_slice(&state.tail[src..src + d]);
            }
        }
        let mut tail_count = prev_tail;
        let mut group_start_pos = if prev_tail > 0 {
            state.tail_pos[slot] as usize
        } else {
            0
        };
        for offset in 0..query_len {
            let token = token_start + offset;
            let rank = prior_total + offset;
            if tail_count == 0 {
                group_start_pos = inputs.positions[token] as usize;
            }
            let k_width = nkv * d;
            for kvh in 0..nkv {
                for dim in 0..d {
                    work_tail[(tail_count * nkv + kvh) * d + dim] =
                        f64::from(inputs.k_raw[token * k_width + kvh * d + dim]);
                }
            }
            tail_count += 1;
            if tail_count == r {
                let group = (rank + 1) / r - 1;
                let pooled = pooled_key_golden(
                    geometry,
                    &work_tail,
                    inputs.k_norm,
                    inputs.eps,
                    group_start_pos,
                    inputs.cache,
                );
                let base = ((slot * geometry.max_groups + group) * nkv) * d;
                state.pooled[base..base + nkv * d].copy_from_slice(&pooled);
                tail_count = 0;
            }
            let complete_groups = (rank + 1) / r;
            let q_width = nh * d;
            let q_token_base = token * q_width;
            let mut scores = vec![0.0; complete_groups];
            let inv_sqrt_d = 1.0 / (d as f64).sqrt();
            for (group, score_slot) in scores.iter_mut().enumerate() {
                let pooled_base = ((slot * geometry.max_groups + group) * nkv) * d;
                let mut sum = 0.0;
                for head in 0..nh {
                    let kvh = head / group_size;
                    let q_head = q_token_base + head * d;
                    let k_head = pooled_base + kvh * d;
                    let mut dot = 0.0;
                    for dim in 0..d {
                        dot += f64::from(inputs.q[q_head + dim]) * state.pooled[k_head + dim];
                    }
                    if dot > 0.0 {
                        sum += dot;
                    }
                }
                *score_slot = sum * inv_sqrt_d;
            }
            let mut order: Vec<usize> = (0..complete_groups).collect();
            order.sort_by(|&left, &right| {
                scores[right]
                    .total_cmp(&scores[left])
                    .then_with(|| left.cmp(&right))
            });
            order.truncate(group_budget.min(complete_groups));
            let row = token * width;
            let row_slice = &mut selected[row..row + width];
            let mut position = 0usize;
            for group in order {
                for member in 0..r {
                    if position < geometry.budget {
                        row_slice[position] = (group * r + member) as i32;
                    }
                    position += 1;
                }
            }
            let tail_base = complete_groups * r;
            let current_count = rank + 1;
            for offset in 0..(r - 1) {
                let target = geometry.budget + offset;
                let tail_rank = tail_base + offset;
                if target < width && tail_rank < current_count {
                    row_slice[target] = tail_rank as i32;
                }
            }
        }
        if query_len > 0 {
            for member in 0..r {
                for kvh in 0..nkv {
                    let dst = ((slot * r + member) * nkv + kvh) * d;
                    if member < tail_count {
                        let src = (member * nkv + kvh) * d;
                        state.tail[dst..dst + d].copy_from_slice(&work_tail[src..src + d]);
                    } else {
                        state.tail[dst..dst + d].fill(0.0);
                    }
                }
            }
            state.tail_pos[slot] = if tail_count > 0 {
                crate::harness::fixture_dim(group_start_pos)
            } else {
                0
            };
        }
        token_start += query_len;
    }
    selected
}

pub(crate) struct AttentionGeometry {
    pub(crate) q_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) block_size: usize,
    pub(crate) num_blocks: usize,
    pub(crate) max_blocks: usize,
    pub(crate) num_seqs: usize,
}

pub(crate) struct AttentionInputs<'a> {
    pub(crate) q: &'a [f32],
    pub(crate) k_cache: &'a [f32],
    pub(crate) v_cache: &'a [f32],
    pub(crate) block_table: &'a [i32],
    pub(crate) seq_lens: &'a [u32],
    pub(crate) query_lens: &'a [u32],
    pub(crate) selected: &'a [i32],
    pub(crate) selected_width: usize,
    pub(crate) scale: f64,
}

pub(crate) fn qsa_attention_golden(
    geometry: &AttentionGeometry,
    inputs: &AttentionInputs<'_>,
) -> Vec<f64> {
    let tokens: usize = inputs.query_lens.iter().map(|&len| len as usize).sum();
    let d = geometry.head_dim;
    let mut out = vec![0.0; tokens * geometry.q_heads * d];
    let group = geometry.q_heads / geometry.kv_heads;
    let mut token = 0usize;
    for seq in 0..geometry.num_seqs {
        let seq_len = inputs.seq_lens[seq] as usize;
        let query_len = inputs.query_lens[seq] as usize;
        let seq_row = seq * geometry.max_blocks;
        for _ in 0..query_len {
            let row = token * inputs.selected_width;
            let entries = &inputs.selected[row..row + inputs.selected_width];
            let mut positions = Vec::new();
            for &entry in entries {
                if entry >= 0 && (entry as usize) < seq_len {
                    positions.push(entry as usize);
                }
            }
            if positions.is_empty() {
                token += 1;
                continue;
            }
            for head in 0..geometry.q_heads {
                let kvh = head / group;
                let q_base = (token * geometry.q_heads + head) * d;
                let mut scores = Vec::new();
                for &position in &positions {
                    let block = position / geometry.block_size;
                    let offset = position % geometry.block_size;
                    let block_id = inputs.block_table[seq_row + block] as usize;
                    let base =
                        ((block_id * geometry.block_size + offset) * geometry.kv_heads + kvh) * d;
                    let mut dot = 0.0;
                    for dim in 0..d {
                        dot += f64::from(inputs.q[q_base + dim])
                            * f64::from(inputs.k_cache[base + dim]);
                    }
                    scores.push(dot * inputs.scale);
                }
                let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut weights = vec![0.0; scores.len()];
                let mut sum = 0.0;
                if max_score == f64::INFINITY {
                    for (index, &score) in scores.iter().enumerate() {
                        if score == f64::INFINITY {
                            weights[index] = 1.0;
                            sum += 1.0;
                        }
                    }
                } else if max_score == f64::NEG_INFINITY {
                    weights.fill(1.0);
                    sum = scores.len() as f64;
                } else {
                    for (index, &score) in scores.iter().enumerate() {
                        let weight = (score - max_score).exp();
                        weights[index] = weight;
                        sum += weight;
                    }
                    if !(sum > 0.0 && sum.is_finite()) {
                        weights.fill(1.0);
                        sum = scores.len() as f64;
                    }
                }
                let mut accum = vec![0.0; d];
                for (index, &position) in positions.iter().enumerate() {
                    let weight = weights[index] / sum;
                    if weight == 0.0 {
                        continue;
                    }
                    let block = position / geometry.block_size;
                    let offset = position % geometry.block_size;
                    let block_id = inputs.block_table[seq_row + block] as usize;
                    let base =
                        ((block_id * geometry.block_size + offset) * geometry.kv_heads + kvh) * d;
                    for (dim, accum_value) in accum.iter_mut().enumerate() {
                        *accum_value += weight * f64::from(inputs.v_cache[base + dim]);
                    }
                }
                out[q_base..q_base + d].copy_from_slice(&accum[..d]);
            }
            token += 1;
        }
    }
    out
}
