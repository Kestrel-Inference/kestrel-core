// SPDX-License-Identifier: Apache-2.0

//! CPU golden references for the Kestrel Runtime v1 DFlash2 and top-k operations.

pub(crate) struct Dflash2ConvGeometry {
    pub(crate) tokens: usize,
    pub(crate) hidden: usize,
    pub(crate) group_size: usize,
    pub(crate) kernel: usize,
    pub(crate) block_size: usize,
    pub(crate) side: usize,
}

pub(crate) fn dflash2_conv_golden(
    geometry: &Dflash2ConvGeometry,
    input: &[f32],
    delta: &[f32],
    base: &[f32],
) -> Vec<f64> {
    let hidden = geometry.hidden;
    let groups = hidden / geometry.group_size;
    let delta_width = 2 * geometry.kernel * groups;
    let mut out = vec![0.0_f64; geometry.tokens * hidden];
    for block_start in (0..geometry.tokens).step_by(geometry.block_size) {
        for row_in_block in 0..geometry.block_size {
            let token = block_start + row_in_block;
            for channel in 0..hidden {
                let group = channel / geometry.group_size;
                let mut sum = 0.0_f64;
                for tap in 0..geometry.kernel {
                    if row_in_block < tap {
                        continue;
                    }
                    let base_coeff =
                        f64::from(base[(geometry.side * geometry.kernel + tap) * hidden + channel]);
                    let delta_coeff = f64::from(
                        delta[token * delta_width
                            + (geometry.side * geometry.kernel + tap) * groups
                            + group],
                    );
                    sum += (base_coeff + delta_coeff)
                        * f64::from(input[(token - tap) * hidden + channel]);
                }
                out[token * hidden + channel] = sum;
            }
        }
    }
    out
}

pub(crate) struct Dflash2AttentionGeometry {
    pub(crate) q_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) ring_size: usize,
    pub(crate) block_size: usize,
    pub(crate) window_left: u64,
}

pub(crate) struct Dflash2AttentionInputs<'a> {
    pub(crate) q: &'a [f32],
    pub(crate) k_cache: &'a [f32],
    pub(crate) v_cache: &'a [f32],
    pub(crate) positions: &'a [u32],
    pub(crate) softmax_scale: f64,
}

pub(crate) fn dflash2_attention_golden(
    geometry: &Dflash2AttentionGeometry,
    inputs: &Dflash2AttentionInputs<'_>,
) -> Vec<f64> {
    let tokens = geometry.block_size;
    let d = geometry.head_dim;
    let group = geometry.q_heads / geometry.kv_heads;
    let mut out = vec![0.0_f64; tokens * geometry.q_heads * d];
    for row in 0..tokens {
        let position = u64::from(inputs.positions[row]);
        let start = position.saturating_sub(geometry.window_left);
        for head in 0..geometry.q_heads {
            let kvh = head / group;
            let q_base = (row * geometry.q_heads + head) * d;
            let mut max_score = 0.0_f64;
            let mut have_score = false;
            let mut sum = 0.0_f64;
            let mut accum = vec![0.0_f64; d];
            for k in start..=position {
                let slot = crate::harness::fixture_len(k % geometry.ring_size as u64);
                let kv_base = (slot * geometry.kv_heads + kvh) * d;
                let mut dot = 0.0_f64;
                for dim in 0..d {
                    dot += f64::from(inputs.q[q_base + dim])
                        * f64::from(inputs.k_cache[kv_base + dim]);
                }
                let score = dot * inputs.softmax_scale;
                if !have_score {
                    max_score = score;
                    sum = 1.0;
                    for (dim, value) in accum.iter_mut().enumerate() {
                        *value = f64::from(inputs.v_cache[kv_base + dim]);
                    }
                    have_score = true;
                } else if score > max_score {
                    let scale_old = (max_score - score).exp();
                    sum = sum * scale_old + 1.0;
                    for (dim, value) in accum.iter_mut().enumerate() {
                        *value = *value * scale_old + f64::from(inputs.v_cache[kv_base + dim]);
                    }
                    max_score = score;
                } else {
                    let weight = (score - max_score).exp();
                    sum += weight;
                    for (dim, value) in accum.iter_mut().enumerate() {
                        *value += weight * f64::from(inputs.v_cache[kv_base + dim]);
                    }
                }
            }
            if have_score && sum > 0.0 && sum.is_finite() {
                let inv_sum = 1.0 / sum;
                for (dim, &value) in accum.iter().enumerate() {
                    out[q_base + dim] = value * inv_sum;
                }
            }
        }
    }
    out
}

fn normalize_logit(value: f32) -> f32 {
    if value.is_nan() {
        f32::NEG_INFINITY
    } else {
        value
    }
}

pub(crate) fn topk_golden(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    k: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f64>) {
    let mut indices = Vec::with_capacity(rows * k);
    let mut values = Vec::with_capacity(rows * k);
    let mut values_f64 = Vec::with_capacity(rows * k);
    for row in 0..rows {
        let row_logits = &logits[row * vocab..(row + 1) * vocab];
        let mut items: Vec<(f32, u32)> = row_logits
            .iter()
            .enumerate()
            .map(|(index, &value)| (normalize_logit(value), crate::harness::fixture_dim(index)))
            .collect();
        items.sort_unstable_by(|left, right| {
            right
                .0
                .partial_cmp(&left.0)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| left.1.cmp(&right.1))
        });
        for &(value, index) in items.iter().take(k) {
            indices.push(index);
            values.push(value);
            values_f64.push(f64::from(value));
        }
    }
    (indices, values, values_f64)
}

pub(crate) struct Dflash2SelectorInputs<'a> {
    pub(crate) hidden_proj: &'a [f32],
    pub(crate) candidate_ids: &'a [u32],
    pub(crate) unary_logits: &'a [f32],
    pub(crate) predecessor_codebook: &'a [f32],
    pub(crate) successor_codebook: &'a [f32],
    pub(crate) uniforms: Option<&'a [f32]>,
    pub(crate) anchor_id: usize,
    pub(crate) temperature: f32,
    pub(crate) rows: usize,
    pub(crate) topk: usize,
    pub(crate) rank: usize,
}

pub(crate) fn dflash2_selector_golden(inputs: &Dflash2SelectorInputs<'_>) -> (Vec<u32>, Vec<f32>) {
    let rows = inputs.rows;
    let topk = inputs.topk;
    let rank = inputs.rank;
    let mut proposals = vec![0_u32; rows];
    let mut q_rows = vec![0.0_f32; rows * topk];
    let mut previous = 0usize;
    for row in 0..rows {
        let predecessor_id = if row == 0 {
            inputs.anchor_id
        } else {
            inputs.candidate_ids[(row - 1) * topk + previous] as usize
        };
        let hidden_row = &inputs.hidden_proj[row * rank..(row + 1) * rank];
        let pred_row =
            &inputs.predecessor_codebook[predecessor_id * rank..(predecessor_id + 1) * rank];
        let unary_row = &inputs.unary_logits[row * topk..(row + 1) * topk];
        let candidate_row = &inputs.candidate_ids[row * topk..(row + 1) * topk];
        let mut scores = vec![0.0_f32; topk];
        for c in 0..topk {
            let candidate_id = candidate_row[c] as usize;
            let succ_row =
                &inputs.successor_codebook[candidate_id * rank..(candidate_id + 1) * rank];
            let mut transition = 0.0_f32;
            for r in 0..rank {
                transition += (pred_row[r] * hidden_row[r]) * succ_row[r];
            }
            scores[c] = unary_row[c] + transition;
        }
        let chosen = if inputs.temperature <= 0.0 {
            let mut best = 0usize;
            for c in 1..topk {
                if scores[c] > scores[best] {
                    best = c;
                }
            }
            q_rows[row * topk + best] = 1.0;
            best
        } else {
            let temperature = inputs.temperature;
            let mut max_scaled = scores[0] / temperature;
            for &score in &scores {
                let scaled = score / temperature;
                if scaled > max_scaled {
                    max_scaled = scaled;
                }
            }
            let mut sum = 0.0_f32;
            for c in 0..topk {
                let weight = (scores[c] / temperature - max_scaled).exp();
                q_rows[row * topk + c] = weight;
                sum += weight;
            }
            if sum > 0.0 && sum.is_finite() {
                let inv_sum = 1.0 / sum;
                for c in 0..topk {
                    q_rows[row * topk + c] *= inv_sum;
                }
            } else {
                q_rows[row * topk..(row + 1) * topk].fill(1.0 / topk as f32);
            }
            let uniform = inputs.uniforms.map(|values| values[row]).unwrap_or(0.0);
            let mut cumulative = 0.0_f32;
            let mut selected = topk - 1;
            for c in 0..topk {
                cumulative += q_rows[row * topk + c];
                if uniform < cumulative {
                    selected = c;
                    break;
                }
            }
            selected
        };
        proposals[row] = candidate_row[chosen];
        previous = chosen;
    }
    (proposals, q_rows)
}
