// SPDX-License-Identifier: Apache-2.0

//! CPU golden references for the vision extension v1 operations.

use kestrel_vision_ext::{
    KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST, KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER,
    KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE,
};

pub(crate) struct AttentionHeads {
    pub(crate) num_q_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
}

pub(crate) struct RotaryTables<'a> {
    pub(crate) cos: &'a [f32],
    pub(crate) sin: &'a [f32],
}

pub(crate) struct AttentionInputs<'a> {
    pub(crate) q: &'a [f32],
    pub(crate) k: &'a [f32],
    pub(crate) v: &'a [f32],
}

const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

pub(crate) fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

pub(crate) fn normalize_patchify_golden(
    bytes: &[u8],
    [num_patches, patch_size, temporal]: [usize; 3],
    mean: [f32; 3],
    std: [f32; 3],
    flags: u32,
) -> Vec<f64> {
    let pp = patch_size * patch_size;
    let pixels = temporal * pp;
    let patch_dim = pixels * 3;
    let channel_first = flags & KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST != 0;
    let temporal_inner = flags & KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER != 0;
    let mut out = vec![0.0_f64; num_patches * patch_dim];
    for patch in 0..num_patches {
        for t in 0..temporal {
            for dy in 0..patch_size {
                for dx in 0..patch_size {
                    let pixel = t * pp + dy * patch_size + dx;
                    let spatial = dy * patch_size + dx;
                    for channel in 0..3 {
                        let byte = bytes[patch * patch_dim + pixel * 3 + channel];
                        let value = (f64::from(byte) / 255.0 - f64::from(mean[channel]))
                            / f64::from(std[channel]);
                        let offset = match (channel_first, temporal_inner) {
                            (false, false) => pixel * 3 + channel,
                            (false, true) => (spatial * temporal + t) * 3 + channel,
                            (true, false) => channel * pixels + pixel,
                            (true, true) => channel * pixels + spatial * temporal + t,
                        };
                        out[patch * patch_dim + offset] = value;
                    }
                }
            }
        }
    }
    out
}

pub(crate) fn layernorm_golden(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    let cols_f = cols as f64;
    for row in 0..rows {
        let start = row * cols;
        let mut sum = 0.0_f64;
        for &value in &input[start..start + cols] {
            sum += f64::from(value);
        }
        let mean = sum / cols_f;
        let mut var = 0.0_f64;
        for &value in &input[start..start + cols] {
            let diff = f64::from(value) - mean;
            var += diff * diff;
        }
        let inv = 1.0 / (var / cols_f + f64::from(eps)).sqrt();
        for col in 0..cols {
            let x = f64::from(input[start + col]);
            let g = f64::from(weight[col]);
            let b = bias.map_or(0.0, |values| f64::from(values[col]));
            out[start + col] = (x - mean) * inv * g + b;
        }
    }
    out
}

pub(crate) fn gelu_golden(input: &[f32], tanh_approx: bool) -> Vec<f64> {
    input
        .iter()
        .map(|&value| {
            let x = f64::from(value);
            if tanh_approx {
                let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            } else {
                0.5 * x * (1.0 + erf_f64(x / std::f64::consts::SQRT_2))
            }
        })
        .collect()
}

pub(crate) fn rope_2d_golden(
    q: &[f32],
    k: &[f32],
    tables: RotaryTables<'_>,
    tokens: usize,
    heads: AttentionHeads,
    neox: bool,
) -> (Vec<f64>, Vec<f64>) {
    let AttentionHeads {
        num_q_heads,
        num_kv_heads,
        head_dim,
    } = heads;
    let RotaryTables { cos, sin } = tables;

    let half = head_dim / 2;
    let rotate = |values: &[f32], heads: usize| -> Vec<f64> {
        let mut out: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
        for token in 0..tokens {
            for head in 0..heads {
                let base = (token * heads + head) * head_dim;
                for pair in 0..half {
                    let c = f64::from(cos[token * half + pair]);
                    let s = f64::from(sin[token * half + pair]);
                    let (off0, off1) = if neox {
                        (base + pair, base + pair + half)
                    } else {
                        (base + pair * 2, base + pair * 2 + 1)
                    };
                    let x0 = f64::from(values[off0]);
                    let x1 = f64::from(values[off1]);
                    out[off0] = x0 * c - x1 * s;
                    out[off1] = x1 * c + x0 * s;
                }
            }
        }
        out
    };
    (rotate(q, num_q_heads), rotate(k, num_kv_heads))
}

pub(crate) fn varlen_sdpa_golden(
    inputs: AttentionInputs<'_>,
    cu_seqlens: &[i32],
    heads: AttentionHeads,
    softmax_scale: f32,
    causal: bool,
) -> Vec<f64> {
    let AttentionHeads {
        num_q_heads,
        num_kv_heads,
        head_dim,
    } = heads;
    let AttentionInputs { q, k, v } = inputs;

    let total_tokens = q.len() / (num_q_heads * head_dim);
    let group = num_q_heads / num_kv_heads;
    let mut out = vec![0.0_f64; total_tokens * num_q_heads * head_dim];
    for seq in 0..cu_seqlens.len() - 1 {
        let start = cu_seqlens[seq] as usize;
        let end = cu_seqlens[seq + 1] as usize;
        for token in start..end {
            let visible_end = if causal { token + 1 } else { end };
            for head in 0..num_q_heads {
                let kv_head = head / group;
                let q_base = (token * num_q_heads + head) * head_dim;
                let mut scores = Vec::with_capacity(visible_end - start);
                let mut max_score = f64::NEG_INFINITY;
                for key in start..visible_end {
                    let kv_base = (key * num_kv_heads + kv_head) * head_dim;
                    let mut dot = 0.0_f64;
                    for dim in 0..head_dim {
                        dot += f64::from(q[q_base + dim]) * f64::from(k[kv_base + dim]);
                    }
                    let score = dot * f64::from(softmax_scale);
                    if score > max_score {
                        max_score = score;
                    }
                    scores.push(score);
                }
                let weights: Vec<f64> = scores
                    .iter()
                    .map(|&score| (score - max_score).exp())
                    .collect();
                let sum: f64 = weights.iter().sum();
                for dim in 0..head_dim {
                    let mut acc = 0.0_f64;
                    for (offset, key) in (start..visible_end).enumerate() {
                        let kv_base = (key * num_kv_heads + kv_head) * head_dim;
                        acc += weights[offset] * f64::from(v[kv_base + dim]);
                    }
                    out[q_base + dim] = acc / sum;
                }
            }
        }
    }
    out
}

pub(crate) fn spatial_merge_golden(
    input: &[f32],
    grids: &[(i32, i32)],
    cu_seqlens: &[i32],
    hidden_size: usize,
    merge_size: usize,
    flags: u32,
) -> Vec<f64> {
    let m2 = merge_size * merge_size;
    let total_merged: usize = grids
        .iter()
        .map(|&(gh, gw)| (gh as usize / merge_size) * (gw as usize / merge_size))
        .sum();
    let pixel_shuffle = flags & KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE != 0;
    let mut out = vec![0.0_f64; total_merged * hidden_size * m2];
    let mut out_row = 0usize;
    for (image, &(grid_h, grid_w)) in grids.iter().enumerate() {
        let grid_h = grid_h as usize;
        let grid_w = grid_w as usize;
        let img_start = cu_seqlens[image] as usize;
        for bh in 0..grid_h / merge_size {
            for bw in 0..grid_w / merge_size {
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        let sub = mh * merge_size + mw;
                        let src_patch =
                            img_start + (bh * merge_size + mh) * grid_w + (bw * merge_size + mw);
                        for channel in 0..hidden_size {
                            let value = f64::from(input[src_patch * hidden_size + channel]);
                            let dst_index = if pixel_shuffle {
                                out_row * hidden_size * m2 + channel * m2 + sub
                            } else {
                                out_row * hidden_size * m2 + sub * hidden_size + channel
                            };
                            out[dst_index] = value;
                        }
                    }
                }
                out_row += 1;
            }
        }
    }
    out
}

pub(crate) fn row_gather_golden(
    src: &[f32],
    indices: &[i32],
    rows: usize,
    cols: usize,
    zero_negative: bool,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; indices.len() * cols];
    for (row, &index) in indices.iter().enumerate() {
        if index < 0 {
            assert!(zero_negative, "negative gather index in golden");
            continue;
        }
        let source = index as usize;
        assert!(source < rows);
        for col in 0..cols {
            out[row * cols + col] = f64::from(src[source * cols + col]);
        }
    }
    out
}

pub(crate) fn scatter_embed_golden(
    src: &[f32],
    positions: &[i32],
    dst_init: &[f32],
    tokens: usize,
    hidden_size: usize,
) -> Vec<f64> {
    let mut out: Vec<f64> = dst_init.iter().map(|&v| f64::from(v)).collect();
    for (source_row, &position) in positions.iter().enumerate() {
        if position < 0 {
            continue;
        }
        let dst_row = position as usize;
        assert!(dst_row < tokens);
        for channel in 0..hidden_size {
            out[dst_row * hidden_size + channel] =
                f64::from(src[source_row * hidden_size + channel]);
        }
    }
    out
}
