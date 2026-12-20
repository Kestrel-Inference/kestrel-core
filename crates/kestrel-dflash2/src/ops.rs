// SPDX-License-Identifier: Apache-2.0

pub(crate) fn rmsnorm(
    input: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut output = vec![0.0; rows * dim];
    for row in 0..rows {
        let x = &input[row * dim..(row + 1) * dim];
        let sum_squares: f32 = x.iter().map(|&value| value * value).sum();
        let scale = 1.0 / (sum_squares / dim as f32 + eps).sqrt();
        let out = &mut output[row * dim..(row + 1) * dim];
        for i in 0..dim {
            out[i] = x[i] * scale * weight[i];
        }
    }
    output
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let mut i = 0;
    while i + 8 <= a.len() {
        acc[0] += a[i] * b[i];
        acc[1] += a[i + 1] * b[i + 1];
        acc[2] += a[i + 2] * b[i + 2];
        acc[3] += a[i + 3] * b[i + 3];
        acc[4] += a[i + 4] * b[i + 4];
        acc[5] += a[i + 5] * b[i + 5];
        acc[6] += a[i + 6] * b[i + 6];
        acc[7] += a[i + 7] * b[i + 7];
        i += 8;
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    while i < a.len() {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

pub(crate) fn linear(
    input: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0; rows * out_dim];
    for j in 0..out_dim {
        let weight_row = &weight[j * in_dim..(j + 1) * in_dim];
        for row in 0..rows {
            let input_row = &input[row * in_dim..(row + 1) * in_dim];
            output[row * out_dim + j] = dot(weight_row, input_row);
        }
    }
    output
}

pub(crate) fn apply_rope(
    values: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    theta: f32,
    positions: &[i64],
) {
    let half = head_dim / 2;
    let mut cos_table = vec![0.0f32; rows * half];
    let mut sin_table = vec![0.0f32; rows * half];
    for i in 0..half {
        let exponent = (2 * i) as f32 / head_dim as f32;
        let inv_freq = 1.0 / theta.powf(exponent);
        for row in 0..rows {
            let angle = positions[row] as f32 * inv_freq;
            cos_table[row * half + i] = angle.cos();
            sin_table[row * half + i] = angle.sin();
        }
    }
    for row in 0..rows {
        let cos_row = &cos_table[row * half..(row + 1) * half];
        let sin_row = &sin_table[row * half..(row + 1) * half];
        for head in 0..heads {
            let base = (row * heads + head) * head_dim;
            for i in 0..half {
                let x0 = values[base + i];
                let x1 = values[base + i + half];
                let cos = cos_row[i];
                let sin = sin_row[i];
                values[base + i] = x0 * cos - x1 * sin;
                values[base + i + half] = x1 * cos + x0 * sin;
            }
        }
    }
}

pub(crate) fn silu(value: f32) -> f32 {
    if value >= 0.0 {
        value / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        value * exp / (1.0 + exp)
    }
}
