// SPDX-License-Identifier: Apache-2.0

pub const VOCAB_SIZE: usize = 32;
pub const HIDDEN_SIZE: usize = 16;
pub const INTERMEDIATE_SIZE: usize = 24;
pub const NUM_LAYERS: usize = 2;
pub const NUM_Q_HEADS: usize = 2;
pub const NUM_KV_HEADS: usize = 1;
pub const HEAD_DIM: usize = 8;
pub const MAX_POSITION_EMBEDDINGS: usize = 64;
pub const RMS_NORM_EPS: f32 = 1e-5;
pub const ROPE_THETA: f64 = 10_000.0;
pub const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM;

const DEFAULT_SEED: u64 = 0x1234_5678_9abc_def0;
const LCG_MUL: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;
const WEIGHT_SCALE: f32 = 0.2;
const NORM_PERTURB_SCALE: f32 = 0.02;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenShape {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
}

impl GoldenShape {
    pub const TINY: Self = Self {
        vocab_size: VOCAB_SIZE,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        num_layers: NUM_LAYERS,
        num_q_heads: NUM_Q_HEADS,
        num_kv_heads: NUM_KV_HEADS,
        head_dim: HEAD_DIM,
        max_position_embeddings: MAX_POSITION_EMBEDDINGS,
    };

    pub const fn q_dim(&self) -> usize {
        self.num_q_heads * self.head_dim
    }

    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

pub struct LayerWeights {
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub q_bias: Vec<f32>,
    pub k_bias: Vec<f32>,
    pub v_bias: Vec<f32>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

pub struct GoldenWeights {
    pub embed: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub layers: Vec<LayerWeights>,
}

struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
        (self.state >> 32) as u32
    }

    fn next_signed_unit(&mut self) -> f32 {
        let unit = f64::from(self.next_u32()) / f64::from(u32::MAX);
        (unit * 2.0 - 1.0) as f32
    }

    fn weight(&mut self) -> f32 {
        self.next_signed_unit() * WEIGHT_SCALE
    }

    fn norm_weight(&mut self) -> f32 {
        1.0 + self.next_signed_unit() * NORM_PERTURB_SCALE
    }
}

pub fn deterministic_weights() -> GoldenWeights {
    deterministic_weights_for(GoldenShape::TINY, false)
}

pub fn deterministic_weights_with_qk_norm() -> GoldenWeights {
    deterministic_weights_for(GoldenShape::TINY, true)
}

pub fn deterministic_weights_for(shape: GoldenShape, include_qk_norm: bool) -> GoldenWeights {
    let mut rng = Lcg::new(DEFAULT_SEED);
    let embed = random_matrix(&mut rng, shape.vocab_size, shape.hidden_size);
    let final_norm = random_norm(&mut rng, shape.hidden_size);
    let q_dim = shape.q_dim();
    let kv_dim = shape.kv_dim();
    let mut layers = Vec::with_capacity(shape.num_layers);
    for _ in 0..shape.num_layers {
        let q_norm = include_qk_norm.then(|| random_norm(&mut rng, shape.head_dim));
        let k_norm = include_qk_norm.then(|| random_norm(&mut rng, shape.head_dim));
        layers.push(LayerWeights {
            input_norm: random_norm(&mut rng, shape.hidden_size),
            post_attn_norm: random_norm(&mut rng, shape.hidden_size),
            q_proj: random_matrix(&mut rng, q_dim, shape.hidden_size),
            k_proj: random_matrix(&mut rng, kv_dim, shape.hidden_size),
            v_proj: random_matrix(&mut rng, kv_dim, shape.hidden_size),
            o_proj: random_matrix(&mut rng, shape.hidden_size, q_dim),
            q_bias: random_vector(&mut rng, q_dim),
            k_bias: random_vector(&mut rng, kv_dim),
            v_bias: random_vector(&mut rng, kv_dim),
            q_norm,
            k_norm,
            gate_proj: random_matrix(&mut rng, shape.intermediate_size, shape.hidden_size),
            up_proj: random_matrix(&mut rng, shape.intermediate_size, shape.hidden_size),
            down_proj: random_matrix(&mut rng, shape.hidden_size, shape.intermediate_size),
        });
    }
    GoldenWeights {
        embed,
        final_norm,
        layers,
    }
}

fn random_matrix(rng: &mut Lcg, rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|_| rng.weight()).collect()
}

fn random_vector(rng: &mut Lcg, width: usize) -> Vec<f32> {
    (0..width).map(|_| rng.weight()).collect()
}

fn random_norm(rng: &mut Lcg, width: usize) -> Vec<f32> {
    (0..width).map(|_| rng.norm_weight()).collect()
}

pub fn generate_greedy(weights: &GoldenWeights, prompt: &[u32], max_new_tokens: usize) -> Vec<u32> {
    generate_greedy_for(weights, GoldenShape::TINY, prompt, max_new_tokens)
}

pub fn generate_greedy_for(
    weights: &GoldenWeights,
    shape: GoldenShape,
    prompt: &[u32],
    max_new_tokens: usize,
) -> Vec<u32> {
    let cache = rope_cache(shape);
    let mut tokens = prompt.to_vec();
    let mut output = Vec::with_capacity(max_new_tokens);
    for _ in 0..max_new_tokens {
        let logits = last_token_logits(shape, weights, &tokens, &cache);
        let next = argmax(&logits);
        output.push(next);
        tokens.push(next);
    }
    output
}

fn argmax(row: &[f32]) -> u32 {
    let mut best_index = 0u32;
    let mut best_value = f32::NEG_INFINITY;
    let mut found = false;
    for (index, &value) in row.iter().enumerate() {
        if value.is_nan() {
            continue;
        }
        if !found || value > best_value {
            best_value = value;
            best_index = index as u32;
            found = true;
        }
    }
    best_index
}

fn rope_cache(shape: GoldenShape) -> Vec<f32> {
    let rotary_dim = shape.head_dim;
    let half = rotary_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|index| ROPE_THETA.powf(-2.0 * index as f64 / rotary_dim as f64))
        .collect();
    let mut cache = vec![0f32; shape.max_position_embeddings * rotary_dim];
    for position in 0..shape.max_position_embeddings {
        for (index, &frequency) in inv_freq.iter().enumerate() {
            let angle = position as f64 * frequency;
            let (sin, cos) = angle.sin_cos();
            let base = position * rotary_dim;
            cache[base + index] = cos as f32;
            cache[base + half + index] = sin as f32;
        }
    }
    cache
}

fn apply_rope_head(head: &mut [f32], position: usize, cache: &[f32]) {
    let dim = head.len();
    let half = dim / 2;
    let row = &cache[position * dim..(position + 1) * dim];
    for index in 0..half {
        let cos = f64::from(row[index]);
        let sin = f64::from(row[half + index]);
        let x1 = f64::from(head[index]);
        let x2 = f64::from(head[index + half]);
        head[index] = (x1 * cos - x2 * sin) as f32;
        head[index + half] = (x2 * cos + x1 * sin) as f32;
    }
}

fn rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let width = input.len();
    let sum_squares: f64 = input
        .iter()
        .map(|&value| f64::from(value) * f64::from(value))
        .sum();
    let inv_scale = 1.0 / (sum_squares / width as f64 + f64::from(eps)).sqrt();
    input
        .iter()
        .zip(weight.iter())
        .map(|(&value, &scale)| (f64::from(value) * inv_scale * f64::from(scale)) as f32)
        .collect()
}

fn linear(
    input: &[f32],
    weight: &[f32],
    out_features: usize,
    in_features: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0f32; out_features];
    for out_index in 0..out_features {
        let row = &weight[out_index * in_features..(out_index + 1) * in_features];
        let mut sum = 0.0f64;
        for (&input_value, &weight_value) in input.iter().zip(row.iter()) {
            sum += f64::from(input_value) * f64::from(weight_value);
        }
        if let Some(bias_values) = bias {
            sum += f64::from(bias_values[out_index]);
        }
        out[out_index] = sum as f32;
    }
    out
}

fn last_token_logits(
    shape: GoldenShape,
    weights: &GoldenWeights,
    tokens: &[u32],
    cache: &[f32],
) -> Vec<f32> {
    let hidden_size = shape.hidden_size;
    let q_dim = shape.q_dim();
    let kv_dim = shape.kv_dim();
    let token_count = tokens.len();
    let mut hidden: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&token| {
            let start = token as usize * hidden_size;
            weights.embed[start..start + hidden_size].to_vec()
        })
        .collect();
    for layer in &weights.layers {
        let mut q_all = Vec::with_capacity(token_count);
        let mut k_all = Vec::with_capacity(token_count);
        let mut v_all = Vec::with_capacity(token_count);
        for (position, hidden_row) in hidden.iter().enumerate() {
            let norm = rms_norm(hidden_row, &layer.input_norm, RMS_NORM_EPS);
            let mut q = linear(
                &norm,
                &layer.q_proj,
                q_dim,
                hidden_size,
                Some(&layer.q_bias),
            );
            let mut k = linear(
                &norm,
                &layer.k_proj,
                kv_dim,
                hidden_size,
                Some(&layer.k_bias),
            );
            let v = linear(
                &norm,
                &layer.v_proj,
                kv_dim,
                hidden_size,
                Some(&layer.v_bias),
            );
            if let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) {
                for head in 0..shape.num_q_heads {
                    let range = head * shape.head_dim..(head + 1) * shape.head_dim;
                    let normalized = rms_norm(&q[range.clone()], q_norm, RMS_NORM_EPS);
                    q[range].copy_from_slice(&normalized);
                }
                for head in 0..shape.num_kv_heads {
                    let range = head * shape.head_dim..(head + 1) * shape.head_dim;
                    let normalized = rms_norm(&k[range.clone()], k_norm, RMS_NORM_EPS);
                    k[range].copy_from_slice(&normalized);
                }
            }
            for head in 0..shape.num_q_heads {
                apply_rope_head(
                    &mut q[head * shape.head_dim..(head + 1) * shape.head_dim],
                    position,
                    cache,
                );
            }
            for head in 0..shape.num_kv_heads {
                apply_rope_head(
                    &mut k[head * shape.head_dim..(head + 1) * shape.head_dim],
                    position,
                    cache,
                );
            }
            q_all.push(q);
            k_all.push(k);
            v_all.push(v);
        }
        attend_layer(shape, &mut hidden, layer, &q_all, &k_all, &v_all);
    }
    let final_hidden = rms_norm(&hidden[token_count - 1], &weights.final_norm, RMS_NORM_EPS);
    linear(
        &final_hidden,
        &weights.embed,
        shape.vocab_size,
        hidden_size,
        None,
    )
}

fn attend_layer(
    shape: GoldenShape,
    hidden: &mut [Vec<f32>],
    layer: &LayerWeights,
    q_all: &[Vec<f32>],
    k_all: &[Vec<f32>],
    v_all: &[Vec<f32>],
) {
    let head_dim = shape.head_dim;
    let hidden_size = shape.hidden_size;
    let q_dim = shape.q_dim();
    let scale = f64::from((1.0 / (head_dim as f64).sqrt()) as f32);
    let group = shape.num_q_heads / shape.num_kv_heads;
    for position in 0..q_all.len() {
        let mut attn_out = vec![0f32; q_dim];
        for head in 0..shape.num_q_heads {
            let kv_head = head / group;
            let q_head = &q_all[position][head * head_dim..(head + 1) * head_dim];
            let mut scores = Vec::with_capacity(position + 1);
            for key_token in k_all.iter().take(position + 1) {
                let k_head = &key_token[kv_head * head_dim..(kv_head + 1) * head_dim];
                let mut dot = 0.0f64;
                for dim in 0..head_dim {
                    dot += f64::from(q_head[dim]) * f64::from(k_head[dim]);
                }
                scores.push(dot * scale);
            }
            let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut weights: Vec<f64> = scores
                .iter()
                .map(|&score| (score - max_score).exp())
                .collect();
            let sum: f64 = weights.iter().sum();
            for weight in &mut weights {
                *weight /= sum;
            }
            let mut accum = vec![0.0f64; head_dim];
            for (key_position, &weight) in weights.iter().enumerate() {
                let v_head = &v_all[key_position][kv_head * head_dim..(kv_head + 1) * head_dim];
                for dim in 0..head_dim {
                    accum[dim] += weight * f64::from(v_head[dim]);
                }
            }
            for dim in 0..head_dim {
                attn_out[head * head_dim + dim] = accum[dim] as f32;
            }
        }
        let o_out = linear(&attn_out, &layer.o_proj, hidden_size, q_dim, None);
        for (hidden_value, &projection) in hidden[position].iter_mut().zip(o_out.iter()) {
            *hidden_value += projection;
        }
        let post_norm = rms_norm(&hidden[position], &layer.post_attn_norm, RMS_NORM_EPS);
        let gate = linear(
            &post_norm,
            &layer.gate_proj,
            shape.intermediate_size,
            hidden_size,
            None,
        );
        let up = linear(
            &post_norm,
            &layer.up_proj,
            shape.intermediate_size,
            hidden_size,
            None,
        );
        let mut activated = vec![0f32; shape.intermediate_size];
        for index in 0..shape.intermediate_size {
            let gate_value = f64::from(gate[index]);
            let silu = gate_value / (1.0 + (-gate_value).exp());
            activated[index] = (silu * f64::from(up[index])) as f32;
        }
        let down = linear(
            &activated,
            &layer.down_proj,
            hidden_size,
            shape.intermediate_size,
            None,
        );
        for (hidden_value, &projection) in hidden[position].iter_mut().zip(down.iter()) {
            *hidden_value += projection;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        GoldenShape, KV_DIM, VOCAB_SIZE, deterministic_weights, deterministic_weights_with_qk_norm,
        generate_greedy,
    };

    #[test]
    fn golden_generation_is_deterministic_and_in_vocab() {
        let weights = deterministic_weights();
        let first = generate_greedy(&weights, &[1, 2, 3], 4);
        let second = generate_greedy(&weights, &[1, 2, 3], 4);
        assert_eq!(first, second);
        assert_eq!(first.len(), 4);
        assert!(first.iter().all(|&token| (token as usize) < VOCAB_SIZE));
    }

    #[test]
    fn golden_shape_tiny_matches_constants() {
        let shape = GoldenShape::TINY;
        assert_eq!(shape.vocab_size, VOCAB_SIZE);
        assert_eq!(shape.q_dim(), 16);
        assert_eq!(shape.kv_dim(), KV_DIM);
        let qk_weights = deterministic_weights_with_qk_norm();
        assert!(
            qk_weights
                .layers
                .iter()
                .all(|layer| layer.q_norm.is_some() && layer.k_norm.is_some())
        );
    }
}
