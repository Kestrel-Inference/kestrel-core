// SPDX-License-Identifier: Apache-2.0

//! CPU golden reference for ABI v1.5 tiered-expert ops: host quantized
//! matrices, router top-k selection, and cached-slot MoE forward.

use crate::harness::{fixture_dim, fixture_len};
use core::cmp::Ordering;

use kestrel_backend_abi::{KESTREL_QUANT_BLOCK_SCALED, KESTREL_QUANT_PER_CHANNEL};

use crate::golden_quant::{
    INT4_GROUP_SIZE, decode_block_scaled_int4, decode_per_channel_int8, f16_scale_bytes,
};

const SCALE_CYCLE: [f32; 8] = [0.25, 0.5, 0.125, -0.25, 0.375, 0.0625, -0.125, 0.1875];
const VALUE_CYCLE: [f32; 8] = [-0.5, 0.25, 0.75, -0.25, 0.5, -0.75, 0.125, -0.125];

/// Deterministic dense values that are exactly representable in F32/F16/BF16.
pub(crate) fn dense_values(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
    let count = rows * cols;
    (0..count)
        .map(|index| VALUE_CYCLE[(index * 5 + seed) % VALUE_CYCLE.len()])
        .collect()
}

pub(crate) struct QuantMatrix {
    pub(crate) data: Vec<u8>,
    pub(crate) scales: Vec<u8>,
    pub(crate) values: Vec<f32>,
}

/// Builds a deterministic canonical quantized host matrix and its FP32
/// dequantized values for golden computation.
pub(crate) fn quant_matrix(
    kind: u32,
    rows: u32,
    cols: u32,
    seed: usize,
) -> Result<QuantMatrix, String> {
    let rows_usize = usize::try_from(rows).map_err(|_| String::from("rows exceed usize"))?;
    let cols_usize = usize::try_from(cols).map_err(|_| String::from("cols exceed usize"))?;
    if rows_usize == 0 || cols_usize == 0 {
        return Err(String::from("quant matrix dimensions must be positive"));
    }
    let shape = [u64::from(rows), u64::from(cols)];
    match kind {
        KESTREL_QUANT_BLOCK_SCALED => {
            let group = fixture_len(INT4_GROUP_SIZE);
            if cols_usize % group != 0 {
                return Err(format!(
                    "W4 group-32 columns {cols_usize} must be divisible by {group}"
                ));
            }
            let numel = rows_usize
                .checked_mul(cols_usize)
                .ok_or_else(|| String::from("quant matrix element count overflows usize"))?;
            let mut data = Vec::with_capacity(numel / 2);
            for pair_index in 0..(numel / 2) {
                let base = pair_index * 2;
                let q0 = ((base * 7 + seed) % 15) as i32 - 7;
                let q1 = (((base + 1) * 7 + seed) % 15) as i32 - 7;
                let low = (q0 & 0x0F) as u8;
                let high = (q1 & 0x0F) as u8;
                data.push(low | (high << 4));
            }
            let groups = cols_usize / group;
            let mut scale_values = Vec::with_capacity(rows_usize * groups);
            for row in 0..rows_usize {
                for group_index in 0..groups {
                    scale_values
                        .push(SCALE_CYCLE[(row * groups + group_index + seed) % SCALE_CYCLE.len()]);
                }
            }
            let scales = f16_scale_bytes(&scale_values)?;
            let values = decode_block_scaled_int4(&shape, &data, &scales)?;
            Ok(QuantMatrix {
                data,
                scales,
                values,
            })
        }
        KESTREL_QUANT_PER_CHANNEL => {
            let numel = rows_usize
                .checked_mul(cols_usize)
                .ok_or_else(|| String::from("quant matrix element count overflows usize"))?;
            let mut data = Vec::with_capacity(numel);
            for index in 0..numel {
                let q = ((index * 13 + seed * 3) % 251) as i32 - 125;
                data.push((q as i8) as u8);
            }
            let scale_values: Vec<f32> = (0..rows_usize)
                .map(|row| SCALE_CYCLE[(row + seed) % SCALE_CYCLE.len()])
                .collect();
            let scales = f16_scale_bytes(&scale_values)?;
            let values = decode_per_channel_int8(&shape, &data, &scales)?;
            Ok(QuantMatrix {
                data,
                scales,
                values,
            })
        }
        other => Err(format!("unsupported host quant kind {other}")),
    }
}

fn dot_f64(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

fn silu_f32(value: f32) -> f32 {
    let value = f64::from(value);
    (value / (1.0 + (-value).exp())) as f32
}

fn sigmoid_f32(value: f32) -> f32 {
    let value = f64::from(value);
    (1.0 / (1.0 + (-value).exp())) as f32
}

pub(crate) struct RouteGolden {
    pub(crate) indices: Vec<u32>,
    pub(crate) probs: Vec<f32>,
}

pub(crate) fn moe_route_golden(
    hidden: &[f32],
    tokens: usize,
    hidden_size: usize,
    router: &[f32],
    experts: usize,
    top_k: usize,
    norm_topk: bool,
) -> Result<RouteGolden, String> {
    if hidden.len() != tokens * hidden_size
        || router.len() != experts * hidden_size
        || experts == 0
        || top_k == 0
        || top_k > experts
        || hidden_size == 0
    {
        return Err(String::from("invalid moe_route golden geometry"));
    }
    let mut indices = Vec::with_capacity(tokens * top_k);
    let mut probs = Vec::with_capacity(tokens * top_k);
    for token in 0..tokens {
        let row = &hidden[token * hidden_size..(token + 1) * hidden_size];
        let mut logits = vec![0.0f32; experts];
        for (expert, logit) in logits.iter_mut().enumerate() {
            let weight = &router[expert * hidden_size..(expert + 1) * hidden_size];
            *logit = dot_f64(row, weight) as f32;
        }
        let max_logit = logits
            .iter()
            .fold(f64::NEG_INFINITY, |acc, &value| acc.max(f64::from(value)));
        let exps: Vec<f64> = logits
            .iter()
            .map(|&value| (f64::from(value) - max_logit).exp())
            .collect();
        let sum: f64 = exps.iter().sum();
        let probabilities: Vec<f32> = exps.iter().map(|&value| (value / sum) as f32).collect();
        let mut order: Vec<usize> = (0..experts).collect();
        order.sort_by(|&left, &right| {
            let ordering = match probabilities[right].partial_cmp(&probabilities[left]) {
                Some(ordering) => ordering,
                None => Ordering::Equal,
            };
            ordering.then_with(|| left.cmp(&right))
        });
        let mut selected: Vec<(u32, f32)> = order
            .iter()
            .take(top_k)
            .map(|&expert| (fixture_dim(expert), probabilities[expert]))
            .collect();
        if norm_topk {
            let sum: f64 = selected.iter().map(|&(_, p)| f64::from(p)).sum();
            for (_, probability) in &mut selected {
                *probability = (f64::from(*probability) / sum) as f32;
            }
        }
        for (expert, probability) in selected {
            indices.push(expert);
            probs.push(probability);
        }
    }
    Ok(RouteGolden { indices, probs })
}

fn expert_output(
    input: &[f32],
    gate_up: &[f32],
    down: &[f32],
    hidden_size: usize,
    intermediate: usize,
) -> Result<Vec<f32>, String> {
    if input.len() != hidden_size
        || gate_up.len() != 2 * intermediate * hidden_size
        || down.len() != hidden_size * intermediate
    {
        return Err(String::from("invalid expert matrix geometry"));
    }
    let mut mid = vec![0.0f32; intermediate];
    for index in 0..intermediate {
        let gate_row = &gate_up[index * hidden_size..(index + 1) * hidden_size];
        let up_start = (index + intermediate) * hidden_size;
        let up_row = &gate_up[up_start..up_start + hidden_size];
        let gate = dot_f64(gate_row, input) as f32;
        let up = dot_f64(up_row, input) as f32;
        mid[index] = silu_f32(gate) * up;
    }
    let mut out = vec![0.0f32; hidden_size];
    for (output, value) in out.iter_mut().enumerate() {
        let down_row = &down[output * intermediate..(output + 1) * intermediate];
        *value = dot_f64(down_row, &mid) as f32;
    }
    Ok(out)
}

pub(crate) struct SharedGolden<'a> {
    pub(crate) gate_up: &'a [f32],
    pub(crate) down: &'a [f32],
    pub(crate) gate_weight: Option<&'a [f32]>,
    pub(crate) intermediate: usize,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
pub(crate) fn moe_forward_cached_golden(
    hidden: &[f32],
    tokens: usize,
    hidden_size: usize,
    intermediate: usize,
    top_k: usize,
    selected_idx: &[u32],
    selected_prob: &[f32],
    expert_slots: &[u32],
    slots: &[Option<(&[f32], &[f32])>],
    shared: Option<&SharedGolden<'_>>,
) -> Result<Vec<f64>, String> {
    if hidden.len() != tokens * hidden_size
        || selected_idx.len() != tokens * top_k
        || selected_prob.len() != tokens * top_k
        || intermediate == 0
        || hidden_size == 0
    {
        return Err(String::from("invalid moe_forward_cached golden geometry"));
    }
    let mut out = Vec::with_capacity(tokens * hidden_size);
    for token in 0..tokens {
        let input = &hidden[token * hidden_size..(token + 1) * hidden_size];
        let mut out_row = vec![0.0f32; hidden_size];
        for rank in 0..top_k {
            let entry = token * top_k + rank;
            let expert_id = selected_idx[entry] as usize;
            if expert_id >= expert_slots.len() {
                continue;
            }
            let slot = expert_slots[expert_id];
            if slot == u32::MAX {
                continue;
            }
            let slot_value = slots
                .get(slot as usize)
                .and_then(|entry| *entry)
                .ok_or_else(|| format!("slot {slot} for expert {expert_id} is not uploaded"))?;
            let expert_out =
                expert_output(input, slot_value.0, slot_value.1, hidden_size, intermediate)?;
            let probability = selected_prob[entry];
            for (out_value, expert_value) in out_row.iter_mut().zip(expert_out.iter()) {
                *out_value += probability * *expert_value;
            }
        }
        if let Some(shared) = shared {
            let shared_out = expert_output(
                input,
                shared.gate_up,
                shared.down,
                hidden_size,
                shared.intermediate,
            )?;
            let scale = match shared.gate_weight {
                Some(weight) => {
                    if weight.len() < hidden_size {
                        return Err(String::from("shared gate weight is too short"));
                    }
                    sigmoid_f32(dot_f64(&weight[..hidden_size], input) as f32)
                }
                None => 1.0f32,
            };
            for (out_value, shared_value) in out_row.iter_mut().zip(shared_out.iter()) {
                *out_value += *shared_value * scale;
            }
        }
        out.extend(out_row.iter().map(|&value| f64::from(value)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_matrix_builders_produce_canonical_sizes() {
        let w4 = quant_matrix(KESTREL_QUANT_BLOCK_SCALED, 4, 64, 11).expect("w4 matrix");
        assert_eq!(w4.data.len(), 4 * 64 / 2);
        assert_eq!(w4.scales.len(), 4 * 2 * 2);
        assert_eq!(w4.values.len(), 4 * 64);
        assert!(w4.values.iter().all(|value| value.is_finite()));

        let w8 = quant_matrix(KESTREL_QUANT_PER_CHANNEL, 3, 5, 12).expect("w8 matrix");
        assert_eq!(w8.data.len(), 3 * 5);
        assert_eq!(w8.scales.len(), 3 * 2);
        assert_eq!(w8.values.len(), 3 * 5);
        assert!(w8.values.iter().all(|value| value.is_finite()));

        assert!(quant_matrix(KESTREL_QUANT_BLOCK_SCALED, 2, 48, 1).is_err());
        assert!(quant_matrix(99, 2, 2, 1).is_err());
        assert!(quant_matrix(KESTREL_QUANT_PER_CHANNEL, 0, 2, 1).is_err());
    }

    #[test]
    fn route_golden_tie_breaks_to_lower_expert_and_normalizes() {
        let hidden = [0.0f32; 4];
        let router = [
            0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let plain = moe_route_golden(&hidden, 1, 4, &router, 3, 2, false).expect("plain route");
        assert_eq!(plain.indices, vec![0, 1]);
        for probability in &plain.probs {
            assert!((probability - 1.0 / 3.0).abs() < 1e-6);
        }
        let normalized =
            moe_route_golden(&hidden, 1, 4, &router, 3, 2, true).expect("normalized route");
        assert_eq!(normalized.indices, vec![0, 1]);
        for probability in &normalized.probs {
            assert!((probability - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn cached_golden_skips_missing_slots_and_adds_shared_expert() {
        let hidden = [0.5f32, 0.25];
        let gate_up = [1.0f32, 0.0, 0.0, 1.0];
        let down = [0.5f32, 0.25];
        let slots = [None, Some((gate_up.as_slice(), down.as_slice()))];
        let out = moe_forward_cached_golden(
            &hidden,
            1,
            2,
            1,
            1,
            &[0],
            &[1.0],
            &[u32::MAX, 0],
            &slots,
            None,
        )
        .expect("missing slot skip");
        assert_eq!(out, vec![0.0, 0.0]);

        let shared = SharedGolden {
            gate_up: &gate_up,
            down: &down,
            gate_weight: Some(&[1.0f32, 0.0]),
            intermediate: 1,
        };
        let out = moe_forward_cached_golden(
            &hidden,
            1,
            2,
            1,
            1,
            &[0],
            &[1.0],
            &[u32::MAX, 0],
            &slots,
            Some(&shared),
        )
        .expect("shared expert only");
        let expected = expert_output(&hidden, &gate_up, &down, 2, 1).expect("expert");
        let scale = sigmoid_f32(0.5);
        let expected: Vec<f64> = expected
            .iter()
            .map(|&value| f64::from(value * scale))
            .collect();
        for (actual, wanted) in out.iter().zip(expected.iter()) {
            assert!(
                (actual - wanted).abs() < 1e-6,
                "actual={actual} wanted={wanted}"
            );
        }
        assert!(out.iter().any(|&value| value.abs() > 1e-3));
    }
}
