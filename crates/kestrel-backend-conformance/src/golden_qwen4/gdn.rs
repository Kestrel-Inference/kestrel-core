// SPDX-License-Identifier: Apache-2.0

use super::{len_matches, sigmoid, silu, softplus};
pub(crate) struct GdnGolden<'a> {
    pub(crate) qkv: &'a [f32],
    pub(crate) z: &'a [f32],
    pub(crate) b: &'a [f32],
    pub(crate) a: &'a [f32],
    pub(crate) conv_weight: &'a [f32],
    pub(crate) dt_bias: &'a [f32],
    pub(crate) a_log: &'a [f32],
    pub(crate) norm_weight: &'a [f32],
    pub(crate) seq_slots: &'a [u32],
    pub(crate) query_lens: &'a [u32],
    pub(crate) num_slots: usize,
    pub(crate) num_k_heads: usize,
    pub(crate) num_v_heads: usize,
    pub(crate) key_head_dim: usize,
    pub(crate) value_head_dim: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) rms_eps: f32,
    pub(crate) l2norm_eps: f32,
    pub(crate) sigmoid_gate: bool,
}

pub(crate) fn gdn_core(
    golden: &GdnGolden<'_>,
    conv_state: &mut [f64],
    ssm_state: &mut [f64],
) -> Result<Vec<f64>, String> {
    golden.validate_dims()?;
    let hk = golden.num_k_heads;
    let hv = golden.num_v_heads;
    let dk = golden.key_head_dim;
    let dv = golden.value_head_dim;
    let k_total = hk * dk;
    let v_total = hv * dv;
    let conv_dim = 2 * k_total + v_total;
    let tokens: usize = golden.query_lens.iter().map(|&len| len as usize).sum();
    validate_gdn(golden, conv_state, ssm_state, tokens)?;
    let mut out = vec![0.0f64; tokens * v_total];
    let mut token_index = 0usize;
    for (&slot_u32, &len_u32) in golden.seq_slots.iter().zip(golden.query_lens.iter()) {
        let slot = slot_u32 as usize;
        if slot >= golden.num_slots {
            return Err(String::from("gdn_core golden: slot out of range"));
        }
        for _ in 0..len_u32 {
            let conv_out = gdn_convolution(golden, conv_state, slot, token_index, conv_dim);
            let (q_norm, k_norm) = normalize_qk(golden, &conv_out, k_total);
            let repeat = hv / hk;
            for v_head in 0..hv {
                let k_head = v_head / repeat;
                let k_base = k_head * dk;
                let k_slice = &k_norm[k_base..k_base + dk];
                let q_slice = &q_norm[k_base..k_base + dk];
                let beta = sigmoid(golden.b[token_index * hv + v_head] as f64);
                let decay = (-((golden.a_log[v_head] as f64).exp()
                    * softplus(
                        golden.a[token_index * hv + v_head] as f64 + golden.dt_bias[v_head] as f64,
                    )))
                .exp();
                let state_base = (slot * hv + v_head) * dk * dv;
                for value in &mut ssm_state[state_base..state_base + dk * dv] {
                    *value *= decay;
                }
                let mut kv_mem = vec![0.0f64; dv];
                for dim in 0..dv {
                    let mut sum = 0.0f64;
                    for k_index in 0..dk {
                        sum += k_slice[k_index] * ssm_state[state_base + k_index * dv + dim];
                    }
                    kv_mem[dim] = sum;
                }
                let mut delta = vec![0.0f64; dv];
                for dim in 0..dv {
                    let value = conv_out[2 * k_total + v_head * dv + dim];
                    delta[dim] = (value - kv_mem[dim]) * beta;
                }
                for k_index in 0..dk {
                    for dim in 0..dv {
                        ssm_state[state_base + k_index * dv + dim] += k_slice[k_index] * delta[dim];
                    }
                }
                let mut o = vec![0.0f64; dv];
                for dim in 0..dv {
                    let mut sum = 0.0f64;
                    for k_index in 0..dk {
                        sum += q_slice[k_index] * ssm_state[state_base + k_index * dv + dim];
                    }
                    o[dim] = sum;
                }
                let variance: f64 = o.iter().map(|&value| value * value).sum::<f64>() / dv as f64;
                let scale = 1.0 / (variance + golden.rms_eps as f64).sqrt();
                for dim in 0..dv {
                    let z_value = golden.z[token_index * v_total + v_head * dv + dim] as f64;
                    let gate = if golden.sigmoid_gate {
                        sigmoid(z_value)
                    } else {
                        silu(z_value)
                    };
                    out[token_index * v_total + v_head * dv + dim] =
                        o[dim] * scale * golden.norm_weight[dim] as f64 * gate;
                }
            }
            token_index += 1;
        }
    }
    Ok(out)
}

fn normalize_qk(golden: &GdnGolden<'_>, conv_out: &[f64], k_total: usize) -> (Vec<f64>, Vec<f64>) {
    let hk = golden.num_k_heads;
    let dk = golden.key_head_dim;
    let mut q_norm = vec![0.0f64; k_total];
    let mut k_norm = vec![0.0f64; k_total];
    for head in 0..hk {
        let base = head * dk;
        let q_sq: f64 = conv_out[base..base + dk]
            .iter()
            .map(|&value| value * value)
            .sum();
        let k_sq: f64 = conv_out[k_total + base..k_total + base + dk]
            .iter()
            .map(|&value| value * value)
            .sum();
        let q_scale = 1.0 / (q_sq + golden.l2norm_eps as f64).sqrt() / (dk as f64).sqrt();
        let k_scale = 1.0 / (k_sq + golden.l2norm_eps as f64).sqrt();
        for dim in 0..dk {
            q_norm[base + dim] = conv_out[base + dim] * q_scale;
            k_norm[base + dim] = conv_out[k_total + base + dim] * k_scale;
        }
    }
    (q_norm, k_norm)
}

fn validate_gdn(
    golden: &GdnGolden<'_>,
    conv_state: &[f64],
    ssm_state: &[f64],
    tokens: usize,
) -> Result<(), String> {
    let hk = golden.num_k_heads;
    let hv = golden.num_v_heads;
    let dk = golden.key_head_dim;
    let dv = golden.value_head_dim;
    let k_total = hk * dk;
    let v_total = hv * dv;
    let conv_dim = 2 * k_total + v_total;
    let history = golden.conv_kernel - 1;
    if golden.seq_slots.len() != golden.query_lens.len() {
        return Err(String::from(
            "gdn_core golden: sequence array length mismatch",
        ));
    }
    len_matches(golden.qkv, tokens * conv_dim, "gdn_core golden qkv")?;
    len_matches(golden.z, tokens * v_total, "gdn_core golden z")?;
    len_matches(golden.b, tokens * hv, "gdn_core golden b")?;
    len_matches(golden.a, tokens * hv, "gdn_core golden a")?;
    len_matches(
        golden.conv_weight,
        conv_dim * golden.conv_kernel,
        "gdn_core golden conv_weight",
    )?;
    len_matches(golden.dt_bias, hv, "gdn_core golden dt_bias")?;
    len_matches(golden.a_log, hv, "gdn_core golden a_log")?;
    len_matches(golden.norm_weight, dv, "gdn_core golden norm_weight")?;
    len_matches(
        conv_state,
        golden.num_slots * conv_dim * history,
        "gdn_core golden conv_state",
    )?;
    len_matches(
        ssm_state,
        golden.num_slots * hv * dk * dv,
        "gdn_core golden ssm_state",
    )?;

    Ok(())
}

fn gdn_convolution(
    golden: &GdnGolden<'_>,
    conv_state: &mut [f64],
    slot: usize,
    token_index: usize,
    conv_dim: usize,
) -> Vec<f64> {
    let history = golden.conv_kernel - 1;
    let qkv_base = token_index * conv_dim;
    let mut conv_out = vec![0.0f64; conv_dim];
    for (channel, conv_value) in conv_out.iter_mut().enumerate() {
        let current = golden.qkv[qkv_base + channel] as f64;
        let weight_base = channel * golden.conv_kernel;
        let mut sum = 0.0f64;
        for lag in 0..history {
            let weight = golden.conv_weight[weight_base + lag] as f64;
            let hist_index = (slot * conv_dim + channel) * history + lag;
            sum += weight * conv_state[hist_index];
        }
        let current_weight = golden.conv_weight[weight_base + golden.conv_kernel - 1] as f64;
        sum += current_weight * current;
        *conv_value = silu(sum);
        if history > 0 {
            let base = (slot * conv_dim + channel) * history;
            for lag in 0..history - 1 {
                conv_state[base + lag] = conv_state[base + lag + 1];
            }
            conv_state[base + history - 1] = current;
        }
    }
    conv_out
}

impl GdnGolden<'_> {
    fn validate_dims(&self) -> Result<(), String> {
        if self.num_k_heads == 0
            || self.num_v_heads == 0
            || !self.num_v_heads.is_multiple_of(self.num_k_heads)
            || self.key_head_dim == 0
            || self.value_head_dim == 0
            || self.conv_kernel == 0
        {
            return Err(String::from("gdn_core golden: invalid dimensions"));
        }
        Ok(())
    }
}
