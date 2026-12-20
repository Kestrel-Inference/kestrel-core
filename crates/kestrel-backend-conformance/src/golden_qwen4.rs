// SPDX-License-Identifier: Apache-2.0

//! Independent f64 CPU reference math for the Qwen4 operation checks.

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f64) -> f64 {
    value * sigmoid(value)
}

fn softplus(value: f64) -> f64 {
    value.max(0.0) + (-value.abs()).exp().ln_1p()
}

fn checked_len(a: usize, b: usize, label: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{label}: size overflows usize"))
}

fn len_matches<T>(values: &[T], expected: usize, label: &str) -> Result<(), String> {
    if values.len() != expected {
        return Err(format!(
            "{label}: length {} != expected {expected}",
            values.len()
        ));
    }
    Ok(())
}

fn grouped_rms_norm(
    input: &[f32],
    rows: usize,
    groups: usize,
    group_size: usize,
    gamma: &[f32],
    eps: f32,
) -> Result<Vec<f64>, String> {
    if group_size == 0 || groups == 0 {
        return Err(String::from("grouped_rms_norm: zero group dimension"));
    }
    let channel = checked_len(groups, group_size, "grouped_rms_norm")?;
    let total = checked_len(rows, channel, "grouped_rms_norm")?;
    len_matches(input, total, "grouped_rms_norm input")?;
    len_matches(gamma, channel, "grouped_rms_norm gamma")?;
    let mut out = vec![0.0f64; total];
    for row in 0..rows {
        for group in 0..groups {
            let base = row * channel + group * group_size;
            let src = input
                .get(base..base + group_size)
                .ok_or_else(|| String::from("grouped_rms_norm: input range unavailable"))?;
            let sum_squares: f64 = src
                .iter()
                .map(|&value| {
                    let value = value as f64;
                    value * value
                })
                .sum();
            let scale = 1.0 / (sum_squares / group_size as f64 + eps as f64).sqrt();
            let gamma_part = gamma
                .get(group * group_size..(group + 1) * group_size)
                .ok_or_else(|| String::from("grouped_rms_norm: gamma range unavailable"))?;
            for (offset, (&input_value, &gamma_value)) in
                src.iter().zip(gamma_part.iter()).enumerate()
            {
                let index = base + offset;
                if let Some(slot) = out.get_mut(index) {
                    *slot = input_value as f64 * scale * gamma_value as f64;
                }
            }
        }
    }
    Ok(out)
}

pub(crate) fn sigmoid_mul(value: &[f32], gate: &[f32]) -> Result<Vec<f64>, String> {
    if value.len() != gate.len() {
        return Err(format!(
            "sigmoid_mul: value length {} != gate length {}",
            value.len(),
            gate.len()
        ));
    }
    Ok(value
        .iter()
        .zip(gate.iter())
        .map(|(&value, &gate)| value as f64 * sigmoid(gate as f64))
        .collect())
}

pub(crate) struct HyperPreGolden<'a> {
    pub(crate) input: &'a [f32],
    pub(crate) norm_weight: &'a [f32],
    pub(crate) down: &'a [f32],
    pub(crate) up: &'a [f32],
    pub(crate) inject: Option<&'a [f32]>,
    pub(crate) tokens: usize,
    pub(crate) hc: usize,
    pub(crate) hidden: usize,
    pub(crate) lowrank: usize,
    pub(crate) eps: f32,
}

pub(crate) fn hyper_pre(
    golden: &HyperPreGolden<'_>,
) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
    let channel = checked_len(golden.hc, golden.hidden, "hyper_pre")?;
    len_matches(
        golden.input,
        checked_len(golden.tokens, channel, "hyper_pre")?,
        "hyper_pre input",
    )?;
    len_matches(golden.norm_weight, channel, "hyper_pre norm_weight")?;
    len_matches(
        golden.down,
        checked_len(golden.lowrank, channel, "hyper_pre")?,
        "hyper_pre down",
    )?;
    len_matches(
        golden.up,
        checked_len(channel, golden.lowrank, "hyper_pre")?,
        "hyper_pre up",
    )?;
    let hn = grouped_rms_norm(
        golden.input,
        golden.tokens,
        golden.hc,
        golden.hidden,
        golden.norm_weight,
        golden.eps,
    )?;
    let mut low = vec![0.0f64; checked_len(golden.tokens, golden.lowrank, "hyper_pre")?];
    for token in 0..golden.tokens {
        for rank in 0..golden.lowrank {
            let mut sum = 0.0f64;
            for index in 0..channel {
                let hn_value = *hn
                    .get(token * channel + index)
                    .ok_or_else(|| String::from("hyper_pre: hn unavailable"))?;
                let weight = *golden
                    .down
                    .get(rank * channel + index)
                    .ok_or_else(|| String::from("hyper_pre: down unavailable"))?;
                sum += hn_value * weight as f64;
            }
            if let Some(slot) = low.get_mut(token * golden.lowrank + rank) {
                *slot = silu(sum / golden.hc as f64);
            }
        }
    }
    let mut up = vec![0.0f64; checked_len(golden.tokens, channel, "hyper_pre")?];
    for token in 0..golden.tokens {
        for index in 0..channel {
            let mut sum = 0.0f64;
            for rank in 0..golden.lowrank {
                let low_value = *low
                    .get(token * golden.lowrank + rank)
                    .ok_or_else(|| String::from("hyper_pre: low unavailable"))?;
                let weight = *golden
                    .up
                    .get(index * golden.lowrank + rank)
                    .ok_or_else(|| String::from("hyper_pre: up unavailable"))?;
                sum += low_value * weight as f64;
            }
            if let Some(slot) = up.get_mut(token * channel + index) {
                *slot = sigmoid(sum);
            }
        }
    }
    let mut mixed = vec![0.0f64; checked_len(golden.tokens, golden.hidden, "hyper_pre")?];
    for token in 0..golden.tokens {
        for dim in 0..golden.hidden {
            let mut sum = 0.0f64;
            for stream in 0..golden.hc {
                let index = token * channel + stream * golden.hidden + dim;
                sum += *up
                    .get(index)
                    .ok_or_else(|| String::from("hyper_pre: up unavailable"))?
                    * *hn
                        .get(index)
                        .ok_or_else(|| String::from("hyper_pre: hn unavailable"))?;
            }
            if let Some(slot) = mixed.get_mut(token * golden.hidden + dim) {
                *slot = sum / golden.hc as f64;
            }
        }
    }
    let inject_out = if let Some(inject) = golden.inject {
        len_matches(
            inject,
            checked_len(golden.hc, channel, "hyper_pre")?,
            "hyper_pre inject",
        )?;
        let mut out = vec![0.0f64; checked_len(golden.tokens, golden.hc, "hyper_pre")?];
        for token in 0..golden.tokens {
            for stream in 0..golden.hc {
                let mut sum = 0.0f64;
                for index in 0..channel {
                    let hn_value = *hn
                        .get(token * channel + index)
                        .ok_or_else(|| String::from("hyper_pre: hn unavailable"))?;
                    let weight = *inject
                        .get(stream * channel + index)
                        .ok_or_else(|| String::from("hyper_pre: inject unavailable"))?;
                    sum += hn_value * weight as f64;
                }
                if let Some(slot) = out.get_mut(token * golden.hc + stream) {
                    *slot = 2.0 * sigmoid(sum / golden.hc as f64);
                }
            }
        }
        Some(out)
    } else {
        None
    };
    Ok((mixed, inject_out))
}

pub(crate) fn hyper_post(
    residual: &[f32],
    block_out: &[f32],
    inject_w: &[f32],
    tokens: usize,
    hc: usize,
    hidden: usize,
) -> Result<Vec<f64>, String> {
    let channel = checked_len(hc, hidden, "hyper_post")?;
    len_matches(
        residual,
        checked_len(tokens, channel, "hyper_post")?,
        "hyper_post residual",
    )?;
    len_matches(
        block_out,
        checked_len(tokens, hidden, "hyper_post")?,
        "hyper_post block_out",
    )?;
    len_matches(
        inject_w,
        checked_len(tokens, hc, "hyper_post")?,
        "hyper_post inject_w",
    )?;
    let mut out = vec![0.0f64; tokens * channel];
    for token in 0..tokens {
        for stream in 0..hc {
            let inject_value = inject_w[token * hc + stream] as f64;
            for dim in 0..hidden {
                let index = token * channel + stream * hidden + dim;
                let block_value = block_out[token * hidden + dim] as f64;
                out[index] = residual[index] as f64 + block_value * inject_value;
            }
        }
    }
    Ok(out)
}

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
    if golden.num_k_heads == 0
        || golden.num_v_heads == 0
        || !golden.num_v_heads.is_multiple_of(golden.num_k_heads)
        || golden.key_head_dim == 0
        || golden.value_head_dim == 0
        || golden.conv_kernel == 0
    {
        return Err(String::from("gdn_core golden: invalid dimensions"));
    }
    let hk = golden.num_k_heads;
    let hv = golden.num_v_heads;
    let dk = golden.key_head_dim;
    let dv = golden.value_head_dim;
    let k_total = hk * dk;
    let v_total = hv * dv;
    let conv_dim = 2 * k_total + v_total;
    let history = golden.conv_kernel - 1;
    let tokens: usize = golden.query_lens.iter().map(|&len| len as usize).sum();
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

    let mut out = vec![0.0f64; tokens * v_total];
    let mut token_index = 0usize;
    for (&slot_u32, &len_u32) in golden.seq_slots.iter().zip(golden.query_lens.iter()) {
        let slot = slot_u32 as usize;
        if slot >= golden.num_slots {
            return Err(String::from("gdn_core golden: slot out of range"));
        }
        for _ in 0..len_u32 {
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
                let current_weight =
                    golden.conv_weight[weight_base + golden.conv_kernel - 1] as f64;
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

pub(crate) struct PleGolden<'a> {
    pub(crate) hyper: &'a [f32],
    pub(crate) ngram_rows: &'a [u32],
    pub(crate) key_weight: &'a [f32],
    pub(crate) value_weight: &'a [f32],
    pub(crate) table_weight: &'a [f32],
    pub(crate) norm_key: &'a [f32],
    pub(crate) norm_query: &'a [f32],
    pub(crate) norm_conv: &'a [f32],
    pub(crate) conv_weight: &'a [f32],
    pub(crate) seq_slots: &'a [u32],
    pub(crate) query_lens: &'a [u32],
    pub(crate) num_slots: usize,
    pub(crate) hc: usize,
    pub(crate) hidden: usize,
    pub(crate) ngram_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) kernel: usize,
    pub(crate) dilation: usize,
    pub(crate) eps: f32,
}

pub(crate) fn ple_forward(
    golden: &PleGolden<'_>,
    conv_state: &mut [f64],
) -> Result<Vec<f64>, String> {
    let channel = golden.hc * golden.hidden;
    let embed_dim = golden.ngram_heads * golden.head_dim;
    let history = (golden.kernel - 1) * golden.dilation;
    let tokens: usize = golden.query_lens.iter().map(|&len| len as usize).sum();
    let table_rows = golden
        .table_weight
        .len()
        .checked_div(golden.head_dim)
        .ok_or_else(|| String::from("ple golden: zero head_dim"))?;
    len_matches(golden.hyper, tokens * channel, "ple golden hyper")?;
    len_matches(
        golden.ngram_rows,
        tokens * golden.ngram_heads,
        "ple golden ngram_rows",
    )?;
    len_matches(
        golden.key_weight,
        channel * embed_dim,
        "ple golden key_weight",
    )?;
    len_matches(
        golden.value_weight,
        golden.hidden * embed_dim,
        "ple golden value_weight",
    )?;
    len_matches(
        golden.table_weight,
        table_rows * golden.head_dim,
        "ple golden table_weight",
    )?;
    len_matches(golden.norm_key, channel, "ple golden norm_key")?;
    len_matches(golden.norm_query, channel, "ple golden norm_query")?;
    len_matches(golden.norm_conv, channel, "ple golden norm_conv")?;
    len_matches(
        golden.conv_weight,
        channel * golden.kernel,
        "ple golden conv_weight",
    )?;
    len_matches(
        conv_state,
        golden.num_slots * channel * history,
        "ple golden conv_state",
    )?;

    let mut embeddings = vec![0.0f32; tokens * embed_dim];
    for token in 0..tokens {
        for head in 0..golden.ngram_heads {
            let row = golden.ngram_rows[token * golden.ngram_heads + head] as usize;
            if row >= table_rows {
                return Err(String::from("ple golden: ngram row out of range"));
            }
            for dim in 0..golden.head_dim {
                embeddings[token * embed_dim + head * golden.head_dim + dim] =
                    golden.table_weight[row * golden.head_dim + dim];
            }
        }
    }
    let mut key = vec![0.0f32; tokens * channel];
    let mut value = vec![0.0f32; tokens * golden.hidden];
    for token in 0..tokens {
        for out_index in 0..channel {
            let mut sum = 0.0f64;
            for dim in 0..embed_dim {
                sum += embeddings[token * embed_dim + dim] as f64
                    * golden.key_weight[out_index * embed_dim + dim] as f64;
            }
            key[token * channel + out_index] = sum as f32;
        }
        for out_index in 0..golden.hidden {
            let mut sum = 0.0f64;
            for dim in 0..embed_dim {
                sum += embeddings[token * embed_dim + dim] as f64
                    * golden.value_weight[out_index * embed_dim + dim] as f64;
            }
            value[token * golden.hidden + out_index] = sum as f32;
        }
    }
    let k_norm = grouped_rms_norm(
        &key,
        tokens,
        golden.hc,
        golden.hidden,
        golden.norm_key,
        golden.eps,
    )?;
    let q_norm = grouped_rms_norm(
        golden.hyper,
        tokens,
        golden.hc,
        golden.hidden,
        golden.norm_query,
        golden.eps,
    )?;
    let mut gated = vec![0.0f32; tokens * channel];
    for token in 0..tokens {
        for stream in 0..golden.hc {
            let base = token * channel + stream * golden.hidden;
            let mut sum = 0.0f64;
            for dim in 0..golden.hidden {
                sum += k_norm[base + dim] * q_norm[base + dim];
            }
            let gate_raw = sum / (golden.hidden as f64).sqrt();
            let sign = if gate_raw > 0.0 {
                1.0
            } else if gate_raw < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = sign * gate_raw.abs().max(1e-6).sqrt();
            let gate_sigmoid = sigmoid(gate);
            for dim in 0..golden.hidden {
                gated[base + dim] =
                    (gate_sigmoid * value[token * golden.hidden + dim] as f64) as f32;
            }
        }
    }
    let gated_normed = grouped_rms_norm(
        &gated,
        tokens,
        golden.hc,
        golden.hidden,
        golden.norm_conv,
        golden.eps,
    )?;
    let mut out = vec![0.0f64; tokens * channel];
    let mut token_index = 0usize;
    for (&slot_u32, &len_u32) in golden.seq_slots.iter().zip(golden.query_lens.iter()) {
        let slot = slot_u32 as usize;
        if slot >= golden.num_slots {
            return Err(String::from("ple golden: slot out of range"));
        }
        for _ in 0..len_u32 {
            for channel_index in 0..channel {
                let current = gated_normed[token_index * channel + channel_index];
                let weight_base = channel_index * golden.kernel;
                let mut sum = 0.0f64;
                for tap in 0..golden.kernel - 1 {
                    let weight = golden.conv_weight[weight_base + tap] as f64;
                    let hist_index =
                        (slot * channel + channel_index) * history + tap * golden.dilation;
                    sum += weight * conv_state[hist_index];
                }
                let current_weight = golden.conv_weight[weight_base + golden.kernel - 1] as f64;
                sum += current_weight * current;
                if history > 0 {
                    let base = (slot * channel + channel_index) * history;
                    for lag in 0..history - 1 {
                        conv_state[base + lag] = conv_state[base + lag + 1];
                    }
                    conv_state[base + history - 1] = current;
                }
                out[token_index * channel + channel_index] =
                    golden.hyper[token_index * channel + channel_index] as f64
                        + gated[token_index * channel + channel_index] as f64
                        + silu(sum);
            }
            token_index += 1;
        }
    }
    Ok(out)
}

pub(crate) struct MoeGolden<'a> {
    pub(crate) hidden: &'a [f32],
    pub(crate) router: &'a [f32],
    pub(crate) expert_gate_up: &'a [&'a [f32]],
    pub(crate) expert_down: &'a [&'a [f32]],
    pub(crate) shared_gate_up: Option<&'a [f32]>,
    pub(crate) shared_down: Option<&'a [f32]>,
    pub(crate) shared_gate_weight: Option<&'a [f32]>,
    pub(crate) tokens: usize,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) intermediate: usize,
    pub(crate) shared_intermediate: usize,
    pub(crate) hidden_size: usize,
    pub(crate) norm_topk: bool,
}

pub(crate) fn moe_forward(golden: &MoeGolden<'_>) -> Result<Vec<f64>, String> {
    let h = golden.hidden_size;
    len_matches(golden.hidden, golden.tokens * h, "moe golden hidden")?;
    len_matches(golden.router, golden.num_experts * h, "moe golden router")?;
    if golden.expert_gate_up.len() != golden.num_experts
        || golden.expert_down.len() != golden.num_experts
    {
        return Err(String::from("moe golden: expert count mismatch"));
    }
    for (gate_up, down) in golden.expert_gate_up.iter().zip(golden.expert_down.iter()) {
        len_matches(gate_up, 2 * golden.intermediate * h, "moe golden gate_up")?;
        len_matches(down, h * golden.intermediate, "moe golden down")?;
    }
    if golden.shared_gate_up.is_some() != golden.shared_down.is_some() {
        return Err(String::from("moe golden: shared weights unpaired"));
    }
    if let (Some(gate_up), Some(down)) = (golden.shared_gate_up, golden.shared_down) {
        len_matches(
            gate_up,
            2 * golden.shared_intermediate * h,
            "moe golden shared_gate_up",
        )?;
        len_matches(
            down,
            h * golden.shared_intermediate,
            "moe golden shared_down",
        )?;
    }
    if let Some(weight) = golden.shared_gate_weight {
        len_matches(weight, h, "moe golden shared_gate_weight")?;
    }
    let mut out = vec![0.0f64; golden.tokens * h];
    for token in 0..golden.tokens {
        let input_row = &golden.hidden[token * h..(token + 1) * h];
        let mut logits = vec![0.0f64; golden.num_experts];
        for (expert, logit) in logits.iter_mut().enumerate() {
            let weight_row_start = expert * h;
            let weight_row = golden
                .router
                .get(weight_row_start..weight_row_start + h)
                .ok_or_else(|| String::from("moe golden: router row unavailable"))?;
            let mut sum = 0.0f64;
            for (&input_value, &weight) in input_row.iter().zip(weight_row.iter()) {
                sum += input_value as f64 * weight as f64;
            }
            *logit = sum;
        }
        let max_logit = logits
            .iter()
            .fold(f64::NEG_INFINITY, |acc, &value| acc.max(value));
        let exps: Vec<f64> = logits
            .iter()
            .map(|&value| (value - max_logit).exp())
            .collect();
        let sum_exp: f64 = exps.iter().sum();
        let probabilities: Vec<f64> = exps.iter().map(|&value| value / sum_exp).collect();
        let mut order: Vec<usize> = (0..golden.num_experts).collect();
        order.sort_by(|&left, &right| {
            probabilities[right]
                .partial_cmp(&probabilities[left])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.cmp(&right))
        });
        let mut selected: Vec<(usize, f64)> = order
            .into_iter()
            .take(golden.top_k)
            .map(|expert| (expert, probabilities[expert]))
            .collect();
        if golden.norm_topk {
            let sum: f64 = selected.iter().map(|&(_, probability)| probability).sum();
            for (_, probability) in &mut selected {
                *probability /= sum;
            }
        }
        for &(expert, probability) in &selected {
            let gate_up = golden.expert_gate_up[expert];
            let down = golden.expert_down[expert];
            let mut mid = vec![0.0f64; golden.intermediate];
            for index in 0..golden.intermediate {
                let mut gate = 0.0f64;
                let mut up = 0.0f64;
                for dim in 0..h {
                    gate += input_row[dim] as f64 * gate_up[index * h + dim] as f64;
                    up += input_row[dim] as f64
                        * gate_up[(golden.intermediate + index) * h + dim] as f64;
                }
                mid[index] = silu(gate) * up;
            }
            for dim in 0..h {
                let mut value = 0.0f64;
                for index in 0..golden.intermediate {
                    value += mid[index] * down[dim * golden.intermediate + index] as f64;
                }
                out[token * h + dim] += probability * value;
            }
        }
        if let (Some(gate_up), Some(down)) = (golden.shared_gate_up, golden.shared_down) {
            let mut mid = vec![0.0f64; golden.shared_intermediate];
            for index in 0..golden.shared_intermediate {
                let mut gate = 0.0f64;
                let mut up = 0.0f64;
                for dim in 0..h {
                    gate += input_row[dim] as f64 * gate_up[index * h + dim] as f64;
                    up += input_row[dim] as f64
                        * gate_up[(golden.shared_intermediate + index) * h + dim] as f64;
                }
                mid[index] = silu(gate) * up;
            }
            let gate_scale = if let Some(weight) = golden.shared_gate_weight {
                let mut dot = 0.0f64;
                for dim in 0..h {
                    dot += input_row[dim] as f64 * weight[dim] as f64;
                }
                sigmoid(dot)
            } else {
                1.0
            };
            for dim in 0..h {
                let mut value = 0.0f64;
                for index in 0..golden.shared_intermediate {
                    value += mid[index] * down[dim * golden.shared_intermediate + index] as f64;
                }
                out[token * h + dim] += value * gate_scale;
            }
        }
    }
    Ok(out)
}
