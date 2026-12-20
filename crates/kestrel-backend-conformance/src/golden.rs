// SPDX-License-Identifier: Apache-2.0

//! CPU golden reference math in f64, consuming original f32 inputs.

fn checked_range(
    len: usize,
    start: usize,
    count: usize,
    label: &str,
) -> Result<(usize, usize), String> {
    let end = start
        .checked_add(count)
        .ok_or_else(|| format!("{label}: range overflow at {start} + {count}"))?;
    if end > len {
        return Err(format!(
            "{label}: range {start}..{end} exceeds length {len}"
        ));
    }
    Ok((start, end))
}

fn slice_range<'a, T>(
    values: &'a [T],
    start: usize,
    count: usize,
    label: &str,
) -> Result<&'a [T], String> {
    let (start, end) = checked_range(values.len(), start, count, label)?;
    values
        .get(start..end)
        .ok_or_else(|| format!("{label}: range {start}..{end} unavailable"))
}

pub(crate) fn get_f64(values: &[f32], index: usize, label: &str) -> Result<f64, String> {
    values
        .get(index)
        .copied()
        .map(|value| value as f64)
        .ok_or_else(|| format!("{label}: index {index} out of range {}", values.len()))
}

pub(crate) fn add(a: &[f32], b: &[f32]) -> Result<Vec<f64>, String> {
    if a.len() != b.len() {
        return Err(format!("add golden: length {} != {}", a.len(), b.len()));
    }
    Ok(a.iter()
        .zip(b.iter())
        .map(|(&left, &right)| left as f64 + right as f64)
        .collect())
}

pub(crate) fn rms_norm(
    input: &[f32],
    weight: &[f32],
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<Vec<f64>, String> {
    if hidden == 0 {
        return Err(String::from("rms_norm golden: hidden must be non-zero"));
    }
    if weight.len() != hidden {
        return Err(format!(
            "rms_norm golden: weight length {} != hidden {hidden}",
            weight.len()
        ));
    }
    let expected_len = rows
        .checked_mul(hidden)
        .ok_or_else(|| String::from("rms_norm golden: shape size overflows usize"))?;
    if input.len() != expected_len {
        return Err(format!(
            "rms_norm golden: input length {} != expected {expected_len}",
            input.len()
        ));
    }
    let eps = eps as f64;
    let hidden_f = hidden as f64;
    let mut out = Vec::with_capacity(expected_len);
    for row in input.chunks_exact(hidden) {
        let sum_squares: f64 = row
            .iter()
            .map(|&value| {
                let value = value as f64;
                value * value
            })
            .sum();
        let scale = 1.0 / (sum_squares / hidden_f + eps).sqrt();
        for (&value, &weight_value) in row.iter().zip(weight.iter()) {
            out.push(value as f64 * scale * weight_value as f64);
        }
    }
    Ok(out)
}

pub(crate) fn silu_and_mul(input: &[f32], rows: usize, width: usize) -> Result<Vec<f64>, String> {
    if width == 0 {
        return Err(String::from("silu_and_mul golden: width must be non-zero"));
    }
    let input_width = width
        .checked_mul(2)
        .ok_or_else(|| String::from("silu_and_mul golden: input width overflows usize"))?;
    let expected_len = rows
        .checked_mul(input_width)
        .ok_or_else(|| String::from("silu_and_mul golden: size overflows usize"))?;
    if input.len() != expected_len {
        return Err(format!(
            "silu_and_mul golden: input length {} != expected {expected_len}",
            input.len()
        ));
    }
    let mut out = Vec::with_capacity(rows * width);
    for row in input.chunks_exact(input_width) {
        let (gate, up) = row.split_at(width);
        for (&gate_value, &up_value) in gate.iter().zip(up.iter()) {
            let gate_value = gate_value as f64;
            let silu = gate_value / (1.0 + (-gate_value).exp());
            out.push(silu * up_value as f64);
        }
    }
    Ok(out)
}

pub(crate) struct RopeGolden<'a> {
    pub(crate) values: &'a [f32],
    pub(crate) tokens: usize,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) rotary_dim: usize,
    pub(crate) positions: &'a [u32],
    pub(crate) cache: &'a [f32],
    pub(crate) interleaved: bool,
}

pub(crate) fn rope(input: &RopeGolden<'_>) -> Result<Vec<f64>, String> {
    let RopeGolden {
        values,
        tokens,
        heads,
        head_dim,
        rotary_dim,
        positions,
        cache,
        interleaved,
    } = *input;
    if heads == 0 || head_dim == 0 {
        return Err(format!(
            "rope golden: heads={heads} and head_dim={head_dim} must be non-zero"
        ));
    }
    if rotary_dim == 0 || rotary_dim % 2 != 0 || rotary_dim > head_dim {
        return Err(format!(
            "rope golden: invalid rotary_dim {rotary_dim} for head_dim {head_dim}"
        ));
    }
    if positions.len() != tokens {
        return Err(format!(
            "rope golden: positions length {} != tokens {tokens}",
            positions.len()
        ));
    }
    if cache.len() % rotary_dim != 0 {
        return Err(format!(
            "rope golden: cache length {} is not a multiple of rotary_dim {rotary_dim}",
            cache.len()
        ));
    }
    let max_pos = cache.len() / rotary_dim;
    let token_stride = heads
        .checked_mul(head_dim)
        .ok_or_else(|| String::from("rope golden: token stride overflows usize"))?;
    let expected_len = tokens
        .checked_mul(token_stride)
        .ok_or_else(|| String::from("rope golden: value length overflows usize"))?;
    if values.len() != expected_len {
        return Err(format!(
            "rope golden: values length {} != expected {expected_len}",
            values.len()
        ));
    }
    let mut out: Vec<f64> = values.iter().map(|&value| value as f64).collect();
    let half = rotary_dim / 2;
    for (token, &position) in positions.iter().enumerate() {
        let position = usize::try_from(position)
            .map_err(|_| format!("rope golden: position {position} exceeds usize"))?;
        if position >= max_pos {
            return Err(format!(
                "rope golden: position {position} >= max_pos {max_pos}"
            ));
        }
        let cache_base = position
            .checked_mul(rotary_dim)
            .ok_or_else(|| String::from("rope golden: cache offset overflows usize"))?;
        let token_base = token
            .checked_mul(token_stride)
            .ok_or_else(|| String::from("rope golden: token offset overflows usize"))?;
        for head in 0..heads {
            let head_base = token_base
                .checked_add(
                    head.checked_mul(head_dim)
                        .ok_or_else(|| String::from("rope golden: head offset overflows usize"))?,
                )
                .ok_or_else(|| String::from("rope golden: head base overflows usize"))?;
            for pair in 0..half {
                let (first, second) = if interleaved {
                    (pair * 2, pair * 2 + 1)
                } else {
                    (pair, pair + half)
                };
                let cos = get_f64(cache, cache_base + pair, "rope cos")?;
                let sin = get_f64(cache, cache_base + pair + half, "rope sin")?;
                let first_index = head_base
                    .checked_add(first)
                    .ok_or_else(|| String::from("rope golden: first index overflows usize"))?;
                let second_index = head_base
                    .checked_add(second)
                    .ok_or_else(|| String::from("rope golden: second index overflows usize"))?;
                let x1 = get_f64(values, first_index, "rope x1")?;
                let x2 = get_f64(values, second_index, "rope x2")?;
                let y1 = x1 * cos - x2 * sin;
                let y2 = x2 * cos + x1 * sin;
                *out.get_mut(first_index)
                    .ok_or_else(|| String::from("rope golden: first output unavailable"))? = y1;
                *out.get_mut(second_index)
                    .ok_or_else(|| String::from("rope golden: second output unavailable"))? = y2;
            }
        }
    }
    Ok(out)
}

pub(crate) struct KvCacheWriteGolden<'a> {
    pub(crate) k_cache: &'a mut [f32],
    pub(crate) v_cache: &'a mut [f32],
    pub(crate) k: &'a [f32],
    pub(crate) v: &'a [f32],
    pub(crate) slot_mapping: &'a [i32],
    pub(crate) num_blocks: usize,
    pub(crate) block_size: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
}

pub(crate) fn kv_cache_write(input: &mut KvCacheWriteGolden<'_>) -> Result<(), String> {
    if input.block_size == 0 || input.num_kv_heads == 0 || input.head_dim == 0 {
        return Err(String::from(
            "kv_cache_write golden: block_size, num_kv_heads and head_dim must be non-zero",
        ));
    }
    let slot_stride = input
        .num_kv_heads
        .checked_mul(input.head_dim)
        .ok_or_else(|| String::from("kv_cache_write golden: slot stride overflows usize"))?;
    let block_stride = input
        .block_size
        .checked_mul(slot_stride)
        .ok_or_else(|| String::from("kv_cache_write golden: block stride overflows usize"))?;
    let cache_len = input
        .num_blocks
        .checked_mul(block_stride)
        .ok_or_else(|| String::from("kv_cache_write golden: cache length overflows usize"))?;
    if input.k_cache.len() != cache_len || input.v_cache.len() != cache_len {
        return Err(format!(
            "kv_cache_write golden: cache lengths ({}, {}) != expected {cache_len}",
            input.k_cache.len(),
            input.v_cache.len()
        ));
    }
    let tokens = input.slot_mapping.len();
    let token_len = tokens
        .checked_mul(slot_stride)
        .ok_or_else(|| String::from("kv_cache_write golden: token length overflows usize"))?;
    if input.k.len() != token_len || input.v.len() != token_len {
        return Err(format!(
            "kv_cache_write golden: k/v lengths ({}, {}) != expected {token_len}",
            input.k.len(),
            input.v.len()
        ));
    }
    let total_slots = input
        .num_blocks
        .checked_mul(input.block_size)
        .ok_or_else(|| String::from("kv_cache_write golden: slot count overflows usize"))?;
    for (token, &slot) in input.slot_mapping.iter().enumerate() {
        if slot < 0 {
            continue;
        }
        let slot = usize::try_from(slot)
            .map_err(|_| format!("kv_cache_write golden: slot {slot} exceeds usize"))?;
        if slot >= total_slots {
            return Err(format!(
                "kv_cache_write golden: slot {slot} >= total slots {total_slots}"
            ));
        }
        let cache_base = slot
            .checked_mul(slot_stride)
            .ok_or_else(|| String::from("kv_cache_write golden: cache offset overflows usize"))?;
        let token_base = token
            .checked_mul(slot_stride)
            .ok_or_else(|| String::from("kv_cache_write golden: token offset overflows usize"))?;
        let k_src = slice_range(input.k, token_base, slot_stride, "kv_cache_write k")?;
        let v_src = slice_range(input.v, token_base, slot_stride, "kv_cache_write v")?;
        let k_dst = input
            .k_cache
            .get_mut(cache_base..cache_base + slot_stride)
            .ok_or_else(|| String::from("kv_cache_write golden: k cache slice unavailable"))?;
        let v_dst = input
            .v_cache
            .get_mut(cache_base..cache_base + slot_stride)
            .ok_or_else(|| String::from("kv_cache_write golden: v cache slice unavailable"))?;
        k_dst.copy_from_slice(k_src);
        v_dst.copy_from_slice(v_src);
    }
    Ok(())
}

pub(crate) struct GemmGolden<'a> {
    pub(crate) a: &'a [f32],
    pub(crate) weight: &'a [f32],
    pub(crate) c_init: Option<&'a [f32]>,
    pub(crate) bias: Option<&'a [f32]>,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) alpha: f64,
    pub(crate) beta: f64,
}

pub(crate) fn gemm(input: &GemmGolden<'_>) -> Result<Vec<f64>, String> {
    let a_len = input
        .m
        .checked_mul(input.k)
        .ok_or_else(|| String::from("gemm golden: a size overflows usize"))?;
    let weight_len = input
        .n
        .checked_mul(input.k)
        .ok_or_else(|| String::from("gemm golden: weight size overflows usize"))?;
    let out_len = input
        .m
        .checked_mul(input.n)
        .ok_or_else(|| String::from("gemm golden: c size overflows usize"))?;
    if input.a.len() != a_len {
        return Err(format!(
            "gemm golden: a length {} != expected {a_len}",
            input.a.len()
        ));
    }
    if input.weight.len() != weight_len {
        return Err(format!(
            "gemm golden: weight length {} != expected {weight_len}",
            input.weight.len()
        ));
    }
    if let Some(c_init) = input.c_init
        && c_init.len() != out_len
    {
        return Err(format!(
            "gemm golden: c_init length {} != expected {out_len}",
            c_init.len()
        ));
    }
    if input.beta != 0.0 && input.c_init.is_none() {
        return Err(String::from(
            "gemm golden: non-zero beta requires c_init values",
        ));
    }
    if let Some(bias) = input.bias
        && bias.len() != input.n
    {
        return Err(format!(
            "gemm golden: bias length {} != n {}",
            bias.len(),
            input.n
        ));
    }
    let mut out = Vec::with_capacity(out_len);
    for row in 0..input.m {
        let a_row = slice_range(input.a, row * input.k, input.k, "gemm a row")?;
        for col in 0..input.n {
            let weight_row = slice_range(input.weight, col * input.k, input.k, "gemm weight row")?;
            let mut sum = 0.0f64;
            for (&a_value, &weight_value) in a_row.iter().zip(weight_row.iter()) {
                sum += a_value as f64 * weight_value as f64;
            }
            let mut value = input.alpha * sum;
            if input.beta != 0.0
                && let Some(c_init) = input.c_init
            {
                let old_index = row * input.n + col;
                let old_value = get_f64(c_init, old_index, "gemm c_init")?;
                value += input.beta * old_value;
            }
            if let Some(bias) = input.bias {
                let bias_value = get_f64(bias, col, "gemm bias")?;
                value += bias_value;
            }
            out.push(value);
        }
    }
    Ok(out)
}

pub(crate) fn argmax_row(row: &[f32]) -> Result<(u32, f32), String> {
    if row.is_empty() {
        return Err(String::from("argmax golden: row must be non-empty"));
    }
    if row.len() > u32::MAX as usize {
        return Err(String::from("argmax golden: row length exceeds u32"));
    }
    let mut best_index = 0u32;
    let mut best_value = f32::NEG_INFINITY;
    let mut found = false;
    for (index, &value) in row.iter().enumerate() {
        if value.is_nan() {
            continue;
        }
        if !found || value > best_value {
            best_value = value;
            best_index = crate::harness::fixture_dim(index);
            found = true;
        }
    }
    if found {
        Ok((best_index, best_value))
    } else {
        Ok((0, f32::NAN))
    }
}

pub(crate) fn argmax_rows(
    logits: &[f32],
    rows: usize,
    vocab: usize,
) -> Result<Vec<(u32, f32)>, String> {
    if vocab == 0 {
        return Err(String::from("argmax golden: vocab must be non-zero"));
    }
    let expected_len = rows
        .checked_mul(vocab)
        .ok_or_else(|| String::from("argmax golden: logits size overflows usize"))?;
    if logits.len() != expected_len {
        return Err(format!(
            "argmax golden: logits length {} != expected {expected_len}",
            logits.len()
        ));
    }
    let mut out = Vec::with_capacity(rows);
    for row in logits.chunks_exact(vocab) {
        out.push(argmax_row(row)?);
    }
    Ok(out)
}

pub(crate) fn greedy_index(row: &[f32]) -> Result<u32, String> {
    argmax_row(row).map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64) {
        assert_eq!(actual.len(), expected.len(), "length mismatch");
        for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tolerance,
                "index {index}: actual {a} expected {e}"
            );
        }
    }

    #[test]
    fn add_sums_in_f64() {
        let out = add(&[1.5, -2.0], &[-0.5, 0.25]).expect("add golden");
        assert_close(&out, &[1.0, -1.75], 1e-12);
        assert!(add(&[1.0], &[1.0, 2.0]).is_err());
    }

    #[test]
    fn rms_norm_matches_manual() {
        let input = [3.0f32, 4.0];
        let weight = [1.0f32, 2.0];
        let out = rms_norm(&input, &weight, 1, 2, 1.0).expect("rms_norm golden");
        let scale = 1.0 / (12.5f64 + 1.0).sqrt();
        assert_close(&out, &[3.0 * scale, 4.0 * scale * 2.0], 1e-12);
        assert!(rms_norm(&input, &[1.0], 1, 2, 1.0).is_err());
        assert!(rms_norm(&input, &weight, 1, 0, 1.0).is_err());
    }

    #[test]
    fn silu_and_mul_matches_manual() {
        let input = [0.0f32, 1.0, 0.0, 2.0];
        let out = silu_and_mul(&input, 1, 2).expect("silu golden");
        let silu_one = 1.0 / (1.0 + (-1.0f64).exp());
        assert_close(&out, &[0.0, silu_one * 2.0], 1e-12);
        assert!(silu_and_mul(&input, 1, 3).is_err());
    }

    #[test]
    fn rope_split_half_and_interleaved() {
        let cache = [0.0f32, 0.0, 0.0, 0.0, 0.5, 0.25, 0.75, -0.25];
        let values = [1.0f32, 2.0, 3.0, 4.0];
        let positions = [1u32];
        let split = rope(&RopeGolden {
            values: &values,
            tokens: 1,
            heads: 1,
            head_dim: 4,
            rotary_dim: 4,
            positions: &positions,
            cache: &cache,
            interleaved: false,
        })
        .expect("rope split");
        assert_close(&split, &[-1.75, 1.5, 2.25, 0.5], 1e-12);
        let interleaved = rope(&RopeGolden {
            values: &values,
            tokens: 1,
            heads: 1,
            head_dim: 4,
            rotary_dim: 4,
            positions: &positions,
            cache: &cache,
            interleaved: true,
        })
        .expect("rope interleaved");
        assert_close(&interleaved, &[-1.0, 1.75, 1.75, 0.25], 1e-12);
        let bad = rope(&RopeGolden {
            values: &values,
            tokens: 1,
            heads: 1,
            head_dim: 4,
            rotary_dim: 4,
            positions: &[2],
            cache: &cache,
            interleaved: false,
        });
        assert!(bad.is_err());
    }

    #[test]
    fn kv_cache_write_writes_slots_and_skips_negative() {
        let mut k_cache = vec![0.0f32; 32];
        let mut v_cache = vec![0.0f32; 32];
        let k = [
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let v: Vec<f32> = k.iter().map(|value| -value).collect();
        {
            let mut golden = KvCacheWriteGolden {
                k_cache: &mut k_cache,
                v_cache: &mut v_cache,
                k: &k,
                v: &v,
                slot_mapping: &[5, -1, 0],
                num_blocks: 2,
                block_size: 4,
                num_kv_heads: 1,
                head_dim: 4,
            };
            kv_cache_write(&mut golden).expect("kv golden");
        }
        assert_eq!(&k_cache[0..4], &[9.0, 10.0, 11.0, 12.0]);
        assert_eq!(&k_cache[20..24], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&v_cache[0..4], &[-9.0, -10.0, -11.0, -12.0]);
        for (index, value) in k_cache.iter().enumerate() {
            if !(0..4).contains(&index) && !(20..24).contains(&index) {
                assert_eq!(*value, 0.0, "index {index} should stay zero");
            }
        }
    }

    #[test]
    fn gemm_applies_alpha_beta_and_bias() {
        let a = [1.0f32, 2.0];
        let weight = [3.0f32, 4.0, 0.5, -1.0];
        let c_init = [2.0f32, 4.0];
        let bias = [1.0f32, -0.5];
        let out = gemm(&GemmGolden {
            a: &a,
            weight: &weight,
            c_init: Some(&c_init),
            bias: Some(&bias),
            m: 1,
            n: 2,
            k: 2,
            alpha: 2.0,
            beta: 0.5,
        })
        .expect("gemm golden");
        assert_close(&out, &[24.0, -1.5], 1e-12);
        let no_bias = gemm(&GemmGolden {
            a: &a,
            weight: &weight,
            c_init: None,
            bias: None,
            m: 1,
            n: 2,
            k: 2,
            alpha: 1.0,
            beta: 0.0,
        })
        .expect("gemm no bias");
        assert_close(&no_bias, &[11.0, -1.5], 1e-12);
        assert!(
            gemm(&GemmGolden {
                a: &a,
                weight: &weight,
                c_init: None,
                bias: None,
                m: 1,
                n: 2,
                k: 2,
                alpha: 1.0,
                beta: 1.0,
            })
            .is_err()
        );
    }

    #[test]
    fn argmax_and_greedy_handle_ties_and_nan() {
        let logits = [
            1.0f32,
            3.0,
            3.0,
            f32::NAN,
            -1.0,
            0.5,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ];
        let rows = argmax_rows(&logits, 3, 3).expect("argmax rows");
        assert_eq!(rows[0], (1, 3.0));
        assert_eq!(rows[1], (2, 0.5));
        assert_eq!(rows[2].0, 0);
        assert!(rows[2].1.is_nan());
        assert_eq!(greedy_index(&[0.5, 1.0, 1.0, 0.0]).expect("greedy"), 1);
        assert!(greedy_index(&[]).is_err());
    }
}
