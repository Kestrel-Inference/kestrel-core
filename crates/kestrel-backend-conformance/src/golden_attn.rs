// SPDX-License-Identifier: Apache-2.0

use crate::golden::get_f64;

pub(crate) struct PagedAttentionGolden<'a> {
    pub(crate) q: &'a [f32],
    pub(crate) k_cache: &'a [f32],
    pub(crate) v_cache: &'a [f32],
    pub(crate) block_table: &'a [i32],
    pub(crate) seq_lens: &'a [u32],
    pub(crate) query_lens: Option<&'a [u32]>,
    pub(crate) num_q_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) block_size: usize,
    pub(crate) softmax_scale: f64,
    pub(crate) causal: bool,
    pub(crate) sliding_window: Option<usize>,
}

struct AttentionGeometry {
    q_width: usize,
    num_blocks: usize,
    slot_stride: usize,
    block_stride: usize,
    group: usize,
    block_size: usize,
    head_dim: usize,
    num_q_heads: usize,
    causal: bool,
    sliding_window: Option<usize>,
    softmax_scale: f64,
}

struct AttentionTables<'a> {
    q: &'a [f32],
    k_cache: &'a [f32],
    v_cache: &'a [f32],
    block_table: &'a [i32],
}

impl AttentionGeometry {
    fn kv_base(
        &self,
        tables: &AttentionTables<'_>,
        seq_row: usize,
        kvh: usize,
        position: usize,
    ) -> Result<usize, String> {
        let block_position = position / self.block_size;
        let offset = position % self.block_size;
        let table_index = seq_row
            .checked_add(block_position)
            .ok_or_else(|| String::from("paged_attention golden: block table index overflows"))?;
        let block_id = *tables.block_table.get(table_index).ok_or_else(|| {
            format!("paged_attention golden: block table index {table_index} out of range")
        })?;
        let block_id = usize::try_from(block_id)
            .map_err(|_| format!("paged_attention golden: invalid block id {block_id}"))?;
        if block_id >= self.num_blocks {
            return Err(format!(
                "paged_attention golden: block id {block_id} >= num_blocks {}",
                self.num_blocks
            ));
        }
        let base = block_id
            .checked_mul(self.block_stride)
            .and_then(|value| {
                offset
                    .checked_mul(self.slot_stride)
                    .and_then(|slot| value.checked_add(slot))
            })
            .and_then(|value| {
                kvh.checked_mul(self.head_dim)
                    .and_then(|head| value.checked_add(head))
            })
            .ok_or_else(|| String::from("paged_attention golden: cache index overflows"))?;
        let end = base
            .checked_add(self.head_dim)
            .ok_or_else(|| String::from("paged_attention golden: cache end overflows"))?;
        if end > tables.k_cache.len() || end > tables.v_cache.len() {
            return Err(String::from(
                "paged_attention golden: cache index out of range",
            ));
        }
        Ok(base)
    }

    fn attend_token(
        &self,
        tables: &AttentionTables<'_>,
        out: &mut [f64],
        token: usize,
        seq_row: usize,
        abs_pos: usize,
        seq_len: usize,
    ) -> Result<(), String> {
        let upper = if self.causal { abs_pos + 1 } else { seq_len };
        let lower = match self.sliding_window {
            Some(window) => (abs_pos + 1).saturating_sub(window),
            None => 0,
        };
        if upper <= lower {
            return Err(format!(
                "paged_attention golden: empty attention window {lower}..{upper}"
            ));
        }
        let count = upper - lower;
        let group = self.group;
        for head in 0..self.num_q_heads {
            let kvh = head / group;
            let q_head_base = token
                .checked_mul(self.q_width)
                .and_then(|value| {
                    head.checked_mul(self.head_dim)
                        .and_then(|offset| value.checked_add(offset))
                })
                .ok_or_else(|| String::from("paged_attention golden: q index overflows"))?;
            let mut head_scores = Vec::with_capacity(count);
            for position in lower..upper {
                let kv_base = self.kv_base(tables, seq_row, kvh, position)?;
                let mut dot = 0.0f64;
                for dim in 0..self.head_dim {
                    let q_value = get_f64(tables.q, q_head_base + dim, "paged_attention q")?;
                    let k_value = get_f64(tables.k_cache, kv_base + dim, "paged_attention k")?;
                    dot += q_value * k_value;
                }
                head_scores.push(dot * self.softmax_scale);
            }
            let max_score = head_scores
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut weights = Vec::with_capacity(count);
            let mut sum = 0.0f64;
            for &score in &head_scores {
                let weight = (score - max_score).exp();
                weights.push(weight);
                sum += weight;
            }
            if !(sum > 0.0 && sum.is_finite()) {
                return Err(String::from(
                    "paged_attention golden: softmax denominator is not finite",
                ));
            }
            for (offset, weight) in weights.iter().enumerate() {
                let probability = weight / sum;
                let position = lower + offset;
                let kv_base = self.kv_base(tables, seq_row, kvh, position)?;
                for dim in 0..self.head_dim {
                    let v_value = get_f64(tables.v_cache, kv_base + dim, "paged_attention v")?;
                    let out_index = q_head_base.checked_add(dim).ok_or_else(|| {
                        String::from("paged_attention golden: output index overflows")
                    })?;
                    let out_value = out.get_mut(out_index).ok_or_else(|| {
                        String::from("paged_attention golden: output index out of range")
                    })?;
                    *out_value += probability * v_value;
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn paged_attention(input: &PagedAttentionGolden<'_>) -> Result<Vec<f64>, String> {
    let PagedAttentionGolden {
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        query_lens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        softmax_scale,
        causal,
        sliding_window,
    } = *input;
    if num_q_heads == 0
        || num_kv_heads == 0
        || num_q_heads % num_kv_heads != 0
        || head_dim == 0
        || block_size == 0
    {
        return Err(format!(
            "paged_attention golden: invalid dims nq={num_q_heads} nkv={num_kv_heads} hd={head_dim} block_size={block_size}"
        ));
    }
    let num_seqs = seq_lens.len();
    if num_seqs == 0 {
        if q.is_empty() {
            return Ok(Vec::new());
        }
        return Err(String::from(
            "paged_attention golden: zero seq_lens with non-empty q",
        ));
    }
    if block_table.len() % num_seqs != 0 {
        return Err(format!(
            "paged_attention golden: block_table length {} is not a multiple of num_seqs {num_seqs}",
            block_table.len()
        ));
    }
    let max_blocks = block_table.len() / num_seqs;
    let slot_stride = num_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| String::from("paged_attention golden: slot stride overflows usize"))?;
    let block_stride = block_size
        .checked_mul(slot_stride)
        .ok_or_else(|| String::from("paged_attention golden: block stride overflows usize"))?;
    if k_cache.len() != v_cache.len() || k_cache.len() % block_stride != 0 {
        return Err(format!(
            "paged_attention golden: cache lengths ({}, {}) are incompatible with block stride {block_stride}",
            k_cache.len(),
            v_cache.len()
        ));
    }
    let num_blocks = k_cache.len() / block_stride;
    let max_kv = max_blocks
        .checked_mul(block_size)
        .ok_or_else(|| String::from("paged_attention golden: max kv length overflows usize"))?;
    let num_tokens = if let Some(query_lens) = query_lens {
        if query_lens.len() != num_seqs {
            return Err(format!(
                "paged_attention golden: query_lens length {} != num_seqs {num_seqs}",
                query_lens.len()
            ));
        }
        let mut total = 0usize;
        for seq in 0..num_seqs {
            let seq_len = *seq_lens.get(seq).ok_or_else(|| {
                String::from("paged_attention golden: seq_lens index out of range")
            })? as usize;
            let query_len = *query_lens.get(seq).ok_or_else(|| {
                String::from("paged_attention golden: query_lens index out of range")
            })? as usize;
            if query_len > seq_len || seq_len > max_kv {
                return Err(format!(
                    "paged_attention golden: seq {seq} seq_len {seq_len} query_len {query_len} exceeds max_kv {max_kv}"
                ));
            }
            total = total
                .checked_add(query_len)
                .ok_or_else(|| String::from("paged_attention golden: token count overflows"))?;
        }
        total
    } else {
        for seq in 0..num_seqs {
            let seq_len = *seq_lens.get(seq).ok_or_else(|| {
                String::from("paged_attention golden: seq_lens index out of range")
            })? as usize;
            if seq_len == 0 || seq_len > max_kv {
                return Err(format!(
                    "paged_attention golden: decode seq {seq} seq_len {seq_len} invalid for max_kv {max_kv}"
                ));
            }
        }
        num_seqs
    };
    let q_width = num_q_heads
        .checked_mul(head_dim)
        .ok_or_else(|| String::from("paged_attention golden: query width overflows usize"))?;
    let out_len = num_tokens
        .checked_mul(q_width)
        .ok_or_else(|| String::from("paged_attention golden: output length overflows usize"))?;
    if q.len() != out_len {
        return Err(format!(
            "paged_attention golden: q length {} != expected {out_len}",
            q.len()
        ));
    }
    let geometry = AttentionGeometry {
        q_width,
        num_blocks,
        slot_stride,
        block_stride,
        group: num_q_heads / num_kv_heads,
        block_size,
        head_dim,
        num_q_heads,
        causal,
        sliding_window,
        softmax_scale,
    };
    let tables = AttentionTables {
        q,
        k_cache,
        v_cache,
        block_table,
    };
    let mut out = vec![0.0f64; out_len];
    if let Some(query_lens) = query_lens {
        let mut token = 0usize;
        for seq in 0..num_seqs {
            let seq_len = *seq_lens.get(seq).ok_or_else(|| {
                String::from("paged_attention golden: seq_lens index out of range")
            })? as usize;
            let query_len = *query_lens.get(seq).ok_or_else(|| {
                String::from("paged_attention golden: query_lens index out of range")
            })? as usize;
            let seq_row = seq
                .checked_mul(max_blocks)
                .ok_or_else(|| String::from("paged_attention golden: seq row overflows"))?;
            for offset in 0..query_len {
                let abs_pos = seq_len
                    .checked_sub(query_len)
                    .and_then(|value| value.checked_add(offset))
                    .ok_or_else(|| {
                        String::from("paged_attention golden: absolute position underflows")
                    })?;
                geometry.attend_token(&tables, &mut out, token, seq_row, abs_pos, seq_len)?;
                token += 1;
            }
        }
        if token != num_tokens {
            return Err(String::from(
                "paged_attention golden: token cursor mismatch after prefill",
            ));
        }
    } else {
        for seq in 0..num_seqs {
            let seq_len = *seq_lens.get(seq).ok_or_else(|| {
                String::from("paged_attention golden: seq_lens index out of range")
            })? as usize;
            let abs_pos = seq_len - 1;
            let seq_row = seq
                .checked_mul(max_blocks)
                .ok_or_else(|| String::from("paged_attention golden: seq row overflows"))?;
            geometry.attend_token(&tables, &mut out, seq, seq_row, abs_pos, seq_len)?;
        }
    }
    Ok(out)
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
    fn paged_attention_prefill_decode_and_window() {
        let q = [1.0f32, 1.0];
        let k_cache = [0.0f32, 1.0];
        let v_cache = [1.0f32, 2.0];
        let block_table = [0i32];
        let seq_lens = [2u32];
        let query_lens = [2u32];
        let prefill = paged_attention(&PagedAttentionGolden {
            q: &q,
            k_cache: &k_cache,
            v_cache: &v_cache,
            block_table: &block_table,
            seq_lens: &seq_lens,
            query_lens: Some(&query_lens),
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 1,
            block_size: 2,
            softmax_scale: 1.0,
            causal: true,
            sliding_window: None,
        })
        .expect("attention prefill");
        let expected_token1 = (1.0 + 2.0 * 1.0f64.exp()) / (1.0 + 1.0f64.exp());
        assert_close(&prefill, &[1.0, expected_token1], 1e-9);
        let decode_q = [1.0f32];
        let decode = paged_attention(&PagedAttentionGolden {
            q: &decode_q,
            k_cache: &k_cache,
            v_cache: &v_cache,
            block_table: &block_table,
            seq_lens: &seq_lens,
            query_lens: None,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 1,
            block_size: 2,
            softmax_scale: 1.0,
            causal: true,
            sliding_window: None,
        })
        .expect("attention decode");
        assert_close(&decode, &[expected_token1], 1e-9);
        let windowed = paged_attention(&PagedAttentionGolden {
            q: &decode_q,
            k_cache: &k_cache,
            v_cache: &v_cache,
            block_table: &block_table,
            seq_lens: &seq_lens,
            query_lens: None,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 1,
            block_size: 2,
            softmax_scale: 1.0,
            causal: true,
            sliding_window: Some(1),
        })
        .expect("attention windowed");
        assert_close(&windowed, &[2.0], 1e-9);
    }
}
