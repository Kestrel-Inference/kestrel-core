// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_weights::dtype_size_bytes;

use crate::model::StageBatch;
use crate::{DenseConfig, ModelError};

pub struct ValidatedStageBatch {
    pub num_seqs: usize,
    pub logit_rows: usize,
}

pub fn validate_stage_layout(
    config: &DenseConfig,
    start_layer: usize,
    end_layer: usize,
    has_embed: bool,
    has_head: bool,
) -> Result<(), ModelError> {
    if start_layer >= end_layer || end_layer > config.num_hidden_layers {
        return Err(ModelError::Config(format!(
            "invalid stage layer range {start_layer}..{end_layer} for {} layers",
            config.num_hidden_layers
        )));
    }
    let expected_embed = start_layer == 0;
    if has_embed != expected_embed {
        return Err(ModelError::Config(format!(
            "stage layers {start_layer}..{end_layer}: has_embed {has_embed} must be {expected_embed}"
        )));
    }
    let expected_head = end_layer == config.num_hidden_layers;
    if has_head != expected_head {
        return Err(ModelError::Config(format!(
            "stage layers {start_layer}..{end_layer}: has_head {has_head} must be {expected_head}"
        )));
    }
    Ok(())
}

pub fn validate_stage_batch(
    token_count: usize,
    max_context: usize,
    block_size: usize,
    batch: &StageBatch<'_>,
) -> Result<ValidatedStageBatch, ModelError> {
    if token_count == 0 {
        return Err(ModelError::InvalidInput(
            "token count must not be empty".to_string(),
        ));
    }
    if batch.positions.len() != token_count {
        return Err(ModelError::InvalidInput(format!(
            "positions length {} does not match token count {token_count}",
            batch.positions.len()
        )));
    }
    if batch.slot_mapping.len() != token_count {
        return Err(ModelError::InvalidInput(format!(
            "slot_mapping length {} does not match token count {token_count}",
            batch.slot_mapping.len()
        )));
    }
    let num_seqs = batch.seq_lens.len();
    if num_seqs == 0 {
        return Err(ModelError::InvalidInput(
            "seq_lens must not be empty".to_string(),
        ));
    }
    if batch.max_blocks_per_seq == 0 {
        return Err(ModelError::InvalidInput(
            "max_blocks_per_seq must be positive".to_string(),
        ));
    }
    let block_table_len = num_seqs
        .checked_mul(batch.max_blocks_per_seq)
        .ok_or_else(|| {
            ModelError::InvalidInput("block_table length overflows usize".to_string())
        })?;
    if batch.block_table.len() != block_table_len {
        return Err(ModelError::InvalidInput(format!(
            "block_table length {} does not match num_seqs * max_blocks_per_seq {block_table_len}",
            batch.block_table.len()
        )));
    }
    if batch.logit_token_indices.is_empty() {
        return Err(ModelError::InvalidInput(
            "logit_token_indices must not be empty".to_string(),
        ));
    }
    for &row in batch.logit_token_indices {
        let row_index = usize::try_from(row).map_err(|_| {
            ModelError::InvalidInput(format!("logit token index {row} exceeds usize"))
        })?;
        if row_index >= token_count {
            return Err(ModelError::InvalidInput(format!(
                "logit token index {row} out of range for {token_count} tokens"
            )));
        }
    }
    for (token, &position) in batch.positions.iter().enumerate() {
        let position_index = usize::try_from(position)
            .map_err(|_| ModelError::InvalidInput(format!("position {position} exceeds usize")))?;
        if position_index >= max_context {
            return Err(ModelError::InvalidInput(format!(
                "position {position} at token {token} is outside max_context {max_context}"
            )));
        }
    }
    let max_kv_tokens = batch
        .max_blocks_per_seq
        .checked_mul(block_size)
        .ok_or_else(|| ModelError::InvalidInput("max KV tokens overflow usize".to_string()))?;
    validate_seq_lens(batch.seq_lens, max_context, max_kv_tokens)?;

    match batch.query_lens {
        Some(query_lens) => {
            if query_lens.len() != num_seqs {
                return Err(ModelError::InvalidInput(format!(
                    "query_lens length {} does not match num_seqs {num_seqs}",
                    query_lens.len()
                )));
            }
            let mut total_queries = 0u64;
            for (seq, &query_len) in query_lens.iter().enumerate() {
                let seq_len = batch.seq_lens[seq];
                if seq_len < query_len {
                    return Err(ModelError::InvalidInput(format!(
                        "seq {seq} seq_len {seq_len} is smaller than query_len {query_len}"
                    )));
                }
                total_queries =
                    total_queries
                        .checked_add(u64::from(query_len))
                        .ok_or_else(|| {
                            ModelError::InvalidInput("total query length overflows u64".to_string())
                        })?;
            }
            let token_count_u64 = u64::try_from(token_count)
                .map_err(|_| ModelError::InvalidInput("token count exceeds u64".to_string()))?;
            if total_queries != token_count_u64 {
                return Err(ModelError::InvalidInput(format!(
                    "query_lens sum {total_queries} does not match token count {token_count}"
                )));
            }
        }
        None => {
            if token_count != num_seqs {
                return Err(ModelError::InvalidInput(format!(
                    "decode requires token count {token_count} to equal num_seqs {num_seqs}"
                )));
            }
            for (seq, &seq_len) in batch.seq_lens.iter().enumerate() {
                if seq_len == 0 {
                    return Err(ModelError::InvalidInput(format!(
                        "decode seq {seq} has zero seq_len"
                    )));
                }
            }
        }
    }
    Ok(ValidatedStageBatch {
        num_seqs,
        logit_rows: batch.logit_token_indices.len(),
    })
}

fn validate_seq_lens(
    seq_lens: &[u32],
    max_context: usize,
    max_kv_tokens: usize,
) -> Result<(), ModelError> {
    for (seq, &seq_len) in seq_lens.iter().enumerate() {
        let seq_len_usize = usize::try_from(seq_len)
            .map_err(|_| ModelError::InvalidInput(format!("seq_len {seq_len} exceeds usize")))?;
        if seq_len_usize > max_context {
            return Err(ModelError::InvalidInput(format!(
                "seq {seq} seq_len {seq_len} exceeds max_context {max_context}"
            )));
        }
        if seq_len_usize > max_kv_tokens {
            return Err(ModelError::InvalidInput(format!(
                "seq {seq} seq_len {seq_len} exceeds block table capacity {max_kv_tokens}"
            )));
        }
    }
    Ok(())
}

pub fn compute_elem_size(compute_dtype: u32) -> Result<u64, ModelError> {
    if !matches!(
        compute_dtype,
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16
    ) {
        return Err(ModelError::Unsupported(format!(
            "compute dtype {compute_dtype} is not supported; expected F32, F16, or BF16"
        )));
    }
    let size = dtype_size_bytes(compute_dtype).ok_or_else(|| {
        ModelError::Unsupported(format!("compute dtype {compute_dtype} has no element size"))
    })?;
    u64::try_from(size).map_err(|_| ModelError::Backend("element size exceeds u64".to_string()))
}

#[cfg(test)]
mod tests {
    use super::validate_stage_layout;
    use crate::{DenseConfig, ModelError};

    fn config(num_hidden_layers: usize) -> DenseConfig {
        DenseConfig {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 24,
            num_hidden_layers,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: true,
        }
    }

    #[test]
    fn validate_stage_layout_accepts_contiguous_prefix_middle_suffix() {
        let config = config(2);
        assert!(validate_stage_layout(&config, 0, 1, true, false).is_ok());
        assert!(validate_stage_layout(&config, 1, 2, false, true).is_ok());
    }

    #[test]
    fn validate_stage_layout_rejects_bad_ranges_and_flags() {
        let config = config(2);
        for (start, end, has_embed, has_head) in [
            (0, 0, true, false),
            (1, 1, false, true),
            (2, 3, false, true),
            (1, 3, false, true),
            (0, 2, false, true),
            (0, 2, true, false),
            (1, 2, true, true),
            (0, 1, true, true),
            (1, 2, false, false),
        ] {
            let error = validate_stage_layout(&config, start, end, has_embed, has_head)
                .expect_err("invalid stage layout must fail");
            assert!(matches!(error, ModelError::Config(_)));
        }
    }
}
