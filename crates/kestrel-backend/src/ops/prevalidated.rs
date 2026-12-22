// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{
    KESTREL_ATTENTION_FLAG_CAUSAL, KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED,
    KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED,
    KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED, KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED,
    KESTREL_ROPE_FLAG_INTERLEAVED, KestrelAttentionArgs, KestrelEmbeddingArgs, KestrelKvWriteArgs,
    KestrelRopeArgs,
};

use super::{
    Context, EmbeddingArgs, KvCacheWriteArgs, PagedAttentionArgs, RopeArgs, check_status,
    raw_optional, require_fn,
};
use crate::error::BackendError;
use crate::handles::Stream;

/// Returns whether a backend rejected an opt-in prevalidated flag bit (or a
/// shape unsupported by its prevalidated path); wrappers then retry with the
/// bit cleared so backends without the feature keep working.
fn prevalidated_flag_rejected(error: &BackendError) -> bool {
    matches!(
        error,
        BackendError::Status { code, .. }
            if *code == KESTREL_ERR_INVALID_ARG || *code == KESTREL_ERR_UNSUPPORTED
    )
}

impl Context {
    pub fn embedding_lookup(
        &self,
        stream: &Stream,
        args: &EmbeddingArgs<'_>,
    ) -> Result<(), BackendError> {
        self.embedding_lookup_with_flags(stream, args, false)
    }

    /// Embedding lookup with caller-prevalidated token ids.
    ///
    /// The caller asserts every `token_ids` entry is `< weight.rows`. Backends
    /// that reject the prevalidated flag bit retry once with it cleared.
    pub fn embedding_lookup_prevalidated(
        &self,
        stream: &Stream,
        args: &EmbeddingArgs<'_>,
    ) -> Result<(), BackendError> {
        self.embedding_lookup_with_flags(stream, args, true)
    }

    fn embedding_lookup_with_flags(
        &self,
        stream: &Stream,
        args: &EmbeddingArgs<'_>,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_prepared_weight(args.weight)?;
        self.validate_view(&args.token_ids)?;
        self.validate_view(&args.out)?;
        let mut raw = KestrelEmbeddingArgs::new();
        raw.weight = args.weight.raw();
        raw.token_ids = args.token_ids.raw();
        raw.out = args.out.raw();
        if prevalidated {
            raw.flags = KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED;
        }
        let call = require_fn(self.inner.api().embedding_lookup, "embedding_lookup")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        let result = check_status("embedding_lookup", status);
        if !prevalidated {
            return result;
        }
        match result {
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags = 0;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
                check_status("embedding_lookup", status)
            }
            other => other,
        }
    }

    pub fn rope(&self, stream: &Stream, args: &RopeArgs<'_>) -> Result<(), BackendError> {
        self.rope_with_flags(stream, args, false)
    }

    /// RoPE with caller-prevalidated `positions` entries.
    ///
    /// The caller asserts every `positions` entry is `< cos_sin_cache.shape[0]`.
    /// Backends that reject the prevalidated flag bit retry once with it cleared.
    pub fn rope_prevalidated(
        &self,
        stream: &Stream,
        args: &RopeArgs<'_>,
    ) -> Result<(), BackendError> {
        self.rope_with_flags(stream, args, true)
    }

    fn rope_with_flags(
        &self,
        stream: &Stream,
        args: &RopeArgs<'_>,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.q)?;
        self.validate_optional_view(args.k.as_ref())?;
        self.validate_view(&args.positions)?;
        self.validate_view(&args.cos_sin_cache)?;
        let mut raw = KestrelRopeArgs::new();
        raw.q = args.q.raw();
        raw.k = raw_optional(args.k.as_ref());
        raw.positions = args.positions.raw();
        raw.cos_sin_cache = args.cos_sin_cache.raw();
        raw.rotary_dim = args.rotary_dim;
        raw.flags = if args.interleaved {
            KESTREL_ROPE_FLAG_INTERLEAVED
        } else {
            0
        };
        if prevalidated {
            raw.flags |= KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED;
        }
        let call = require_fn(self.inner.api().rope, "rope")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        let result = check_status("rope", status);
        if !prevalidated {
            return result;
        }
        match result {
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags &= !KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
                check_status("rope", status)
            }
            other => other,
        }
    }

    pub fn kv_cache_write(
        &self,
        stream: &Stream,
        args: &KvCacheWriteArgs<'_>,
    ) -> Result<(), BackendError> {
        self.kv_cache_write_with_flags(stream, args, false)
    }

    /// KV cache write with caller-prevalidated `slot_mapping` entries.
    ///
    /// The caller asserts every non-negative `slot_mapping` entry is
    /// `< num_blocks * block_size`. Backends that reject the prevalidated flag
    /// bit retry once with it cleared.
    pub fn kv_cache_write_prevalidated(
        &self,
        stream: &Stream,
        args: &KvCacheWriteArgs<'_>,
    ) -> Result<(), BackendError> {
        self.kv_cache_write_with_flags(stream, args, true)
    }

    fn kv_cache_write_with_flags(
        &self,
        stream: &Stream,
        args: &KvCacheWriteArgs<'_>,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.k_cache)?;
        self.validate_view(&args.v_cache)?;
        self.validate_view(&args.k)?;
        self.validate_view(&args.v)?;
        self.validate_view(&args.slot_mapping)?;
        let mut raw = KestrelKvWriteArgs::new();
        raw.k_cache = args.k_cache.raw();
        raw.v_cache = args.v_cache.raw();
        raw.k = args.k.raw();
        raw.v = args.v.raw();
        raw.slot_mapping = args.slot_mapping.raw();
        if prevalidated {
            raw.flags = KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED;
        }
        let call = require_fn(self.inner.api().kv_cache_write, "kv_cache_write")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        let result = check_status("kv_cache_write", status);
        if !prevalidated {
            return result;
        }
        match result {
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags = 0;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
                check_status("kv_cache_write", status)
            }
            other => other,
        }
    }

    pub fn paged_attention_prefill(
        &self,
        stream: &Stream,
        args: &PagedAttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        self.attention_with_flags(stream, args, false, false)
    }

    /// Paged attention prefill with caller-prevalidated KV metadata.
    ///
    /// The caller asserts every sequence's `query_len <= seq_len`, sequence
    /// lengths fit the block table, `query_lens` sum to `num_tokens`, and all
    /// block-table entries used by `seq_len` are in range. Backends that reject
    /// the prevalidated flag bit retry once with it cleared.
    pub fn paged_attention_prefill_prevalidated(
        &self,
        stream: &Stream,
        args: &PagedAttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        self.attention_with_flags(stream, args, false, true)
    }

    pub fn paged_attention_decode(
        &self,
        stream: &Stream,
        args: &PagedAttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        self.attention_with_flags(stream, args, true, false)
    }

    /// Paged attention decode with caller-prevalidated KV metadata.
    ///
    /// The caller asserts `num_tokens == num_seqs`, every `seq_len` is positive
    /// and fits the block table, and all block-table entries used by `seq_len`
    /// are in range. Backends that reject the prevalidated flag bit retry once
    /// with it cleared.
    pub fn paged_attention_decode_prevalidated(
        &self,
        stream: &Stream,
        args: &PagedAttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        self.attention_with_flags(stream, args, true, true)
    }

    fn attention_with_flags(
        &self,
        stream: &Stream,
        args: &PagedAttentionArgs<'_>,
        decode: bool,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        let mut raw = self.prepare_attention_args(stream, args)?;
        if prevalidated {
            raw.flags |= KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED;
        }
        let (call, operation) = if decode {
            (
                require_fn(
                    self.inner.api().paged_attention_decode,
                    "paged_attention_decode",
                )?,
                "paged_attention_decode",
            )
        } else {
            (
                require_fn(
                    self.inner.api().paged_attention_prefill,
                    "paged_attention_prefill",
                )?,
                "paged_attention_prefill",
            )
        };
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        let result = check_status(operation, status);
        if !prevalidated {
            return result;
        }
        match result {
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags &= !KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
                check_status(operation, status)
            }
            other => other,
        }
    }

    fn prepare_attention_args(
        &self,
        stream: &Stream,
        args: &PagedAttentionArgs<'_>,
    ) -> Result<KestrelAttentionArgs, BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.q)?;
        self.validate_view(&args.k_cache)?;
        self.validate_view(&args.v_cache)?;
        self.validate_view(&args.out)?;
        self.validate_view(&args.block_table)?;
        self.validate_view(&args.seq_lens)?;
        self.validate_optional_view(args.query_lens.as_ref())?;
        let mut raw = KestrelAttentionArgs::new();
        raw.q = args.q.raw();
        raw.k_cache = args.k_cache.raw();
        raw.v_cache = args.v_cache.raw();
        raw.out = args.out.raw();
        raw.block_table = args.block_table.raw();
        raw.seq_lens = args.seq_lens.raw();
        raw.query_lens = raw_optional(args.query_lens.as_ref());
        raw.softmax_scale = args.softmax_scale;
        raw.sliding_window = args.sliding_window;
        raw.num_q_heads = args.num_q_heads;
        raw.num_kv_heads = args.num_kv_heads;
        raw.head_dim = args.head_dim;
        raw.block_size = args.block_size;
        raw.flags = if args.causal {
            KESTREL_ATTENTION_FLAG_CAUSAL
        } else {
            0
        };
        Ok(raw)
    }
}
