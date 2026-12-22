// SPDX-License-Identifier: Apache-2.0

use core::ffi::c_void;

use kestrel_backend::{
    BackendError, Context, ExtensionTable, Plugin, Stream, TensorView, check_backend_status,
};

use crate::{
    KESTREL_QSA_INDEXER_FLAG_INTERLEAVED, KESTREL_QSA_INDEXER_FLAG_STATE_ONLY,
    KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED, KESTREL_QWEN4_QSA_EXT_NAME,
    KESTREL_QWEN4_QSA_EXT_V1_SIZE, KESTREL_QWEN4_QSA_EXT_VERSION, KestrelQsaAttentionArgs,
    KestrelQsaIndexerArgs, KestrelQwen4QsaExtensionV1, prevalidated_flag_rejected,
};

/// Safe mirror of `KestrelQsaIndexerArgs`: sparse QSA indexer state update,
/// score top-k selection, and selected-token output.
#[derive(Debug)]
pub struct QsaIndexerArgs<'a> {
    pub q: TensorView<'a>,
    pub k_raw: TensorView<'a>,
    pub k_norm: TensorView<'a>,
    pub positions: TensorView<'a>,
    pub cos_sin_cache: TensorView<'a>,
    pub seq_slots: TensorView<'a>,
    pub seq_lens: TensorView<'a>,
    pub query_lens: TensorView<'a>,
    pub pooled_keys: TensorView<'a>,
    pub tail_keys: TensorView<'a>,
    pub tail_group_start_pos: TensorView<'a>,
    pub selected_out: TensorView<'a>,
    pub eps: f32,
    pub rotary_dim: u32,
    pub num_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub compress_ratio: u32,
    pub budget: u32,
    pub interleaved: bool,
}

/// Safe mirror of `KestrelQsaAttentionArgs`: sparse QSA paged attention over
/// per-query selected KV positions.
#[derive(Debug)]
pub struct QsaAttentionArgs<'a> {
    pub q: TensorView<'a>,
    pub k_cache: TensorView<'a>,
    pub v_cache: TensorView<'a>,
    pub out: TensorView<'a>,
    pub block_table: TensorView<'a>,
    pub seq_lens: TensorView<'a>,
    pub query_lens: TensorView<'a>,
    pub selected_indices: TensorView<'a>,
    pub softmax_scale: f32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4QsaOps {
    table: KestrelQwen4QsaExtensionV1,
}

impl Qwen4QsaOps {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_QWEN4_QSA_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table = context.query_extension(extension_name(), KESTREL_QWEN4_QSA_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied = validate_and_copy_qsa_table(
            table.version(),
            table.raw_vtable_ptr(),
            table.vtable_size(),
        )?;
        Ok(Self { table: copied })
    }

    pub fn qsa_indexer(
        &self,
        context: &Context,
        stream: &Stream,
        args: &QsaIndexerArgs<'_>,
    ) -> Result<(), BackendError> {
        self.qsa_indexer_with_flags(context, stream, args, false, false)
    }

    /// Sparse QSA indexer with caller-prevalidated metadata.
    ///
    /// The caller asserts every `positions` entry is `< cos_sin_cache.shape[0]`,
    /// `seq_slots` entries are `< pooled_keys.shape[0]` and distinct, each
    /// sequence has `query_len <= seq_len` with `query_lens` summing to `q.shape[0]`,
    /// `floor(seq_len / compress_ratio) <= pooled_keys.shape[1]`, and
    /// `tail_group_start_pos[slot] < cos_sin_cache.shape[0]` whenever the prior
    /// tail is nonempty. Backends that reject the prevalidated flag bit retry
    /// once with that bit cleared.
    pub fn qsa_indexer_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &QsaIndexerArgs<'_>,
    ) -> Result<(), BackendError> {
        self.qsa_indexer_with_flags(context, stream, args, true, false)
    }

    /// State-only QSA indexer update: updates pooled/tail indexer state while
    /// skipping score top-k selection and the selected-token output.
    pub fn qsa_indexer_state_only(
        &self,
        context: &Context,
        stream: &Stream,
        args: &QsaIndexerArgs<'_>,
    ) -> Result<(), BackendError> {
        self.qsa_indexer_with_flags(context, stream, args, false, true)
    }

    /// State-only QSA indexer with caller-prevalidated metadata (see
    /// [`Self::qsa_indexer_prevalidated`]).
    pub fn qsa_indexer_state_only_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &QsaIndexerArgs<'_>,
    ) -> Result<(), BackendError> {
        self.qsa_indexer_with_flags(context, stream, args, true, true)
    }

    fn qsa_indexer_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &QsaIndexerArgs<'_>,
        prevalidated: bool,
        state_only: bool,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.q,
                &args.k_raw,
                &args.k_norm,
                &args.positions,
                &args.cos_sin_cache,
                &args.seq_slots,
                &args.seq_lens,
                &args.query_lens,
                &args.pooled_keys,
                &args.tail_keys,
                &args.tail_group_start_pos,
                &args.selected_out,
            ],
        )?;
        let mut raw = KestrelQsaIndexerArgs::new();
        raw.q = args.q.raw_abi_view();
        raw.k_raw = args.k_raw.raw_abi_view();
        raw.k_norm = args.k_norm.raw_abi_view();
        raw.positions = args.positions.raw_abi_view();
        raw.cos_sin_cache = args.cos_sin_cache.raw_abi_view();
        raw.seq_slots = args.seq_slots.raw_abi_view();
        raw.seq_lens = args.seq_lens.raw_abi_view();
        raw.query_lens = args.query_lens.raw_abi_view();
        raw.pooled_keys = args.pooled_keys.raw_abi_view();
        raw.tail_keys = args.tail_keys.raw_abi_view();
        raw.tail_group_start_pos = args.tail_group_start_pos.raw_abi_view();
        raw.selected_out = args.selected_out.raw_abi_view();
        raw.eps = args.eps;
        raw.rotary_dim = args.rotary_dim;
        raw.num_heads = args.num_heads;
        raw.kv_heads = args.kv_heads;
        raw.head_dim = args.head_dim;
        raw.compress_ratio = args.compress_ratio;
        raw.budget = args.budget;
        raw.flags = if args.interleaved {
            KESTREL_QSA_INDEXER_FLAG_INTERLEAVED
        } else {
            0
        };
        if prevalidated {
            raw.flags |= KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
        }
        if state_only {
            raw.flags |= KESTREL_QSA_INDEXER_FLAG_STATE_ONLY;
        }
        let call = require_qsa_fn(self.table.qsa_indexer, "qsa_indexer")?;
        // SAFETY: context/stream and all tensor handles belong to the same live context
        // and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        let result = check_backend_status("qsa_indexer", status);
        if !prevalidated {
            return result;
        }
        match result {
            Ok(()) => Ok(()),
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags &= !KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("qsa_indexer", status)
            }
            Err(error) => Err(error),
        }
    }

    pub fn qsa_attention(
        &self,
        context: &Context,
        stream: &Stream,
        args: &QsaAttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        self.qsa_attention_with_flags(context, stream, args, false)
    }

    /// Sparse QSA paged attention with caller-prevalidated metadata.
    ///
    /// The caller asserts, for every sequence, `query_len <= seq_len`,
    /// `query_lens` sum to `q.shape[0]`, `seq_len <= block_table.shape[1] *
    /// block_size`, and every block-table entry used by `seq_len` is in
    /// `[0, k_cache.shape[0])`. Backends that reject the prevalidated flag bit
    /// retry once with `flags = 0`.
    pub fn qsa_attention_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &QsaAttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        self.qsa_attention_with_flags(context, stream, args, true)
    }

    fn qsa_attention_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &QsaAttentionArgs<'_>,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.q,
                &args.k_cache,
                &args.v_cache,
                &args.out,
                &args.block_table,
                &args.seq_lens,
                &args.query_lens,
                &args.selected_indices,
            ],
        )?;
        let mut raw = KestrelQsaAttentionArgs::new();
        raw.q = args.q.raw_abi_view();
        raw.k_cache = args.k_cache.raw_abi_view();
        raw.v_cache = args.v_cache.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.block_table = args.block_table.raw_abi_view();
        raw.seq_lens = args.seq_lens.raw_abi_view();
        raw.query_lens = args.query_lens.raw_abi_view();
        raw.selected_indices = args.selected_indices.raw_abi_view();
        raw.softmax_scale = args.softmax_scale;
        raw.num_q_heads = args.num_q_heads;
        raw.num_kv_heads = args.num_kv_heads;
        raw.head_dim = args.head_dim;
        raw.block_size = args.block_size;
        if prevalidated {
            raw.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
        }
        let call = require_qsa_fn(self.table.qsa_attention, "qsa_attention")?;
        // SAFETY: context/stream and all tensor handles belong to the same live context
        // and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        let result = check_backend_status("qsa_attention", status);
        if !prevalidated {
            return result;
        }
        match result {
            Ok(()) => Ok(()),
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags = 0;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("qsa_attention", status)
            }
            Err(error) => Err(error),
        }
    }
}

#[allow(
    clippy::expect_used,
    reason = "The ABI extension name is a static ASCII C string"
)]
fn extension_name() -> &'static str {
    KESTREL_QWEN4_QSA_EXT_NAME
        .to_str()
        .expect("qwen4.qsa.ops extension name is valid UTF-8")
}

fn validate_views(context: &Context, views: &[&TensorView<'_>]) -> Result<(), BackendError> {
    for &view in views {
        context.validate_view(view)?;
    }
    Ok(())
}

fn require_qsa_fn<T: Copy>(function: Option<T>, field: &'static str) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "qwen4.qsa.ops extension is missing function pointer `{field}`"
        ))
    })
}

fn validate_and_copy_qsa_table(
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
) -> Result<KestrelQwen4QsaExtensionV1, BackendError> {
    if version != KESTREL_QWEN4_QSA_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "qwen4.qsa.ops extension version {version} does not match expected {KESTREL_QWEN4_QSA_EXT_VERSION}"
        )));
    }
    if vtable_size < KESTREL_QWEN4_QSA_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "qwen4.qsa.ops extension vtable_size {vtable_size} is smaller than {KESTREL_QWEN4_QSA_EXT_V1_SIZE}"
        )));
    }
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(
            "qwen4.qsa.ops extension returned a null vtable pointer",
        ));
    }
    // SAFETY: vtable_size >= KESTREL_QWEN4_QSA_EXT_V1_SIZE (24) guarantees the first
    // struct_size field is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < KESTREL_QWEN4_QSA_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "qwen4.qsa.ops extension table struct_size {header_size} is smaller than {KESTREL_QWEN4_QSA_EXT_V1_SIZE}"
        )));
    }
    // SAFETY: the table is at least KESTREL_QWEN4_QSA_EXT_V1_SIZE bytes as validated
    // above; read_unaligned reads a fully initialized v1 prefix.
    let copied = unsafe {
        vtable_ptr
            .cast::<KestrelQwen4QsaExtensionV1>()
            .read_unaligned()
    };
    if copied.version != KESTREL_QWEN4_QSA_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "qwen4.qsa.ops extension table version {} does not match expected {KESTREL_QWEN4_QSA_EXT_VERSION}",
            copied.version
        )));
    }
    for (present, field) in [
        (copied.qsa_indexer.is_some(), "qsa_indexer"),
        (copied.qsa_attention.is_some(), "qsa_attention"),
    ] {
        if !present {
            return Err(BackendError::abi(format!(
                "qwen4.qsa.ops extension table is missing function pointer `{field}`"
            )));
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

    unsafe extern "C" fn stub_indexer(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelQsaIndexerArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    unsafe extern "C" fn stub_attention(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelQsaAttentionArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    #[test]
    fn qsa_table_copy_validates_header_version_size_and_entries() {
        let mut table = crate::empty_qwen4_qsa_extension_v1();
        table.qsa_indexer = Some(stub_indexer);
        table.qsa_attention = Some(stub_attention);
        let pointer = (&table as *const KestrelQwen4QsaExtensionV1).cast::<c_void>();
        let copied = validate_and_copy_qsa_table(
            KESTREL_QWEN4_QSA_EXT_VERSION,
            pointer,
            KESTREL_QWEN4_QSA_EXT_V1_SIZE,
        )
        .expect("valid table");
        assert_eq!(copied.struct_size, KESTREL_QWEN4_QSA_EXT_V1_SIZE);
        assert_eq!(copied.version, KESTREL_QWEN4_QSA_EXT_VERSION);
        assert!(copied.qsa_indexer.is_some());
        assert!(copied.qsa_attention.is_some());

        assert!(matches!(
            validate_and_copy_qsa_table(0, pointer, KESTREL_QWEN4_QSA_EXT_V1_SIZE),
            Err(BackendError::Abi { .. })
        ));
        assert!(matches!(
            validate_and_copy_qsa_table(
                KESTREL_QWEN4_QSA_EXT_VERSION,
                pointer,
                KESTREL_QWEN4_QSA_EXT_V1_SIZE - 1
            ),
            Err(BackendError::Abi { .. })
        ));
        assert!(matches!(
            validate_and_copy_qsa_table(
                KESTREL_QWEN4_QSA_EXT_VERSION,
                std::ptr::null(),
                KESTREL_QWEN4_QSA_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut short_header = crate::empty_qwen4_qsa_extension_v1();
        short_header.struct_size = KESTREL_QWEN4_QSA_EXT_V1_SIZE - 1;
        let short_pointer = (&short_header as *const KestrelQwen4QsaExtensionV1).cast::<c_void>();
        assert!(matches!(
            validate_and_copy_qsa_table(
                KESTREL_QWEN4_QSA_EXT_VERSION,
                short_pointer,
                KESTREL_QWEN4_QSA_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut missing = crate::empty_qwen4_qsa_extension_v1();
        missing.qsa_attention = Some(stub_attention);
        let missing_pointer = (&missing as *const KestrelQwen4QsaExtensionV1).cast::<c_void>();
        let error = validate_and_copy_qsa_table(
            KESTREL_QWEN4_QSA_EXT_VERSION,
            missing_pointer,
            KESTREL_QWEN4_QSA_EXT_V1_SIZE,
        )
        .expect_err("missing qsa_indexer");
        assert!(matches!(error, BackendError::Abi { .. }));
        assert!(error.to_string().contains("qsa_indexer"));
    }
}
