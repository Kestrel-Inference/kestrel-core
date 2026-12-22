// SPDX-License-Identifier: Apache-2.0

use core::ffi::c_void;

use kestrel_backend::{
    BackendError, Context, ExtensionTable, Plugin, PreparedWeight, Stream, TensorView,
    check_backend_status,
};
use kestrel_backend_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KestrelTensorView, empty_tensor_view,
};

use crate::{
    KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_V1_SIZE, KESTREL_DFLASH2_EXT_VERSION,
    KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED, KestrelDflash2AttentionArgs, KestrelDflash2ConvArgs,
    KestrelDflash2ExtensionV1, KestrelDflash2SelectorArgs,
};

/// Safe mirror of `KestrelDflash2ConvArgs`: grouped dynamic causal convolution
/// over a block-local draft sequence.
#[derive(Debug)]
pub struct Dflash2ConvArgs<'a> {
    pub input: TensorView<'a>,
    pub delta: TensorView<'a>,
    pub base_kernel: TensorView<'a>,
    pub out: TensorView<'a>,
    pub hidden_size: u32,
    pub group_size: u32,
    pub kernel_size: u32,
    pub block_size: u32,
    pub side: u32,
}

/// Safe mirror of `KestrelDflash2AttentionArgs`: sliding-window causal GQA
/// attention over a per-layer ring KV cache. The safe wrapper sends
/// `flags = 0`; call `Dflash2Ops::dflash2_attention_prevalidated` when the
/// caller already guarantees contiguous positions.
#[derive(Debug)]
pub struct Dflash2AttentionArgs<'a> {
    pub q: TensorView<'a>,
    pub k_cache: TensorView<'a>,
    pub v_cache: TensorView<'a>,
    pub out: TensorView<'a>,
    pub positions: TensorView<'a>,
    pub softmax_scale: f32,
    pub window_left: u32,
    pub ring_size: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
}

/// Safe mirror of `KestrelDflash2SelectorArgs`: sequential candidate selector
/// with greedy and inverse-CDF sampling modes. The safe wrapper sends
/// `flags = 0`; call `Dflash2Ops::dflash2_selector_prevalidated` when the
/// caller already guarantees candidate ids, anchor, and uniforms are valid.
#[derive(Debug)]
pub struct Dflash2SelectorArgs<'a> {
    pub hidden_proj: TensorView<'a>,
    pub candidate_ids: TensorView<'a>,
    pub unary_logits: TensorView<'a>,
    pub predecessor_codebook: &'a PreparedWeight,
    pub successor_codebook: &'a PreparedWeight,
    pub out_proposals: TensorView<'a>,
    pub out_q: Option<TensorView<'a>>,
    pub uniforms: Option<TensorView<'a>>,
    pub anchor_id: u32,
    pub temperature: f32,
    pub rows: u32,
    pub topk: u32,
    pub rank: u32,
    pub vocab: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Dflash2Ops {
    table: KestrelDflash2ExtensionV1,
}

impl Dflash2Ops {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_DFLASH2_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table = context.query_extension(extension_name(), KESTREL_DFLASH2_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied = validate_and_copy_dflash2_table(
            table.version(),
            table.raw_vtable_ptr(),
            table.vtable_size(),
        )?;
        Ok(Self { table: copied })
    }

    pub fn dflash2_conv(
        &self,
        context: &Context,
        stream: &Stream,
        args: &Dflash2ConvArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[&args.input, &args.delta, &args.base_kernel, &args.out],
        )?;
        let mut raw = KestrelDflash2ConvArgs::new();
        raw.input = args.input.raw_abi_view();
        raw.delta = args.delta.raw_abi_view();
        raw.base_kernel = args.base_kernel.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.hidden_size = args.hidden_size;
        raw.group_size = args.group_size;
        raw.kernel_size = args.kernel_size;
        raw.block_size = args.block_size;
        raw.side = args.side;
        let call = require_dflash2_fn(self.table.dflash2_conv, "dflash2_conv")?;
        // SAFETY: context/stream and all tensor handles belong to the same live context
        // and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("dflash2_conv", status)
    }

    pub fn dflash2_attention(
        &self,
        context: &Context,
        stream: &Stream,
        args: &Dflash2AttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        self.dflash2_attention_with_flags(context, stream, args, 0)
    }

    /// Sliding-window causal GQA attention with caller-prevalidated positions.
    ///
    /// The caller asserts that `positions[r] == positions[0] + r` for every
    /// row in the block, letting the backend skip its device-to-host positions
    /// validation.
    pub fn dflash2_attention_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &Dflash2AttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        self.dflash2_attention_with_flags(
            context,
            stream,
            args,
            KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED,
        )
    }

    fn dflash2_attention_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &Dflash2AttentionArgs<'_>,
        flags: u32,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.q,
                &args.k_cache,
                &args.v_cache,
                &args.out,
                &args.positions,
            ],
        )?;
        let mut raw = KestrelDflash2AttentionArgs::new();
        raw.flags = flags;
        raw.q = args.q.raw_abi_view();
        raw.k_cache = args.k_cache.raw_abi_view();
        raw.v_cache = args.v_cache.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.positions = args.positions.raw_abi_view();
        raw.softmax_scale = args.softmax_scale;
        raw.window_left = args.window_left;
        raw.ring_size = args.ring_size;
        raw.num_q_heads = args.num_q_heads;
        raw.num_kv_heads = args.num_kv_heads;
        raw.head_dim = args.head_dim;
        raw.block_size = args.block_size;
        let call = require_dflash2_fn(self.table.dflash2_attention, "dflash2_attention")?;
        // SAFETY: context/stream and all tensor handles belong to the same live context
        // and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        match check_backend_status("dflash2_attention", status) {
            Ok(()) => Ok(()),
            Err(error) if flags != 0 && prevalidated_flag_rejected(&error) => {
                raw.flags = 0;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("dflash2_attention", status)
            }
            Err(error) => Err(error),
        }
    }

    pub fn dflash2_selector(
        &self,
        context: &Context,
        stream: &Stream,
        args: &Dflash2SelectorArgs<'_>,
    ) -> Result<(), BackendError> {
        self.dflash2_selector_with_flags(context, stream, args, 0)
    }

    /// Sequential candidate selection with caller-prevalidated inputs.
    ///
    /// The caller asserts that every `candidate_ids` entry is `< vocab`,
    /// `anchor_id < vocab`, and every `uniforms` value used when
    /// `temperature > 0` is finite and in `[0, 1)`, letting the backend skip
    /// its device-to-host input validation.
    pub fn dflash2_selector_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &Dflash2SelectorArgs<'_>,
    ) -> Result<(), BackendError> {
        self.dflash2_selector_with_flags(
            context,
            stream,
            args,
            KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED,
        )
    }

    fn dflash2_selector_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &Dflash2SelectorArgs<'_>,
        flags: u32,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.hidden_proj,
                &args.candidate_ids,
                &args.unary_logits,
                &args.out_proposals,
            ],
        )?;
        if let Some(out_q) = args.out_q.as_ref() {
            context.validate_view(out_q)?;
        }
        if let Some(uniforms) = args.uniforms.as_ref() {
            context.validate_view(uniforms)?;
        }
        context.validate_prepared_weight(args.predecessor_codebook)?;
        context.validate_prepared_weight(args.successor_codebook)?;
        let mut raw = KestrelDflash2SelectorArgs::new();
        raw.flags = flags;
        raw.hidden_proj = args.hidden_proj.raw_abi_view();
        raw.candidate_ids = args.candidate_ids.raw_abi_view();
        raw.unary_logits = args.unary_logits.raw_abi_view();
        raw.predecessor_codebook = args.predecessor_codebook.raw_handle();
        raw.successor_codebook = args.successor_codebook.raw_handle();
        raw.out_proposals = args.out_proposals.raw_abi_view();
        raw.out_q = raw_optional_view(args.out_q.as_ref());
        raw.uniforms = raw_optional_view(args.uniforms.as_ref());
        raw.anchor_id = args.anchor_id;
        raw.temperature = args.temperature;
        raw.rows = args.rows;
        raw.topk = args.topk;
        raw.rank = args.rank;
        raw.vocab = args.vocab;
        let call = require_dflash2_fn(self.table.dflash2_selector, "dflash2_selector")?;
        // SAFETY: context/stream and all tensor/weight handles belong to the same live
        // context and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        match check_backend_status("dflash2_selector", status) {
            Ok(()) => Ok(()),
            Err(error) if flags != 0 && prevalidated_flag_rejected(&error) => {
                raw.flags = 0;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("dflash2_selector", status)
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
    KESTREL_DFLASH2_EXT_NAME
        .to_str()
        .expect("dflash2.ops extension name is valid UTF-8")
}

fn prevalidated_flag_rejected(error: &BackendError) -> bool {
    matches!(
        error,
        BackendError::Status { code, .. }
            if *code == KESTREL_ERR_INVALID_ARG || *code == KESTREL_ERR_UNSUPPORTED
    )
}

fn validate_views(context: &Context, views: &[&TensorView<'_>]) -> Result<(), BackendError> {
    for &view in views {
        context.validate_view(view)?;
    }
    Ok(())
}

fn raw_optional_view(view: Option<&TensorView<'_>>) -> KestrelTensorView {
    match view {
        Some(view) => view.raw_abi_view(),
        None => empty_tensor_view(),
    }
}

fn require_dflash2_fn<T: Copy>(
    function: Option<T>,
    field: &'static str,
) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "dflash2.ops extension is missing function pointer `{field}`"
        ))
    })
}

fn validate_and_copy_dflash2_table(
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
) -> Result<KestrelDflash2ExtensionV1, BackendError> {
    if version != KESTREL_DFLASH2_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "dflash2.ops extension version {version} does not match expected {KESTREL_DFLASH2_EXT_VERSION}"
        )));
    }
    if vtable_size < KESTREL_DFLASH2_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "dflash2.ops extension vtable_size {vtable_size} is smaller than {KESTREL_DFLASH2_EXT_V1_SIZE}"
        )));
    }
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(
            "dflash2.ops extension returned a null vtable pointer",
        ));
    }
    // SAFETY: vtable_size >= KESTREL_DFLASH2_EXT_V1_SIZE (32) guarantees the first
    // struct_size field is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < KESTREL_DFLASH2_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "dflash2.ops extension table struct_size {header_size} is smaller than {KESTREL_DFLASH2_EXT_V1_SIZE}"
        )));
    }
    // SAFETY: the table is at least KESTREL_DFLASH2_EXT_V1_SIZE bytes as validated
    // above; read_unaligned reads a fully initialized v1 prefix.
    let copied = unsafe {
        vtable_ptr
            .cast::<KestrelDflash2ExtensionV1>()
            .read_unaligned()
    };
    if copied.version != KESTREL_DFLASH2_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "dflash2.ops extension table version {} does not match expected {KESTREL_DFLASH2_EXT_VERSION}",
            copied.version
        )));
    }
    for (present, field) in [
        (copied.dflash2_conv.is_some(), "dflash2_conv"),
        (copied.dflash2_attention.is_some(), "dflash2_attention"),
        (copied.dflash2_selector.is_some(), "dflash2_selector"),
    ] {
        if !present {
            return Err(BackendError::abi(format!(
                "dflash2.ops extension table is missing function pointer `{field}`"
            )));
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

    unsafe extern "C" fn stub_conv(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelDflash2ConvArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    unsafe extern "C" fn stub_attention(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelDflash2AttentionArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    unsafe extern "C" fn stub_selector(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelDflash2SelectorArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    fn full_table() -> KestrelDflash2ExtensionV1 {
        let mut table = crate::empty_dflash2_extension_v1();
        table.dflash2_conv = Some(stub_conv);
        table.dflash2_attention = Some(stub_attention);
        table.dflash2_selector = Some(stub_selector);
        table
    }

    #[test]
    fn dflash2_table_copy_validates_header_version_size_and_entries() {
        let table = full_table();
        let pointer = (&table as *const KestrelDflash2ExtensionV1).cast::<c_void>();
        let copied = validate_and_copy_dflash2_table(
            KESTREL_DFLASH2_EXT_VERSION,
            pointer,
            KESTREL_DFLASH2_EXT_V1_SIZE,
        )
        .expect("valid table");
        assert_eq!(copied.struct_size, KESTREL_DFLASH2_EXT_V1_SIZE);
        assert_eq!(copied.version, KESTREL_DFLASH2_EXT_VERSION);
        assert!(copied.dflash2_conv.is_some());
        assert!(copied.dflash2_attention.is_some());
        assert!(copied.dflash2_selector.is_some());

        assert!(matches!(
            validate_and_copy_dflash2_table(0, pointer, KESTREL_DFLASH2_EXT_V1_SIZE),
            Err(BackendError::Abi { .. })
        ));
        assert!(matches!(
            validate_and_copy_dflash2_table(
                KESTREL_DFLASH2_EXT_VERSION,
                pointer,
                KESTREL_DFLASH2_EXT_V1_SIZE - 1
            ),
            Err(BackendError::Abi { .. })
        ));
        assert!(matches!(
            validate_and_copy_dflash2_table(
                KESTREL_DFLASH2_EXT_VERSION,
                std::ptr::null(),
                KESTREL_DFLASH2_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut short_header = full_table();
        short_header.struct_size = KESTREL_DFLASH2_EXT_V1_SIZE - 1;
        let short_pointer = (&short_header as *const KestrelDflash2ExtensionV1).cast::<c_void>();
        assert!(matches!(
            validate_and_copy_dflash2_table(
                KESTREL_DFLASH2_EXT_VERSION,
                short_pointer,
                KESTREL_DFLASH2_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut wrong_table_version = full_table();
        wrong_table_version.version = 2;
        let wrong_pointer =
            (&wrong_table_version as *const KestrelDflash2ExtensionV1).cast::<c_void>();
        assert!(matches!(
            validate_and_copy_dflash2_table(
                KESTREL_DFLASH2_EXT_VERSION,
                wrong_pointer,
                KESTREL_DFLASH2_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut missing = full_table();
        missing.dflash2_selector = None;
        let missing_pointer = (&missing as *const KestrelDflash2ExtensionV1).cast::<c_void>();
        let error = validate_and_copy_dflash2_table(
            KESTREL_DFLASH2_EXT_VERSION,
            missing_pointer,
            KESTREL_DFLASH2_EXT_V1_SIZE,
        )
        .expect_err("missing entry");
        assert!(matches!(error, BackendError::Abi { .. }));
        assert!(error.to_string().contains("dflash2_selector"));
    }

    #[test]
    fn dflash2_flag_constants_match_contract() {
        assert_eq!(KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED, 1 << 1);
        assert_eq!(
            crate::KESTREL_DFLASH2_FLAG_SUPPORTED_MASK,
            KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED
        );
        assert_eq!(KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED & 1, 0);
    }
}
