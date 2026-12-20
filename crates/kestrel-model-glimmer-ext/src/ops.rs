// SPDX-License-Identifier: Apache-2.0

use core::ffi::c_void;

use kestrel_backend::{
    BackendError, Context, ExtensionTable, Plugin, Stream, TensorView, check_backend_status,
};
use kestrel_backend_abi::{KestrelTensorView, empty_tensor_view};

use crate::{
    KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL, KESTREL_GLIMMER_EXT_NAME, KESTREL_GLIMMER_EXT_V1_SIZE,
    KESTREL_GLIMMER_EXT_VERSION, KestrelGlimmerExtensionV1, KestrelGlimmerKvWriteQuantArgs,
    KestrelGlimmerLogitSoftcapArgs, KestrelGlimmerPagedAttentionQuantArgs,
};

#[derive(Debug)]
pub struct LogitSoftcapArgs<'a> {
    pub input: TensorView<'a>,
    pub out: TensorView<'a>,
    pub cap: f32,
    pub multiplier: f32,
}

#[derive(Debug)]
pub struct KvWriteQuantArgs<'a> {
    pub k: TensorView<'a>,
    pub v: TensorView<'a>,
    pub k_cache: TensorView<'a>,
    pub v_cache: TensorView<'a>,
    pub slot_mapping: TensorView<'a>,
    pub num_tokens: u32,
    pub num_blocks: u32,
    pub block_size: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub quant_kind: u32,
}

#[derive(Debug)]
pub struct PagedAttentionQuantArgs<'a> {
    pub q: TensorView<'a>,
    pub k_cache: TensorView<'a>,
    pub v_cache: TensorView<'a>,
    pub out: TensorView<'a>,
    pub block_table: TensorView<'a>,
    pub seq_lens: TensorView<'a>,
    pub query_lens: Option<TensorView<'a>>,
    pub softmax_scale: f32,
    pub sliding_window: i32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub num_blocks: u32,
    pub quant_kind: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct GlimmerOps {
    table: KestrelGlimmerExtensionV1,
}

impl GlimmerOps {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_GLIMMER_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table = context.query_extension(extension_name(), KESTREL_GLIMMER_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied =
            validate_and_copy_table(table.version(), table.raw_vtable_ptr(), table.vtable_size())?;
        Ok(Self { table: copied })
    }

    pub fn logit_softcap(
        &self,
        context: &Context,
        stream: &Stream,
        args: &LogitSoftcapArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(context, &[&args.input, &args.out])?;
        let mut raw = KestrelGlimmerLogitSoftcapArgs::new();
        raw.input = args.input.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.cap = args.cap;
        raw.multiplier = args.multiplier;
        let call = require_fn(self.table.logit_softcap, "logit_softcap")?;
        // SAFETY: context/stream and both tensor handles belong to the same live
        // context and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("logit_softcap", status)
    }

    pub fn kv_write_quant(
        &self,
        context: &Context,
        stream: &Stream,
        args: &KvWriteQuantArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.k,
                &args.v,
                &args.k_cache,
                &args.v_cache,
                &args.slot_mapping,
            ],
        )?;
        let mut raw = KestrelGlimmerKvWriteQuantArgs::new();
        raw.k = args.k.raw_abi_view();
        raw.v = args.v.raw_abi_view();
        raw.k_cache = args.k_cache.raw_abi_view();
        raw.v_cache = args.v_cache.raw_abi_view();
        raw.slot_mapping = args.slot_mapping.raw_abi_view();
        raw.num_tokens = args.num_tokens;
        raw.num_blocks = args.num_blocks;
        raw.block_size = args.block_size;
        raw.num_kv_heads = args.num_kv_heads;
        raw.head_dim = args.head_dim;
        raw.quant_kind = args.quant_kind;
        let call = require_fn(self.table.kv_write_quant, "kv_write_quant")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("kv_write_quant", status)
    }

    pub fn paged_attention_quant(
        &self,
        context: &Context,
        stream: &Stream,
        args: &PagedAttentionQuantArgs<'_>,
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
            ],
        )?;
        if let Some(query_lens) = args.query_lens.as_ref() {
            context.validate_view(query_lens)?;
        }
        let mut raw = KestrelGlimmerPagedAttentionQuantArgs::new();
        raw.flags = KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL;
        raw.q = args.q.raw_abi_view();
        raw.k_cache = args.k_cache.raw_abi_view();
        raw.v_cache = args.v_cache.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.block_table = args.block_table.raw_abi_view();
        raw.seq_lens = args.seq_lens.raw_abi_view();
        raw.query_lens = raw_optional_view(args.query_lens.as_ref());
        raw.softmax_scale = args.softmax_scale;
        raw.sliding_window = args.sliding_window;
        raw.num_q_heads = args.num_q_heads;
        raw.num_kv_heads = args.num_kv_heads;
        raw.head_dim = args.head_dim;
        raw.block_size = args.block_size;
        raw.num_blocks = args.num_blocks;
        raw.quant_kind = args.quant_kind;
        let call = require_fn(self.table.paged_attention_quant, "paged_attention_quant")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("paged_attention_quant", status)
    }
}

#[allow(
    clippy::expect_used,
    reason = "The ABI extension name is a static ASCII C string"
)]
fn extension_name() -> &'static str {
    KESTREL_GLIMMER_EXT_NAME
        .to_str()
        .expect("glimmer.ops extension name is valid UTF-8")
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

fn require_fn<T: Copy>(function: Option<T>, field: &'static str) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "glimmer.ops extension is missing function pointer `{field}`"
        ))
    })
}

pub(super) fn validate_and_copy_table(
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
) -> Result<KestrelGlimmerExtensionV1, BackendError> {
    if version != KESTREL_GLIMMER_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "glimmer.ops extension version {version} does not match expected {KESTREL_GLIMMER_EXT_VERSION}"
        )));
    }
    if vtable_size < KESTREL_GLIMMER_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "glimmer.ops extension vtable_size {vtable_size} is smaller than {KESTREL_GLIMMER_EXT_V1_SIZE}"
        )));
    }
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(
            "glimmer.ops extension returned a null vtable pointer",
        ));
    }
    // SAFETY: vtable_size >= KESTREL_GLIMMER_EXT_V1_SIZE (32) guarantees the
    // first struct_size field is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < KESTREL_GLIMMER_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "glimmer.ops extension table struct_size {header_size} is smaller than {KESTREL_GLIMMER_EXT_V1_SIZE}"
        )));
    }
    // SAFETY: the table is at least KESTREL_GLIMMER_EXT_V1_SIZE bytes as validated
    // above; read_unaligned reads a fully initialized v1 table.
    let copied = unsafe {
        vtable_ptr
            .cast::<KestrelGlimmerExtensionV1>()
            .read_unaligned()
    };
    if copied.version != KESTREL_GLIMMER_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "glimmer.ops extension table version {} does not match expected {KESTREL_GLIMMER_EXT_VERSION}",
            copied.version
        )));
    }
    for (present, field) in [
        (copied.logit_softcap.is_some(), "logit_softcap"),
        (copied.kv_write_quant.is_some(), "kv_write_quant"),
        (
            copied.paged_attention_quant.is_some(),
            "paged_attention_quant",
        ),
    ] {
        if !present {
            return Err(BackendError::abi(format!(
                "glimmer.ops extension table is missing function pointer `{field}`"
            )));
        }
    }
    Ok(copied)
}
