// SPDX-License-Identifier: Apache-2.0

use core::ffi::c_void;

use kestrel_backend::{
    BackendError, Context, ExtensionTable, Plugin, PreparedWeight, Stream, TensorView,
    check_backend_status,
};
use kestrel_backend_abi::{KestrelPreparedWeight, KestrelTensorView, empty_tensor_view};

use crate::{
    KESTREL_GDN_FLAG_SIGMOID_GATE, KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED,
    KESTREL_QWEN4_OPS_EXT_NAME, KESTREL_QWEN4_OPS_EXT_V1_SIZE, KESTREL_QWEN4_OPS_EXT_VERSION,
    KestrelGdnCoreArgs, KestrelHyperConnectionPostArgs, KestrelHyperConnectionPreArgs,
    KestrelPleEmbeddedArgs, KestrelPleForwardArgs, KestrelQwen4OpsExtensionV1,
    prevalidated_flag_rejected,
};

#[derive(Debug)]
pub struct GdnCoreArgs<'a> {
    pub qkv: TensorView<'a>,
    pub z: TensorView<'a>,
    pub b: TensorView<'a>,
    pub a: TensorView<'a>,
    pub conv_weight: TensorView<'a>,
    pub dt_bias: TensorView<'a>,
    pub a_log: TensorView<'a>,
    pub norm_weight: TensorView<'a>,
    pub out: TensorView<'a>,
    pub conv_state: TensorView<'a>,
    pub ssm_state: TensorView<'a>,
    pub seq_slots: TensorView<'a>,
    pub query_lens: TensorView<'a>,
    pub rms_eps: f32,
    pub l2norm_eps: f32,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
    pub sigmoid_gate: bool,
}

#[derive(Debug)]
pub struct HyperConnectionPreArgs<'a> {
    pub input: TensorView<'a>,
    pub norm_weight: TensorView<'a>,
    pub down_weight: &'a PreparedWeight,
    pub up_weight: &'a PreparedWeight,
    pub inject_weight: Option<&'a PreparedWeight>,
    pub mixed_out: TensorView<'a>,
    pub inject_out: Option<TensorView<'a>>,
    pub eps: f32,
    pub hc_count: u32,
    pub hidden_size: u32,
    pub lowrank: u32,
}

#[derive(Debug)]
pub struct HyperConnectionPostArgs<'a> {
    pub residual: TensorView<'a>,
    pub block_out: TensorView<'a>,
    pub inject_w: TensorView<'a>,
    pub out: TensorView<'a>,
    pub hc_count: u32,
    pub hidden_size: u32,
}

#[derive(Debug)]
pub struct PleForwardArgs<'a> {
    pub hyper: TensorView<'a>,
    pub ngram_rows: TensorView<'a>,
    pub key_weight: &'a PreparedWeight,
    pub value_weight: &'a PreparedWeight,
    pub table_weight: &'a PreparedWeight,
    pub norm_key: TensorView<'a>,
    pub norm_query: TensorView<'a>,
    pub norm_conv: TensorView<'a>,
    pub conv_weight: TensorView<'a>,
    pub out: TensorView<'a>,
    pub conv_state: TensorView<'a>,
    pub seq_slots: TensorView<'a>,
    pub query_lens: TensorView<'a>,
    pub eps: f32,
    pub hc_count: u32,
    pub hidden_size: u32,
    pub ngram_heads: u32,
    pub head_dim_per_ngram: u32,
    pub ple_conv_kernel: u32,
    pub conv_dilation: u32,
}

#[derive(Debug)]
pub struct PleEmbeddedArgs<'a> {
    pub hyper: TensorView<'a>,
    pub embeddings: TensorView<'a>,
    pub key_weight: &'a PreparedWeight,
    pub value_weight: &'a PreparedWeight,
    pub norm_key: TensorView<'a>,
    pub norm_query: TensorView<'a>,
    pub norm_conv: TensorView<'a>,
    pub conv_weight: TensorView<'a>,
    pub out: TensorView<'a>,
    pub conv_state: TensorView<'a>,
    pub seq_slots: TensorView<'a>,
    pub query_lens: TensorView<'a>,
    pub eps: f32,
    pub hc_count: u32,
    pub hidden_size: u32,
    pub ple_embed_dim: u32,
    pub ple_conv_kernel: u32,
    pub conv_dilation: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4Ops {
    table: KestrelQwen4OpsExtensionV1,
}

impl Qwen4Ops {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_QWEN4_OPS_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table = context.query_extension(extension_name(), KESTREL_QWEN4_OPS_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied = validate_and_copy_ops_table(
            table.version(),
            table.raw_vtable_ptr(),
            table.vtable_size(),
        )?;
        Ok(Self { table: copied })
    }

    pub fn gdn_core(
        &self,
        context: &Context,
        stream: &Stream,
        args: &GdnCoreArgs<'_>,
    ) -> Result<(), BackendError> {
        self.gdn_core_with_flags(context, stream, args, false)
    }

    /// GatedDeltaNet core with caller-prevalidated `seq_slots`/`query_lens`.
    ///
    /// The caller asserts each `seq_slots` entry is `< conv_state.shape[0]`,
    /// entries are distinct, and `query_lens` sum to `qkv.shape[0]`. Backends
    /// that reject the prevalidated flag bit retry once with that bit cleared.
    pub fn gdn_core_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &GdnCoreArgs<'_>,
    ) -> Result<(), BackendError> {
        self.gdn_core_with_flags(context, stream, args, true)
    }

    fn gdn_core_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &GdnCoreArgs<'_>,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.qkv,
                &args.z,
                &args.b,
                &args.a,
                &args.conv_weight,
                &args.dt_bias,
                &args.a_log,
                &args.norm_weight,
                &args.out,
                &args.conv_state,
                &args.ssm_state,
                &args.seq_slots,
                &args.query_lens,
            ],
        )?;
        let mut raw = KestrelGdnCoreArgs::new();
        raw.qkv = args.qkv.raw_abi_view();
        raw.z = args.z.raw_abi_view();
        raw.b = args.b.raw_abi_view();
        raw.a = args.a.raw_abi_view();
        raw.conv_weight = args.conv_weight.raw_abi_view();
        raw.dt_bias = args.dt_bias.raw_abi_view();
        raw.a_log = args.a_log.raw_abi_view();
        raw.norm_weight = args.norm_weight.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.conv_state = args.conv_state.raw_abi_view();
        raw.ssm_state = args.ssm_state.raw_abi_view();
        raw.seq_slots = args.seq_slots.raw_abi_view();
        raw.query_lens = args.query_lens.raw_abi_view();
        raw.rms_eps = args.rms_eps;
        raw.l2norm_eps = args.l2norm_eps;
        raw.num_k_heads = args.num_k_heads;
        raw.num_v_heads = args.num_v_heads;
        raw.key_head_dim = args.key_head_dim;
        raw.value_head_dim = args.value_head_dim;
        raw.conv_kernel = args.conv_kernel;
        raw.flags = if args.sigmoid_gate {
            KESTREL_GDN_FLAG_SIGMOID_GATE
        } else {
            0
        };
        if prevalidated {
            raw.flags |= KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
        }
        let call = require_ops_fn(self.table.gdn_core, "gdn_core")?;
        // SAFETY: context/stream and all tensor/weight handles belong to the same live
        // context and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        let result = check_backend_status("gdn_core", status);
        if !prevalidated {
            return result;
        }
        match result {
            Ok(()) => Ok(()),
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags &= !KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("gdn_core", status)
            }
            Err(error) => Err(error),
        }
    }

    pub fn hyper_connection_pre(
        &self,
        context: &Context,
        stream: &Stream,
        args: &HyperConnectionPreArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(context, &[&args.input, &args.norm_weight, &args.mixed_out])?;
        context.validate_prepared_weight(args.down_weight)?;
        context.validate_prepared_weight(args.up_weight)?;
        if args.inject_weight.is_some() != args.inject_out.is_some() {
            return Err(BackendError::invalid_argument(
                "hyper_connection_pre inject_weight and inject_out must both be present or both absent",
            ));
        }
        validate_optional_weight(context, args.inject_weight)?;
        if let Some(inject_out) = args.inject_out.as_ref() {
            context.validate_view(inject_out)?;
        }
        let mut raw = KestrelHyperConnectionPreArgs::new();
        raw.input = args.input.raw_abi_view();
        raw.norm_weight = args.norm_weight.raw_abi_view();
        raw.down_weight = args.down_weight.raw_handle();
        raw.up_weight = args.up_weight.raw_handle();
        raw.inject_weight = raw_optional_weight(args.inject_weight);
        raw.mixed_out = args.mixed_out.raw_abi_view();
        raw.inject_out = raw_optional_view(args.inject_out.as_ref());
        raw.eps = args.eps;
        raw.hc_count = args.hc_count;
        raw.hidden_size = args.hidden_size;
        raw.lowrank = args.lowrank;
        let call = require_ops_fn(self.table.hyper_connection_pre, "hyper_connection_pre")?;
        // SAFETY: context/stream and all tensor/weight handles belong to the same live
        // context and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("hyper_connection_pre", status)
    }

    pub fn hyper_connection_post(
        &self,
        context: &Context,
        stream: &Stream,
        args: &HyperConnectionPostArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[&args.residual, &args.block_out, &args.inject_w, &args.out],
        )?;
        let mut raw = KestrelHyperConnectionPostArgs::new();
        raw.residual = args.residual.raw_abi_view();
        raw.block_out = args.block_out.raw_abi_view();
        raw.inject_w = args.inject_w.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.hc_count = args.hc_count;
        raw.hidden_size = args.hidden_size;
        let call = require_ops_fn(self.table.hyper_connection_post, "hyper_connection_post")?;
        // SAFETY: context/stream and all tensor handles belong to the same live context
        // and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("hyper_connection_post", status)
    }

    pub fn ple_forward(
        &self,
        context: &Context,
        stream: &Stream,
        args: &PleForwardArgs<'_>,
    ) -> Result<(), BackendError> {
        self.ple_forward_with_flags(context, stream, args, false)
    }

    /// PLE forward with caller-prevalidated metadata.
    ///
    /// The caller asserts each `seq_slots` entry is `< conv_state.shape[0]`,
    /// entries are distinct, `query_lens` sum to `hyper.shape[0]`, and every
    /// `ngram_rows` entry is `< table_weight` rows. Backends that reject the
    /// prevalidated flag bit retry once with `flags = 0`.
    pub fn ple_forward_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &PleForwardArgs<'_>,
    ) -> Result<(), BackendError> {
        self.ple_forward_with_flags(context, stream, args, true)
    }

    fn ple_forward_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &PleForwardArgs<'_>,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.hyper,
                &args.ngram_rows,
                &args.norm_key,
                &args.norm_query,
                &args.norm_conv,
                &args.conv_weight,
                &args.out,
                &args.conv_state,
                &args.seq_slots,
                &args.query_lens,
            ],
        )?;
        context.validate_prepared_weight(args.key_weight)?;
        context.validate_prepared_weight(args.value_weight)?;
        context.validate_prepared_weight(args.table_weight)?;
        let mut raw = KestrelPleForwardArgs::new();
        raw.hyper = args.hyper.raw_abi_view();
        raw.ngram_rows = args.ngram_rows.raw_abi_view();
        raw.key_weight = args.key_weight.raw_handle();
        raw.value_weight = args.value_weight.raw_handle();
        raw.table_weight = args.table_weight.raw_handle();
        raw.norm_key = args.norm_key.raw_abi_view();
        raw.norm_query = args.norm_query.raw_abi_view();
        raw.norm_conv = args.norm_conv.raw_abi_view();
        raw.conv_weight = args.conv_weight.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.conv_state = args.conv_state.raw_abi_view();
        raw.seq_slots = args.seq_slots.raw_abi_view();
        raw.query_lens = args.query_lens.raw_abi_view();
        raw.eps = args.eps;
        raw.hc_count = args.hc_count;
        raw.hidden_size = args.hidden_size;
        raw.ngram_heads = args.ngram_heads;
        raw.head_dim_per_ngram = args.head_dim_per_ngram;
        raw.ple_conv_kernel = args.ple_conv_kernel;
        raw.conv_dilation = args.conv_dilation;
        if prevalidated {
            raw.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
        }
        let call = require_ops_fn(self.table.ple_forward, "ple_forward")?;
        // SAFETY: context/stream and all tensor/weight handles belong to the same live
        // context and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        let result = check_backend_status("ple_forward", status);
        if !prevalidated {
            return result;
        }
        match result {
            Ok(()) => Ok(()),
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags = 0;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("ple_forward", status)
            }
            Err(error) => Err(error),
        }
    }

    pub fn ple_forward_embedded(
        &self,
        context: &Context,
        stream: &Stream,
        args: &PleEmbeddedArgs<'_>,
    ) -> Result<(), BackendError> {
        self.ple_forward_embedded_with_flags(context, stream, args, false)
    }

    /// PLE forward over host-gathered embeddings with caller-prevalidated
    /// metadata.
    ///
    /// The caller asserts each `seq_slots` entry is `< conv_state.shape[0]`,
    /// entries are distinct, and `query_lens` sum to `hyper.shape[0]`. Backends
    /// that reject the prevalidated flag bit retry once with `flags = 0`.
    pub fn ple_forward_embedded_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &PleEmbeddedArgs<'_>,
    ) -> Result<(), BackendError> {
        self.ple_forward_embedded_with_flags(context, stream, args, true)
    }

    fn ple_forward_embedded_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &PleEmbeddedArgs<'_>,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.hyper,
                &args.embeddings,
                &args.norm_key,
                &args.norm_query,
                &args.norm_conv,
                &args.conv_weight,
                &args.out,
                &args.conv_state,
                &args.seq_slots,
                &args.query_lens,
            ],
        )?;
        context.validate_prepared_weight(args.key_weight)?;
        context.validate_prepared_weight(args.value_weight)?;
        let mut raw = KestrelPleEmbeddedArgs::new();
        raw.hyper = args.hyper.raw_abi_view();
        raw.embeddings = args.embeddings.raw_abi_view();
        raw.key_weight = args.key_weight.raw_handle();
        raw.value_weight = args.value_weight.raw_handle();
        raw.norm_key = args.norm_key.raw_abi_view();
        raw.norm_query = args.norm_query.raw_abi_view();
        raw.norm_conv = args.norm_conv.raw_abi_view();
        raw.conv_weight = args.conv_weight.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.conv_state = args.conv_state.raw_abi_view();
        raw.seq_slots = args.seq_slots.raw_abi_view();
        raw.query_lens = args.query_lens.raw_abi_view();
        raw.eps = args.eps;
        raw.hc_count = args.hc_count;
        raw.hidden_size = args.hidden_size;
        raw.ple_embed_dim = args.ple_embed_dim;
        raw.ple_conv_kernel = args.ple_conv_kernel;
        raw.conv_dilation = args.conv_dilation;
        if prevalidated {
            raw.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
        }
        let call = require_ops_fn(self.table.ple_forward_embedded, "ple_forward_embedded")?;
        // SAFETY: context/stream and all tensor/weight handles belong to the same live
        // context and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        let result = check_backend_status("ple_forward_embedded", status);
        if !prevalidated {
            return result;
        }
        match result {
            Ok(()) => Ok(()),
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags = 0;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("ple_forward_embedded", status)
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
    KESTREL_QWEN4_OPS_EXT_NAME
        .to_str()
        .expect("qwen4.ops extension name is valid UTF-8")
}

fn validate_views(context: &Context, views: &[&TensorView<'_>]) -> Result<(), BackendError> {
    for &view in views {
        context.validate_view(view)?;
    }
    Ok(())
}

fn validate_optional_weight(
    context: &Context,
    weight: Option<&PreparedWeight>,
) -> Result<(), BackendError> {
    match weight {
        Some(weight) => context.validate_prepared_weight(weight),
        None => Ok(()),
    }
}

fn raw_optional_weight(weight: Option<&PreparedWeight>) -> *mut KestrelPreparedWeight {
    match weight {
        Some(weight) => weight.raw_handle(),
        None => core::ptr::null_mut(),
    }
}

fn raw_optional_view(view: Option<&TensorView<'_>>) -> KestrelTensorView {
    match view {
        Some(view) => view.raw_abi_view(),
        None => empty_tensor_view(),
    }
}

fn require_ops_fn<T: Copy>(function: Option<T>, field: &'static str) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "qwen4.ops extension is missing function pointer `{field}`"
        ))
    })
}

fn validate_and_copy_ops_table(
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
) -> Result<KestrelQwen4OpsExtensionV1, BackendError> {
    if version != KESTREL_QWEN4_OPS_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "qwen4.ops extension version {version} does not match expected {KESTREL_QWEN4_OPS_EXT_VERSION}"
        )));
    }
    if vtable_size < KESTREL_QWEN4_OPS_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "qwen4.ops extension vtable_size {vtable_size} is smaller than {KESTREL_QWEN4_OPS_EXT_V1_SIZE}"
        )));
    }
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(
            "qwen4.ops extension returned a null vtable pointer",
        ));
    }
    // SAFETY: vtable_size >= KESTREL_QWEN4_OPS_EXT_V1_SIZE (48) guarantees the first
    // struct_size field is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < KESTREL_QWEN4_OPS_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "qwen4.ops extension table struct_size {header_size} is smaller than {KESTREL_QWEN4_OPS_EXT_V1_SIZE}"
        )));
    }
    // SAFETY: the table is at least KESTREL_QWEN4_OPS_EXT_V1_SIZE bytes as validated
    // above; read_unaligned reads a fully initialized v1 prefix.
    let copied = unsafe {
        vtable_ptr
            .cast::<KestrelQwen4OpsExtensionV1>()
            .read_unaligned()
    };
    if copied.version != KESTREL_QWEN4_OPS_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "qwen4.ops extension table version {} does not match expected {KESTREL_QWEN4_OPS_EXT_VERSION}",
            copied.version
        )));
    }
    for (present, field) in [
        (copied.gdn_core.is_some(), "gdn_core"),
        (
            copied.hyper_connection_pre.is_some(),
            "hyper_connection_pre",
        ),
        (
            copied.hyper_connection_post.is_some(),
            "hyper_connection_post",
        ),
        (copied.ple_forward.is_some(), "ple_forward"),
        (
            copied.ple_forward_embedded.is_some(),
            "ple_forward_embedded",
        ),
    ] {
        if !present {
            return Err(BackendError::abi(format!(
                "qwen4.ops extension table is missing function pointer `{field}`"
            )));
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

    unsafe extern "C" fn stub_gdn(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelGdnCoreArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    unsafe extern "C" fn stub_hyper_pre(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelHyperConnectionPreArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    unsafe extern "C" fn stub_hyper_post(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelHyperConnectionPostArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    unsafe extern "C" fn stub_ple(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelPleForwardArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    unsafe extern "C" fn stub_ple_embedded(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelPleEmbeddedArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    fn full_table() -> KestrelQwen4OpsExtensionV1 {
        let mut table = crate::empty_qwen4_ops_extension_v1();
        table.gdn_core = Some(stub_gdn);
        table.hyper_connection_pre = Some(stub_hyper_pre);
        table.hyper_connection_post = Some(stub_hyper_post);
        table.ple_forward = Some(stub_ple);
        table.ple_forward_embedded = Some(stub_ple_embedded);
        table
    }

    #[test]
    fn ops_table_copy_validates_header_version_size_and_entries() {
        let table = full_table();
        let pointer = (&table as *const KestrelQwen4OpsExtensionV1).cast::<c_void>();
        let copied = validate_and_copy_ops_table(
            KESTREL_QWEN4_OPS_EXT_VERSION,
            pointer,
            KESTREL_QWEN4_OPS_EXT_V1_SIZE,
        )
        .expect("valid table");
        assert_eq!(copied.struct_size, KESTREL_QWEN4_OPS_EXT_V1_SIZE);
        assert_eq!(copied.version, KESTREL_QWEN4_OPS_EXT_VERSION);
        assert!(copied.gdn_core.is_some());
        assert!(copied.hyper_connection_pre.is_some());
        assert!(copied.hyper_connection_post.is_some());
        assert!(copied.ple_forward.is_some());
        assert!(copied.ple_forward_embedded.is_some());

        assert!(matches!(
            validate_and_copy_ops_table(0, pointer, KESTREL_QWEN4_OPS_EXT_V1_SIZE),
            Err(BackendError::Abi { .. })
        ));
        assert!(matches!(
            validate_and_copy_ops_table(
                KESTREL_QWEN4_OPS_EXT_VERSION,
                pointer,
                KESTREL_QWEN4_OPS_EXT_V1_SIZE - 1
            ),
            Err(BackendError::Abi { .. })
        ));
        assert!(matches!(
            validate_and_copy_ops_table(
                KESTREL_QWEN4_OPS_EXT_VERSION,
                std::ptr::null(),
                KESTREL_QWEN4_OPS_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut short_header = full_table();
        short_header.struct_size = KESTREL_QWEN4_OPS_EXT_V1_SIZE - 1;
        let short_pointer = (&short_header as *const KestrelQwen4OpsExtensionV1).cast::<c_void>();
        assert!(matches!(
            validate_and_copy_ops_table(
                KESTREL_QWEN4_OPS_EXT_VERSION,
                short_pointer,
                KESTREL_QWEN4_OPS_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut wrong_table_version = full_table();
        wrong_table_version.version = 2;
        let wrong_pointer =
            (&wrong_table_version as *const KestrelQwen4OpsExtensionV1).cast::<c_void>();
        assert!(matches!(
            validate_and_copy_ops_table(
                KESTREL_QWEN4_OPS_EXT_VERSION,
                wrong_pointer,
                KESTREL_QWEN4_OPS_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut missing = full_table();
        missing.ple_forward_embedded = None;
        let missing_pointer = (&missing as *const KestrelQwen4OpsExtensionV1).cast::<c_void>();
        let error = validate_and_copy_ops_table(
            KESTREL_QWEN4_OPS_EXT_VERSION,
            missing_pointer,
            KESTREL_QWEN4_OPS_EXT_V1_SIZE,
        )
        .expect_err("missing entry");
        assert!(matches!(error, BackendError::Abi { .. }));
        assert!(error.to_string().contains("ple_forward_embedded"));
    }
}
