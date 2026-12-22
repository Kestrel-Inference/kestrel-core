// SPDX-License-Identifier: Apache-2.0

//! Additive "qwen4.state.ops" extension wrapper for out-of-place GDN verify.

use core::ffi::c_void;

use kestrel_backend::{
    BackendError, Context, ExtensionTable, Plugin, Stream, TensorView, check_backend_status,
};

use crate::{
    KESTREL_GDN_FLAG_SIGMOID_GATE, KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED,
    KESTREL_QWEN4_STATE_EXT_NAME, KESTREL_QWEN4_STATE_EXT_V1_SIZE, KESTREL_QWEN4_STATE_EXT_VERSION,
    KestrelGdnCoreStateOutArgs, KestrelQwen4StateOpsExtensionV1, prevalidated_flag_rejected,
};

/// Safe mirror of `KestrelGdnCoreStateOutArgs`: GDN core that reads committed
/// state from `conv_state_in`/`ssm_state_in` and writes the updated state to
/// `conv_state_out`/`ssm_state_out`.
#[derive(Debug)]
pub struct GdnCoreStateOutArgs<'a> {
    pub qkv: TensorView<'a>,
    pub z: TensorView<'a>,
    pub b: TensorView<'a>,
    pub a: TensorView<'a>,
    pub conv_weight: TensorView<'a>,
    pub dt_bias: TensorView<'a>,
    pub a_log: TensorView<'a>,
    pub norm_weight: TensorView<'a>,
    pub out: TensorView<'a>,
    pub conv_state_in: TensorView<'a>,
    pub ssm_state_in: TensorView<'a>,
    pub conv_state_out: TensorView<'a>,
    pub ssm_state_out: TensorView<'a>,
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

#[derive(Debug, Clone, Copy)]
pub struct Qwen4StateOps {
    table: KestrelQwen4StateOpsExtensionV1,
}

impl Qwen4StateOps {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_QWEN4_STATE_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table = context.query_extension(extension_name(), KESTREL_QWEN4_STATE_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied = validate_and_copy_state_table(
            table.version(),
            table.raw_vtable_ptr(),
            table.vtable_size(),
        )?;
        Ok(Self { table: copied })
    }

    pub fn gdn_core_state_out(
        &self,
        context: &Context,
        stream: &Stream,
        args: &GdnCoreStateOutArgs<'_>,
    ) -> Result<(), BackendError> {
        self.gdn_core_state_out_with_flags(context, stream, args, false)
    }

    /// Out-of-place GDN core with caller-prevalidated `seq_slots`/`query_lens`.
    pub fn gdn_core_state_out_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &GdnCoreStateOutArgs<'_>,
    ) -> Result<(), BackendError> {
        self.gdn_core_state_out_with_flags(context, stream, args, true)
    }

    fn gdn_core_state_out_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &GdnCoreStateOutArgs<'_>,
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
                &args.conv_state_in,
                &args.ssm_state_in,
                &args.conv_state_out,
                &args.ssm_state_out,
                &args.seq_slots,
                &args.query_lens,
            ],
        )?;
        let mut raw = KestrelGdnCoreStateOutArgs::new();
        raw.qkv = args.qkv.raw_abi_view();
        raw.z = args.z.raw_abi_view();
        raw.b = args.b.raw_abi_view();
        raw.a = args.a.raw_abi_view();
        raw.conv_weight = args.conv_weight.raw_abi_view();
        raw.dt_bias = args.dt_bias.raw_abi_view();
        raw.a_log = args.a_log.raw_abi_view();
        raw.norm_weight = args.norm_weight.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.conv_state_in = args.conv_state_in.raw_abi_view();
        raw.ssm_state_in = args.ssm_state_in.raw_abi_view();
        raw.conv_state_out = args.conv_state_out.raw_abi_view();
        raw.ssm_state_out = args.ssm_state_out.raw_abi_view();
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
        let call = require_state_fn(self.table.gdn_core_state_out, "gdn_core_state_out")?;
        // SAFETY: context/stream and all tensor handles belong to the same live context
        // and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        let result = check_backend_status("gdn_core_state_out", status);
        if !prevalidated {
            return result;
        }
        match result {
            Ok(()) => Ok(()),
            Err(error) if prevalidated_flag_rejected(&error) => {
                raw.flags &= !KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("gdn_core_state_out", status)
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
    KESTREL_QWEN4_STATE_EXT_NAME
        .to_str()
        .expect("qwen4.state.ops extension name is valid UTF-8")
}

fn validate_views(context: &Context, views: &[&TensorView<'_>]) -> Result<(), BackendError> {
    for &view in views {
        context.validate_view(view)?;
    }
    Ok(())
}

fn require_state_fn<T: Copy>(function: Option<T>, field: &'static str) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "qwen4.state.ops extension is missing function pointer `{field}`"
        ))
    })
}

fn validate_and_copy_state_table(
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
) -> Result<KestrelQwen4StateOpsExtensionV1, BackendError> {
    if version != KESTREL_QWEN4_STATE_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "qwen4.state.ops extension version {version} does not match expected {KESTREL_QWEN4_STATE_EXT_VERSION}"
        )));
    }
    if vtable_size < KESTREL_QWEN4_STATE_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "qwen4.state.ops extension vtable_size {vtable_size} is smaller than {KESTREL_QWEN4_STATE_EXT_V1_SIZE}"
        )));
    }
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(
            "qwen4.state.ops extension returned a null vtable pointer",
        ));
    }
    // SAFETY: vtable_size >= KESTREL_QWEN4_STATE_EXT_V1_SIZE (16) guarantees the
    // first struct_size field is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < KESTREL_QWEN4_STATE_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "qwen4.state.ops extension table struct_size {header_size} is smaller than {KESTREL_QWEN4_STATE_EXT_V1_SIZE}"
        )));
    }
    // SAFETY: the table is at least KESTREL_QWEN4_STATE_EXT_V1_SIZE bytes as validated
    // above; read_unaligned reads a fully initialized v1 prefix.
    let copied = unsafe {
        vtable_ptr
            .cast::<KestrelQwen4StateOpsExtensionV1>()
            .read_unaligned()
    };
    if copied.version != KESTREL_QWEN4_STATE_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "qwen4.state.ops extension table version {} does not match expected {KESTREL_QWEN4_STATE_EXT_VERSION}",
            copied.version
        )));
    }
    if copied.gdn_core_state_out.is_none() {
        return Err(BackendError::abi(
            "qwen4.state.ops extension table is missing function pointer `gdn_core_state_out`",
        ));
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

    unsafe extern "C" fn stub_state_out(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelGdnCoreStateOutArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    #[test]
    fn state_args_and_table_layout() {
        assert_eq!(core::mem::size_of::<KestrelGdnCoreStateOutArgs>(), 1960);
        assert_eq!(core::mem::size_of::<KestrelQwen4StateOpsExtensionV1>(), 16);
    }

    #[test]
    fn state_table_copy_validates_header_version_size_and_entries() {
        let mut table = crate::empty_qwen4_state_extension_v1();
        table.gdn_core_state_out = Some(stub_state_out);
        let pointer = (&table as *const KestrelQwen4StateOpsExtensionV1).cast::<c_void>();
        let copied = validate_and_copy_state_table(
            KESTREL_QWEN4_STATE_EXT_VERSION,
            pointer,
            KESTREL_QWEN4_STATE_EXT_V1_SIZE,
        )
        .expect("valid table");
        assert_eq!(copied.struct_size, KESTREL_QWEN4_STATE_EXT_V1_SIZE);
        assert_eq!(copied.version, KESTREL_QWEN4_STATE_EXT_VERSION);
        assert!(copied.gdn_core_state_out.is_some());
        let mut missing = table;
        missing.gdn_core_state_out = None;
        let missing_pointer = (&missing as *const KestrelQwen4StateOpsExtensionV1).cast::<c_void>();
        assert!(
            validate_and_copy_state_table(
                KESTREL_QWEN4_STATE_EXT_VERSION,
                missing_pointer,
                KESTREL_QWEN4_STATE_EXT_V1_SIZE
            )
            .is_err()
        );
    }
}
