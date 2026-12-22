// SPDX-License-Identifier: Apache-2.0

use core::ffi::c_void;

use kestrel_backend::{
    BackendError, Context, ExtensionTable, MoeForwardCachedArgs, Plugin, Stream,
    check_backend_status,
};

use crate::{
    KESTREL_QWEN4_MOE_EXT_NAME, KESTREL_QWEN4_MOE_EXT_V1_SIZE, KESTREL_QWEN4_MOE_EXT_VERSION,
    KestrelQwen4MoeExtensionV1,
};

/// Safe wrapper around the optional `qwen4.moe.ops` decode extension.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoeOps {
    table: KestrelQwen4MoeExtensionV1,
}

impl Qwen4MoeOps {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_QWEN4_MOE_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table = context.query_extension(extension_name(), KESTREL_QWEN4_MOE_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied = validate_and_copy_moe_table(
            table.version(),
            table.raw_vtable_ptr(),
            table.vtable_size(),
        )?;
        Ok(Self { table: copied })
    }

    /// Recomputes the assignments skipped by the immediately preceding cached
    /// MoE forward after the caller installed/uploaded their experts and
    /// published an updated slot table on the same stream.
    pub fn moe_forward_cached_resume(
        &self,
        context: &Context,
        stream: &Stream,
        args: &MoeForwardCachedArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        let raw = args.raw_for_extension(context)?;
        let call = self.table.moe_forward_cached_resume.ok_or_else(|| {
            BackendError::abi("qwen4.moe.ops extension is missing `moe_forward_cached_resume`")
        })?;
        // SAFETY: context/stream and all tensor/weight/pool handles belong to the same live
        // context and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("moe_forward_cached_resume", status)
    }
}

#[allow(
    clippy::expect_used,
    reason = "The ABI extension name is a static ASCII C string"
)]
fn extension_name() -> &'static str {
    KESTREL_QWEN4_MOE_EXT_NAME
        .to_str()
        .expect("qwen4.moe.ops extension name is valid UTF-8")
}

fn validate_and_copy_moe_table(
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
) -> Result<KestrelQwen4MoeExtensionV1, BackendError> {
    if version != KESTREL_QWEN4_MOE_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "qwen4.moe.ops extension version {version} does not match expected {KESTREL_QWEN4_MOE_EXT_VERSION}"
        )));
    }
    if vtable_size < KESTREL_QWEN4_MOE_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "qwen4.moe.ops extension vtable_size {vtable_size} is smaller than {KESTREL_QWEN4_MOE_EXT_V1_SIZE}"
        )));
    }
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(
            "qwen4.moe.ops extension returned a null vtable pointer",
        ));
    }
    // SAFETY: vtable_size >= KESTREL_QWEN4_MOE_EXT_V1_SIZE (16) guarantees the first
    // struct_size field is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < KESTREL_QWEN4_MOE_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "qwen4.moe.ops extension table struct_size {header_size} is smaller than {KESTREL_QWEN4_MOE_EXT_V1_SIZE}"
        )));
    }
    // SAFETY: the table is at least KESTREL_QWEN4_MOE_EXT_V1_SIZE bytes as validated
    // above; read_unaligned reads a fully initialized v1 prefix.
    let copied = unsafe {
        vtable_ptr
            .cast::<KestrelQwen4MoeExtensionV1>()
            .read_unaligned()
    };
    if copied.version != KESTREL_QWEN4_MOE_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "qwen4.moe.ops extension table version {} does not match expected {KESTREL_QWEN4_MOE_EXT_VERSION}",
            copied.version
        )));
    }
    if copied.moe_forward_cached_resume.is_none() {
        return Err(BackendError::abi(
            "qwen4.moe.ops extension table is missing function pointer `moe_forward_cached_resume`",
        ));
    }
    Ok(copied)
}
