// SPDX-License-Identifier: Apache-2.0

//! Safe wrappers for the additive "dflash2.fast.ops" extension.

use core::ffi::c_void;

use kestrel_backend::{
    BackendError, Context, ExtensionTable, Plugin, PreparedWeight, Stream, TensorView,
    check_backend_status,
};
use kestrel_backend_abi::{KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED};

use crate::{
    KESTREL_DFLASH2_FAST_EXT_NAME, KESTREL_DFLASH2_FAST_EXT_V1_SIZE,
    KESTREL_DFLASH2_FAST_EXT_VERSION, KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED,
    KestrelDflash2FastExtensionV1, KestrelDflash2TableGemmArgs, KestrelDflash2TopkMergeArgs,
};

/// Safe mirror of `KestrelDflash2TableGemmArgs`.
#[derive(Debug)]
pub struct TableGemmArgs<'a> {
    pub table: &'a PreparedWeight,
    pub row_ids: TensorView<'a>,
    pub input: TensorView<'a>,
    pub out: TensorView<'a>,
    pub rows: u32,
    pub columns: u32,
}

/// Safe mirror of `KestrelDflash2TopkMergeArgs`.
#[derive(Debug)]
pub struct TopkMergeArgs<'a> {
    pub base_ids: TensorView<'a>,
    pub base_values: TensorView<'a>,
    pub context_ids: TensorView<'a>,
    pub context_values: TensorView<'a>,
    pub base_tokens: TensorView<'a>,
    pub context_tokens: TensorView<'a>,
    pub out_ids: TensorView<'a>,
    pub out_values: TensorView<'a>,
    pub rows: u32,
    pub base_k: u32,
    pub context_k: u32,
    pub top_k: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Dflash2FastOps {
    table: KestrelDflash2FastExtensionV1,
}

impl Dflash2FastOps {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_DFLASH2_FAST_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table = context.query_extension(extension_name(), KESTREL_DFLASH2_FAST_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied = validate_and_copy_fast_table(
            table.version(),
            table.raw_vtable_ptr(),
            table.vtable_size(),
        )?;
        Ok(Self { table: copied })
    }

    pub fn table_gemm_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &TableGemmArgs<'_>,
    ) -> Result<(), BackendError> {
        self.table_gemm_with_flags(context, stream, args, true)
    }

    fn table_gemm_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &TableGemmArgs<'_>,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        context.validate_view(&args.row_ids)?;
        context.validate_view(&args.input)?;
        context.validate_view(&args.out)?;
        context.validate_prepared_weight(args.table)?;
        let mut raw = KestrelDflash2TableGemmArgs::new();
        raw.flags = if prevalidated {
            KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED
        } else {
            0
        };
        raw.table = args.table.raw_handle();
        raw.row_ids = args.row_ids.raw_abi_view();
        raw.input = args.input.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.rows = args.rows;
        raw.columns = args.columns;
        let call = require_fast_fn(self.table.dflash2_table_gemm, "dflash2_table_gemm")?;
        // SAFETY: context, stream, tensor handles and prepared weight belong to
        // the same live context and remain alive for this call; raw is initialized.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        match check_backend_status("dflash2_table_gemm", status) {
            Ok(()) => Ok(()),
            Err(error) if prevalidated && prevalidated_flag_rejected(&error) => {
                raw.flags = 0;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("dflash2_table_gemm", status)
            }
            Err(error) => Err(error),
        }
    }

    pub fn topk_merge_prevalidated(
        &self,
        context: &Context,
        stream: &Stream,
        args: &TopkMergeArgs<'_>,
    ) -> Result<(), BackendError> {
        self.topk_merge_with_flags(context, stream, args, true)
    }

    fn topk_merge_with_flags(
        &self,
        context: &Context,
        stream: &Stream,
        args: &TopkMergeArgs<'_>,
        prevalidated: bool,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        for view in [
            &args.base_ids,
            &args.base_values,
            &args.context_ids,
            &args.context_values,
            &args.base_tokens,
            &args.context_tokens,
            &args.out_ids,
            &args.out_values,
        ] {
            context.validate_view(view)?;
        }
        let mut raw = KestrelDflash2TopkMergeArgs::new();
        raw.flags = if prevalidated {
            KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED
        } else {
            0
        };
        raw.base_ids = args.base_ids.raw_abi_view();
        raw.base_values = args.base_values.raw_abi_view();
        raw.context_ids = args.context_ids.raw_abi_view();
        raw.context_values = args.context_values.raw_abi_view();
        raw.base_tokens = args.base_tokens.raw_abi_view();
        raw.context_tokens = args.context_tokens.raw_abi_view();
        raw.out_ids = args.out_ids.raw_abi_view();
        raw.out_values = args.out_values.raw_abi_view();
        raw.rows = args.rows;
        raw.base_k = args.base_k;
        raw.context_k = args.context_k;
        raw.top_k = args.top_k;
        let call = require_fast_fn(self.table.dflash2_topk_merge, "dflash2_topk_merge")?;
        // SAFETY: context, stream and all tensor handles belong to the same
        // live context and remain alive for this call; raw is initialized.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        match check_backend_status("dflash2_topk_merge", status) {
            Ok(()) => Ok(()),
            Err(error) if prevalidated && prevalidated_flag_rejected(&error) => {
                raw.flags = 0;
                // SAFETY: same live context/stream and handles; raw stays initialized.
                let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
                check_backend_status("dflash2_topk_merge", status)
            }
            Err(error) => Err(error),
        }
    }
}

fn prevalidated_flag_rejected(error: &BackendError) -> bool {
    matches!(
        error,
        BackendError::Status { code, .. }
            if *code == KESTREL_ERR_INVALID_ARG || *code == KESTREL_ERR_UNSUPPORTED
    )
}

#[allow(
    clippy::expect_used,
    reason = "The ABI extension name is a static ASCII C string"
)]
fn extension_name() -> &'static str {
    KESTREL_DFLASH2_FAST_EXT_NAME
        .to_str()
        .expect("dflash2.fast.ops extension name is valid UTF-8")
}

fn require_fast_fn<T: Copy>(function: Option<T>, field: &'static str) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "dflash2.fast.ops extension is missing function pointer `{field}`"
        ))
    })
}

fn validate_and_copy_fast_table(
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
) -> Result<KestrelDflash2FastExtensionV1, BackendError> {
    if version != KESTREL_DFLASH2_FAST_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "dflash2.fast.ops extension version {version} does not match expected {KESTREL_DFLASH2_FAST_EXT_VERSION}"
        )));
    }
    if vtable_size < KESTREL_DFLASH2_FAST_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "dflash2.fast.ops extension vtable_size {vtable_size} is smaller than {KESTREL_DFLASH2_FAST_EXT_V1_SIZE}"
        )));
    }
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(
            "dflash2.fast.ops extension returned a null vtable pointer",
        ));
    }
    // SAFETY: vtable_ptr is non-null and vtable_size >= 24 guarantees the
    // struct_size word is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < KESTREL_DFLASH2_FAST_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "dflash2.fast.ops extension table struct_size {header_size} is smaller than {KESTREL_DFLASH2_FAST_EXT_V1_SIZE}"
        )));
    }
    // SAFETY: the table is at least KESTREL_DFLASH2_FAST_EXT_V1_SIZE bytes as
    // validated above; read_unaligned reads a fully initialized v1 prefix.
    let copied = unsafe {
        vtable_ptr
            .cast::<KestrelDflash2FastExtensionV1>()
            .read_unaligned()
    };
    if copied.version != KESTREL_DFLASH2_FAST_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "dflash2.fast.ops extension table version {} does not match expected {KESTREL_DFLASH2_FAST_EXT_VERSION}",
            copied.version
        )));
    }
    for (present, field) in [
        (copied.dflash2_table_gemm.is_some(), "dflash2_table_gemm"),
        (copied.dflash2_topk_merge.is_some(), "dflash2_topk_merge"),
    ] {
        if !present {
            return Err(BackendError::abi(format!(
                "dflash2.fast.ops extension table is missing function pointer `{field}`"
            )));
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

    unsafe extern "C" fn stub_table_gemm(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelDflash2TableGemmArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    unsafe extern "C" fn stub_topk_merge(
        _context: *mut KestrelContext,
        _stream: *mut KestrelStream,
        _args: *const KestrelDflash2TopkMergeArgs,
    ) -> KestrelStatus {
        KESTREL_OK
    }

    fn full_table() -> KestrelDflash2FastExtensionV1 {
        let mut table = crate::empty_dflash2_fast_extension_v1();
        table.dflash2_table_gemm = Some(stub_table_gemm);
        table.dflash2_topk_merge = Some(stub_topk_merge);
        table
    }

    #[test]
    fn fast_table_validates_header_and_entries() {
        let table = full_table();
        let pointer = (&table as *const KestrelDflash2FastExtensionV1).cast::<c_void>();
        let copied = validate_and_copy_fast_table(
            KESTREL_DFLASH2_FAST_EXT_VERSION,
            pointer,
            KESTREL_DFLASH2_FAST_EXT_V1_SIZE,
        )
        .expect("valid table");
        assert_eq!(copied.struct_size, KESTREL_DFLASH2_FAST_EXT_V1_SIZE);
        assert_eq!(copied.version, KESTREL_DFLASH2_FAST_EXT_VERSION);
        assert!(copied.dflash2_table_gemm.is_some());
        assert!(copied.dflash2_topk_merge.is_some());

        assert!(
            validate_and_copy_fast_table(0, pointer, KESTREL_DFLASH2_FAST_EXT_V1_SIZE).is_err()
        );
        assert!(
            validate_and_copy_fast_table(
                KESTREL_DFLASH2_FAST_EXT_VERSION,
                pointer,
                KESTREL_DFLASH2_FAST_EXT_V1_SIZE - 1
            )
            .is_err()
        );
        assert!(
            validate_and_copy_fast_table(
                KESTREL_DFLASH2_FAST_EXT_VERSION,
                std::ptr::null(),
                KESTREL_DFLASH2_FAST_EXT_V1_SIZE
            )
            .is_err()
        );

        let mut missing = full_table();
        missing.dflash2_topk_merge = None;
        let missing_pointer = (&missing as *const KestrelDflash2FastExtensionV1).cast::<c_void>();
        let error = validate_and_copy_fast_table(
            KESTREL_DFLASH2_FAST_EXT_VERSION,
            missing_pointer,
            KESTREL_DFLASH2_FAST_EXT_V1_SIZE,
        )
        .expect_err("missing entry");
        assert!(error.to_string().contains("dflash2_topk_merge"));
    }
}
