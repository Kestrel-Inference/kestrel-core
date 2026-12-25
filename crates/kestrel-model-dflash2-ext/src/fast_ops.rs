// SPDX-License-Identifier: Apache-2.0

//! Safe wrappers for the additive "dflash2.fast.ops" extension.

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
        let copied = kestrel_backend::copy_extension_table::<KestrelDflash2FastExtensionV1>(
            "dflash2.fast.ops",
            KESTREL_DFLASH2_FAST_EXT_VERSION,
            KESTREL_DFLASH2_FAST_EXT_V1_SIZE,
            table,
            validate_fast_table,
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

fn validate_fast_table(copied: &KestrelDflash2FastExtensionV1) -> Result<(), String> {
    if copied.version != KESTREL_DFLASH2_FAST_EXT_VERSION {
        return Err(format!(
            "version {} does not match expected {KESTREL_DFLASH2_FAST_EXT_VERSION}",
            copied.version
        ));
    }
    for (present, field) in [
        (copied.dflash2_table_gemm.is_some(), "dflash2_table_gemm"),
        (copied.dflash2_topk_merge.is_some(), "dflash2_topk_merge"),
    ] {
        if !present {
            return Err(format!("is missing function pointer `{field}`"));
        }
    }
    Ok(())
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
    fn fast_table_validates_version_and_entries() {
        let table = full_table();
        validate_fast_table(&table).expect("valid table");
        assert_eq!(table.struct_size, KESTREL_DFLASH2_FAST_EXT_V1_SIZE);
        assert_eq!(table.version, KESTREL_DFLASH2_FAST_EXT_VERSION);
        assert!(table.dflash2_table_gemm.is_some());
        assert!(table.dflash2_topk_merge.is_some());

        let mut wrong_table_version = full_table();
        wrong_table_version.version = 2;
        assert_eq!(
            validate_fast_table(&wrong_table_version),
            Err(format!(
                "version 2 does not match expected {KESTREL_DFLASH2_FAST_EXT_VERSION}"
            ))
        );

        let mut missing = full_table();
        missing.dflash2_topk_merge = None;
        let error = validate_fast_table(&missing).expect_err("missing entry");
        assert_eq!(error, "is missing function pointer `dflash2_topk_merge`");
    }
}
