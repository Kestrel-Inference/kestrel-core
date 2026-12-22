// SPDX-License-Identifier: Apache-2.0

//! Additive "dflash2.fast.ops" extension contract: selected-row dense GEMM
//! against a prepared table and restricted-vocabulary top-k merge on device.

use core::ffi::CStr;

use kestrel_backend_abi::{
    KestrelContext, KestrelPreparedWeight, KestrelStatus, KestrelStream, KestrelTensorView,
    empty_tensor_view,
};

pub const KESTREL_DFLASH2_FAST_EXT_NAME: &CStr = c"dflash2.fast.ops";
pub const KESTREL_DFLASH2_FAST_EXT_VERSION: u32 = 1;
pub const KESTREL_DFLASH2_FAST_EXT_V1_SIZE: u32 =
    kestrel_backend_abi::abi_size::<KestrelDflash2FastExtensionV1>();

/// Caller asserts all row-index inputs are in range for their token tables.
pub const KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED: u32 = 1 << 1;
pub const KESTREL_DFLASH2_FAST_FLAG_SUPPORTED_MASK: u32 =
    KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelDflash2TableGemmArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub table: *mut KestrelPreparedWeight,
    pub row_ids: KestrelTensorView,
    pub input: KestrelTensorView,
    pub out: KestrelTensorView,
    pub rows: u32,
    pub columns: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelDflash2TopkMergeArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub base_ids: KestrelTensorView,
    pub base_values: KestrelTensorView,
    pub context_ids: KestrelTensorView,
    pub context_values: KestrelTensorView,
    pub base_tokens: KestrelTensorView,
    pub context_tokens: KestrelTensorView,
    pub out_ids: KestrelTensorView,
    pub out_values: KestrelTensorView,
    pub rows: u32,
    pub base_k: u32,
    pub context_k: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelDflash2FastExtensionV1 {
    pub struct_size: u32,
    pub version: u32,
    pub dflash2_table_gemm: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelDflash2TableGemmArgs,
        ) -> KestrelStatus,
    >,
    pub dflash2_topk_merge: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelDflash2TopkMergeArgs,
        ) -> KestrelStatus,
    >,
}

impl KestrelDflash2TableGemmArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            table: core::ptr::null_mut(),
            row_ids: empty_tensor_view(),
            input: empty_tensor_view(),
            out: empty_tensor_view(),
            rows: 0,
            columns: 0,
        }
    }
}

impl KestrelDflash2TopkMergeArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            base_ids: empty_tensor_view(),
            base_values: empty_tensor_view(),
            context_ids: empty_tensor_view(),
            context_values: empty_tensor_view(),
            base_tokens: empty_tensor_view(),
            context_tokens: empty_tensor_view(),
            out_ids: empty_tensor_view(),
            out_values: empty_tensor_view(),
            rows: 0,
            base_k: 0,
            context_k: 0,
            top_k: 0,
        }
    }
}

impl KestrelDflash2FastExtensionV1 {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_DFLASH2_FAST_EXT_VERSION,
            dflash2_table_gemm: None,
            dflash2_topk_merge: None,
        }
    }
}

impl Default for KestrelDflash2TableGemmArgs {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for KestrelDflash2TopkMergeArgs {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for KestrelDflash2FastExtensionV1 {
    fn default() -> Self {
        Self::new()
    }
}

pub const fn empty_dflash2_fast_extension_v1() -> KestrelDflash2FastExtensionV1 {
    KestrelDflash2FastExtensionV1::new()
}
