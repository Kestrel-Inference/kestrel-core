// SPDX-License-Identifier: Apache-2.0

//! DFlash2 drafter backend extension contract.
#![deny(unsafe_op_in_unsafe_fn)]

use core::ffi::CStr;

use kestrel_backend_abi::{
    KestrelContext, KestrelPreparedWeight, KestrelStatus, KestrelStream, KestrelTensorView,
    empty_tensor_view,
};

pub const KESTREL_DFLASH2_EXT_NAME: &CStr = c"dflash2.ops";
pub const KESTREL_DFLASH2_EXT_VERSION: u32 = 1;
pub const KESTREL_DFLASH2_EXT_V1_SIZE: u32 =
    kestrel_backend_abi::abi_size::<KestrelDflash2ExtensionV1>();

/// Flag bit for `KestrelDflash2AttentionArgs::flags` and
/// `KestrelDflash2SelectorArgs::flags`: the caller asserts the device-data
/// invariants that would otherwise require a host readback and validation.
///
/// For attention, `positions` is contiguous and increases by 1
/// (`positions[r] == positions[0] + r` for every row). For the selector, every
/// `candidate_ids` entry is `< vocab`, `anchor_id < vocab`, and every
/// `uniforms` value used when `temperature > 0` is finite and in `[0, 1)`.
/// Unknown flags are rejected by the backend; host-visible argument validation
/// still runs.
pub const KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED: u32 = 1 << 1;

/// All flag bits accepted by the v1 attention and selector ops. Flag bit 0 is
/// intentionally reserved/unused.
pub const KESTREL_DFLASH2_FLAG_SUPPORTED_MASK: u32 = KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelDflash2ConvArgs {
    pub struct_size: u32,
    /// Must be 0.
    pub flags: u32,
    pub input: KestrelTensorView,
    pub delta: KestrelTensorView,
    pub base_kernel: KestrelTensorView,
    pub out: KestrelTensorView,
    pub hidden_size: u32,
    pub group_size: u32,
    pub kernel_size: u32,
    pub block_size: u32,
    pub side: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelDflash2AttentionArgs {
    pub struct_size: u32,
    /// Zero or `KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED`; other bits are
    /// rejected by the backend.
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k_cache: KestrelTensorView,
    pub v_cache: KestrelTensorView,
    pub out: KestrelTensorView,
    pub positions: KestrelTensorView,
    pub softmax_scale: f32,
    pub window_left: u32,
    pub ring_size: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelDflash2SelectorArgs {
    pub struct_size: u32,
    /// Zero or `KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED`; other bits are
    /// rejected by the backend.
    pub flags: u32,
    pub hidden_proj: KestrelTensorView,
    pub candidate_ids: KestrelTensorView,
    pub unary_logits: KestrelTensorView,
    pub predecessor_codebook: *mut KestrelPreparedWeight,
    pub successor_codebook: *mut KestrelPreparedWeight,
    pub out_proposals: KestrelTensorView,
    pub out_q: KestrelTensorView,
    pub uniforms: KestrelTensorView,
    pub anchor_id: u32,
    pub temperature: f32,
    pub rows: u32,
    pub topk: u32,
    pub rank: u32,
    pub vocab: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelDflash2ExtensionV1 {
    pub struct_size: u32,
    pub version: u32,
    pub dflash2_conv: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelDflash2ConvArgs,
        ) -> KestrelStatus,
    >,
    pub dflash2_attention: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelDflash2AttentionArgs,
        ) -> KestrelStatus,
    >,
    pub dflash2_selector: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelDflash2SelectorArgs,
        ) -> KestrelStatus,
    >,
}

impl KestrelDflash2ConvArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            input: empty_tensor_view(),
            delta: empty_tensor_view(),
            base_kernel: empty_tensor_view(),
            out: empty_tensor_view(),
            hidden_size: 0,
            group_size: 0,
            kernel_size: 0,
            block_size: 0,
            side: 0,
            reserved0: 0,
        }
    }
}

impl KestrelDflash2AttentionArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            q: empty_tensor_view(),
            k_cache: empty_tensor_view(),
            v_cache: empty_tensor_view(),
            out: empty_tensor_view(),
            positions: empty_tensor_view(),
            softmax_scale: 0.0,
            window_left: 0,
            ring_size: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            block_size: 0,
            reserved0: 0,
        }
    }
}

impl KestrelDflash2SelectorArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            hidden_proj: empty_tensor_view(),
            candidate_ids: empty_tensor_view(),
            unary_logits: empty_tensor_view(),
            predecessor_codebook: core::ptr::null_mut(),
            successor_codebook: core::ptr::null_mut(),
            out_proposals: empty_tensor_view(),
            out_q: empty_tensor_view(),
            uniforms: empty_tensor_view(),
            anchor_id: 0,
            temperature: 0.0,
            rows: 0,
            topk: 0,
            rank: 0,
            vocab: 0,
        }
    }
}

impl KestrelDflash2ExtensionV1 {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_DFLASH2_EXT_VERSION,
            dflash2_conv: None,
            dflash2_attention: None,
            dflash2_selector: None,
        }
    }
}

pub const fn empty_dflash2_conv_args() -> KestrelDflash2ConvArgs {
    KestrelDflash2ConvArgs::new()
}

pub const fn empty_dflash2_attention_args() -> KestrelDflash2AttentionArgs {
    KestrelDflash2AttentionArgs::new()
}

pub const fn empty_dflash2_selector_args() -> KestrelDflash2SelectorArgs {
    KestrelDflash2SelectorArgs::new()
}

pub const fn empty_dflash2_extension_v1() -> KestrelDflash2ExtensionV1 {
    KestrelDflash2ExtensionV1::new()
}

macro_rules! impl_default_via_new {
    ($($name:ident),+ $(,)?) => {
        $(
            impl Default for $name {
                fn default() -> Self {
                    Self::new()
                }
            }
        )+
    };
}

impl_default_via_new!(
    KestrelDflash2ConvArgs,
    KestrelDflash2AttentionArgs,
    KestrelDflash2SelectorArgs,
    KestrelDflash2ExtensionV1,
);

mod fast_ext;
mod fast_ops;
mod ops;

pub use fast_ext::{
    KESTREL_DFLASH2_FAST_EXT_NAME, KESTREL_DFLASH2_FAST_EXT_V1_SIZE,
    KESTREL_DFLASH2_FAST_EXT_VERSION, KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED,
    KESTREL_DFLASH2_FAST_FLAG_SUPPORTED_MASK, KestrelDflash2FastExtensionV1,
    KestrelDflash2TableGemmArgs, KestrelDflash2TopkMergeArgs, empty_dflash2_fast_extension_v1,
};
pub use fast_ops::{Dflash2FastOps, TableGemmArgs, TopkMergeArgs};
pub use ops::{Dflash2AttentionArgs, Dflash2ConvArgs, Dflash2Ops, Dflash2SelectorArgs};

#[cfg(test)]
mod layout_tests;
