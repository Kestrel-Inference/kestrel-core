// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer model-specific backend extension contract.
#![deny(unsafe_op_in_unsafe_fn)]

use core::ffi::CStr;

use kestrel_backend_abi::{
    KestrelContext, KestrelStatus, KestrelStream, KestrelTensorView, empty_tensor_view,
};

pub const KESTREL_GLIMMER_EXT_NAME: &CStr = c"glimmer.ops";
pub const KESTREL_GLIMMER_EXT_VERSION: u32 = 1;
pub const KESTREL_GLIMMER_EXT_V1_SIZE: u32 =
    kestrel_backend_abi::abi_size::<KestrelGlimmerExtensionV1>();

pub const KESTREL_GLIMMER_KV_QUANT_INT8: u32 = 1;
pub const KESTREL_GLIMMER_KV_QUANT_FP8: u32 = 2;
pub const KESTREL_GLIMMER_KV_QUANT_W4: u32 = 3;

pub const KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL: u32 = 1 << 0;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelGlimmerLogitSoftcapArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub input: KestrelTensorView,
    pub out: KestrelTensorView,
    pub cap: f32,
    pub multiplier: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelGlimmerKvWriteQuantArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub k: KestrelTensorView,
    pub v: KestrelTensorView,
    pub k_cache: KestrelTensorView,
    pub v_cache: KestrelTensorView,
    pub slot_mapping: KestrelTensorView,
    pub num_tokens: u32,
    pub num_blocks: u32,
    pub block_size: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub quant_kind: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelGlimmerPagedAttentionQuantArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k_cache: KestrelTensorView,
    pub v_cache: KestrelTensorView,
    pub out: KestrelTensorView,
    pub block_table: KestrelTensorView,
    pub seq_lens: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub softmax_scale: f32,
    pub sliding_window: i32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub num_blocks: u32,
    pub quant_kind: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelGlimmerExtensionV1 {
    pub struct_size: u32,
    pub version: u32,
    pub logit_softcap: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelGlimmerLogitSoftcapArgs,
        ) -> KestrelStatus,
    >,
    pub kv_write_quant: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelGlimmerKvWriteQuantArgs,
        ) -> KestrelStatus,
    >,
    pub paged_attention_quant: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelGlimmerPagedAttentionQuantArgs,
        ) -> KestrelStatus,
    >,
}

impl KestrelGlimmerLogitSoftcapArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            input: empty_tensor_view(),
            out: empty_tensor_view(),
            cap: 0.0,
            multiplier: 0.0,
        }
    }
}

impl KestrelGlimmerKvWriteQuantArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            k: empty_tensor_view(),
            v: empty_tensor_view(),
            k_cache: empty_tensor_view(),
            v_cache: empty_tensor_view(),
            slot_mapping: empty_tensor_view(),
            num_tokens: 0,
            num_blocks: 0,
            block_size: 0,
            num_kv_heads: 0,
            head_dim: 0,
            quant_kind: 0,
        }
    }
}

impl KestrelGlimmerPagedAttentionQuantArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            q: empty_tensor_view(),
            k_cache: empty_tensor_view(),
            v_cache: empty_tensor_view(),
            out: empty_tensor_view(),
            block_table: empty_tensor_view(),
            seq_lens: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            softmax_scale: 0.0,
            sliding_window: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            block_size: 0,
            num_blocks: 0,
            quant_kind: 0,
        }
    }
}

impl KestrelGlimmerExtensionV1 {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_GLIMMER_EXT_VERSION,
            logit_softcap: None,
            kv_write_quant: None,
            paged_attention_quant: None,
        }
    }
}

pub const fn empty_glimmer_logit_softcap_args() -> KestrelGlimmerLogitSoftcapArgs {
    KestrelGlimmerLogitSoftcapArgs::new()
}
pub const fn empty_glimmer_kv_write_quant_args() -> KestrelGlimmerKvWriteQuantArgs {
    KestrelGlimmerKvWriteQuantArgs::new()
}
pub const fn empty_glimmer_paged_attention_quant_args() -> KestrelGlimmerPagedAttentionQuantArgs {
    KestrelGlimmerPagedAttentionQuantArgs::new()
}
pub const fn empty_glimmer_extension_v1() -> KestrelGlimmerExtensionV1 {
    KestrelGlimmerExtensionV1::new()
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
    KestrelGlimmerLogitSoftcapArgs,
    KestrelGlimmerKvWriteQuantArgs,
    KestrelGlimmerPagedAttentionQuantArgs,
    KestrelGlimmerExtensionV1,
);

mod ops;

pub use ops::{GlimmerOps, KvWriteQuantArgs, LogitSoftcapArgs, PagedAttentionQuantArgs};

#[cfg(test)]
mod layout_tests;

#[cfg(test)]
mod ops_tests;
