// SPDX-License-Identifier: Apache-2.0

//! Mistral 5 (NemoChonk / ML5) model-specific backend extension contract.
#![deny(unsafe_op_in_unsafe_fn)]

use core::ffi::CStr;
use core::ptr::null_mut;

use kestrel_backend_abi::{
    KestrelContext, KestrelExpertPool, KestrelPreparedWeight, KestrelStatus, KestrelStream,
    KestrelTensorView, empty_tensor_view,
};

pub const KESTREL_MISTRAL5_EXT_NAME: &CStr = c"mistral5.ops";
pub const KESTREL_MISTRAL5_EXT_VERSION: u32 = 1;
pub const KESTREL_MISTRAL5_EXT_V1_SIZE: u32 =
    kestrel_backend_abi::abi_size::<KestrelMistral5ExtensionV1>();

pub const KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND: u32 = 1 << 0;
pub const KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER: u32 = 1 << 0;
pub const KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE: u32 = 1 << 0;
pub const KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS: u32 = 1 << 0;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5WideReadArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub streams: KestrelTensorView,
    pub read_logit: KestrelTensorView,
    pub norm_weight: KestrelTensorView,
    pub out: KestrelTensorView,
    pub num_streams: u32,
    pub hidden_size: u32,
    pub eps: f32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5WideWriteArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub streams: KestrelTensorView,
    pub update: KestrelTensorView,
    pub extra_update: KestrelTensorView,
    pub write_logit: KestrelTensorView,
    pub retention_logit: KestrelTensorView,
    pub out: KestrelTensorView,
    pub num_streams: u32,
    pub hidden_size: u32,
    pub max_forget: f32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5ClampedRelu2Args {
    pub struct_size: u32,
    pub flags: u32,
    pub input: KestrelTensorView,
    pub out: KestrelTensorView,
    pub clamp_scale: f32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5GdpArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k: KestrelTensorView,
    pub v: KestrelTensorView,
    pub gate: KestrelTensorView,
    pub decay: KestrelTensorView,
    pub beta: KestrelTensorView,
    pub conv_weight: KestrelTensorView,
    pub dt_bias: KestrelTensorView,
    pub a_log: KestrelTensorView,
    pub norm_weight: KestrelTensorView,
    pub out: KestrelTensorView,
    pub conv_state: KestrelTensorView,
    pub ssm_state: KestrelTensorView,
    pub seq_slots: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub decay_lower_bound: f32,
    pub rms_eps: f32,
    pub l2norm_eps: f32,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub num_householder: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5DsaIndexerArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub hidden: KestrelTensorView,
    pub q_input_norm_weight: KestrelTensorView,
    pub q_input_norm_bias: KestrelTensorView,
    pub wq_b_weight: *mut KestrelPreparedWeight,
    pub wk_weight: *mut KestrelPreparedWeight,
    pub weights_proj_weight: *mut KestrelPreparedWeight,
    pub k_norm_weight: KestrelTensorView,
    pub k_norm_bias: KestrelTensorView,
    pub k_cache: KestrelTensorView,
    pub positions: KestrelTensorView,
    pub seq_slots: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub selected_out: KestrelTensorView,
    pub norm_eps: f32,
    pub q_amax_floor: f32,
    pub k_amax_floor: f32,
    pub num_heads: u32,
    pub index_head_dim: u32,
    pub topk: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5DsaAttentionArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k: KestrelTensorView,
    pub v: KestrelTensorView,
    pub k_cache: KestrelTensorView,
    pub v_cache: KestrelTensorView,
    pub positions: KestrelTensorView,
    pub seq_slots: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub selected_indices: KestrelTensorView,
    pub out: KestrelTensorView,
    pub softmax_scale: f32,
    pub kv_cache_scale_floor: f32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5LatentMoeArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub ffn_input: KestrelTensorView,
    pub shortcut: KestrelTensorView,
    pub gate_weight: *mut KestrelPreparedWeight,
    pub router_bias: KestrelTensorView,
    pub routed_down_weight: *mut KestrelPreparedWeight,
    pub routed_norm_weight: KestrelTensorView,
    pub routed_up_weight: *mut KestrelPreparedWeight,
    pub expert_w1: *const *mut KestrelPreparedWeight,
    pub expert_w2: *const *mut KestrelPreparedWeight,
    pub shared_w1: *mut KestrelPreparedWeight,
    pub shared_w2: *mut KestrelPreparedWeight,
    pub out: KestrelTensorView,
    pub routed_scale: f32,
    pub clamp_scale: f32,
    pub eps: f32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub latent_size: u32,
    pub expert_hidden_size: u32,
    pub shared_hidden_size: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5LatentMoeRouteArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub shortcut: KestrelTensorView,
    pub gate_weight: *mut KestrelPreparedWeight,
    pub router_bias: KestrelTensorView,
    pub selected_idx: KestrelTensorView,
    pub selected_weight: KestrelTensorView,
    pub routed_scale: f32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5LatentMoeCachedArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub ffn_input: KestrelTensorView,
    pub shortcut: KestrelTensorView,
    pub routed_down_weight: *mut KestrelPreparedWeight,
    pub routed_norm_weight: KestrelTensorView,
    pub routed_up_weight: *mut KestrelPreparedWeight,
    pub shared_w1: *mut KestrelPreparedWeight,
    pub shared_w2: *mut KestrelPreparedWeight,
    pub expert_pool: *mut KestrelExpertPool,
    pub expert_slots: KestrelTensorView,
    pub selected_idx: KestrelTensorView,
    pub selected_weight: KestrelTensorView,
    pub out: KestrelTensorView,
    pub clamp_scale: f32,
    pub eps: f32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub latent_size: u32,
    pub expert_hidden_size: u32,
    pub shared_hidden_size: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMistral5ExtensionV1 {
    pub struct_size: u32,
    pub version: u32,
    pub wide_read: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMistral5WideReadArgs,
        ) -> KestrelStatus,
    >,
    pub wide_write: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMistral5WideWriteArgs,
        ) -> KestrelStatus,
    >,
    pub clamped_relu2: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMistral5ClampedRelu2Args,
        ) -> KestrelStatus,
    >,
    pub gdp: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMistral5GdpArgs,
        ) -> KestrelStatus,
    >,
    pub dsa_indexer: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMistral5DsaIndexerArgs,
        ) -> KestrelStatus,
    >,
    pub dsa_attention: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMistral5DsaAttentionArgs,
        ) -> KestrelStatus,
    >,
    pub latent_moe: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMistral5LatentMoeArgs,
        ) -> KestrelStatus,
    >,
    pub latent_moe_route: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMistral5LatentMoeRouteArgs,
        ) -> KestrelStatus,
    >,
    pub latent_moe_cached: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMistral5LatentMoeCachedArgs,
        ) -> KestrelStatus,
    >,
}

impl KestrelMistral5WideReadArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            streams: empty_tensor_view(),
            read_logit: empty_tensor_view(),
            norm_weight: empty_tensor_view(),
            out: empty_tensor_view(),
            num_streams: 0,
            hidden_size: 0,
            eps: 0.0,
            reserved0: 0,
        }
    }
}

impl KestrelMistral5WideWriteArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            streams: empty_tensor_view(),
            update: empty_tensor_view(),
            extra_update: empty_tensor_view(),
            write_logit: empty_tensor_view(),
            retention_logit: empty_tensor_view(),
            out: empty_tensor_view(),
            num_streams: 0,
            hidden_size: 0,
            max_forget: 0.0,
            reserved0: 0,
        }
    }
}

impl KestrelMistral5ClampedRelu2Args {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            input: empty_tensor_view(),
            out: empty_tensor_view(),
            clamp_scale: 0.0,
            reserved0: 0,
        }
    }
}

impl KestrelMistral5GdpArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            q: empty_tensor_view(),
            k: empty_tensor_view(),
            v: empty_tensor_view(),
            gate: empty_tensor_view(),
            decay: empty_tensor_view(),
            beta: empty_tensor_view(),
            conv_weight: empty_tensor_view(),
            dt_bias: empty_tensor_view(),
            a_log: empty_tensor_view(),
            norm_weight: empty_tensor_view(),
            out: empty_tensor_view(),
            conv_state: empty_tensor_view(),
            ssm_state: empty_tensor_view(),
            seq_slots: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            decay_lower_bound: 0.0,
            rms_eps: 0.0,
            l2norm_eps: 0.0,
            num_k_heads: 0,
            num_v_heads: 0,
            num_householder: 0,
            key_head_dim: 0,
            value_head_dim: 0,
            conv_kernel: 0,
            reserved0: 0,
        }
    }
}

impl KestrelMistral5DsaIndexerArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            hidden: empty_tensor_view(),
            q_input_norm_weight: empty_tensor_view(),
            q_input_norm_bias: empty_tensor_view(),
            wq_b_weight: null_mut(),
            wk_weight: null_mut(),
            weights_proj_weight: null_mut(),
            k_norm_weight: empty_tensor_view(),
            k_norm_bias: empty_tensor_view(),
            k_cache: empty_tensor_view(),
            positions: empty_tensor_view(),
            seq_slots: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            selected_out: empty_tensor_view(),
            norm_eps: 0.0,
            q_amax_floor: 0.0,
            k_amax_floor: 0.0,
            num_heads: 0,
            index_head_dim: 0,
            topk: 0,
            reserved0: 0,
        }
    }
}

impl KestrelMistral5DsaAttentionArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            q: empty_tensor_view(),
            k: empty_tensor_view(),
            v: empty_tensor_view(),
            k_cache: empty_tensor_view(),
            v_cache: empty_tensor_view(),
            positions: empty_tensor_view(),
            seq_slots: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            selected_indices: empty_tensor_view(),
            out: empty_tensor_view(),
            softmax_scale: 0.0,
            kv_cache_scale_floor: 0.0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            reserved0: 0,
        }
    }
}

impl KestrelMistral5LatentMoeArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            ffn_input: empty_tensor_view(),
            shortcut: empty_tensor_view(),
            gate_weight: null_mut(),
            router_bias: empty_tensor_view(),
            routed_down_weight: null_mut(),
            routed_norm_weight: empty_tensor_view(),
            routed_up_weight: null_mut(),
            expert_w1: null_mut(),
            expert_w2: null_mut(),
            shared_w1: null_mut(),
            shared_w2: null_mut(),
            out: empty_tensor_view(),
            routed_scale: 0.0,
            clamp_scale: 0.0,
            eps: 0.0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            latent_size: 0,
            expert_hidden_size: 0,
            shared_hidden_size: 0,
            reserved0: 0,
        }
    }
}

impl KestrelMistral5LatentMoeRouteArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            shortcut: empty_tensor_view(),
            gate_weight: null_mut(),
            router_bias: empty_tensor_view(),
            selected_idx: empty_tensor_view(),
            selected_weight: empty_tensor_view(),
            routed_scale: 0.0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            reserved0: 0,
        }
    }
}

impl KestrelMistral5LatentMoeCachedArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            ffn_input: empty_tensor_view(),
            shortcut: empty_tensor_view(),
            routed_down_weight: null_mut(),
            routed_norm_weight: empty_tensor_view(),
            routed_up_weight: null_mut(),
            shared_w1: null_mut(),
            shared_w2: null_mut(),
            expert_pool: null_mut(),
            expert_slots: empty_tensor_view(),
            selected_idx: empty_tensor_view(),
            selected_weight: empty_tensor_view(),
            out: empty_tensor_view(),
            clamp_scale: 0.0,
            eps: 0.0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            latent_size: 0,
            expert_hidden_size: 0,
            shared_hidden_size: 0,
            reserved0: 0,
        }
    }
}

impl KestrelMistral5ExtensionV1 {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_MISTRAL5_EXT_VERSION,
            wide_read: None,
            wide_write: None,
            clamped_relu2: None,
            gdp: None,
            dsa_indexer: None,
            dsa_attention: None,
            latent_moe: None,
            latent_moe_route: None,
            latent_moe_cached: None,
        }
    }
}

pub const fn empty_mistral5_wide_read_args() -> KestrelMistral5WideReadArgs {
    KestrelMistral5WideReadArgs::new()
}
pub const fn empty_mistral5_wide_write_args() -> KestrelMistral5WideWriteArgs {
    KestrelMistral5WideWriteArgs::new()
}
pub const fn empty_mistral5_clamped_relu2_args() -> KestrelMistral5ClampedRelu2Args {
    KestrelMistral5ClampedRelu2Args::new()
}
pub const fn empty_mistral5_gdp_args() -> KestrelMistral5GdpArgs {
    KestrelMistral5GdpArgs::new()
}
pub const fn empty_mistral5_dsa_indexer_args() -> KestrelMistral5DsaIndexerArgs {
    KestrelMistral5DsaIndexerArgs::new()
}
pub const fn empty_mistral5_dsa_attention_args() -> KestrelMistral5DsaAttentionArgs {
    KestrelMistral5DsaAttentionArgs::new()
}
pub const fn empty_mistral5_latent_moe_args() -> KestrelMistral5LatentMoeArgs {
    KestrelMistral5LatentMoeArgs::new()
}
pub const fn empty_mistral5_latent_moe_route_args() -> KestrelMistral5LatentMoeRouteArgs {
    KestrelMistral5LatentMoeRouteArgs::new()
}
pub const fn empty_mistral5_latent_moe_cached_args() -> KestrelMistral5LatentMoeCachedArgs {
    KestrelMistral5LatentMoeCachedArgs::new()
}
pub const fn empty_mistral5_extension_v1() -> KestrelMistral5ExtensionV1 {
    KestrelMistral5ExtensionV1::new()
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
    KestrelMistral5WideReadArgs,
    KestrelMistral5WideWriteArgs,
    KestrelMistral5ClampedRelu2Args,
    KestrelMistral5GdpArgs,
    KestrelMistral5DsaIndexerArgs,
    KestrelMistral5DsaAttentionArgs,
    KestrelMistral5LatentMoeArgs,
    KestrelMistral5LatentMoeRouteArgs,
    KestrelMistral5LatentMoeCachedArgs,
    KestrelMistral5ExtensionV1,
);

mod ops;

pub use ops::{
    ClampedRelu2Args, DsaAttentionArgs, DsaIndexerArgs, GdpArgs, LatentMoeArgs,
    LatentMoeCachedArgs, LatentMoeRouteArgs, Mistral5Ops, WideReadArgs, WideWriteArgs,
};

#[cfg(test)]
mod layout_tests;

#[cfg(test)]
mod ops_tests;
