// SPDX-License-Identifier: Apache-2.0

//! Qwen4-specific backend extension contract (Qwen4 ops and QSA ops).
#![deny(unsafe_op_in_unsafe_fn)]

use core::ffi::CStr;

use kestrel_backend::BackendError;
use kestrel_backend_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KestrelContext, KestrelMoeForwardCachedArgs,
    KestrelPreparedWeight, KestrelStatus, KestrelStream, KestrelTensorView, empty_tensor_view,
};

pub const KESTREL_QWEN4_OPS_EXT_NAME: &CStr = c"qwen4.ops";
pub const KESTREL_QWEN4_OPS_EXT_VERSION: u32 = 1;
pub const KESTREL_QWEN4_MOE_EXT_NAME: &CStr = c"qwen4.moe.ops";
pub const KESTREL_QWEN4_MOE_EXT_VERSION: u32 = 1;
pub const KESTREL_QWEN4_MOE_EXT_V1_SIZE: u32 = 16;
pub const KESTREL_QWEN4_QSA_EXT_NAME: &CStr = c"qwen4.qsa.ops";
pub const KESTREL_QWEN4_QSA_EXT_VERSION: u32 = 1;
pub const KESTREL_QWEN4_STATE_EXT_NAME: &CStr = c"qwen4.state.ops";
pub const KESTREL_QWEN4_STATE_EXT_VERSION: u32 = 1;
pub const KESTREL_QWEN4_STATE_EXT_V1_SIZE: u32 =
    kestrel_backend_abi::abi_size::<KestrelQwen4StateOpsExtensionV1>();
pub const KESTREL_QWEN4_OPS_EXT_V1_SIZE: u32 =
    kestrel_backend_abi::abi_size::<KestrelQwen4OpsExtensionV1>();
pub const KESTREL_QWEN4_QSA_EXT_V1_SIZE: u32 =
    kestrel_backend_abi::abi_size::<KestrelQwen4QsaExtensionV1>();

pub const KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED: u32 = 1 << 1;
pub const KESTREL_GDN_FLAG_SIGMOID_GATE: u32 = 1 << 0;
pub const KESTREL_GDN_FLAG_SUPPORTED_MASK: u32 =
    KESTREL_GDN_FLAG_SIGMOID_GATE | KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
pub const KESTREL_PLE_FLAG_SUPPORTED_MASK: u32 = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
pub const KESTREL_QSA_INDEXER_FLAG_INTERLEAVED: u32 = 1 << 0;
/// Update indexer pooled/tail state only; skip score top-k selection and
/// selected-token output. `q`/`selected_out` views remain validated for shape
/// but are not read or written.
pub const KESTREL_QSA_INDEXER_FLAG_STATE_ONLY: u32 = 1 << 3;
pub const KESTREL_QSA_INDEXER_FLAG_SUPPORTED_MASK: u32 = KESTREL_QSA_INDEXER_FLAG_INTERLEAVED
    | KESTREL_QSA_INDEXER_FLAG_STATE_ONLY
    | KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
pub const KESTREL_QSA_ATTENTION_FLAG_SUPPORTED_MASK: u32 = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;

/// Returns whether a backend rejected a prevalidated call because it does not
/// implement the prevalidated flag bit (or a shape unsupported by the device
/// metadata path). Prevalidated wrappers retry once with the bit cleared.
pub(crate) fn prevalidated_flag_rejected(error: &BackendError) -> bool {
    matches!(
        error,
        BackendError::Status { code, .. }
            if *code == KESTREL_ERR_INVALID_ARG || *code == KESTREL_ERR_UNSUPPORTED
    )
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelGdnCoreArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub qkv: KestrelTensorView,
    pub z: KestrelTensorView,
    pub b: KestrelTensorView,
    pub a: KestrelTensorView,
    pub conv_weight: KestrelTensorView,
    pub dt_bias: KestrelTensorView,
    pub a_log: KestrelTensorView,
    pub norm_weight: KestrelTensorView,
    pub out: KestrelTensorView,
    pub conv_state: KestrelTensorView,
    pub ssm_state: KestrelTensorView,
    pub seq_slots: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub rms_eps: f32,
    pub l2norm_eps: f32,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelGdnCoreStateOutArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub qkv: KestrelTensorView,
    pub z: KestrelTensorView,
    pub b: KestrelTensorView,
    pub a: KestrelTensorView,
    pub conv_weight: KestrelTensorView,
    pub dt_bias: KestrelTensorView,
    pub a_log: KestrelTensorView,
    pub norm_weight: KestrelTensorView,
    pub out: KestrelTensorView,
    pub conv_state_in: KestrelTensorView,
    pub ssm_state_in: KestrelTensorView,
    pub conv_state_out: KestrelTensorView,
    pub ssm_state_out: KestrelTensorView,
    pub seq_slots: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub rms_eps: f32,
    pub l2norm_eps: f32,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelQwen4StateOpsExtensionV1 {
    pub struct_size: u32,
    pub version: u32,
    pub gdn_core_state_out: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelGdnCoreStateOutArgs,
        ) -> KestrelStatus,
    >,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelHyperConnectionPreArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub input: KestrelTensorView,
    pub norm_weight: KestrelTensorView,
    pub down_weight: *mut KestrelPreparedWeight,
    pub up_weight: *mut KestrelPreparedWeight,
    pub inject_weight: *mut KestrelPreparedWeight,
    pub mixed_out: KestrelTensorView,
    pub inject_out: KestrelTensorView,
    pub eps: f32,
    pub hc_count: u32,
    pub hidden_size: u32,
    pub lowrank: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelHyperConnectionPostArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub residual: KestrelTensorView,
    pub block_out: KestrelTensorView,
    pub inject_w: KestrelTensorView,
    pub out: KestrelTensorView,
    pub hc_count: u32,
    pub hidden_size: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelPleForwardArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub hyper: KestrelTensorView,
    pub ngram_rows: KestrelTensorView,
    pub key_weight: *mut KestrelPreparedWeight,
    pub value_weight: *mut KestrelPreparedWeight,
    pub table_weight: *mut KestrelPreparedWeight,
    pub norm_key: KestrelTensorView,
    pub norm_query: KestrelTensorView,
    pub norm_conv: KestrelTensorView,
    pub conv_weight: KestrelTensorView,
    pub out: KestrelTensorView,
    pub conv_state: KestrelTensorView,
    pub seq_slots: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub eps: f32,
    pub hc_count: u32,
    pub hidden_size: u32,
    pub ngram_heads: u32,
    pub head_dim_per_ngram: u32,
    pub ple_conv_kernel: u32,
    pub conv_dilation: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelPleEmbeddedArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub hyper: KestrelTensorView,
    pub embeddings: KestrelTensorView,
    pub key_weight: *mut KestrelPreparedWeight,
    pub value_weight: *mut KestrelPreparedWeight,
    pub norm_key: KestrelTensorView,
    pub norm_query: KestrelTensorView,
    pub norm_conv: KestrelTensorView,
    pub conv_weight: KestrelTensorView,
    pub out: KestrelTensorView,
    pub conv_state: KestrelTensorView,
    pub seq_slots: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub eps: f32,
    pub hc_count: u32,
    pub hidden_size: u32,
    pub ple_embed_dim: u32,
    pub ple_conv_kernel: u32,
    pub conv_dilation: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelQsaIndexerArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k_raw: KestrelTensorView,
    pub k_norm: KestrelTensorView,
    pub positions: KestrelTensorView,
    pub cos_sin_cache: KestrelTensorView,
    pub seq_slots: KestrelTensorView,
    pub seq_lens: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub pooled_keys: KestrelTensorView,
    pub tail_keys: KestrelTensorView,
    pub tail_group_start_pos: KestrelTensorView,
    pub selected_out: KestrelTensorView,
    pub eps: f32,
    pub rotary_dim: u32,
    pub num_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub compress_ratio: u32,
    pub budget: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelQsaAttentionArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k_cache: KestrelTensorView,
    pub v_cache: KestrelTensorView,
    pub out: KestrelTensorView,
    pub block_table: KestrelTensorView,
    pub seq_lens: KestrelTensorView,
    pub query_lens: KestrelTensorView,
    pub selected_indices: KestrelTensorView,
    pub softmax_scale: f32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelQwen4OpsExtensionV1 {
    pub struct_size: u32,
    pub version: u32,
    pub gdn_core: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelGdnCoreArgs,
        ) -> KestrelStatus,
    >,
    pub hyper_connection_pre: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelHyperConnectionPreArgs,
        ) -> KestrelStatus,
    >,
    pub hyper_connection_post: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelHyperConnectionPostArgs,
        ) -> KestrelStatus,
    >,
    pub ple_forward: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelPleForwardArgs,
        ) -> KestrelStatus,
    >,
    pub ple_forward_embedded: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelPleEmbeddedArgs,
        ) -> KestrelStatus,
    >,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelQwen4QsaExtensionV1 {
    pub struct_size: u32,
    pub version: u32,
    pub qsa_indexer: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelQsaIndexerArgs,
        ) -> KestrelStatus,
    >,
    pub qsa_attention: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelQsaAttentionArgs,
        ) -> KestrelStatus,
    >,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelQwen4MoeExtensionV1 {
    pub struct_size: u32,
    pub version: u32,
    pub moe_forward_cached_resume: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMoeForwardCachedArgs,
        ) -> KestrelStatus,
    >,
}

impl KestrelGdnCoreArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            qkv: empty_tensor_view(),
            z: empty_tensor_view(),
            b: empty_tensor_view(),
            a: empty_tensor_view(),
            conv_weight: empty_tensor_view(),
            dt_bias: empty_tensor_view(),
            a_log: empty_tensor_view(),
            norm_weight: empty_tensor_view(),
            out: empty_tensor_view(),
            conv_state: empty_tensor_view(),
            ssm_state: empty_tensor_view(),
            seq_slots: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            rms_eps: 0.0,
            l2norm_eps: 0.0,
            num_k_heads: 0,
            num_v_heads: 0,
            key_head_dim: 0,
            value_head_dim: 0,
            conv_kernel: 0,
            reserved0: 0,
        }
    }
}

impl KestrelHyperConnectionPreArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            input: empty_tensor_view(),
            norm_weight: empty_tensor_view(),
            down_weight: core::ptr::null_mut(),
            up_weight: core::ptr::null_mut(),
            inject_weight: core::ptr::null_mut(),
            mixed_out: empty_tensor_view(),
            inject_out: empty_tensor_view(),
            eps: 0.0,
            hc_count: 0,
            hidden_size: 0,
            lowrank: 0,
            reserved0: 0,
        }
    }
}

impl KestrelHyperConnectionPostArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            residual: empty_tensor_view(),
            block_out: empty_tensor_view(),
            inject_w: empty_tensor_view(),
            out: empty_tensor_view(),
            hc_count: 0,
            hidden_size: 0,
            reserved0: 0,
            reserved1: 0,
        }
    }
}

impl KestrelPleForwardArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            hyper: empty_tensor_view(),
            ngram_rows: empty_tensor_view(),
            key_weight: core::ptr::null_mut(),
            value_weight: core::ptr::null_mut(),
            table_weight: core::ptr::null_mut(),
            norm_key: empty_tensor_view(),
            norm_query: empty_tensor_view(),
            norm_conv: empty_tensor_view(),
            conv_weight: empty_tensor_view(),
            out: empty_tensor_view(),
            conv_state: empty_tensor_view(),
            seq_slots: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            eps: 0.0,
            hc_count: 0,
            hidden_size: 0,
            ngram_heads: 0,
            head_dim_per_ngram: 0,
            ple_conv_kernel: 0,
            conv_dilation: 0,
            reserved0: 0,
        }
    }
}

impl KestrelPleEmbeddedArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            hyper: empty_tensor_view(),
            embeddings: empty_tensor_view(),
            key_weight: core::ptr::null_mut(),
            value_weight: core::ptr::null_mut(),
            norm_key: empty_tensor_view(),
            norm_query: empty_tensor_view(),
            norm_conv: empty_tensor_view(),
            conv_weight: empty_tensor_view(),
            out: empty_tensor_view(),
            conv_state: empty_tensor_view(),
            seq_slots: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            eps: 0.0,
            hc_count: 0,
            hidden_size: 0,
            ple_embed_dim: 0,
            ple_conv_kernel: 0,
            conv_dilation: 0,
            reserved0: 0,
        }
    }
}

impl KestrelQsaIndexerArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            q: empty_tensor_view(),
            k_raw: empty_tensor_view(),
            k_norm: empty_tensor_view(),
            positions: empty_tensor_view(),
            cos_sin_cache: empty_tensor_view(),
            seq_slots: empty_tensor_view(),
            seq_lens: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            pooled_keys: empty_tensor_view(),
            tail_keys: empty_tensor_view(),
            tail_group_start_pos: empty_tensor_view(),
            selected_out: empty_tensor_view(),
            eps: 0.0,
            rotary_dim: 0,
            num_heads: 0,
            kv_heads: 0,
            head_dim: 0,
            compress_ratio: 0,
            budget: 0,
            reserved0: 0,
        }
    }
}

impl KestrelQsaAttentionArgs {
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
            selected_indices: empty_tensor_view(),
            softmax_scale: 0.0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            block_size: 0,
            reserved0: 0,
            reserved1: 0,
        }
    }
}

impl KestrelQwen4OpsExtensionV1 {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_QWEN4_OPS_EXT_VERSION,
            gdn_core: None,
            hyper_connection_pre: None,
            hyper_connection_post: None,
            ple_forward: None,
            ple_forward_embedded: None,
        }
    }
}

impl KestrelGdnCoreStateOutArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            qkv: empty_tensor_view(),
            z: empty_tensor_view(),
            b: empty_tensor_view(),
            a: empty_tensor_view(),
            conv_weight: empty_tensor_view(),
            dt_bias: empty_tensor_view(),
            a_log: empty_tensor_view(),
            norm_weight: empty_tensor_view(),
            out: empty_tensor_view(),
            conv_state_in: empty_tensor_view(),
            ssm_state_in: empty_tensor_view(),
            conv_state_out: empty_tensor_view(),
            ssm_state_out: empty_tensor_view(),
            seq_slots: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            rms_eps: 0.0,
            l2norm_eps: 0.0,
            num_k_heads: 0,
            num_v_heads: 0,
            key_head_dim: 0,
            value_head_dim: 0,
            conv_kernel: 0,
            reserved0: 0,
        }
    }
}

impl KestrelQwen4StateOpsExtensionV1 {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_QWEN4_STATE_EXT_VERSION,
            gdn_core_state_out: None,
        }
    }
}

impl KestrelQwen4QsaExtensionV1 {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_QWEN4_QSA_EXT_VERSION,
            qsa_indexer: None,
            qsa_attention: None,
        }
    }
}

impl KestrelQwen4MoeExtensionV1 {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_QWEN4_MOE_EXT_VERSION,
            moe_forward_cached_resume: None,
        }
    }
}

pub const fn empty_gdn_core_args() -> KestrelGdnCoreArgs {
    KestrelGdnCoreArgs::new()
}

pub const fn empty_hyper_connection_pre_args() -> KestrelHyperConnectionPreArgs {
    KestrelHyperConnectionPreArgs::new()
}

pub const fn empty_hyper_connection_post_args() -> KestrelHyperConnectionPostArgs {
    KestrelHyperConnectionPostArgs::new()
}

pub const fn empty_ple_forward_args() -> KestrelPleForwardArgs {
    KestrelPleForwardArgs::new()
}

pub const fn empty_ple_embedded_args() -> KestrelPleEmbeddedArgs {
    KestrelPleEmbeddedArgs::new()
}

pub const fn empty_qsa_indexer_args() -> KestrelQsaIndexerArgs {
    KestrelQsaIndexerArgs::new()
}

pub const fn empty_qsa_attention_args() -> KestrelQsaAttentionArgs {
    KestrelQsaAttentionArgs::new()
}

pub const fn empty_qwen4_ops_extension_v1() -> KestrelQwen4OpsExtensionV1 {
    KestrelQwen4OpsExtensionV1::new()
}

pub const fn empty_qwen4_qsa_extension_v1() -> KestrelQwen4QsaExtensionV1 {
    KestrelQwen4QsaExtensionV1::new()
}

pub const fn empty_qwen4_state_extension_v1() -> KestrelQwen4StateOpsExtensionV1 {
    KestrelQwen4StateOpsExtensionV1::new()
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
    KestrelGdnCoreArgs,
    KestrelGdnCoreStateOutArgs,
    KestrelHyperConnectionPreArgs,
    KestrelHyperConnectionPostArgs,
    KestrelPleForwardArgs,
    KestrelPleEmbeddedArgs,
    KestrelQsaIndexerArgs,
    KestrelQsaAttentionArgs,
    KestrelQwen4OpsExtensionV1,
    KestrelQwen4MoeExtensionV1,
    KestrelQwen4MoeRingExtensionV1,
    KestrelQwen4QsaExtensionV1,
    KestrelQwen4StateOpsExtensionV1,
);

mod moe;
mod ops;
mod qsa;
mod ring;
mod state;

pub use moe::Qwen4MoeOps;
pub use ops::{
    GdnCoreArgs, HyperConnectionPostArgs, HyperConnectionPreArgs, PleEmbeddedArgs, PleForwardArgs,
    Qwen4Ops,
};
pub use qsa::{QsaAttentionArgs, QsaIndexerArgs, Qwen4QsaOps};
pub use ring::{
    KESTREL_MOE_RING_ANSWER_FAILED, KESTREL_MOE_RING_FLAG_NORM_TOPK_PROB,
    KESTREL_MOE_RING_LANE_BYTES, KESTREL_QWEN4_MOE_RING_EXT_NAME,
    KESTREL_QWEN4_MOE_RING_EXT_V1_SIZE, KESTREL_QWEN4_MOE_RING_EXT_VERSION,
    KESTREL_QWEN4_RING_SUPPORT_MAPPED, KestrelMoeRingRaiseArgs, KestrelMoeRingWaitArgs,
    KestrelMoeRoutePublishArgs, KestrelQwen4MoeRingExtensionV1, Qwen4MoeRingOps,
    RingRoutePublishArgs, RingWaitArgs,
};
pub use state::{GdnCoreStateOutArgs, Qwen4StateOps};

#[cfg(test)]
mod layout_tests;
