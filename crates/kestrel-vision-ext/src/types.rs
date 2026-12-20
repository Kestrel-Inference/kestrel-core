// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{
    KestrelContext, KestrelStatus, KestrelStream, KestrelTensorView, empty_tensor_view,
};

use crate::{
    KESTREL_VISION_EXT_ABI_MAJOR, KESTREL_VISION_EXT_ABI_MINOR, KESTREL_VISION_EXT_VERSION,
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelVisionNormalizePatchifyArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub src: KestrelTensorView,
    pub dst: KestrelTensorView,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub num_patches: u32,
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub patch_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelVisionLayernormArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub input: KestrelTensorView,
    pub weight: KestrelTensorView,
    pub bias: KestrelTensorView,
    pub out: KestrelTensorView,
    pub rows: u32,
    pub cols: u32,
    pub eps: f32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelVisionGeluArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub input: KestrelTensorView,
    pub out: KestrelTensorView,
    pub count: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelVisionRope2dArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k: KestrelTensorView,
    pub cos: KestrelTensorView,
    pub sin: KestrelTensorView,
    pub tokens: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelVisionVarlenSdpaArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub q: KestrelTensorView,
    pub k: KestrelTensorView,
    pub v: KestrelTensorView,
    pub out: KestrelTensorView,
    pub cu_seqlens: KestrelTensorView,
    pub softmax_scale: f32,
    pub num_seqs: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelVisionSpatialMergeArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub input: KestrelTensorView,
    pub output: KestrelTensorView,
    pub grid_hw: KestrelTensorView,
    pub cu_seqlens: KestrelTensorView,
    pub num_images: u32,
    pub num_patches: u32,
    pub hidden_size: u32,
    pub merge_size: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelVisionRowGatherArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub src: KestrelTensorView,
    pub indices: KestrelTensorView,
    pub dst: KestrelTensorView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelVisionScatterEmbedArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub src: KestrelTensorView,
    pub positions: KestrelTensorView,
    pub dst: KestrelTensorView,
    pub count: u32,
    pub tokens: u32,
    pub hidden_size: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelVisionApi {
    pub struct_size: u32,
    pub version: u32,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub normalize_patchify: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelVisionNormalizePatchifyArgs,
        ) -> KestrelStatus,
    >,
    pub layernorm: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelVisionLayernormArgs,
        ) -> KestrelStatus,
    >,
    pub gelu: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelVisionGeluArgs,
        ) -> KestrelStatus,
    >,
    pub rope_2d: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelVisionRope2dArgs,
        ) -> KestrelStatus,
    >,
    pub varlen_sdpa: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelVisionVarlenSdpaArgs,
        ) -> KestrelStatus,
    >,
    pub spatial_merge: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelVisionSpatialMergeArgs,
        ) -> KestrelStatus,
    >,
    pub row_gather: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelVisionRowGatherArgs,
        ) -> KestrelStatus,
    >,
    pub scatter_embed: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelVisionScatterEmbedArgs,
        ) -> KestrelStatus,
    >,
}

impl KestrelVisionNormalizePatchifyArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            src: empty_tensor_view(),
            dst: empty_tensor_view(),
            mean: [0.0; 3],
            std: [0.0; 3],
            num_patches: 0,
            patch_size: 0,
            temporal_patch_size: 0,
            patch_dim: 0,
        }
    }
}

impl KestrelVisionLayernormArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            input: empty_tensor_view(),
            weight: empty_tensor_view(),
            bias: empty_tensor_view(),
            out: empty_tensor_view(),
            rows: 0,
            cols: 0,
            eps: 0.0,
            reserved0: 0,
        }
    }
}

impl KestrelVisionGeluArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            input: empty_tensor_view(),
            out: empty_tensor_view(),
            count: 0,
            reserved0: 0,
        }
    }
}

impl KestrelVisionRope2dArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            q: empty_tensor_view(),
            k: empty_tensor_view(),
            cos: empty_tensor_view(),
            sin: empty_tensor_view(),
            tokens: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
        }
    }
}

impl KestrelVisionVarlenSdpaArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            q: empty_tensor_view(),
            k: empty_tensor_view(),
            v: empty_tensor_view(),
            out: empty_tensor_view(),
            cu_seqlens: empty_tensor_view(),
            softmax_scale: 0.0,
            num_seqs: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            reserved0: 0,
        }
    }
}

impl KestrelVisionSpatialMergeArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            input: empty_tensor_view(),
            output: empty_tensor_view(),
            grid_hw: empty_tensor_view(),
            cu_seqlens: empty_tensor_view(),
            num_images: 0,
            num_patches: 0,
            hidden_size: 0,
            merge_size: 0,
        }
    }
}

impl KestrelVisionRowGatherArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            src: empty_tensor_view(),
            indices: empty_tensor_view(),
            dst: empty_tensor_view(),
        }
    }
}

impl KestrelVisionScatterEmbedArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            flags: 0,
            src: empty_tensor_view(),
            positions: empty_tensor_view(),
            dst: empty_tensor_view(),
            count: 0,
            tokens: 0,
            hidden_size: 0,
            reserved0: 0,
        }
    }
}

impl KestrelVisionApi {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_VISION_EXT_VERSION,
            abi_major: KESTREL_VISION_EXT_ABI_MAJOR,
            abi_minor: KESTREL_VISION_EXT_ABI_MINOR,
            normalize_patchify: None,
            layernorm: None,
            gelu: None,
            rope_2d: None,
            varlen_sdpa: None,
            spatial_merge: None,
            row_gather: None,
            scatter_embed: None,
        }
    }
}

pub const fn empty_vision_normalize_patchify_args() -> KestrelVisionNormalizePatchifyArgs {
    KestrelVisionNormalizePatchifyArgs::new()
}

pub const fn empty_vision_layernorm_args() -> KestrelVisionLayernormArgs {
    KestrelVisionLayernormArgs::new()
}

pub const fn empty_vision_gelu_args() -> KestrelVisionGeluArgs {
    KestrelVisionGeluArgs::new()
}

pub const fn empty_vision_rope_2d_args() -> KestrelVisionRope2dArgs {
    KestrelVisionRope2dArgs::new()
}

pub const fn empty_vision_varlen_sdpa_args() -> KestrelVisionVarlenSdpaArgs {
    KestrelVisionVarlenSdpaArgs::new()
}

pub const fn empty_vision_spatial_merge_args() -> KestrelVisionSpatialMergeArgs {
    KestrelVisionSpatialMergeArgs::new()
}

pub const fn empty_vision_row_gather_args() -> KestrelVisionRowGatherArgs {
    KestrelVisionRowGatherArgs::new()
}

pub const fn empty_vision_scatter_embed_args() -> KestrelVisionScatterEmbedArgs {
    KestrelVisionScatterEmbedArgs::new()
}

pub const fn empty_vision_api() -> KestrelVisionApi {
    KestrelVisionApi::new()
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
    KestrelVisionNormalizePatchifyArgs,
    KestrelVisionLayernormArgs,
    KestrelVisionGeluArgs,
    KestrelVisionRope2dArgs,
    KestrelVisionVarlenSdpaArgs,
    KestrelVisionSpatialMergeArgs,
    KestrelVisionRowGatherArgs,
    KestrelVisionScatterEmbedArgs,
    KestrelVisionApi,
);
