use core::mem::{align_of, offset_of, size_of};

use crate::{
    KESTREL_VISION_EXT_ABI_MAJOR, KESTREL_VISION_EXT_ABI_MINOR, KESTREL_VISION_EXT_NAME,
    KESTREL_VISION_EXT_V1_SIZE, KESTREL_VISION_EXT_VERSION,
    KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE, KESTREL_VISION_GELU_FLAG_TANH,
    KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST, KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER,
    KESTREL_VISION_ROPE_FLAG_NEOX, KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES,
    KESTREL_VISION_SDPA_FLAG_CAUSAL, KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE,
    KestrelVisionApi, KestrelVisionGeluArgs, KestrelVisionLayernormArgs,
    KestrelVisionNormalizePatchifyArgs, KestrelVisionRope2dArgs, KestrelVisionRowGatherArgs,
    KestrelVisionScatterEmbedArgs, KestrelVisionSpatialMergeArgs, KestrelVisionVarlenSdpaArgs,
    empty_vision_api, empty_vision_gelu_args, empty_vision_layernorm_args,
    empty_vision_normalize_patchify_args, empty_vision_rope_2d_args, empty_vision_row_gather_args,
    empty_vision_scatter_embed_args, empty_vision_spatial_merge_args,
    empty_vision_varlen_sdpa_args,
};

#[test]
fn vision_constants_match_contract() {
    assert_eq!(KESTREL_VISION_EXT_NAME.to_bytes(), b"kestrel.vision.ops");
    assert_eq!(KESTREL_VISION_EXT_VERSION, 1);
    assert_eq!(KESTREL_VISION_EXT_ABI_MAJOR, 1);
    assert_eq!(KESTREL_VISION_EXT_ABI_MINOR, 1);
    assert_eq!(KESTREL_VISION_EXT_V1_SIZE, 80);
    assert_eq!(
        size_of::<KestrelVisionApi>() as u32,
        KESTREL_VISION_EXT_V1_SIZE
    );
    assert_eq!(KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST, 1);
    assert_eq!(KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER, 2);
    assert_eq!(KESTREL_VISION_GELU_FLAG_TANH, 1);
    assert_eq!(KESTREL_VISION_ROPE_FLAG_NEOX, 1);
    assert_eq!(KESTREL_VISION_SDPA_FLAG_CAUSAL, 1);
    assert_eq!(KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE, 1);
    assert_eq!(KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE, 1);
    assert_eq!(KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES, 1);
}

#[test]
fn normalize_patchify_args_layout() {
    assert_eq!(align_of::<KestrelVisionNormalizePatchifyArgs>(), 8);
    assert_eq!(size_of::<KestrelVisionNormalizePatchifyArgs>(), 304);
    assert_eq!(
        offset_of!(KestrelVisionNormalizePatchifyArgs, struct_size),
        0
    );
    assert_eq!(offset_of!(KestrelVisionNormalizePatchifyArgs, flags), 4);
    assert_eq!(offset_of!(KestrelVisionNormalizePatchifyArgs, src), 8);
    assert_eq!(offset_of!(KestrelVisionNormalizePatchifyArgs, dst), 136);
    assert_eq!(offset_of!(KestrelVisionNormalizePatchifyArgs, mean), 264);
    assert_eq!(offset_of!(KestrelVisionNormalizePatchifyArgs, std), 276);
    assert_eq!(
        offset_of!(KestrelVisionNormalizePatchifyArgs, num_patches),
        288
    );
    assert_eq!(
        offset_of!(KestrelVisionNormalizePatchifyArgs, patch_size),
        292
    );
    assert_eq!(
        offset_of!(KestrelVisionNormalizePatchifyArgs, temporal_patch_size),
        296
    );
    assert_eq!(
        offset_of!(KestrelVisionNormalizePatchifyArgs, patch_dim),
        300
    );
}

#[test]
fn layernorm_args_layout() {
    assert_eq!(align_of::<KestrelVisionLayernormArgs>(), 8);
    assert_eq!(size_of::<KestrelVisionLayernormArgs>(), 536);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, flags), 4);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, input), 8);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, weight), 136);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, bias), 264);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, out), 392);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, rows), 520);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, cols), 524);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, eps), 528);
    assert_eq!(offset_of!(KestrelVisionLayernormArgs, reserved0), 532);
}

#[test]
fn gelu_args_layout() {
    assert_eq!(align_of::<KestrelVisionGeluArgs>(), 8);
    assert_eq!(size_of::<KestrelVisionGeluArgs>(), 272);
    assert_eq!(offset_of!(KestrelVisionGeluArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelVisionGeluArgs, flags), 4);
    assert_eq!(offset_of!(KestrelVisionGeluArgs, input), 8);
    assert_eq!(offset_of!(KestrelVisionGeluArgs, out), 136);
    assert_eq!(offset_of!(KestrelVisionGeluArgs, count), 264);
    assert_eq!(offset_of!(KestrelVisionGeluArgs, reserved0), 268);
}

#[test]
fn rope_2d_args_layout() {
    assert_eq!(align_of::<KestrelVisionRope2dArgs>(), 8);
    assert_eq!(size_of::<KestrelVisionRope2dArgs>(), 536);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, flags), 4);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, q), 8);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, k), 136);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, cos), 264);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, sin), 392);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, tokens), 520);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, num_q_heads), 524);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, num_kv_heads), 528);
    assert_eq!(offset_of!(KestrelVisionRope2dArgs, head_dim), 532);
}

#[test]
fn varlen_sdpa_args_layout() {
    assert_eq!(align_of::<KestrelVisionVarlenSdpaArgs>(), 8);
    assert_eq!(size_of::<KestrelVisionVarlenSdpaArgs>(), 672);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, flags), 4);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, q), 8);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, k), 136);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, v), 264);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, out), 392);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, cu_seqlens), 520);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, softmax_scale), 648);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, num_seqs), 652);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, num_q_heads), 656);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, num_kv_heads), 660);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, head_dim), 664);
    assert_eq!(offset_of!(KestrelVisionVarlenSdpaArgs, reserved0), 668);
}

#[test]
fn spatial_merge_args_layout() {
    assert_eq!(align_of::<KestrelVisionSpatialMergeArgs>(), 8);
    assert_eq!(size_of::<KestrelVisionSpatialMergeArgs>(), 536);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, flags), 4);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, input), 8);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, output), 136);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, grid_hw), 264);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, cu_seqlens), 392);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, num_images), 520);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, num_patches), 524);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, hidden_size), 528);
    assert_eq!(offset_of!(KestrelVisionSpatialMergeArgs, merge_size), 532);
}

#[test]
fn row_gather_args_layout() {
    assert_eq!(align_of::<KestrelVisionRowGatherArgs>(), 8);
    assert_eq!(size_of::<KestrelVisionRowGatherArgs>(), 392);
    assert_eq!(offset_of!(KestrelVisionRowGatherArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelVisionRowGatherArgs, flags), 4);
    assert_eq!(offset_of!(KestrelVisionRowGatherArgs, src), 8);
    assert_eq!(offset_of!(KestrelVisionRowGatherArgs, indices), 136);
    assert_eq!(offset_of!(KestrelVisionRowGatherArgs, dst), 264);
}

#[test]
fn scatter_embed_args_layout() {
    assert_eq!(align_of::<KestrelVisionScatterEmbedArgs>(), 8);
    assert_eq!(size_of::<KestrelVisionScatterEmbedArgs>(), 408);
    assert_eq!(offset_of!(KestrelVisionScatterEmbedArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelVisionScatterEmbedArgs, flags), 4);
    assert_eq!(offset_of!(KestrelVisionScatterEmbedArgs, src), 8);
    assert_eq!(offset_of!(KestrelVisionScatterEmbedArgs, positions), 136);
    assert_eq!(offset_of!(KestrelVisionScatterEmbedArgs, dst), 264);
    assert_eq!(offset_of!(KestrelVisionScatterEmbedArgs, count), 392);
    assert_eq!(offset_of!(KestrelVisionScatterEmbedArgs, tokens), 396);
    assert_eq!(offset_of!(KestrelVisionScatterEmbedArgs, hidden_size), 400);
    assert_eq!(offset_of!(KestrelVisionScatterEmbedArgs, reserved0), 404);
}

#[test]
fn vision_api_layout() {
    assert_eq!(align_of::<KestrelVisionApi>(), 8);
    assert_eq!(size_of::<KestrelVisionApi>(), 80);
    assert_eq!(offset_of!(KestrelVisionApi, struct_size), 0);
    assert_eq!(offset_of!(KestrelVisionApi, version), 4);
    assert_eq!(offset_of!(KestrelVisionApi, abi_major), 8);
    assert_eq!(offset_of!(KestrelVisionApi, abi_minor), 12);
    assert_eq!(offset_of!(KestrelVisionApi, normalize_patchify), 16);
    assert_eq!(offset_of!(KestrelVisionApi, layernorm), 24);
    assert_eq!(offset_of!(KestrelVisionApi, gelu), 32);
    assert_eq!(offset_of!(KestrelVisionApi, rope_2d), 40);
    assert_eq!(offset_of!(KestrelVisionApi, varlen_sdpa), 48);
    assert_eq!(offset_of!(KestrelVisionApi, spatial_merge), 56);
    assert_eq!(offset_of!(KestrelVisionApi, row_gather), 64);
    assert_eq!(offset_of!(KestrelVisionApi, scatter_embed), 72);
}

#[test]
fn vision_args_new_initializes_struct_size_and_zeroed_payload() {
    let normalize = KestrelVisionNormalizePatchifyArgs::new();
    assert_eq!(
        normalize.struct_size,
        size_of::<KestrelVisionNormalizePatchifyArgs>() as u32
    );
    assert_eq!(normalize.flags, 0);
    assert!(normalize.src.buffer.is_null());
    assert!(normalize.dst.buffer.is_null());
    assert_eq!(normalize.mean, [0.0; 3]);
    assert_eq!(normalize.std, [0.0; 3]);
    assert_eq!(normalize.num_patches, 0);
    assert_eq!(normalize.patch_size, 0);
    assert_eq!(normalize.temporal_patch_size, 0);
    assert_eq!(normalize.patch_dim, 0);

    let layernorm = KestrelVisionLayernormArgs::new();
    assert_eq!(
        layernorm.struct_size,
        size_of::<KestrelVisionLayernormArgs>() as u32
    );
    assert_eq!(layernorm.flags, 0);
    assert!(layernorm.input.buffer.is_null());
    assert!(layernorm.weight.buffer.is_null());
    assert!(layernorm.bias.buffer.is_null());
    assert!(layernorm.out.buffer.is_null());
    assert_eq!(layernorm.rows, 0);
    assert_eq!(layernorm.cols, 0);
    assert_eq!(layernorm.eps, 0.0);
    assert_eq!(layernorm.reserved0, 0);

    let gelu = KestrelVisionGeluArgs::new();
    assert_eq!(gelu.struct_size, size_of::<KestrelVisionGeluArgs>() as u32);
    assert_eq!(gelu.flags, 0);
    assert!(gelu.input.buffer.is_null());
    assert!(gelu.out.buffer.is_null());
    assert_eq!(gelu.count, 0);
    assert_eq!(gelu.reserved0, 0);

    let rope = KestrelVisionRope2dArgs::new();
    assert_eq!(
        rope.struct_size,
        size_of::<KestrelVisionRope2dArgs>() as u32
    );
    assert_eq!(rope.flags, 0);
    assert!(rope.q.buffer.is_null());
    assert!(rope.k.buffer.is_null());
    assert!(rope.cos.buffer.is_null());
    assert!(rope.sin.buffer.is_null());
    assert_eq!(rope.tokens, 0);
    assert_eq!(rope.num_q_heads, 0);
    assert_eq!(rope.num_kv_heads, 0);
    assert_eq!(rope.head_dim, 0);

    let sdpa = KestrelVisionVarlenSdpaArgs::new();
    assert_eq!(
        sdpa.struct_size,
        size_of::<KestrelVisionVarlenSdpaArgs>() as u32
    );
    assert_eq!(sdpa.flags, 0);
    assert!(sdpa.q.buffer.is_null());
    assert!(sdpa.k.buffer.is_null());
    assert!(sdpa.v.buffer.is_null());
    assert!(sdpa.out.buffer.is_null());
    assert!(sdpa.cu_seqlens.buffer.is_null());
    assert_eq!(sdpa.softmax_scale, 0.0);
    assert_eq!(sdpa.num_seqs, 0);
    assert_eq!(sdpa.num_q_heads, 0);
    assert_eq!(sdpa.num_kv_heads, 0);
    assert_eq!(sdpa.head_dim, 0);
    assert_eq!(sdpa.reserved0, 0);

    let merge = KestrelVisionSpatialMergeArgs::new();
    assert_eq!(
        merge.struct_size,
        size_of::<KestrelVisionSpatialMergeArgs>() as u32
    );
    assert_eq!(merge.flags, 0);
    assert!(merge.input.buffer.is_null());
    assert!(merge.output.buffer.is_null());
    assert!(merge.grid_hw.buffer.is_null());
    assert!(merge.cu_seqlens.buffer.is_null());
    assert_eq!(merge.num_images, 0);
    assert_eq!(merge.num_patches, 0);
    assert_eq!(merge.hidden_size, 0);
    assert_eq!(merge.merge_size, 0);

    let gather = KestrelVisionRowGatherArgs::new();
    assert_eq!(
        gather.struct_size,
        size_of::<KestrelVisionRowGatherArgs>() as u32
    );
    assert_eq!(gather.flags, 0);
    assert!(gather.src.buffer.is_null());
    assert!(gather.indices.buffer.is_null());
    assert!(gather.dst.buffer.is_null());

    let scatter = KestrelVisionScatterEmbedArgs::new();
    assert_eq!(
        scatter.struct_size,
        size_of::<KestrelVisionScatterEmbedArgs>() as u32
    );
    assert_eq!(scatter.flags, 0);
    assert!(scatter.src.buffer.is_null());
    assert!(scatter.positions.buffer.is_null());
    assert!(scatter.dst.buffer.is_null());
    assert_eq!(scatter.count, 0);
    assert_eq!(scatter.tokens, 0);
    assert_eq!(scatter.hidden_size, 0);
    assert_eq!(scatter.reserved0, 0);

    let api = KestrelVisionApi::new();
    assert_eq!(api.struct_size, KESTREL_VISION_EXT_V1_SIZE);
    assert_eq!(api.version, KESTREL_VISION_EXT_VERSION);
    assert_eq!(api.abi_major, KESTREL_VISION_EXT_ABI_MAJOR);
    assert_eq!(api.abi_minor, KESTREL_VISION_EXT_ABI_MINOR);
    assert!(api.normalize_patchify.is_none());
    assert!(api.layernorm.is_none());
    assert!(api.gelu.is_none());
    assert!(api.rope_2d.is_none());
    assert!(api.varlen_sdpa.is_none());
    assert!(api.spatial_merge.is_none());
    assert!(api.row_gather.is_none());
    assert!(api.scatter_embed.is_none());

    let empty = empty_vision_api();
    assert_eq!(empty.struct_size, KESTREL_VISION_EXT_V1_SIZE);
    assert_eq!(empty.version, KESTREL_VISION_EXT_VERSION);
    assert!(empty.gelu.is_none());
}

#[test]
fn vision_default_matches_new() {
    assert_eq!(
        KestrelVisionNormalizePatchifyArgs::default().struct_size,
        KestrelVisionNormalizePatchifyArgs::new().struct_size
    );
    assert_eq!(
        KestrelVisionLayernormArgs::default().struct_size,
        KestrelVisionLayernormArgs::new().struct_size
    );
    assert_eq!(
        KestrelVisionGeluArgs::default().struct_size,
        KestrelVisionGeluArgs::new().struct_size
    );
    assert_eq!(
        KestrelVisionRope2dArgs::default().struct_size,
        KestrelVisionRope2dArgs::new().struct_size
    );
    assert_eq!(
        KestrelVisionVarlenSdpaArgs::default().struct_size,
        KestrelVisionVarlenSdpaArgs::new().struct_size
    );
    assert_eq!(
        KestrelVisionSpatialMergeArgs::default().struct_size,
        KestrelVisionSpatialMergeArgs::new().struct_size
    );
    assert_eq!(
        KestrelVisionRowGatherArgs::default().struct_size,
        KestrelVisionRowGatherArgs::new().struct_size
    );
    assert_eq!(
        KestrelVisionScatterEmbedArgs::default().struct_size,
        KestrelVisionScatterEmbedArgs::new().struct_size
    );
    assert_eq!(
        KestrelVisionApi::default().struct_size,
        KestrelVisionApi::new().struct_size
    );
    assert_eq!(
        empty_vision_normalize_patchify_args().struct_size,
        KestrelVisionNormalizePatchifyArgs::new().struct_size
    );
    assert_eq!(
        empty_vision_layernorm_args().struct_size,
        KestrelVisionLayernormArgs::new().struct_size
    );
    assert_eq!(
        empty_vision_gelu_args().struct_size,
        KestrelVisionGeluArgs::new().struct_size
    );
    assert_eq!(
        empty_vision_rope_2d_args().struct_size,
        KestrelVisionRope2dArgs::new().struct_size
    );
    assert_eq!(
        empty_vision_varlen_sdpa_args().struct_size,
        KestrelVisionVarlenSdpaArgs::new().struct_size
    );
    assert_eq!(
        empty_vision_spatial_merge_args().struct_size,
        KestrelVisionSpatialMergeArgs::new().struct_size
    );
    assert_eq!(
        empty_vision_row_gather_args().struct_size,
        KestrelVisionRowGatherArgs::new().struct_size
    );
    assert_eq!(
        empty_vision_scatter_embed_args().struct_size,
        KestrelVisionScatterEmbedArgs::new().struct_size
    );
}
