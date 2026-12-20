#include "kestrel_vision_ext_v1.h"

#define KESTREL_STATIC_ASSERT_SIZE(type, expected) \
    typedef char kestrel_assert_size_##type[(sizeof(type) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_OFFSET(type, field, expected) \
    typedef char kestrel_assert_offset_##type##_##field[ \
        (offsetof(type, field) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_CONST(name, expected) \
    typedef char kestrel_assert_const_##name[(expected) ? 1 : -1]

KESTREL_STATIC_ASSERT_CONST(vision_ext_name_len,
                           sizeof(KESTREL_VISION_EXT_NAME) == 19);
KESTREL_STATIC_ASSERT_CONST(vision_ext_version,
                           KESTREL_VISION_EXT_VERSION == 1u);
KESTREL_STATIC_ASSERT_CONST(vision_ext_abi_major,
                           KESTREL_VISION_EXT_ABI_MAJOR == 1u);
KESTREL_STATIC_ASSERT_CONST(vision_ext_abi_minor,
                           KESTREL_VISION_EXT_ABI_MINOR == 1u);
KESTREL_STATIC_ASSERT_CONST(vision_ext_v1_size,
                           KESTREL_VISION_EXT_V1_SIZE == 80u);
KESTREL_STATIC_ASSERT_CONST(vision_patchify_channel_first,
                           KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST == 1u);
KESTREL_STATIC_ASSERT_CONST(vision_patchify_temporal_inner,
                           KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER == 2u);
KESTREL_STATIC_ASSERT_CONST(vision_gelu_tanh,
                           KESTREL_VISION_GELU_FLAG_TANH == 1u);
KESTREL_STATIC_ASSERT_CONST(vision_rope_neox,
                           KESTREL_VISION_ROPE_FLAG_NEOX == 1u);
KESTREL_STATIC_ASSERT_CONST(vision_sdpa_causal,
                           KESTREL_VISION_SDPA_FLAG_CAUSAL == 1u);
KESTREL_STATIC_ASSERT_CONST(vision_merge_pixel_shuffle,
                           KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE == 1u);
KESTREL_STATIC_ASSERT_CONST(vision_gather_zero_negative,
                           KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE == 1u);
KESTREL_STATIC_ASSERT_CONST(vision_scatter_allow_duplicates,
                           KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES == 1u);

KESTREL_STATIC_ASSERT_SIZE(KestrelVisionNormalizePatchifyArgs, 304);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, src, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, dst, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, mean, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, std, 276);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, num_patches, 288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, patch_size, 292);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, temporal_patch_size, 296);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionNormalizePatchifyArgs, patch_dim, 300);

KESTREL_STATIC_ASSERT_SIZE(KestrelVisionLayernormArgs, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, weight, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, bias, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, out, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, rows, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, cols, 524);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, eps, 528);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionLayernormArgs, reserved0, 532);

KESTREL_STATIC_ASSERT_SIZE(KestrelVisionGeluArgs, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionGeluArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionGeluArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionGeluArgs, input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionGeluArgs, out, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionGeluArgs, count, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionGeluArgs, reserved0, 268);

KESTREL_STATIC_ASSERT_SIZE(KestrelVisionRope2dArgs, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, k, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, cos, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, sin, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, tokens, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, num_q_heads, 524);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, num_kv_heads, 528);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRope2dArgs, head_dim, 532);

KESTREL_STATIC_ASSERT_SIZE(KestrelVisionVarlenSdpaArgs, 672);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, k, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, v, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, out, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, cu_seqlens, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, softmax_scale, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, num_seqs, 652);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, num_q_heads, 656);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, num_kv_heads, 660);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, head_dim, 664);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionVarlenSdpaArgs, reserved0, 668);

KESTREL_STATIC_ASSERT_SIZE(KestrelVisionSpatialMergeArgs, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, output, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, grid_hw, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, cu_seqlens, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, num_images, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, num_patches, 524);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, hidden_size, 528);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionSpatialMergeArgs, merge_size, 532);

KESTREL_STATIC_ASSERT_SIZE(KestrelVisionRowGatherArgs, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRowGatherArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRowGatherArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRowGatherArgs, src, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRowGatherArgs, indices, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionRowGatherArgs, dst, 264);

KESTREL_STATIC_ASSERT_SIZE(KestrelVisionScatterEmbedArgs, 408);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionScatterEmbedArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionScatterEmbedArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionScatterEmbedArgs, src, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionScatterEmbedArgs, positions, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionScatterEmbedArgs, dst, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionScatterEmbedArgs, count, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionScatterEmbedArgs, tokens, 396);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionScatterEmbedArgs, hidden_size, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionScatterEmbedArgs, reserved0, 404);

KESTREL_STATIC_ASSERT_SIZE(KestrelVisionApi, 80);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, version, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, abi_major, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, abi_minor, 12);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, normalize_patchify, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, layernorm, 24);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, gelu, 32);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, rope_2d, 40);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, varlen_sdpa, 48);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, spatial_merge, 56);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, row_gather, 64);
KESTREL_STATIC_ASSERT_OFFSET(KestrelVisionApi, scatter_embed, 72);

void kestrel_vision_ext_layout_probe_entry_points(void)
{
    KestrelVisionApi ext;

    ext.struct_size = 0;
    ext.version = 0;
    ext.abi_major = 0;
    ext.abi_minor = 0;
    ext.normalize_patchify = 0;
    ext.layernorm = 0;
    ext.gelu = 0;
    ext.rope_2d = 0;
    ext.varlen_sdpa = 0;
    ext.spatial_merge = 0;
    ext.row_gather = 0;
    ext.scatter_embed = 0;
    (void)ext;
}