#include "kestrel_vision_ext_v1.h"

#include <type_traits>

static_assert(sizeof(KESTREL_VISION_EXT_NAME) == 19);
static_assert(KESTREL_VISION_EXT_VERSION == 1u);
static_assert(KESTREL_VISION_EXT_ABI_MAJOR == 1u);
static_assert(KESTREL_VISION_EXT_ABI_MINOR == 1u);
static_assert(KESTREL_VISION_EXT_V1_SIZE == 80u);
static_assert(KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST == 1u);
static_assert(KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER == 2u);
static_assert(KESTREL_VISION_GELU_FLAG_TANH == 1u);
static_assert(KESTREL_VISION_ROPE_FLAG_NEOX == 1u);
static_assert(KESTREL_VISION_SDPA_FLAG_CAUSAL == 1u);
static_assert(KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE == 1u);
static_assert(KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE == 1u);
static_assert(KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES == 1u);

static_assert(std::is_standard_layout_v<KestrelVisionNormalizePatchifyArgs>);
static_assert(std::is_standard_layout_v<KestrelVisionLayernormArgs>);
static_assert(std::is_standard_layout_v<KestrelVisionGeluArgs>);
static_assert(std::is_standard_layout_v<KestrelVisionRope2dArgs>);
static_assert(std::is_standard_layout_v<KestrelVisionVarlenSdpaArgs>);
static_assert(std::is_standard_layout_v<KestrelVisionSpatialMergeArgs>);
static_assert(std::is_standard_layout_v<KestrelVisionRowGatherArgs>);
static_assert(std::is_standard_layout_v<KestrelVisionScatterEmbedArgs>);
static_assert(std::is_standard_layout_v<KestrelVisionApi>);

static_assert(sizeof(KestrelVisionNormalizePatchifyArgs) == 304);
static_assert(sizeof(KestrelVisionLayernormArgs) == 536);
static_assert(sizeof(KestrelVisionGeluArgs) == 272);
static_assert(sizeof(KestrelVisionRope2dArgs) == 536);
static_assert(sizeof(KestrelVisionVarlenSdpaArgs) == 672);
static_assert(sizeof(KestrelVisionSpatialMergeArgs) == 536);
static_assert(sizeof(KestrelVisionRowGatherArgs) == 392);
static_assert(sizeof(KestrelVisionScatterEmbedArgs) == 408);
static_assert(sizeof(KestrelVisionApi) == 80);

static_assert(std::is_same_v<
    decltype(KestrelVisionApi::normalize_patchify),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelVisionNormalizePatchifyArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelVisionApi::layernorm),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelVisionLayernormArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelVisionApi::gelu),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelVisionGeluArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelVisionApi::rope_2d),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelVisionRope2dArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelVisionApi::varlen_sdpa),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelVisionVarlenSdpaArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelVisionApi::spatial_merge),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelVisionSpatialMergeArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelVisionApi::row_gather),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelVisionRowGatherArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelVisionApi::scatter_embed),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelVisionScatterEmbedArgs *)>);

void kestrel_vision_ext_compile_probe(void)
{
    KestrelVisionNormalizePatchifyArgs normalize{};
    KestrelVisionLayernormArgs layernorm{};
    KestrelVisionGeluArgs gelu{};
    KestrelVisionRope2dArgs rope{};
    KestrelVisionVarlenSdpaArgs sdpa{};
    KestrelVisionSpatialMergeArgs merge{};
    KestrelVisionRowGatherArgs gather{};
    KestrelVisionScatterEmbedArgs scatter{};
    KestrelVisionApi ext{};

    ext.normalize_patchify = nullptr;
    ext.layernorm = nullptr;
    ext.gelu = nullptr;
    ext.rope_2d = nullptr;
    ext.varlen_sdpa = nullptr;
    ext.spatial_merge = nullptr;
    ext.row_gather = nullptr;
    ext.scatter_embed = nullptr;

    (void)normalize;
    (void)layernorm;
    (void)gelu;
    (void)rope;
    (void)sdpa;
    (void)merge;
    (void)gather;
    (void)scatter;
    (void)ext;
}