#include "kestrel_mistral5_ext_v1.h"

#include <type_traits>

static_assert(sizeof(KESTREL_MISTRAL5_EXT_NAME) == 13);
static_assert(KESTREL_MISTRAL5_EXT_VERSION == 1u);
static_assert(KESTREL_MISTRAL5_EXT_V1_SIZE == 80u);

static_assert(std::is_standard_layout_v<KestrelMistral5WideReadArgs>);
static_assert(std::is_standard_layout_v<KestrelMistral5WideWriteArgs>);
static_assert(std::is_standard_layout_v<KestrelMistral5ClampedRelu2Args>);
static_assert(std::is_standard_layout_v<KestrelMistral5GdpArgs>);
static_assert(std::is_standard_layout_v<KestrelMistral5DsaIndexerArgs>);
static_assert(std::is_standard_layout_v<KestrelMistral5DsaAttentionArgs>);
static_assert(std::is_standard_layout_v<KestrelMistral5LatentMoeArgs>);
static_assert(std::is_standard_layout_v<KestrelMistral5LatentMoeRouteArgs>);
static_assert(std::is_standard_layout_v<KestrelMistral5LatentMoeCachedArgs>);
static_assert(std::is_standard_layout_v<KestrelMistral5ExtensionV1>);

static_assert(sizeof(KestrelMistral5WideReadArgs) == 536);
static_assert(sizeof(KestrelMistral5WideWriteArgs) == 792);
static_assert(sizeof(KestrelMistral5ClampedRelu2Args) == 272);
static_assert(sizeof(KestrelMistral5GdpArgs) == 1968);
static_assert(sizeof(KestrelMistral5DsaIndexerArgs) == 1344);
static_assert(sizeof(KestrelMistral5DsaAttentionArgs) == 1312);
static_assert(sizeof(KestrelMistral5LatentMoeArgs) == 744);
static_assert(sizeof(KestrelMistral5LatentMoeRouteArgs) == 552);
static_assert(sizeof(KestrelMistral5LatentMoeCachedArgs) == 984);
static_assert(sizeof(KestrelMistral5ExtensionV1) == 80);

static_assert(std::is_same_v<
    decltype(KestrelMistral5ExtensionV1::wide_read),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelMistral5WideReadArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelMistral5ExtensionV1::wide_write),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelMistral5WideWriteArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelMistral5ExtensionV1::clamped_relu2),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelMistral5ClampedRelu2Args *)>);
static_assert(std::is_same_v<
    decltype(KestrelMistral5ExtensionV1::gdp),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelMistral5GdpArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelMistral5ExtensionV1::dsa_indexer),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelMistral5DsaIndexerArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelMistral5ExtensionV1::dsa_attention),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelMistral5DsaAttentionArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelMistral5ExtensionV1::latent_moe),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelMistral5LatentMoeArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelMistral5ExtensionV1::latent_moe_route),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelMistral5LatentMoeRouteArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelMistral5ExtensionV1::latent_moe_cached),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelMistral5LatentMoeCachedArgs *)>);

void kestrel_mistral5_ext_compile_probe(void)
{
    KestrelMistral5WideReadArgs wide_read{};
    KestrelMistral5WideWriteArgs wide_write{};
    KestrelMistral5ClampedRelu2Args relu2{};
    KestrelMistral5GdpArgs gdp{};
    KestrelMistral5DsaIndexerArgs indexer{};
    KestrelMistral5DsaAttentionArgs attention{};
    KestrelMistral5LatentMoeArgs moe{};
    KestrelMistral5LatentMoeRouteArgs route{};
    KestrelMistral5LatentMoeCachedArgs cached{};
    KestrelMistral5ExtensionV1 ext{};

    ext.wide_read = nullptr;
    ext.wide_write = nullptr;
    ext.clamped_relu2 = nullptr;
    ext.gdp = nullptr;
    ext.dsa_indexer = nullptr;
    ext.dsa_attention = nullptr;
    ext.latent_moe = nullptr;
    ext.latent_moe_route = nullptr;
    ext.latent_moe_cached = nullptr;

    (void)wide_read;
    (void)wide_write;
    (void)relu2;
    (void)gdp;
    (void)indexer;
    (void)attention;
    (void)moe;
    (void)route;
    (void)cached;
    (void)ext;
}