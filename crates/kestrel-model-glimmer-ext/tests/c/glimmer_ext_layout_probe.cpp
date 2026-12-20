#include "kestrel_glimmer_ext_v1.h"

#include <type_traits>

static_assert(sizeof(KESTREL_GLIMMER_EXT_NAME) == 12);
static_assert(KESTREL_GLIMMER_EXT_VERSION == 1u);
static_assert(KESTREL_GLIMMER_EXT_V1_SIZE == 32u);

static_assert(std::is_standard_layout_v<KestrelGlimmerLogitSoftcapArgs>);
static_assert(std::is_standard_layout_v<KestrelGlimmerKvWriteQuantArgs>);
static_assert(std::is_standard_layout_v<KestrelGlimmerPagedAttentionQuantArgs>);
static_assert(std::is_standard_layout_v<KestrelGlimmerExtensionV1>);

static_assert(sizeof(KestrelGlimmerLogitSoftcapArgs) == 272);
static_assert(sizeof(KestrelGlimmerKvWriteQuantArgs) == 672);
static_assert(sizeof(KestrelGlimmerPagedAttentionQuantArgs) == 936);
static_assert(sizeof(KestrelGlimmerExtensionV1) == 32);

static_assert(std::is_same_v<
    decltype(KestrelGlimmerExtensionV1::logit_softcap),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelGlimmerLogitSoftcapArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelGlimmerExtensionV1::kv_write_quant),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelGlimmerKvWriteQuantArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelGlimmerExtensionV1::paged_attention_quant),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelGlimmerPagedAttentionQuantArgs *)>);

void kestrel_glimmer_ext_compile_probe(void)
{
    KestrelGlimmerLogitSoftcapArgs softcap{};
    KestrelGlimmerKvWriteQuantArgs kv_write{};
    KestrelGlimmerPagedAttentionQuantArgs attention{};
    KestrelGlimmerExtensionV1 ext{};

    ext.logit_softcap = nullptr;
    ext.kv_write_quant = nullptr;
    ext.paged_attention_quant = nullptr;

    (void)softcap;
    (void)kv_write;
    (void)attention;
    (void)ext;
}