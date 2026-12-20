#include "kestrel_dflash2_ext_v1.h"

#include <type_traits>

static_assert(sizeof(KESTREL_DFLASH2_EXT_NAME) == 12);
static_assert(KESTREL_DFLASH2_EXT_VERSION == 1u);
static_assert(KESTREL_DFLASH2_EXT_V1_SIZE == 32u);

static_assert(std::is_standard_layout_v<KestrelDflash2ConvArgs>);
static_assert(std::is_standard_layout_v<KestrelDflash2AttentionArgs>);
static_assert(std::is_standard_layout_v<KestrelDflash2SelectorArgs>);
static_assert(std::is_standard_layout_v<KestrelDflash2ExtensionV1>);

static_assert(sizeof(KestrelDflash2ConvArgs) == 544);
static_assert(sizeof(KestrelDflash2AttentionArgs) == 680);
static_assert(sizeof(KestrelDflash2SelectorArgs) == 816);
static_assert(sizeof(KestrelDflash2ExtensionV1) == 32);

static_assert(std::is_same_v<
    decltype(KestrelDflash2ExtensionV1::dflash2_conv),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelDflash2ConvArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelDflash2ExtensionV1::dflash2_attention),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelDflash2AttentionArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelDflash2ExtensionV1::dflash2_selector),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelDflash2SelectorArgs *)>);

void kestrel_dflash2_ext_compile_probe(void)
{
    KestrelDflash2ConvArgs conv{};
    KestrelDflash2AttentionArgs attention{};
    KestrelDflash2SelectorArgs selector{};
    KestrelDflash2ExtensionV1 ext{};

    ext.dflash2_conv = nullptr;
    ext.dflash2_attention = nullptr;
    ext.dflash2_selector = nullptr;

    (void)conv;
    (void)attention;
    (void)selector;
    (void)ext;
}