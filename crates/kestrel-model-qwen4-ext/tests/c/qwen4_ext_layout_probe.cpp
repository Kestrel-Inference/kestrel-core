#include "kestrel_qwen4_ext_v1.h"

#include <type_traits>

static_assert(sizeof(KESTREL_QWEN4_OPS_EXT_NAME) == 10);
static_assert(sizeof(KESTREL_QWEN4_QSA_EXT_NAME) == 14);
static_assert(KESTREL_QWEN4_OPS_EXT_VERSION == 1u);
static_assert(KESTREL_QWEN4_QSA_EXT_VERSION == 1u);
static_assert(KESTREL_QWEN4_OPS_EXT_V1_SIZE == 48u);
static_assert(KESTREL_QWEN4_QSA_EXT_V1_SIZE == 24u);
static_assert(KESTREL_GDN_FLAG_SIGMOID_GATE == (1u << 0));
static_assert(KESTREL_QSA_INDEXER_FLAG_INTERLEAVED == (1u << 0));

static_assert(std::is_standard_layout_v<KestrelGdnCoreArgs>);
static_assert(std::is_standard_layout_v<KestrelHyperConnectionPreArgs>);
static_assert(std::is_standard_layout_v<KestrelHyperConnectionPostArgs>);
static_assert(std::is_standard_layout_v<KestrelPleForwardArgs>);
static_assert(std::is_standard_layout_v<KestrelPleEmbeddedArgs>);
static_assert(std::is_standard_layout_v<KestrelQsaIndexerArgs>);
static_assert(std::is_standard_layout_v<KestrelQsaAttentionArgs>);
static_assert(std::is_standard_layout_v<KestrelQwen4OpsExtensionV1>);
static_assert(std::is_standard_layout_v<KestrelQwen4QsaExtensionV1>);

static_assert(sizeof(KestrelGdnCoreArgs) == 1704);
static_assert(sizeof(KestrelHyperConnectionPreArgs) == 568);
static_assert(sizeof(KestrelHyperConnectionPostArgs) == 536);
static_assert(sizeof(KestrelPleForwardArgs) == 1344);
static_assert(sizeof(KestrelPleEmbeddedArgs) == 1336);
static_assert(sizeof(KestrelQsaIndexerArgs) == 1576);
static_assert(sizeof(KestrelQsaAttentionArgs) == 1064);
static_assert(sizeof(KestrelQwen4OpsExtensionV1) == 48);
static_assert(sizeof(KestrelQwen4QsaExtensionV1) == 24);

static_assert(std::is_same_v<
    decltype(KestrelQwen4OpsExtensionV1::gdn_core),
    KestrelStatus (*)(KestrelContext *, KestrelStream *, const KestrelGdnCoreArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelQwen4OpsExtensionV1::hyper_connection_pre),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelHyperConnectionPreArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelQwen4OpsExtensionV1::hyper_connection_post),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelHyperConnectionPostArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelQwen4OpsExtensionV1::ple_forward),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelPleForwardArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelQwen4OpsExtensionV1::ple_forward_embedded),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelPleEmbeddedArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelQwen4QsaExtensionV1::qsa_indexer),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelQsaIndexerArgs *)>);
static_assert(std::is_same_v<
    decltype(KestrelQwen4QsaExtensionV1::qsa_attention),
    KestrelStatus (*)(KestrelContext *, KestrelStream *,
                     const KestrelQsaAttentionArgs *)>);

void kestrel_qwen4_ext_compile_probe(void)
{
    KestrelGdnCoreArgs gdn_core{};
    KestrelHyperConnectionPreArgs hyper_pre{};
    KestrelHyperConnectionPostArgs hyper_post{};
    KestrelPleForwardArgs ple_forward{};
    KestrelPleEmbeddedArgs ple_embedded{};
    KestrelQsaIndexerArgs qsa_indexer{};
    KestrelQsaAttentionArgs qsa_attention{};
    KestrelQwen4OpsExtensionV1 ops{};
    KestrelQwen4QsaExtensionV1 qsa{};

    ops.gdn_core = nullptr;
    ops.hyper_connection_pre = nullptr;
    ops.hyper_connection_post = nullptr;
    ops.ple_forward = nullptr;
    ops.ple_forward_embedded = nullptr;
    qsa.qsa_indexer = nullptr;
    qsa.qsa_attention = nullptr;

    (void)gdn_core;
    (void)hyper_pre;
    (void)hyper_post;
    (void)ple_forward;
    (void)ple_embedded;
    (void)qsa_indexer;
    (void)qsa_attention;
    (void)ops;
    (void)qsa;
}