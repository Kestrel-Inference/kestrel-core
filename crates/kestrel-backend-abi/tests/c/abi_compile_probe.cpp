#include "kestrel_backend_v1.h"

#include <type_traits>

static_assert(KESTREL_BACKEND_ABI_MAJOR == 1u);
static_assert(KESTREL_BACKEND_ABI_MINOR == 0u);
static_assert(KESTREL_BACKEND_API_SIZE == 400u);
static_assert(KESTREL_EXTENSION_INFO_SIZE == 24u);
static_assert(KESTREL_DEVICE_CAPS_VERSION == 1u);
static_assert(KESTREL_MAX_TENSOR_RANK == 4u);
static_assert(KESTREL_ERR_BUFFER_TOO_SMALL == 9u);
static_assert(KESTREL_ROPE_FLAG_INTERLEAVED == (1u << 0));
static_assert(KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED == (1u << 1));
static_assert(KESTREL_ROPE_FLAG_SUPPORTED_MASK == ((1u << 0) | (1u << 1)));
static_assert(KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED == (1u << 1));
static_assert(KESTREL_KV_WRITE_FLAG_SUPPORTED_MASK == (1u << 1));
static_assert(KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED == (1u << 1));
static_assert(KESTREL_EMBEDDING_FLAG_SUPPORTED_MASK == (1u << 1));
static_assert(KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED == (1u << 1));
static_assert(KESTREL_ATTENTION_FLAG_SUPPORTED_MASK == ((1u << 0) | (1u << 1)));
static_assert(KESTREL_ATTENTION_FLAG_CAUSAL == (1u << 0));
static_assert(KESTREL_MOE_FLAG_NORM_TOPK_PROB == (1u << 0));
static_assert(KESTREL_TENSOR_FLAG_NONE == 0u);
static_assert(KESTREL_QUANT_GGUF_Q4_0 == 5u);
static_assert(KESTREL_QUANT_GGUF_Q4_1 == 6u);
static_assert(KESTREL_QUANT_GGUF_Q5_0 == 7u);
static_assert(KESTREL_QUANT_GGUF_Q5_1 == 8u);
static_assert(KESTREL_QUANT_GGUF_Q8_0 == 9u);
static_assert(KESTREL_QUANT_GGUF_Q8_1 == 10u);
static_assert(KESTREL_QUANT_GGUF_Q2_K == 11u);
static_assert(KESTREL_QUANT_GGUF_Q3_K == 12u);
static_assert(KESTREL_QUANT_GGUF_Q4_K == 13u);
static_assert(KESTREL_QUANT_GGUF_Q5_K == 14u);
static_assert(KESTREL_QUANT_GGUF_Q6_K == 15u);
static_assert(KESTREL_QUANT_GGUF_Q8_K == 16u);
static_assert(KESTREL_QUANT_GGUF_IQ4_NL == 17u);
static_assert(KESTREL_QUANT_GGUF_IQ4_XS == 18u);
static_assert(KESTREL_QUANT_MXFP4 == 19u);
static_assert(KESTREL_QUANT_MXFP8_E4M3 == 20u);
static_assert(KESTREL_QUANT_MXFP8_E5M2 == 21u);
static_assert(KESTREL_QUANT_GGUF_IQ3_XXS == 22u);
static_assert(KESTREL_QUANT_GGUF_IQ3_S == 23u);
static_assert(KESTREL_QUANT_GGUF_IQ2_XXS == 24u);
static_assert(KESTREL_QUANT_GGUF_IQ2_XS == 25u);
static_assert(KESTREL_QUANT_GGUF_IQ2_S == 26u);
static_assert(KESTREL_QUANT_GGUF_IQ1_S == 27u);
static_assert(KESTREL_QUANT_GGUF_IQ1_M == 28u);
static_assert(KESTREL_QUANT_NVFP4 == 29u);
static_assert(KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q4_K) == (1ULL << 13));
static_assert(KESTREL_QUANT_BIT(KESTREL_QUANT_MXFP8_E5M2) == (1ULL << 21));
static_assert(KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ3_XXS) == (1ULL << 22));
static_assert(KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ1_M) == (1ULL << 28));
static_assert(KESTREL_QUANT_BIT(KESTREL_QUANT_NVFP4) == (1ULL << 29));

static_assert(std::is_standard_layout_v<KestrelQuantSchema>);
static_assert(std::is_standard_layout_v<KestrelDataSource>);
static_assert(std::is_standard_layout_v<KestrelTensorView>);
static_assert(std::is_standard_layout_v<KestrelWeightView>);
static_assert(std::is_standard_layout_v<KestrelDeviceCaps>);
static_assert(std::is_standard_layout_v<KestrelPluginInfo>);
static_assert(std::is_standard_layout_v<KestrelExtensionInfo>);
static_assert(std::is_standard_layout_v<KestrelEmbeddingArgs>);
static_assert(std::is_standard_layout_v<KestrelRmsNormArgs>);
static_assert(std::is_standard_layout_v<KestrelAddArgs>);
static_assert(std::is_standard_layout_v<KestrelSiluMulArgs>);
static_assert(std::is_standard_layout_v<KestrelRopeArgs>);
static_assert(std::is_standard_layout_v<KestrelKvWriteArgs>);
static_assert(std::is_standard_layout_v<KestrelAttentionArgs>);
static_assert(std::is_standard_layout_v<KestrelGemmArgs>);
static_assert(std::is_standard_layout_v<KestrelArgmaxArgs>);
static_assert(std::is_standard_layout_v<KestrelSampleArgs>);
static_assert(std::is_standard_layout_v<KestrelMoeForwardArgs>);
static_assert(std::is_standard_layout_v<KestrelSigmoidMulArgs>);
static_assert(std::is_standard_layout_v<KestrelTopkArgs>);
static_assert(std::is_standard_layout_v<KestrelHostQuantMatrix>);
static_assert(std::is_standard_layout_v<KestrelExpertUpload>);
static_assert(std::is_standard_layout_v<KestrelMoeRouteArgs>);
static_assert(std::is_standard_layout_v<KestrelMoeForwardCachedArgs>);
static_assert(std::is_standard_layout_v<KestrelBackendApi>);

static_assert(sizeof(KestrelQuantSchema) == 32);
static_assert(sizeof(KestrelDataSource) == 48);
static_assert(sizeof(KestrelTensorView) == 128);
static_assert(sizeof(KestrelWeightView) == 256);
static_assert(sizeof(KestrelDeviceCaps) == 280);
static_assert(sizeof(KestrelPluginInfo) == 192);
static_assert(sizeof(KestrelExtensionInfo) == 24);
static_assert(sizeof(KestrelEmbeddingArgs) == 272);
static_assert(sizeof(KestrelRmsNormArgs) == 400);
static_assert(sizeof(KestrelAddArgs) == 392);
static_assert(sizeof(KestrelSiluMulArgs) == 264);
static_assert(sizeof(KestrelRopeArgs) == 528);
static_assert(sizeof(KestrelKvWriteArgs) == 648);
static_assert(sizeof(KestrelAttentionArgs) == 936);
static_assert(sizeof(KestrelGemmArgs) == 416);
static_assert(sizeof(KestrelArgmaxArgs) == 392);
static_assert(sizeof(KestrelSampleArgs) == 312);
static_assert(offsetof(KestrelSampleArgs, min_p) == 304);
static_assert(sizeof(KestrelMoeForwardArgs) == 336);
static_assert(sizeof(KestrelSigmoidMulArgs) == 392);
static_assert(sizeof(KestrelTopkArgs) == 408);
static_assert(sizeof(KestrelHostQuantMatrix) == 64);
static_assert(alignof(KestrelHostQuantMatrix) == 8);
static_assert(sizeof(KestrelExpertUpload) == 136);
static_assert(alignof(KestrelExpertUpload) == 8);
static_assert(offsetof(KestrelExpertUpload, struct_size) == 0);
static_assert(offsetof(KestrelExpertUpload, slot) == 4);
static_assert(offsetof(KestrelExpertUpload, gate_up) == 8);
static_assert(offsetof(KestrelExpertUpload, down) == 72);
static_assert(sizeof(KestrelMoeRouteArgs) == 416);
static_assert(sizeof(KestrelMoeForwardCachedArgs) == 704);
static_assert(sizeof(KestrelBackendApi) == 400);
static_assert(offsetof(KestrelBackendApi, expert_pool_upload_batch) == 392);

static_assert(std::is_same_v<KestrelPluginQueryV1Fn,
    KestrelStatus (*)(uint32_t, uint32_t, KestrelPluginInfo *)>);
static_assert(std::is_same_v<KestrelPluginOpenV1Fn,
    KestrelStatus (*)(uint32_t, uint32_t, const KestrelPluginInfo *,
                     KestrelPlugin **, const KestrelBackendApi **)>);
static_assert(std::is_same_v<
    decltype(KestrelBackendApi::query_extension),
    KestrelStatus (*)(KestrelPlugin *, const char *, uint32_t,
                     KestrelExtensionInfo *)>);
static_assert(std::is_same_v<
    decltype(KestrelBackendApi::stream_begin_capture),
    KestrelStatus (*)(KestrelContext *, KestrelStream *)>);
static_assert(std::is_same_v<
    decltype(KestrelBackendApi::stream_end_capture),
    KestrelStatus (*)(KestrelContext *, KestrelStream *, KestrelGraph **)>);
static_assert(std::is_same_v<
    decltype(KestrelBackendApi::graph_launch),
    KestrelStatus (*)(KestrelContext *, KestrelStream *, KestrelGraph *)>);
static_assert(std::is_same_v<
    decltype(KestrelBackendApi::graph_destroy),
    KestrelStatus (*)(KestrelGraph *)>);
static_assert(std::is_same_v<
    decltype(KestrelBackendApi::expert_pool_upload_batch),
    KestrelStatus (*)(KestrelContext *, KestrelStream *, KestrelExpertPool *,
                     const KestrelExpertUpload *, uint64_t)>);
static_assert(std::is_same_v<
    decltype(KestrelExpertUpload::gate_up), KestrelHostQuantMatrix>);
static_assert(std::is_same_v<
    decltype(KestrelExpertUpload::down), KestrelHostQuantMatrix>);

void kestrel_abi_cpp_probe(void)
{
    KestrelQuantSchema quant{};
    KestrelDataSource source{};
    KestrelTensorView view{};
    KestrelWeightView weight{};
    KestrelDeviceCaps caps{};
    KestrelPluginInfo info{};
    KestrelExtensionInfo extension{};
    KestrelEmbeddingArgs embedding{};
    KestrelRmsNormArgs rms_norm{};
    KestrelAddArgs add{};
    KestrelSiluMulArgs silu_mul{};
    KestrelRopeArgs rope{};
    KestrelKvWriteArgs kv_write{};
    KestrelAttentionArgs attention{};
    KestrelGemmArgs gemm{};
    KestrelArgmaxArgs argmax{};
    KestrelSampleArgs sample{};
    KestrelMoeForwardArgs moe_forward{};
    KestrelSigmoidMulArgs sigmoid_mul{};
    KestrelTopkArgs topk{};
    KestrelHostQuantMatrix host_quant_matrix{};
    KestrelExpertUpload expert_upload{};
    KestrelMoeRouteArgs moe_route{};
    KestrelMoeForwardCachedArgs moe_forward_cached{};
    KestrelBackendApi api{};

    KestrelPlugin *plugin = nullptr;
    KestrelContext *context = nullptr;
    KestrelBuffer *buffer = nullptr;
    KestrelHostBuffer *host_buffer = nullptr;
    KestrelStream *stream = nullptr;
    KestrelEvent *event = nullptr;
    KestrelGraph *graph = nullptr;
    KestrelPreparedWeight *prepared = nullptr;
    KestrelExpertPool *expert_pool = nullptr;

    KestrelPluginQueryV1Fn query = &kestrel_plugin_query_v1;
    KestrelPluginOpenV1Fn open = &kestrel_plugin_open_v1;

    (void)quant;
    (void)source;
    (void)view;
    (void)weight;
    (void)caps;
    (void)info;
    (void)extension;
    (void)embedding;
    (void)rms_norm;
    (void)add;
    (void)silu_mul;
    (void)rope;
    (void)kv_write;
    (void)attention;
    (void)gemm;
    (void)argmax;
    (void)sample;
    (void)moe_forward;
    (void)sigmoid_mul;
    (void)topk;
    (void)host_quant_matrix;
    (void)expert_upload;
    (void)moe_route;
    (void)moe_forward_cached;
    (void)api;
    (void)plugin;
    (void)context;
    (void)buffer;
    (void)host_buffer;
    (void)stream;
    (void)event;
    (void)graph;
    (void)prepared;
    (void)expert_pool;
    (void)query;
    (void)open;
}