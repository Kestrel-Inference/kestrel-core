#include "kestrel_glimmer_ext_v1.h"

#define KESTREL_STATIC_ASSERT_SIZE(type, expected) \
    typedef char kestrel_assert_size_##type[(sizeof(type) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_OFFSET(type, field, expected) \
    typedef char kestrel_assert_offset_##type##_##field[ \
        (offsetof(type, field) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_CONST(name, expected) \
    typedef char kestrel_assert_const_##name[(expected) ? 1 : -1]

KESTREL_STATIC_ASSERT_CONST(glimmer_ext_name_len,
                           sizeof(KESTREL_GLIMMER_EXT_NAME) == 12);
KESTREL_STATIC_ASSERT_CONST(glimmer_ext_version,
                           KESTREL_GLIMMER_EXT_VERSION == 1u);
KESTREL_STATIC_ASSERT_CONST(glimmer_ext_v1_size,
                           KESTREL_GLIMMER_EXT_V1_SIZE == 32u);
KESTREL_STATIC_ASSERT_CONST(glimmer_kv_quant_int8,
                           KESTREL_GLIMMER_KV_QUANT_INT8 == 1u);
KESTREL_STATIC_ASSERT_CONST(glimmer_kv_quant_fp8,
                           KESTREL_GLIMMER_KV_QUANT_FP8 == 2u);
KESTREL_STATIC_ASSERT_CONST(glimmer_kv_quant_w4,
                           KESTREL_GLIMMER_KV_QUANT_W4 == 3u);
KESTREL_STATIC_ASSERT_CONST(glimmer_attention_causal_flag,
                           KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL == 1u);

KESTREL_STATIC_ASSERT_SIZE(KestrelGlimmerLogitSoftcapArgs, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerLogitSoftcapArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerLogitSoftcapArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerLogitSoftcapArgs, input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerLogitSoftcapArgs, out, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerLogitSoftcapArgs, cap, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerLogitSoftcapArgs, multiplier, 268);

KESTREL_STATIC_ASSERT_SIZE(KestrelGlimmerKvWriteQuantArgs, 672);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, k, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, v, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, k_cache, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, v_cache, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, slot_mapping, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, num_tokens, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, num_blocks, 652);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, block_size, 656);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, num_kv_heads, 660);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, head_dim, 664);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerKvWriteQuantArgs, quant_kind, 668);

KESTREL_STATIC_ASSERT_SIZE(KestrelGlimmerPagedAttentionQuantArgs, 936);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, k_cache, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, v_cache, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, out, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, block_table, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, seq_lens, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, query_lens, 776);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, softmax_scale, 904);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, sliding_window, 908);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, num_q_heads, 912);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, num_kv_heads, 916);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, head_dim, 920);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, block_size, 924);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, num_blocks, 928);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerPagedAttentionQuantArgs, quant_kind, 932);

KESTREL_STATIC_ASSERT_SIZE(KestrelGlimmerExtensionV1, 32);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerExtensionV1, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerExtensionV1, version, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerExtensionV1, logit_softcap, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerExtensionV1, kv_write_quant, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGlimmerExtensionV1, paged_attention_quant, 24);

void kestrel_glimmer_ext_layout_probe_entry_points(void)
{
    KestrelGlimmerExtensionV1 ext;
    ext.struct_size = 0;
    ext.version = 0;
    ext.logit_softcap = 0;
    ext.kv_write_quant = 0;
    ext.paged_attention_quant = 0;
    (void)ext;
}