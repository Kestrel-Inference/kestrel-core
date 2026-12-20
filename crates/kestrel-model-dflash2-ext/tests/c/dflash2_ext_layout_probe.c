#include "kestrel_dflash2_ext_v1.h"

#define KESTREL_STATIC_ASSERT_SIZE(type, expected) \
    typedef char kestrel_assert_size_##type[(sizeof(type) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_OFFSET(type, field, expected) \
    typedef char kestrel_assert_offset_##type##_##field[ \
        (offsetof(type, field) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_CONST(name, expected) \
    typedef char kestrel_assert_const_##name[(expected) ? 1 : -1]

KESTREL_STATIC_ASSERT_CONST(dflash2_ext_name_len,
                           sizeof(KESTREL_DFLASH2_EXT_NAME) == 12);
KESTREL_STATIC_ASSERT_CONST(dflash2_ext_version,
                           KESTREL_DFLASH2_EXT_VERSION == 1u);
KESTREL_STATIC_ASSERT_CONST(dflash2_ext_v1_size,
                           KESTREL_DFLASH2_EXT_V1_SIZE == 32u);

KESTREL_STATIC_ASSERT_SIZE(KestrelDflash2ConvArgs, 544);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, delta, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, base_kernel, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, out, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, hidden_size, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, group_size, 524);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, kernel_size, 528);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, block_size, 532);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, side, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ConvArgs, reserved0, 540);

KESTREL_STATIC_ASSERT_SIZE(KestrelDflash2AttentionArgs, 680);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, k_cache, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, v_cache, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, out, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, positions, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, softmax_scale, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, window_left, 652);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, ring_size, 656);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, num_q_heads, 660);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, num_kv_heads, 664);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, head_dim, 668);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, block_size, 672);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2AttentionArgs, reserved0, 676);

KESTREL_STATIC_ASSERT_SIZE(KestrelDflash2SelectorArgs, 816);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, hidden_proj, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, candidate_ids, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, unary_logits, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, predecessor_codebook, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, successor_codebook, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, out_proposals, 408);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, out_q, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, uniforms, 664);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, anchor_id, 792);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, temperature, 796);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, rows, 800);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, topk, 804);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, rank, 808);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2SelectorArgs, vocab, 812);

KESTREL_STATIC_ASSERT_SIZE(KestrelDflash2ExtensionV1, 32);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ExtensionV1, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ExtensionV1, version, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ExtensionV1, dflash2_conv, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ExtensionV1, dflash2_attention, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDflash2ExtensionV1, dflash2_selector, 24);

void kestrel_dflash2_ext_layout_probe_entry_points(void)
{
    KestrelDflash2ExtensionV1 ext;

    ext.struct_size = 0;
    ext.version = 0;
    ext.dflash2_conv = 0;
    ext.dflash2_attention = 0;
    ext.dflash2_selector = 0;
    (void)ext;
}