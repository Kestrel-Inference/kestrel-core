#include "kestrel_qwen4_ext_v1.h"

#define KESTREL_STATIC_ASSERT_SIZE(type, expected) \
    typedef char kestrel_assert_size_##type[(sizeof(type) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_OFFSET(type, field, expected) \
    typedef char kestrel_assert_offset_##type##_##field[ \
        (offsetof(type, field) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_CONST(name, expected) \
    typedef char kestrel_assert_const_##name[(expected) ? 1 : -1]

KESTREL_STATIC_ASSERT_CONST(qwen4_ops_ext_name_len,
                           sizeof(KESTREL_QWEN4_OPS_EXT_NAME) == 10);
KESTREL_STATIC_ASSERT_CONST(qwen4_ops_ext_version,
                           KESTREL_QWEN4_OPS_EXT_VERSION == 1u);
KESTREL_STATIC_ASSERT_CONST(qwen4_qsa_ext_name_len,
                           sizeof(KESTREL_QWEN4_QSA_EXT_NAME) == 14);
KESTREL_STATIC_ASSERT_CONST(qwen4_qsa_ext_version,
                           KESTREL_QWEN4_QSA_EXT_VERSION == 1u);
KESTREL_STATIC_ASSERT_CONST(qwen4_ops_ext_v1_size,
                           KESTREL_QWEN4_OPS_EXT_V1_SIZE == 48u);
KESTREL_STATIC_ASSERT_CONST(qwen4_qsa_ext_v1_size,
                           KESTREL_QWEN4_QSA_EXT_V1_SIZE == 24u);
KESTREL_STATIC_ASSERT_CONST(gdn_flag_sigmoid_gate,
                           KESTREL_GDN_FLAG_SIGMOID_GATE == (1u << 0));
KESTREL_STATIC_ASSERT_CONST(qsa_indexer_flag_interleaved,
                           KESTREL_QSA_INDEXER_FLAG_INTERLEAVED == (1u << 0));

KESTREL_STATIC_ASSERT_SIZE(KestrelGdnCoreArgs, 1704);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, qkv, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, z, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, b, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, a, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, conv_weight, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, dt_bias, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, a_log, 776);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, norm_weight, 904);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, out, 1032);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, conv_state, 1160);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, ssm_state, 1288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, seq_slots, 1416);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, query_lens, 1544);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, rms_eps, 1672);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, l2norm_eps, 1676);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, num_k_heads, 1680);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, num_v_heads, 1684);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, key_head_dim, 1688);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, value_head_dim, 1692);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, conv_kernel, 1696);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGdnCoreArgs, reserved0, 1700);

KESTREL_STATIC_ASSERT_SIZE(KestrelHyperConnectionPreArgs, 568);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, norm_weight, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, down_weight, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, up_weight, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, inject_weight, 280);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, mixed_out, 288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, inject_out, 416);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, eps, 544);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, hc_count, 548);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, hidden_size, 552);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, lowrank, 556);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPreArgs, reserved0, 560);

KESTREL_STATIC_ASSERT_SIZE(KestrelHyperConnectionPostArgs, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, residual, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, block_out, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, inject_w, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, out, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, hc_count, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, hidden_size, 524);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, reserved0, 528);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHyperConnectionPostArgs, reserved1, 532);

KESTREL_STATIC_ASSERT_SIZE(KestrelPleForwardArgs, 1344);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, hyper, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, ngram_rows, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, key_weight, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, value_weight, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, table_weight, 280);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, norm_key, 288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, norm_query, 416);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, norm_conv, 544);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, conv_weight, 672);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, out, 800);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, conv_state, 928);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, seq_slots, 1056);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, query_lens, 1184);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, eps, 1312);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, hc_count, 1316);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, hidden_size, 1320);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, ngram_heads, 1324);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, head_dim_per_ngram, 1328);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, ple_conv_kernel, 1332);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, conv_dilation, 1336);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleForwardArgs, reserved0, 1340);

KESTREL_STATIC_ASSERT_SIZE(KestrelPleEmbeddedArgs, 1336);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, hyper, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, embeddings, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, key_weight, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, value_weight, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, norm_key, 280);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, norm_query, 408);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, norm_conv, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, conv_weight, 664);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, out, 792);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, conv_state, 920);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, seq_slots, 1048);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, query_lens, 1176);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, eps, 1304);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, hc_count, 1308);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, hidden_size, 1312);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, ple_embed_dim, 1316);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, ple_conv_kernel, 1320);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, conv_dilation, 1324);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPleEmbeddedArgs, reserved0, 1328);

KESTREL_STATIC_ASSERT_SIZE(KestrelQsaIndexerArgs, 1576);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, k_raw, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, k_norm, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, positions, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, cos_sin_cache, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, seq_slots, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, seq_lens, 776);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, query_lens, 904);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, pooled_keys, 1032);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, tail_keys, 1160);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, tail_group_start_pos, 1288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, selected_out, 1416);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, eps, 1544);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, rotary_dim, 1548);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, num_heads, 1552);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, kv_heads, 1556);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, head_dim, 1560);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, compress_ratio, 1564);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, budget, 1568);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaIndexerArgs, reserved0, 1572);

KESTREL_STATIC_ASSERT_SIZE(KestrelQsaAttentionArgs, 1064);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, k_cache, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, v_cache, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, out, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, block_table, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, seq_lens, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, query_lens, 776);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, selected_indices, 904);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, softmax_scale, 1032);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, num_q_heads, 1036);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, num_kv_heads, 1040);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, head_dim, 1044);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, block_size, 1048);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, reserved0, 1052);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQsaAttentionArgs, reserved1, 1056);

KESTREL_STATIC_ASSERT_SIZE(KestrelQwen4OpsExtensionV1, 48);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4OpsExtensionV1, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4OpsExtensionV1, version, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4OpsExtensionV1, gdn_core, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4OpsExtensionV1, hyper_connection_pre, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4OpsExtensionV1, hyper_connection_post, 24);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4OpsExtensionV1, ple_forward, 32);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4OpsExtensionV1, ple_forward_embedded, 40);

KESTREL_STATIC_ASSERT_SIZE(KestrelQwen4QsaExtensionV1, 24);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4QsaExtensionV1, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4QsaExtensionV1, version, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4QsaExtensionV1, qsa_indexer, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQwen4QsaExtensionV1, qsa_attention, 16);

void kestrel_qwen4_ext_layout_probe_entry_points(void)
{
    KestrelQwen4OpsExtensionV1 ops;
    KestrelQwen4QsaExtensionV1 qsa;

    ops.struct_size = 0;
    ops.version = 0;
    ops.gdn_core = 0;
    ops.hyper_connection_pre = 0;
    ops.hyper_connection_post = 0;
    ops.ple_forward = 0;
    ops.ple_forward_embedded = 0;
    qsa.struct_size = 0;
    qsa.version = 0;
    qsa.qsa_indexer = 0;
    qsa.qsa_attention = 0;
    (void)ops;
    (void)qsa;
}