#include "kestrel_mistral5_ext_v1.h"

#define KESTREL_STATIC_ASSERT_SIZE(type, expected) \
    typedef char kestrel_assert_size_##type[(sizeof(type) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_OFFSET(type, field, expected) \
    typedef char kestrel_assert_offset_##type##_##field[ \
        (offsetof(type, field) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_CONST(name, expected) \
    typedef char kestrel_assert_const_##name[(expected) ? 1 : -1]

KESTREL_STATIC_ASSERT_CONST(mistral5_ext_name_len,
                           sizeof(KESTREL_MISTRAL5_EXT_NAME) == 13);
KESTREL_STATIC_ASSERT_CONST(mistral5_ext_version,
                           KESTREL_MISTRAL5_EXT_VERSION == 1u);
KESTREL_STATIC_ASSERT_CONST(mistral5_ext_v1_size,
                           KESTREL_MISTRAL5_EXT_V1_SIZE == 80u);
KESTREL_STATIC_ASSERT_CONST(mistral5_gdp_flag,
                           KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND == 1u);
KESTREL_STATIC_ASSERT_CONST(mistral5_indexer_flag,
                           KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER == 1u);
KESTREL_STATIC_ASSERT_CONST(mistral5_attention_flag,
                           KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE == 1u);
KESTREL_STATIC_ASSERT_CONST(mistral5_moe_flag,
                           KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS == 1u);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5WideReadArgs, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, streams, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, read_logit, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, norm_weight, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, out, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, num_streams, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, hidden_size, 524);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, eps, 528);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideReadArgs, reserved0, 532);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5WideWriteArgs, 792);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, streams, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, update, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, extra_update, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, write_logit, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, retention_logit, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, out, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, num_streams, 776);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, hidden_size, 780);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, max_forget, 784);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5WideWriteArgs, reserved0, 788);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5ClampedRelu2Args, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ClampedRelu2Args, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ClampedRelu2Args, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ClampedRelu2Args, input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ClampedRelu2Args, out, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ClampedRelu2Args, clamp_scale, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ClampedRelu2Args, reserved0, 268);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5GdpArgs, 1968);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, k, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, v, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, gate, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, decay, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, beta, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, conv_weight, 776);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, dt_bias, 904);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, a_log, 1032);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, norm_weight, 1160);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, out, 1288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, conv_state, 1416);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, ssm_state, 1544);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, seq_slots, 1672);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, query_lens, 1800);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, decay_lower_bound, 1928);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, rms_eps, 1932);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, l2norm_eps, 1936);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, num_k_heads, 1940);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, num_v_heads, 1944);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, num_householder, 1948);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, key_head_dim, 1952);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, value_head_dim, 1956);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, conv_kernel, 1960);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5GdpArgs, reserved0, 1964);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5DsaIndexerArgs, 1344);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, hidden, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, q_input_norm_weight, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, q_input_norm_bias, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, wq_b_weight, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, wk_weight, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, weights_proj_weight, 408);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, k_norm_weight, 416);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, k_norm_bias, 544);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, k_cache, 672);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, positions, 800);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, seq_slots, 928);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, query_lens, 1056);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, selected_out, 1184);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, norm_eps, 1312);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, q_amax_floor, 1316);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, k_amax_floor, 1320);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, num_heads, 1324);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, index_head_dim, 1328);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, topk, 1332);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaIndexerArgs, reserved0, 1336);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5DsaAttentionArgs, 1312);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, k, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, v, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, k_cache, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, v_cache, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, positions, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, seq_slots, 776);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, query_lens, 904);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, selected_indices, 1032);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, out, 1160);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, softmax_scale, 1288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, kv_cache_scale_floor, 1292);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, num_q_heads, 1296);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, num_kv_heads, 1300);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, head_dim, 1304);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5DsaAttentionArgs, reserved0, 1308);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5LatentMoeArgs, 744);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, ffn_input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, shortcut, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, gate_weight, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, router_bias, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, routed_down_weight, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, routed_norm_weight, 408);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, routed_up_weight, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, expert_w1, 544);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, expert_w2, 552);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, shared_w1, 560);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, shared_w2, 568);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, out, 576);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, routed_scale, 704);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, clamp_scale, 708);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, eps, 712);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, num_experts, 716);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, top_k, 720);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, hidden_size, 724);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, latent_size, 728);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, expert_hidden_size, 732);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, shared_hidden_size, 736);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeArgs, reserved0, 740);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5LatentMoeRouteArgs, 552);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, shortcut, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, gate_weight, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, router_bias, 144);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, selected_idx, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, selected_weight, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, routed_scale, 528);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, num_experts, 532);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, top_k, 536);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, hidden_size, 540);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeRouteArgs, reserved0, 544);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5LatentMoeCachedArgs, 984);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, ffn_input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, shortcut, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, routed_down_weight, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, routed_norm_weight, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, routed_up_weight, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, shared_w1, 408);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, shared_w2, 416);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, expert_pool, 424);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, expert_slots, 432);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, selected_idx, 560);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, selected_weight, 688);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, out, 816);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, clamp_scale, 944);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, eps, 948);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, num_experts, 952);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, top_k, 956);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, hidden_size, 960);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, latent_size, 964);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, expert_hidden_size, 968);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, shared_hidden_size, 972);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5LatentMoeCachedArgs, reserved0, 976);

KESTREL_STATIC_ASSERT_SIZE(KestrelMistral5ExtensionV1, 80);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, version, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, wide_read, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, wide_write, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, clamped_relu2, 24);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, gdp, 32);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, dsa_indexer, 40);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, dsa_attention, 48);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, latent_moe, 56);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, latent_moe_route, 64);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMistral5ExtensionV1, latent_moe_cached, 72);

void kestrel_mistral5_ext_layout_probe_entry_points(void)
{
    KestrelMistral5ExtensionV1 ext;
    ext.struct_size = 0;
    ext.version = 0;
    ext.wide_read = 0;
    ext.wide_write = 0;
    ext.clamped_relu2 = 0;
    ext.gdp = 0;
    ext.dsa_indexer = 0;
    ext.dsa_attention = 0;
    ext.latent_moe = 0;
    ext.latent_moe_route = 0;
    ext.latent_moe_cached = 0;
    (void)ext;
}