use core::mem::{align_of, offset_of, size_of};

use crate::{
    KESTREL_MISTRAL5_EXT_NAME, KESTREL_MISTRAL5_EXT_V1_SIZE, KESTREL_MISTRAL5_EXT_VERSION,
    KestrelMistral5ClampedRelu2Args, KestrelMistral5DsaAttentionArgs,
    KestrelMistral5DsaIndexerArgs, KestrelMistral5ExtensionV1, KestrelMistral5GdpArgs,
    KestrelMistral5LatentMoeArgs, KestrelMistral5LatentMoeCachedArgs,
    KestrelMistral5LatentMoeRouteArgs, KestrelMistral5WideReadArgs, KestrelMistral5WideWriteArgs,
    empty_mistral5_extension_v1,
};

#[test]
fn wide_read_args_layout() {
    assert_eq!(align_of::<KestrelMistral5WideReadArgs>(), 8);
    assert_eq!(size_of::<KestrelMistral5WideReadArgs>(), 536);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, streams), 8);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, read_logit), 136);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, norm_weight), 264);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, out), 392);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, num_streams), 520);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, hidden_size), 524);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, eps), 528);
    assert_eq!(offset_of!(KestrelMistral5WideReadArgs, reserved0), 532);
}

#[test]
fn wide_write_args_layout() {
    assert_eq!(align_of::<KestrelMistral5WideWriteArgs>(), 8);
    assert_eq!(size_of::<KestrelMistral5WideWriteArgs>(), 792);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, streams), 8);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, update), 136);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, extra_update), 264);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, write_logit), 392);
    assert_eq!(
        offset_of!(KestrelMistral5WideWriteArgs, retention_logit),
        520
    );
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, out), 648);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, num_streams), 776);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, hidden_size), 780);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, max_forget), 784);
    assert_eq!(offset_of!(KestrelMistral5WideWriteArgs, reserved0), 788);
}

#[test]
fn clamped_relu2_args_layout() {
    assert_eq!(align_of::<KestrelMistral5ClampedRelu2Args>(), 8);
    assert_eq!(size_of::<KestrelMistral5ClampedRelu2Args>(), 272);
    assert_eq!(offset_of!(KestrelMistral5ClampedRelu2Args, struct_size), 0);
    assert_eq!(offset_of!(KestrelMistral5ClampedRelu2Args, flags), 4);
    assert_eq!(offset_of!(KestrelMistral5ClampedRelu2Args, input), 8);
    assert_eq!(offset_of!(KestrelMistral5ClampedRelu2Args, out), 136);
    assert_eq!(
        offset_of!(KestrelMistral5ClampedRelu2Args, clamp_scale),
        264
    );
    assert_eq!(offset_of!(KestrelMistral5ClampedRelu2Args, reserved0), 268);
}

#[test]
fn gdp_args_layout() {
    assert_eq!(align_of::<KestrelMistral5GdpArgs>(), 8);
    assert_eq!(size_of::<KestrelMistral5GdpArgs>(), 1968);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, q), 8);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, k), 136);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, v), 264);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, gate), 392);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, decay), 520);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, beta), 648);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, conv_weight), 776);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, dt_bias), 904);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, a_log), 1032);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, norm_weight), 1160);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, out), 1288);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, conv_state), 1416);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, ssm_state), 1544);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, seq_slots), 1672);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, query_lens), 1800);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, decay_lower_bound), 1928);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, rms_eps), 1932);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, l2norm_eps), 1936);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, num_k_heads), 1940);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, num_v_heads), 1944);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, num_householder), 1948);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, key_head_dim), 1952);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, value_head_dim), 1956);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, conv_kernel), 1960);
    assert_eq!(offset_of!(KestrelMistral5GdpArgs, reserved0), 1964);
}

#[test]
fn dsa_indexer_args_layout() {
    assert_eq!(align_of::<KestrelMistral5DsaIndexerArgs>(), 8);
    assert_eq!(size_of::<KestrelMistral5DsaIndexerArgs>(), 1344);
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, hidden), 8);
    assert_eq!(
        offset_of!(KestrelMistral5DsaIndexerArgs, q_input_norm_weight),
        136
    );
    assert_eq!(
        offset_of!(KestrelMistral5DsaIndexerArgs, q_input_norm_bias),
        264
    );
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, wq_b_weight), 392);
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, wk_weight), 400);
    assert_eq!(
        offset_of!(KestrelMistral5DsaIndexerArgs, weights_proj_weight),
        408
    );
    assert_eq!(
        offset_of!(KestrelMistral5DsaIndexerArgs, k_norm_weight),
        416
    );
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, k_norm_bias), 544);
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, k_cache), 672);
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, positions), 800);
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, seq_slots), 928);
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, query_lens), 1056);
    assert_eq!(
        offset_of!(KestrelMistral5DsaIndexerArgs, selected_out),
        1184
    );
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, norm_eps), 1312);
    assert_eq!(
        offset_of!(KestrelMistral5DsaIndexerArgs, q_amax_floor),
        1316
    );
    assert_eq!(
        offset_of!(KestrelMistral5DsaIndexerArgs, k_amax_floor),
        1320
    );
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, num_heads), 1324);
    assert_eq!(
        offset_of!(KestrelMistral5DsaIndexerArgs, index_head_dim),
        1328
    );
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, topk), 1332);
    assert_eq!(offset_of!(KestrelMistral5DsaIndexerArgs, reserved0), 1336);
}

#[test]
fn dsa_attention_args_layout() {
    assert_eq!(align_of::<KestrelMistral5DsaAttentionArgs>(), 8);
    assert_eq!(size_of::<KestrelMistral5DsaAttentionArgs>(), 1312);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, q), 8);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, k), 136);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, v), 264);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, k_cache), 392);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, v_cache), 520);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, positions), 648);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, seq_slots), 776);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, query_lens), 904);
    assert_eq!(
        offset_of!(KestrelMistral5DsaAttentionArgs, selected_indices),
        1032
    );
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, out), 1160);
    assert_eq!(
        offset_of!(KestrelMistral5DsaAttentionArgs, softmax_scale),
        1288
    );
    assert_eq!(
        offset_of!(KestrelMistral5DsaAttentionArgs, kv_cache_scale_floor),
        1292
    );
    assert_eq!(
        offset_of!(KestrelMistral5DsaAttentionArgs, num_q_heads),
        1296
    );
    assert_eq!(
        offset_of!(KestrelMistral5DsaAttentionArgs, num_kv_heads),
        1300
    );
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, head_dim), 1304);
    assert_eq!(offset_of!(KestrelMistral5DsaAttentionArgs, reserved0), 1308);
}

#[test]
fn latent_moe_args_layout() {
    assert_eq!(align_of::<KestrelMistral5LatentMoeArgs>(), 8);
    assert_eq!(size_of::<KestrelMistral5LatentMoeArgs>(), 744);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, ffn_input), 8);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, shortcut), 136);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, gate_weight), 264);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, router_bias), 272);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeArgs, routed_down_weight),
        400
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeArgs, routed_norm_weight),
        408
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeArgs, routed_up_weight),
        536
    );
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, expert_w1), 544);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, expert_w2), 552);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, shared_w1), 560);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, shared_w2), 568);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, out), 576);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, routed_scale), 704);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, clamp_scale), 708);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, eps), 712);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, num_experts), 716);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, top_k), 720);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, hidden_size), 724);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, latent_size), 728);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeArgs, expert_hidden_size),
        732
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeArgs, shared_hidden_size),
        736
    );
    assert_eq!(offset_of!(KestrelMistral5LatentMoeArgs, reserved0), 740);
}

#[test]
fn latent_moe_route_args_layout() {
    assert_eq!(align_of::<KestrelMistral5LatentMoeRouteArgs>(), 8);
    assert_eq!(size_of::<KestrelMistral5LatentMoeRouteArgs>(), 552);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeRouteArgs, struct_size),
        0
    );
    assert_eq!(offset_of!(KestrelMistral5LatentMoeRouteArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeRouteArgs, shortcut), 8);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeRouteArgs, gate_weight),
        136
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeRouteArgs, router_bias),
        144
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeRouteArgs, selected_idx),
        272
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeRouteArgs, selected_weight),
        400
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeRouteArgs, routed_scale),
        528
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeRouteArgs, num_experts),
        532
    );
    assert_eq!(offset_of!(KestrelMistral5LatentMoeRouteArgs, top_k), 536);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeRouteArgs, hidden_size),
        540
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeRouteArgs, reserved0),
        544
    );
}

#[test]
fn latent_moe_cached_args_layout() {
    assert_eq!(align_of::<KestrelMistral5LatentMoeCachedArgs>(), 8);
    assert_eq!(size_of::<KestrelMistral5LatentMoeCachedArgs>(), 984);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, struct_size),
        0
    );
    assert_eq!(offset_of!(KestrelMistral5LatentMoeCachedArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMistral5LatentMoeCachedArgs, ffn_input), 8);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, shortcut),
        136
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, routed_down_weight),
        264
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, routed_norm_weight),
        272
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, routed_up_weight),
        400
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, shared_w1),
        408
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, shared_w2),
        416
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, expert_pool),
        424
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, expert_slots),
        432
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, selected_idx),
        560
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, selected_weight),
        688
    );
    assert_eq!(offset_of!(KestrelMistral5LatentMoeCachedArgs, out), 816);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, clamp_scale),
        944
    );
    assert_eq!(offset_of!(KestrelMistral5LatentMoeCachedArgs, eps), 948);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, num_experts),
        952
    );
    assert_eq!(offset_of!(KestrelMistral5LatentMoeCachedArgs, top_k), 956);
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, hidden_size),
        960
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, latent_size),
        964
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, expert_hidden_size),
        968
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, shared_hidden_size),
        972
    );
    assert_eq!(
        offset_of!(KestrelMistral5LatentMoeCachedArgs, reserved0),
        976
    );
}

#[test]
fn mistral5_extension_v1_layout() {
    assert_eq!(align_of::<KestrelMistral5ExtensionV1>(), 8);
    assert_eq!(size_of::<KestrelMistral5ExtensionV1>(), 80);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, struct_size), 0);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, version), 4);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, wide_read), 8);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, wide_write), 16);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, clamped_relu2), 24);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, gdp), 32);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, dsa_indexer), 40);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, dsa_attention), 48);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, latent_moe), 56);
    assert_eq!(offset_of!(KestrelMistral5ExtensionV1, latent_moe_route), 64);
    assert_eq!(
        offset_of!(KestrelMistral5ExtensionV1, latent_moe_cached),
        72
    );
}

#[test]
fn mistral5_extension_constants_and_defaults() {
    assert_eq!(KESTREL_MISTRAL5_EXT_NAME.to_bytes(), b"mistral5.ops");
    assert_eq!(KESTREL_MISTRAL5_EXT_VERSION, 1);
    assert_eq!(KESTREL_MISTRAL5_EXT_V1_SIZE, 80);
    assert_eq!(
        size_of::<KestrelMistral5ExtensionV1>() as u32,
        KESTREL_MISTRAL5_EXT_V1_SIZE
    );
    let table = empty_mistral5_extension_v1();
    assert_eq!(table.struct_size, KESTREL_MISTRAL5_EXT_V1_SIZE);
    assert_eq!(table.version, KESTREL_MISTRAL5_EXT_VERSION);
    assert!(table.wide_read.is_none());
    assert!(table.wide_write.is_none());
    assert!(table.clamped_relu2.is_none());
    assert!(table.gdp.is_none());
    assert!(table.dsa_indexer.is_none());
    assert!(table.dsa_attention.is_none());
    assert!(table.latent_moe.is_none());
    assert!(table.latent_moe_route.is_none());
    assert!(table.latent_moe_cached.is_none());
    let gdp = KestrelMistral5GdpArgs::new();
    assert_eq!(gdp.struct_size, size_of::<KestrelMistral5GdpArgs>() as u32);
    assert_eq!(gdp.flags, 0);
    assert!(gdp.out.buffer.is_null());
    let moe = KestrelMistral5LatentMoeArgs::new();
    assert_eq!(
        moe.struct_size,
        size_of::<KestrelMistral5LatentMoeArgs>() as u32
    );
    assert!(moe.expert_w1.is_null());
    assert!(moe.expert_w2.is_null());
    let route = KestrelMistral5LatentMoeRouteArgs::new();
    assert_eq!(
        route.struct_size,
        size_of::<KestrelMistral5LatentMoeRouteArgs>() as u32
    );
    assert!(route.gate_weight.is_null());
    let cached = KestrelMistral5LatentMoeCachedArgs::new();
    assert_eq!(
        cached.struct_size,
        size_of::<KestrelMistral5LatentMoeCachedArgs>() as u32
    );
    assert!(cached.expert_pool.is_null());
}
