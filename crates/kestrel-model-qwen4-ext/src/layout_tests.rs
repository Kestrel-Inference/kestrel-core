use core::mem::{align_of, offset_of, size_of};

use crate::{
    KESTREL_GDN_FLAG_SIGMOID_GATE, KESTREL_GDN_FLAG_SUPPORTED_MASK,
    KESTREL_PLE_FLAG_SUPPORTED_MASK, KESTREL_QSA_ATTENTION_FLAG_SUPPORTED_MASK,
    KESTREL_QSA_INDEXER_FLAG_INTERLEAVED, KESTREL_QSA_INDEXER_FLAG_STATE_ONLY,
    KESTREL_QSA_INDEXER_FLAG_SUPPORTED_MASK, KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED,
    KESTREL_QWEN4_OPS_EXT_NAME, KESTREL_QWEN4_OPS_EXT_V1_SIZE, KESTREL_QWEN4_OPS_EXT_VERSION,
    KESTREL_QWEN4_QSA_EXT_NAME, KESTREL_QWEN4_QSA_EXT_V1_SIZE, KESTREL_QWEN4_QSA_EXT_VERSION,
    KestrelGdnCoreArgs, KestrelHyperConnectionPostArgs, KestrelHyperConnectionPreArgs,
    KestrelMoeRingRaiseArgs, KestrelMoeRingWaitArgs, KestrelMoeRoutePublishArgs,
    KestrelPleEmbeddedArgs, KestrelPleForwardArgs, KestrelQsaAttentionArgs, KestrelQsaIndexerArgs,
    KestrelQwen4OpsExtensionV1, KestrelQwen4QsaExtensionV1, KestrelTensorView,
    empty_qwen4_ops_extension_v1, empty_qwen4_qsa_extension_v1,
};

#[test]
fn qwen4_prevalidated_flag_constants() {
    assert_eq!(KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED, 1 << 1);
    assert_eq!(KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED & 1, 0);
    assert_eq!(
        KESTREL_GDN_FLAG_SUPPORTED_MASK,
        KESTREL_GDN_FLAG_SIGMOID_GATE | KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED
    );
    assert_eq!(
        KESTREL_PLE_FLAG_SUPPORTED_MASK,
        KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED
    );
    assert_eq!(
        KESTREL_QSA_INDEXER_FLAG_SUPPORTED_MASK,
        KESTREL_QSA_INDEXER_FLAG_INTERLEAVED
            | KESTREL_QSA_INDEXER_FLAG_STATE_ONLY
            | KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED
    );
    assert_eq!(KESTREL_QSA_INDEXER_FLAG_STATE_ONLY, 1 << 3);
    assert_eq!(
        KESTREL_QSA_ATTENTION_FLAG_SUPPORTED_MASK,
        KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED
    );
    assert_eq!(KESTREL_GDN_FLAG_SIGMOID_GATE, 1);
    assert_eq!(KESTREL_QSA_INDEXER_FLAG_INTERLEAVED, 1);
}

#[test]
fn gdn_core_args_layout() {
    assert_eq!(align_of::<KestrelGdnCoreArgs>(), 8);
    assert_eq!(size_of::<KestrelGdnCoreArgs>(), 1704);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, flags), 4);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, qkv), 8);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, z), 136);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, b), 264);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, a), 392);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, conv_weight), 520);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, dt_bias), 648);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, a_log), 776);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, norm_weight), 904);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, out), 1032);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, conv_state), 1160);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, ssm_state), 1288);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, seq_slots), 1416);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, query_lens), 1544);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, rms_eps), 1672);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, l2norm_eps), 1676);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, num_k_heads), 1680);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, num_v_heads), 1684);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, key_head_dim), 1688);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, value_head_dim), 1692);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, conv_kernel), 1696);
    assert_eq!(offset_of!(KestrelGdnCoreArgs, reserved0), 1700);
}

#[test]
fn hyper_connection_pre_args_layout() {
    assert_eq!(align_of::<KestrelHyperConnectionPreArgs>(), 8);
    assert_eq!(size_of::<KestrelHyperConnectionPreArgs>(), 568);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, flags), 4);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, input), 8);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, norm_weight), 136);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, down_weight), 264);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, up_weight), 272);
    assert_eq!(
        offset_of!(KestrelHyperConnectionPreArgs, inject_weight),
        280
    );
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, mixed_out), 288);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, inject_out), 416);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, eps), 544);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, hc_count), 548);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, hidden_size), 552);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, lowrank), 556);
    assert_eq!(offset_of!(KestrelHyperConnectionPreArgs, reserved0), 560);
}

#[test]
fn hyper_connection_post_args_layout() {
    assert_eq!(align_of::<KestrelHyperConnectionPostArgs>(), 8);
    assert_eq!(size_of::<KestrelHyperConnectionPostArgs>(), 536);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, flags), 4);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, residual), 8);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, block_out), 136);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, inject_w), 264);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, out), 392);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, hc_count), 520);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, hidden_size), 524);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, reserved0), 528);
    assert_eq!(offset_of!(KestrelHyperConnectionPostArgs, reserved1), 532);
}

#[test]
fn ple_forward_args_layout() {
    assert_eq!(align_of::<KestrelPleForwardArgs>(), 8);
    assert_eq!(size_of::<KestrelPleForwardArgs>(), 1344);
    assert_eq!(offset_of!(KestrelPleForwardArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelPleForwardArgs, flags), 4);
    assert_eq!(offset_of!(KestrelPleForwardArgs, hyper), 8);
    assert_eq!(offset_of!(KestrelPleForwardArgs, ngram_rows), 136);
    assert_eq!(offset_of!(KestrelPleForwardArgs, key_weight), 264);
    assert_eq!(offset_of!(KestrelPleForwardArgs, value_weight), 272);
    assert_eq!(offset_of!(KestrelPleForwardArgs, table_weight), 280);
    assert_eq!(offset_of!(KestrelPleForwardArgs, norm_key), 288);
    assert_eq!(offset_of!(KestrelPleForwardArgs, norm_query), 416);
    assert_eq!(offset_of!(KestrelPleForwardArgs, norm_conv), 544);
    assert_eq!(offset_of!(KestrelPleForwardArgs, conv_weight), 672);
    assert_eq!(offset_of!(KestrelPleForwardArgs, out), 800);
    assert_eq!(offset_of!(KestrelPleForwardArgs, conv_state), 928);
    assert_eq!(offset_of!(KestrelPleForwardArgs, seq_slots), 1056);
    assert_eq!(offset_of!(KestrelPleForwardArgs, query_lens), 1184);
    assert_eq!(offset_of!(KestrelPleForwardArgs, eps), 1312);
    assert_eq!(offset_of!(KestrelPleForwardArgs, hc_count), 1316);
    assert_eq!(offset_of!(KestrelPleForwardArgs, hidden_size), 1320);
    assert_eq!(offset_of!(KestrelPleForwardArgs, ngram_heads), 1324);
    assert_eq!(offset_of!(KestrelPleForwardArgs, head_dim_per_ngram), 1328);
    assert_eq!(offset_of!(KestrelPleForwardArgs, ple_conv_kernel), 1332);
    assert_eq!(offset_of!(KestrelPleForwardArgs, conv_dilation), 1336);
    assert_eq!(offset_of!(KestrelPleForwardArgs, reserved0), 1340);
}

#[test]
fn ple_embedded_args_layout() {
    assert_eq!(align_of::<KestrelPleEmbeddedArgs>(), 8);
    assert_eq!(size_of::<KestrelPleEmbeddedArgs>(), 1336);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, flags), 4);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, hyper), 8);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, embeddings), 136);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, key_weight), 264);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, value_weight), 272);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, norm_key), 280);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, norm_query), 408);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, norm_conv), 536);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, conv_weight), 664);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, out), 792);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, conv_state), 920);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, seq_slots), 1048);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, query_lens), 1176);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, eps), 1304);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, hc_count), 1308);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, hidden_size), 1312);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, ple_embed_dim), 1316);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, ple_conv_kernel), 1320);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, conv_dilation), 1324);
    assert_eq!(offset_of!(KestrelPleEmbeddedArgs, reserved0), 1328);
}

#[test]
fn qsa_indexer_args_layout() {
    assert_eq!(align_of::<KestrelQsaIndexerArgs>(), 8);
    assert_eq!(size_of::<KestrelQsaIndexerArgs>(), 1576);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, flags), 4);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, q), 8);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, k_raw), 136);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, k_norm), 264);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, positions), 392);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, cos_sin_cache), 520);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, seq_slots), 648);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, seq_lens), 776);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, query_lens), 904);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, pooled_keys), 1032);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, tail_keys), 1160);
    assert_eq!(
        offset_of!(KestrelQsaIndexerArgs, tail_group_start_pos),
        1288
    );
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, selected_out), 1416);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, eps), 1544);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, rotary_dim), 1548);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, num_heads), 1552);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, kv_heads), 1556);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, head_dim), 1560);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, compress_ratio), 1564);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, budget), 1568);
    assert_eq!(offset_of!(KestrelQsaIndexerArgs, reserved0), 1572);
}

#[test]
fn qsa_attention_args_layout() {
    assert_eq!(align_of::<KestrelQsaAttentionArgs>(), 8);
    assert_eq!(size_of::<KestrelQsaAttentionArgs>(), 1064);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, flags), 4);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, q), 8);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, k_cache), 136);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, v_cache), 264);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, out), 392);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, block_table), 520);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, seq_lens), 648);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, query_lens), 776);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, selected_indices), 904);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, softmax_scale), 1032);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, num_q_heads), 1036);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, num_kv_heads), 1040);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, head_dim), 1044);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, block_size), 1048);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, reserved0), 1052);
    assert_eq!(offset_of!(KestrelQsaAttentionArgs, reserved1), 1056);
}

#[test]
fn qwen4_ops_extension_v1_layout() {
    assert_eq!(align_of::<KestrelQwen4OpsExtensionV1>(), 8);
    assert_eq!(size_of::<KestrelQwen4OpsExtensionV1>(), 48);
    assert_eq!(offset_of!(KestrelQwen4OpsExtensionV1, struct_size), 0);
    assert_eq!(offset_of!(KestrelQwen4OpsExtensionV1, version), 4);
    assert_eq!(offset_of!(KestrelQwen4OpsExtensionV1, gdn_core), 8);
    assert_eq!(
        offset_of!(KestrelQwen4OpsExtensionV1, hyper_connection_pre),
        16
    );
    assert_eq!(
        offset_of!(KestrelQwen4OpsExtensionV1, hyper_connection_post),
        24
    );
    assert_eq!(offset_of!(KestrelQwen4OpsExtensionV1, ple_forward), 32);
    assert_eq!(
        offset_of!(KestrelQwen4OpsExtensionV1, ple_forward_embedded),
        40
    );
}

#[test]
fn qwen4_qsa_extension_v1_layout() {
    assert_eq!(align_of::<KestrelQwen4QsaExtensionV1>(), 8);
    assert_eq!(size_of::<KestrelQwen4QsaExtensionV1>(), 24);
    assert_eq!(offset_of!(KestrelQwen4QsaExtensionV1, struct_size), 0);
    assert_eq!(offset_of!(KestrelQwen4QsaExtensionV1, version), 4);
    assert_eq!(offset_of!(KestrelQwen4QsaExtensionV1, qsa_indexer), 8);
    assert_eq!(offset_of!(KestrelQwen4QsaExtensionV1, qsa_attention), 16);
}

#[test]
fn qwen4_extension_constants_match_contract() {
    assert_eq!(KESTREL_QWEN4_OPS_EXT_NAME.to_bytes(), b"qwen4.ops");
    assert_eq!(KESTREL_QWEN4_OPS_EXT_VERSION, 1);
    assert_eq!(KESTREL_QWEN4_QSA_EXT_NAME.to_bytes(), b"qwen4.qsa.ops");
    assert_eq!(KESTREL_QWEN4_QSA_EXT_VERSION, 1);
    assert_eq!(KESTREL_QWEN4_OPS_EXT_V1_SIZE, 48);
    assert_eq!(KESTREL_QWEN4_QSA_EXT_V1_SIZE, 24);
    assert_eq!(KESTREL_GDN_FLAG_SIGMOID_GATE, 1u32 << 0);
    assert_eq!(KESTREL_QSA_INDEXER_FLAG_INTERLEAVED, 1u32 << 0);
    assert_eq!(
        size_of::<KestrelQwen4OpsExtensionV1>() as u32,
        KESTREL_QWEN4_OPS_EXT_V1_SIZE
    );
    assert_eq!(
        size_of::<KestrelQwen4QsaExtensionV1>() as u32,
        KESTREL_QWEN4_QSA_EXT_V1_SIZE
    );
}

#[test]
fn qwen4_args_new_initializes_struct_size_and_zeroed_payload() {
    let gdn = KestrelGdnCoreArgs::new();
    assert_eq!(gdn.struct_size, size_of::<KestrelGdnCoreArgs>() as u32);
    assert_eq!(gdn.flags, 0);
    for view in [
        &gdn.qkv,
        &gdn.z,
        &gdn.b,
        &gdn.a,
        &gdn.conv_weight,
        &gdn.dt_bias,
        &gdn.a_log,
        &gdn.norm_weight,
        &gdn.out,
        &gdn.conv_state,
        &gdn.ssm_state,
        &gdn.seq_slots,
        &gdn.query_lens,
    ] {
        assert!(view.buffer.is_null());
        assert_eq!(view.struct_size, size_of::<KestrelTensorView>() as u32);
    }
    assert_eq!(gdn.rms_eps.to_bits(), 0);
    assert_eq!(gdn.l2norm_eps.to_bits(), 0);
    assert_eq!(gdn.num_k_heads, 0);
    assert_eq!(gdn.num_v_heads, 0);
    assert_eq!(gdn.key_head_dim, 0);
    assert_eq!(gdn.value_head_dim, 0);
    assert_eq!(gdn.conv_kernel, 0);
    assert_eq!(gdn.reserved0, 0);

    let hyper_pre = KestrelHyperConnectionPreArgs::new();
    assert_eq!(
        hyper_pre.struct_size,
        size_of::<KestrelHyperConnectionPreArgs>() as u32
    );
    assert_eq!(hyper_pre.flags, 0);
    assert!(hyper_pre.down_weight.is_null());
    assert!(hyper_pre.up_weight.is_null());
    assert!(hyper_pre.inject_weight.is_null());
    assert_eq!(hyper_pre.eps.to_bits(), 0);
    assert_eq!(hyper_pre.reserved0, 0);

    let hyper_post = KestrelHyperConnectionPostArgs::new();
    assert_eq!(
        hyper_post.struct_size,
        size_of::<KestrelHyperConnectionPostArgs>() as u32
    );
    assert_eq!(hyper_post.flags, 0);
    assert_eq!(hyper_post.reserved0, 0);
    assert_eq!(hyper_post.reserved1, 0);

    let ple = KestrelPleForwardArgs::new();
    assert_eq!(ple.struct_size, size_of::<KestrelPleForwardArgs>() as u32);
    assert!(ple.key_weight.is_null());
    assert!(ple.value_weight.is_null());
    assert!(ple.table_weight.is_null());
    assert_eq!(ple.eps.to_bits(), 0);
    assert_eq!(ple.reserved0, 0);

    let embedded = KestrelPleEmbeddedArgs::new();
    assert_eq!(
        embedded.struct_size,
        size_of::<KestrelPleEmbeddedArgs>() as u32
    );
    assert!(embedded.key_weight.is_null());
    assert!(embedded.value_weight.is_null());
    assert_eq!(embedded.ple_embed_dim, 0);
    assert_eq!(embedded.reserved0, 0);

    let indexer = KestrelQsaIndexerArgs::new();
    assert_eq!(
        indexer.struct_size,
        size_of::<KestrelQsaIndexerArgs>() as u32
    );
    assert!(indexer.q.buffer.is_null());
    assert!(indexer.selected_out.buffer.is_null());
    assert_eq!(indexer.eps, 0.0);
    assert_eq!(indexer.budget, 0);
    assert_eq!(indexer.reserved0, 0);

    let attention = KestrelQsaAttentionArgs::new();
    assert_eq!(
        attention.struct_size,
        size_of::<KestrelQsaAttentionArgs>() as u32
    );
    assert!(attention.q.buffer.is_null());
    assert!(attention.selected_indices.buffer.is_null());
    assert_eq!(attention.softmax_scale, 0.0);
    assert_eq!(attention.reserved0, 0);
    assert_eq!(attention.reserved1, 0);
}

#[test]
fn qwen4_tables_new_and_default_initialize_empty_vtables() {
    let ops = KestrelQwen4OpsExtensionV1::new();
    assert_eq!(ops.struct_size, KESTREL_QWEN4_OPS_EXT_V1_SIZE);
    assert_eq!(ops.version, KESTREL_QWEN4_OPS_EXT_VERSION);
    assert!(ops.gdn_core.is_none());
    assert!(ops.hyper_connection_pre.is_none());
    assert!(ops.hyper_connection_post.is_none());
    assert!(ops.ple_forward.is_none());
    assert!(ops.ple_forward_embedded.is_none());

    let qsa = KestrelQwen4QsaExtensionV1::new();
    assert_eq!(qsa.struct_size, KESTREL_QWEN4_QSA_EXT_V1_SIZE);
    assert_eq!(qsa.version, KESTREL_QWEN4_QSA_EXT_VERSION);
    assert!(qsa.qsa_indexer.is_none());
    assert!(qsa.qsa_attention.is_none());

    let ops_empty = empty_qwen4_ops_extension_v1();
    assert_eq!(ops_empty.struct_size, KESTREL_QWEN4_OPS_EXT_V1_SIZE);
    assert!(ops_empty.gdn_core.is_none());
    let qsa_empty = empty_qwen4_qsa_extension_v1();
    assert_eq!(qsa_empty.struct_size, KESTREL_QWEN4_QSA_EXT_V1_SIZE);
    assert!(qsa_empty.qsa_indexer.is_none());

    assert_eq!(
        KestrelGdnCoreArgs::default().struct_size,
        KestrelGdnCoreArgs::new().struct_size
    );
    assert_eq!(
        KestrelHyperConnectionPreArgs::default().struct_size,
        KestrelHyperConnectionPreArgs::new().struct_size
    );
    assert_eq!(
        KestrelHyperConnectionPostArgs::default().struct_size,
        KestrelHyperConnectionPostArgs::new().struct_size
    );
    assert_eq!(
        KestrelPleForwardArgs::default().struct_size,
        KestrelPleForwardArgs::new().struct_size
    );
    assert_eq!(
        KestrelPleEmbeddedArgs::default().struct_size,
        KestrelPleEmbeddedArgs::new().struct_size
    );
    assert_eq!(
        KestrelQsaIndexerArgs::default().struct_size,
        KestrelQsaIndexerArgs::new().struct_size
    );
    assert_eq!(
        KestrelQsaAttentionArgs::default().struct_size,
        KestrelQsaAttentionArgs::new().struct_size
    );
    assert_eq!(
        KestrelQwen4OpsExtensionV1::default().struct_size,
        KestrelQwen4OpsExtensionV1::new().struct_size
    );
    assert_eq!(
        KestrelQwen4QsaExtensionV1::default().struct_size,
        KestrelQwen4QsaExtensionV1::new().struct_size
    );
}

#[test]
fn moe_ring_v1_struct_layout_is_pinned() {
    // 2 u32 + 3 TensorView (128B each) + 2 pointers (16 total? no: 2 ptrs 8+8)
    // + 3 mapped u64 + 6 trailing u32
    assert_eq!(size_of::<KestrelMoeRoutePublishArgs>(), 464);
    assert_eq!(offset_of!(KestrelMoeRoutePublishArgs, hidden), 8);
    assert_eq!(offset_of!(KestrelMoeRoutePublishArgs, router_weight), 136);
    assert_eq!(offset_of!(KestrelMoeRoutePublishArgs, selected_idx), 144);
    assert_eq!(offset_of!(KestrelMoeRoutePublishArgs, ring_ids), 400);
    assert_eq!(offset_of!(KestrelMoeRoutePublishArgs, ring_launch), 416);
    assert_eq!(offset_of!(KestrelMoeRoutePublishArgs, entries), 440);
    assert_eq!(align_of::<KestrelMoeRoutePublishArgs>(), 8);

    assert_eq!(size_of::<KestrelMoeRingWaitArgs>(), 8 + 6 * 8 + 8);
    assert_eq!(offset_of!(KestrelMoeRingWaitArgs, launch), 8);
    assert_eq!(offset_of!(KestrelMoeRingWaitArgs, violated), 48);
    assert_eq!(offset_of!(KestrelMoeRingWaitArgs, reserved0), 56);

    assert_eq!(size_of::<KestrelMoeRingRaiseArgs>(), 8 + 16 + 8);
    assert_eq!(offset_of!(KestrelMoeRingRaiseArgs, answer), 8);
    assert_eq!(offset_of!(KestrelMoeRingRaiseArgs, launch), 16);
    assert_eq!(offset_of!(KestrelMoeRingRaiseArgs, failed), 24);
}
