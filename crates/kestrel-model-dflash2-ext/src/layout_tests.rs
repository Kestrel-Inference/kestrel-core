use core::mem::{align_of, offset_of, size_of};

use crate::{
    KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_V1_SIZE, KESTREL_DFLASH2_EXT_VERSION,
    KESTREL_DFLASH2_FAST_EXT_NAME, KESTREL_DFLASH2_FAST_EXT_V1_SIZE,
    KESTREL_DFLASH2_FAST_EXT_VERSION, KestrelDflash2AttentionArgs, KestrelDflash2ConvArgs,
    KestrelDflash2ExtensionV1, KestrelDflash2FastExtensionV1, KestrelDflash2SelectorArgs,
    KestrelDflash2TableGemmArgs, KestrelDflash2TopkMergeArgs, KestrelTensorView,
    empty_dflash2_attention_args, empty_dflash2_conv_args, empty_dflash2_extension_v1,
    empty_dflash2_fast_extension_v1, empty_dflash2_selector_args,
};

#[test]
fn dflash2_conv_args_layout() {
    assert_eq!(align_of::<KestrelDflash2ConvArgs>(), 8);
    assert_eq!(size_of::<KestrelDflash2ConvArgs>(), 544);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, flags), 4);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, input), 8);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, delta), 136);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, base_kernel), 264);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, out), 392);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, hidden_size), 520);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, group_size), 524);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, kernel_size), 528);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, block_size), 532);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, side), 536);
    assert_eq!(offset_of!(KestrelDflash2ConvArgs, reserved0), 540);
}

#[test]
fn dflash2_attention_args_layout() {
    assert_eq!(align_of::<KestrelDflash2AttentionArgs>(), 8);
    assert_eq!(size_of::<KestrelDflash2AttentionArgs>(), 680);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, flags), 4);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, q), 8);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, k_cache), 136);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, v_cache), 264);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, out), 392);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, positions), 520);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, softmax_scale), 648);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, window_left), 652);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, ring_size), 656);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, num_q_heads), 660);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, num_kv_heads), 664);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, head_dim), 668);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, block_size), 672);
    assert_eq!(offset_of!(KestrelDflash2AttentionArgs, reserved0), 676);
}

#[test]
fn dflash2_selector_args_layout() {
    assert_eq!(align_of::<KestrelDflash2SelectorArgs>(), 8);
    assert_eq!(size_of::<KestrelDflash2SelectorArgs>(), 816);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, flags), 4);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, hidden_proj), 8);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, candidate_ids), 136);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, unary_logits), 264);
    assert_eq!(
        offset_of!(KestrelDflash2SelectorArgs, predecessor_codebook),
        392
    );
    assert_eq!(
        offset_of!(KestrelDflash2SelectorArgs, successor_codebook),
        400
    );
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, out_proposals), 408);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, out_q), 536);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, uniforms), 664);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, anchor_id), 792);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, temperature), 796);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, rows), 800);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, topk), 804);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, rank), 808);
    assert_eq!(offset_of!(KestrelDflash2SelectorArgs, vocab), 812);
}

#[test]
fn dflash2_extension_v1_layout() {
    assert_eq!(align_of::<KestrelDflash2ExtensionV1>(), 8);
    assert_eq!(size_of::<KestrelDflash2ExtensionV1>(), 32);
    assert_eq!(offset_of!(KestrelDflash2ExtensionV1, struct_size), 0);
    assert_eq!(offset_of!(KestrelDflash2ExtensionV1, version), 4);
    assert_eq!(offset_of!(KestrelDflash2ExtensionV1, dflash2_conv), 8);
    assert_eq!(offset_of!(KestrelDflash2ExtensionV1, dflash2_attention), 16);
    assert_eq!(offset_of!(KestrelDflash2ExtensionV1, dflash2_selector), 24);
}

#[test]
fn dflash2_extension_constants_match_contract() {
    assert_eq!(KESTREL_DFLASH2_EXT_NAME.to_bytes(), b"dflash2.ops");
    assert_eq!(KESTREL_DFLASH2_EXT_VERSION, 1);
    assert_eq!(KESTREL_DFLASH2_EXT_V1_SIZE, 32);
    assert_eq!(
        size_of::<KestrelDflash2ExtensionV1>() as u32,
        KESTREL_DFLASH2_EXT_V1_SIZE
    );
}

#[test]
fn dflash2_args_new_initializes_struct_size_and_zeroed_payload() {
    let conv = KestrelDflash2ConvArgs::new();
    assert_eq!(conv.struct_size, size_of::<KestrelDflash2ConvArgs>() as u32);
    assert_eq!(conv.flags, 0);
    for view in [&conv.input, &conv.delta, &conv.base_kernel, &conv.out] {
        assert!(view.buffer.is_null());
        assert_eq!(view.struct_size, size_of::<KestrelTensorView>() as u32);
    }
    assert_eq!(conv.hidden_size, 0);
    assert_eq!(conv.group_size, 0);
    assert_eq!(conv.kernel_size, 0);
    assert_eq!(conv.block_size, 0);
    assert_eq!(conv.side, 0);
    assert_eq!(conv.reserved0, 0);

    let attention = KestrelDflash2AttentionArgs::new();
    assert_eq!(
        attention.struct_size,
        size_of::<KestrelDflash2AttentionArgs>() as u32
    );
    assert_eq!(attention.flags, 0);
    for view in [
        &attention.q,
        &attention.k_cache,
        &attention.v_cache,
        &attention.out,
        &attention.positions,
    ] {
        assert!(view.buffer.is_null());
    }
    assert_eq!(attention.softmax_scale, 0.0);
    assert_eq!(attention.window_left, 0);
    assert_eq!(attention.ring_size, 0);
    assert_eq!(attention.num_q_heads, 0);
    assert_eq!(attention.num_kv_heads, 0);
    assert_eq!(attention.head_dim, 0);
    assert_eq!(attention.block_size, 0);
    assert_eq!(attention.reserved0, 0);

    let selector = KestrelDflash2SelectorArgs::new();
    assert_eq!(
        selector.struct_size,
        size_of::<KestrelDflash2SelectorArgs>() as u32
    );
    assert_eq!(selector.flags, 0);
    assert!(selector.hidden_proj.buffer.is_null());
    assert!(selector.candidate_ids.buffer.is_null());
    assert!(selector.unary_logits.buffer.is_null());
    assert!(selector.predecessor_codebook.is_null());
    assert!(selector.successor_codebook.is_null());
    assert!(selector.out_proposals.buffer.is_null());
    assert!(selector.out_q.buffer.is_null());
    assert!(selector.uniforms.buffer.is_null());
    assert_eq!(selector.anchor_id, 0);
    assert_eq!(selector.temperature, 0.0);
    assert_eq!(selector.rows, 0);
    assert_eq!(selector.topk, 0);
    assert_eq!(selector.rank, 0);
    assert_eq!(selector.vocab, 0);

    let extension = KestrelDflash2ExtensionV1::new();
    assert_eq!(extension.struct_size, KESTREL_DFLASH2_EXT_V1_SIZE);
    assert_eq!(extension.version, KESTREL_DFLASH2_EXT_VERSION);
    assert!(extension.dflash2_conv.is_none());
    assert!(extension.dflash2_attention.is_none());
    assert!(extension.dflash2_selector.is_none());

    let empty = empty_dflash2_extension_v1();
    assert_eq!(empty.struct_size, KESTREL_DFLASH2_EXT_V1_SIZE);
    assert_eq!(empty.version, KESTREL_DFLASH2_EXT_VERSION);
    assert!(empty.dflash2_conv.is_none());
}

#[test]
fn dflash2_default_matches_new() {
    assert_eq!(
        KestrelDflash2ConvArgs::default().struct_size,
        KestrelDflash2ConvArgs::new().struct_size
    );
    assert_eq!(
        KestrelDflash2AttentionArgs::default().struct_size,
        KestrelDflash2AttentionArgs::new().struct_size
    );
    assert_eq!(
        KestrelDflash2SelectorArgs::default().struct_size,
        KestrelDflash2SelectorArgs::new().struct_size
    );
    assert_eq!(
        KestrelDflash2ExtensionV1::default().struct_size,
        KestrelDflash2ExtensionV1::new().struct_size
    );
    assert_eq!(
        empty_dflash2_conv_args().struct_size,
        KestrelDflash2ConvArgs::new().struct_size
    );
    assert_eq!(
        empty_dflash2_attention_args().struct_size,
        KestrelDflash2AttentionArgs::new().struct_size
    );
    assert_eq!(
        empty_dflash2_selector_args().struct_size,
        KestrelDflash2SelectorArgs::new().struct_size
    );
}

#[test]
fn dflash2_fast_args_and_extension_layout() {
    assert_eq!(align_of::<KestrelDflash2TableGemmArgs>(), 8);
    assert_eq!(size_of::<KestrelDflash2TableGemmArgs>(), 408);
    assert_eq!(offset_of!(KestrelDflash2TableGemmArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelDflash2TableGemmArgs, flags), 4);
    assert_eq!(offset_of!(KestrelDflash2TableGemmArgs, table), 8);
    assert_eq!(offset_of!(KestrelDflash2TableGemmArgs, row_ids), 16);
    assert_eq!(offset_of!(KestrelDflash2TableGemmArgs, input), 144);
    assert_eq!(offset_of!(KestrelDflash2TableGemmArgs, out), 272);
    assert_eq!(offset_of!(KestrelDflash2TableGemmArgs, rows), 400);
    assert_eq!(offset_of!(KestrelDflash2TableGemmArgs, columns), 404);

    assert_eq!(align_of::<KestrelDflash2TopkMergeArgs>(), 8);
    assert_eq!(size_of::<KestrelDflash2TopkMergeArgs>(), 1048);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, flags), 4);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, base_ids), 8);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, base_values), 136);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, context_ids), 264);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, context_values), 392);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, base_tokens), 520);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, context_tokens), 648);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, out_ids), 776);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, out_values), 904);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, rows), 1032);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, base_k), 1036);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, context_k), 1040);
    assert_eq!(offset_of!(KestrelDflash2TopkMergeArgs, top_k), 1044);

    assert_eq!(align_of::<KestrelDflash2FastExtensionV1>(), 8);
    assert_eq!(size_of::<KestrelDflash2FastExtensionV1>(), 24);
    assert_eq!(offset_of!(KestrelDflash2FastExtensionV1, struct_size), 0);
    assert_eq!(offset_of!(KestrelDflash2FastExtensionV1, version), 4);
    assert_eq!(
        offset_of!(KestrelDflash2FastExtensionV1, dflash2_table_gemm),
        8
    );
    assert_eq!(
        offset_of!(KestrelDflash2FastExtensionV1, dflash2_topk_merge),
        16
    );
    assert_eq!(
        KESTREL_DFLASH2_FAST_EXT_NAME.to_bytes(),
        b"dflash2.fast.ops"
    );
    assert_eq!(KESTREL_DFLASH2_FAST_EXT_VERSION, 1);
    assert_eq!(KESTREL_DFLASH2_FAST_EXT_V1_SIZE, 24);
    let empty = empty_dflash2_fast_extension_v1();
    assert_eq!(empty.struct_size, 24);
    assert!(empty.dflash2_table_gemm.is_none());
    assert!(empty.dflash2_topk_merge.is_none());
    let args = KestrelDflash2TableGemmArgs::new();
    assert_eq!(args.struct_size, 408);
    assert!(args.table.is_null());
    let merge = KestrelDflash2TopkMergeArgs::new();
    assert_eq!(merge.struct_size, 1048);
    assert!(merge.base_ids.buffer.is_null());
}
