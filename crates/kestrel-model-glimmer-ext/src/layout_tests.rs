use core::mem::{align_of, offset_of, size_of};

use crate::{
    KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL, KESTREL_GLIMMER_EXT_NAME, KESTREL_GLIMMER_EXT_V1_SIZE,
    KESTREL_GLIMMER_EXT_VERSION, KESTREL_GLIMMER_KV_QUANT_FP8, KESTREL_GLIMMER_KV_QUANT_INT8,
    KESTREL_GLIMMER_KV_QUANT_W4, KestrelGlimmerExtensionV1, KestrelGlimmerKvWriteQuantArgs,
    KestrelGlimmerLogitSoftcapArgs, KestrelGlimmerPagedAttentionQuantArgs,
    empty_glimmer_extension_v1,
};

#[test]
fn constants_match_contract() {
    assert_eq!(KESTREL_GLIMMER_EXT_NAME.to_bytes(), b"glimmer.ops");
    assert_eq!(KESTREL_GLIMMER_EXT_VERSION, 1);
    assert_eq!(KESTREL_GLIMMER_EXT_V1_SIZE, 32);
    assert_eq!(KESTREL_GLIMMER_KV_QUANT_INT8, 1);
    assert_eq!(KESTREL_GLIMMER_KV_QUANT_FP8, 2);
    assert_eq!(KESTREL_GLIMMER_KV_QUANT_W4, 3);
    assert_eq!(KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL, 1);
}

#[test]
fn logit_softcap_args_layout() {
    assert_eq!(align_of::<KestrelGlimmerLogitSoftcapArgs>(), 8);
    assert_eq!(size_of::<KestrelGlimmerLogitSoftcapArgs>(), 272);
    assert_eq!(offset_of!(KestrelGlimmerLogitSoftcapArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelGlimmerLogitSoftcapArgs, flags), 4);
    assert_eq!(offset_of!(KestrelGlimmerLogitSoftcapArgs, input), 8);
    assert_eq!(offset_of!(KestrelGlimmerLogitSoftcapArgs, out), 136);
    assert_eq!(offset_of!(KestrelGlimmerLogitSoftcapArgs, cap), 264);
    assert_eq!(offset_of!(KestrelGlimmerLogitSoftcapArgs, multiplier), 268);
}

#[test]
fn kv_write_quant_args_layout() {
    assert_eq!(align_of::<KestrelGlimmerKvWriteQuantArgs>(), 8);
    assert_eq!(size_of::<KestrelGlimmerKvWriteQuantArgs>(), 672);
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, flags), 4);
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, k), 8);
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, v), 136);
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, k_cache), 264);
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, v_cache), 392);
    assert_eq!(
        offset_of!(KestrelGlimmerKvWriteQuantArgs, slot_mapping),
        520
    );
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, num_tokens), 648);
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, num_blocks), 652);
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, block_size), 656);
    assert_eq!(
        offset_of!(KestrelGlimmerKvWriteQuantArgs, num_kv_heads),
        660
    );
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, head_dim), 664);
    assert_eq!(offset_of!(KestrelGlimmerKvWriteQuantArgs, quant_kind), 668);
}

#[test]
fn paged_attention_quant_args_layout() {
    assert_eq!(align_of::<KestrelGlimmerPagedAttentionQuantArgs>(), 8);
    assert_eq!(size_of::<KestrelGlimmerPagedAttentionQuantArgs>(), 936);
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, struct_size),
        0
    );
    assert_eq!(offset_of!(KestrelGlimmerPagedAttentionQuantArgs, flags), 4);
    assert_eq!(offset_of!(KestrelGlimmerPagedAttentionQuantArgs, q), 8);
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, k_cache),
        136
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, v_cache),
        264
    );
    assert_eq!(offset_of!(KestrelGlimmerPagedAttentionQuantArgs, out), 392);
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, block_table),
        520
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, seq_lens),
        648
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, query_lens),
        776
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, softmax_scale),
        904
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, sliding_window),
        908
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, num_q_heads),
        912
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, num_kv_heads),
        916
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, head_dim),
        920
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, block_size),
        924
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, num_blocks),
        928
    );
    assert_eq!(
        offset_of!(KestrelGlimmerPagedAttentionQuantArgs, quant_kind),
        932
    );
}

#[test]
fn extension_table_layout() {
    assert_eq!(align_of::<KestrelGlimmerExtensionV1>(), 8);
    assert_eq!(size_of::<KestrelGlimmerExtensionV1>(), 32);
    assert_eq!(offset_of!(KestrelGlimmerExtensionV1, struct_size), 0);
    assert_eq!(offset_of!(KestrelGlimmerExtensionV1, version), 4);
    assert_eq!(offset_of!(KestrelGlimmerExtensionV1, logit_softcap), 8);
    assert_eq!(offset_of!(KestrelGlimmerExtensionV1, kv_write_quant), 16);
    assert_eq!(
        offset_of!(KestrelGlimmerExtensionV1, paged_attention_quant),
        24
    );
    let table = empty_glimmer_extension_v1();
    assert_eq!(table.struct_size, KESTREL_GLIMMER_EXT_V1_SIZE);
    assert_eq!(table.version, KESTREL_GLIMMER_EXT_VERSION);
    assert!(table.logit_softcap.is_none());
    assert!(table.kv_write_quant.is_none());
    assert!(table.paged_attention_quant.is_none());
}
