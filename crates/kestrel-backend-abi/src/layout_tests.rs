use core::mem::{align_of, offset_of, size_of};

use crate::{
    KESTREL_ATTENTION_FLAG_CAUSAL, KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED,
    KESTREL_ATTENTION_FLAG_SUPPORTED_MASK, KESTREL_BACKEND_ABI_MAJOR, KESTREL_BACKEND_ABI_MINOR,
    KESTREL_BACKEND_API_SIZE, KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE, KESTREL_DEVICE_CAPS_VERSION,
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_INT4, KESTREL_DTYPE_INT8, KESTREL_DTYPE_INT32,
    KESTREL_DTYPE_INT64, KESTREL_DTYPE_MXFP4, KESTREL_DTYPE_MXFP8, KESTREL_DTYPE_NVFP4,
    KESTREL_DTYPE_UINT4, KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_DTYPE_UINT64,
    KESTREL_DTYPE_UNKNOWN, KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED,
    KESTREL_EMBEDDING_FLAG_SUPPORTED_MASK, KESTREL_ERR_ABORTED, KESTREL_ERR_BUFFER_TOO_SMALL,
    KESTREL_ERR_CANCELLED, KESTREL_ERR_DEVICE, KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG,
    KESTREL_ERR_NOT_FOUND, KESTREL_ERR_OUT_OF_MEMORY, KESTREL_ERR_UNSUPPORTED,
    KESTREL_EXTENSION_INFO_SIZE, KESTREL_FEATURE_ASYNC_COPY, KESTREL_FEATURE_COLLECTIVE,
    KESTREL_FEATURE_FP4, KESTREL_FEATURE_FP8, KESTREL_FEATURE_GRAPH, KESTREL_FEATURE_P2P,
    KESTREL_FEATURE_PINNED_HOST, KESTREL_FEATURE_TENSOR_CORE, KESTREL_FEATURE_TMA,
    KESTREL_FEATURE_UNIFIED_MEMORY, KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED,
    KESTREL_KV_WRITE_FLAG_SUPPORTED_MASK, KESTREL_MAX_TENSOR_RANK, KESTREL_MOE_FLAG_NORM_TOPK_PROB,
    KESTREL_OK, KESTREL_QUANT_BLOCK_SCALED, KESTREL_QUANT_FLAG_2D_BLOCK,
    KESTREL_QUANT_FLAG_ASYMMETRIC, KESTREL_QUANT_FLAG_ZERO_POINT, KESTREL_QUANT_GGUF_IQ1_M,
    KESTREL_QUANT_GGUF_IQ1_S, KESTREL_QUANT_GGUF_IQ2_S, KESTREL_QUANT_GGUF_IQ2_XS,
    KESTREL_QUANT_GGUF_IQ2_XXS, KESTREL_QUANT_GGUF_IQ3_S, KESTREL_QUANT_GGUF_IQ3_XXS,
    KESTREL_QUANT_GGUF_IQ4_NL, KESTREL_QUANT_GGUF_IQ4_XS, KESTREL_QUANT_GGUF_Q2_K,
    KESTREL_QUANT_GGUF_Q3_K, KESTREL_QUANT_GGUF_Q4_0, KESTREL_QUANT_GGUF_Q4_1,
    KESTREL_QUANT_GGUF_Q4_K, KESTREL_QUANT_GGUF_Q5_0, KESTREL_QUANT_GGUF_Q5_1,
    KESTREL_QUANT_GGUF_Q5_K, KESTREL_QUANT_GGUF_Q6_K, KESTREL_QUANT_GGUF_Q8_0,
    KESTREL_QUANT_GGUF_Q8_1, KESTREL_QUANT_GGUF_Q8_K, KESTREL_QUANT_MXFP4,
    KESTREL_QUANT_MXFP8_E4M3, KESTREL_QUANT_MXFP8_E5M2, KESTREL_QUANT_NONE, KESTREL_QUANT_NVFP4,
    KESTREL_QUANT_PER_CHANNEL, KESTREL_QUANT_PER_GROUP, KESTREL_QUANT_PER_TENSOR,
    KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED, KESTREL_ROPE_FLAG_INTERLEAVED,
    KESTREL_ROPE_FLAG_SUPPORTED_MASK, KESTREL_SOURCE_DEVICE, KESTREL_SOURCE_HOST,
    KESTREL_SOURCE_NONE, KESTREL_TENSOR_FLAG_NONE, KestrelAddArgs, KestrelArgmaxArgs,
    KestrelAttentionArgs, KestrelBackendApi, KestrelDataSource, KestrelDeviceCaps,
    KestrelEmbeddingArgs, KestrelExpertUpload, KestrelExtensionInfo, KestrelGemmArgs,
    KestrelHostQuantMatrix, KestrelKvWriteArgs, KestrelMoeForwardArgs, KestrelMoeForwardCachedArgs,
    KestrelMoeRouteArgs, KestrelPluginInfo, KestrelPluginOpenV1Fn, KestrelPluginQueryV1Fn,
    KestrelQuantSchema, KestrelRmsNormArgs, KestrelRopeArgs, KestrelSampleArgs,
    KestrelSigmoidMulArgs, KestrelSiluMulArgs, KestrelTensorView, KestrelTopkArgs,
    KestrelWeightView, dtype_bit, quant_bit,
};

#[test]
fn quant_schema_layout() {
    assert_eq!(align_of::<KestrelQuantSchema>(), 4);
    assert_eq!(size_of::<KestrelQuantSchema>(), 32);
    assert_eq!(offset_of!(KestrelQuantSchema, struct_size), 0);
    assert_eq!(offset_of!(KestrelQuantSchema, kind), 4);
    assert_eq!(offset_of!(KestrelQuantSchema, storage_dtype), 8);
    assert_eq!(offset_of!(KestrelQuantSchema, scale_dtype), 12);
    assert_eq!(offset_of!(KestrelQuantSchema, zero_point_dtype), 16);
    assert_eq!(offset_of!(KestrelQuantSchema, group_size), 20);
    assert_eq!(offset_of!(KestrelQuantSchema, flags), 24);
    assert_eq!(offset_of!(KestrelQuantSchema, reserved0), 28);
}

#[test]
fn data_source_layout() {
    assert_eq!(align_of::<KestrelDataSource>(), 8);
    assert_eq!(size_of::<KestrelDataSource>(), 48);
    assert_eq!(offset_of!(KestrelDataSource, struct_size), 0);
    assert_eq!(offset_of!(KestrelDataSource, kind), 4);
    assert_eq!(offset_of!(KestrelDataSource, host_data), 8);
    assert_eq!(offset_of!(KestrelDataSource, host_bytes), 16);
    assert_eq!(offset_of!(KestrelDataSource, buffer), 24);
    assert_eq!(offset_of!(KestrelDataSource, byte_offset), 32);
    assert_eq!(offset_of!(KestrelDataSource, byte_length), 40);
}

#[test]
fn tensor_view_layout() {
    assert_eq!(align_of::<KestrelTensorView>(), 8);
    assert_eq!(size_of::<KestrelTensorView>(), 128);
    assert_eq!(offset_of!(KestrelTensorView, struct_size), 0);
    assert_eq!(offset_of!(KestrelTensorView, dtype), 4);
    assert_eq!(offset_of!(KestrelTensorView, quant), 8);
    assert_eq!(offset_of!(KestrelTensorView, buffer), 40);
    assert_eq!(offset_of!(KestrelTensorView, byte_offset), 48);
    assert_eq!(offset_of!(KestrelTensorView, rank), 56);
    assert_eq!(offset_of!(KestrelTensorView, flags), 60);
    assert_eq!(offset_of!(KestrelTensorView, shape), 64);
    assert_eq!(offset_of!(KestrelTensorView, strides), 96);
}

#[test]
fn weight_view_layout() {
    assert_eq!(align_of::<KestrelWeightView>(), 8);
    assert_eq!(size_of::<KestrelWeightView>(), 256);
    assert_eq!(offset_of!(KestrelWeightView, struct_size), 0);
    assert_eq!(offset_of!(KestrelWeightView, dtype), 4);
    assert_eq!(offset_of!(KestrelWeightView, quant), 8);
    assert_eq!(offset_of!(KestrelWeightView, rank), 40);
    assert_eq!(offset_of!(KestrelWeightView, flags), 44);
    assert_eq!(offset_of!(KestrelWeightView, shape), 48);
    assert_eq!(offset_of!(KestrelWeightView, strides), 80);
    assert_eq!(offset_of!(KestrelWeightView, data), 112);
    assert_eq!(offset_of!(KestrelWeightView, scales), 160);
    assert_eq!(offset_of!(KestrelWeightView, zero_points), 208);
}

#[test]
fn device_caps_layout() {
    assert_eq!(align_of::<KestrelDeviceCaps>(), 8);
    assert_eq!(size_of::<KestrelDeviceCaps>(), 280);
    assert_eq!(offset_of!(KestrelDeviceCaps, struct_size), 0);
    assert_eq!(offset_of!(KestrelDeviceCaps, caps_version), 4);
    assert_eq!(offset_of!(KestrelDeviceCaps, vendor), 8);
    assert_eq!(offset_of!(KestrelDeviceCaps, device_name), 40);
    assert_eq!(offset_of!(KestrelDeviceCaps, arch), 168);
    assert_eq!(offset_of!(KestrelDeviceCaps, compute_major), 200);
    assert_eq!(offset_of!(KestrelDeviceCaps, compute_minor), 204);
    assert_eq!(offset_of!(KestrelDeviceCaps, vram_total_bytes), 208);
    assert_eq!(offset_of!(KestrelDeviceCaps, vram_free_bytes), 216);
    assert_eq!(
        offset_of!(KestrelDeviceCaps, memory_bandwidth_bytes_per_sec),
        224
    );
    assert_eq!(offset_of!(KestrelDeviceCaps, compute_units), 232);
    assert_eq!(offset_of!(KestrelDeviceCaps, max_shared_mem_per_block), 236);
    assert_eq!(offset_of!(KestrelDeviceCaps, warp_size), 240);
    assert_eq!(offset_of!(KestrelDeviceCaps, concurrency_flags), 244);
    assert_eq!(offset_of!(KestrelDeviceCaps, dtype_mask), 248);
    assert_eq!(offset_of!(KestrelDeviceCaps, quant_mask), 256);
    assert_eq!(offset_of!(KestrelDeviceCaps, feature_mask), 264);
    assert_eq!(offset_of!(KestrelDeviceCaps, max_concurrency_hint), 272);
    assert_eq!(offset_of!(KestrelDeviceCaps, reserved0), 276);
}

#[test]
fn plugin_info_layout() {
    assert_eq!(align_of::<KestrelPluginInfo>(), 8);
    assert_eq!(size_of::<KestrelPluginInfo>(), 192);
    assert_eq!(offset_of!(KestrelPluginInfo, struct_size), 0);
    assert_eq!(offset_of!(KestrelPluginInfo, abi_major), 4);
    assert_eq!(offset_of!(KestrelPluginInfo, abi_minor), 8);
    assert_eq!(offset_of!(KestrelPluginInfo, device_count), 12);
    assert_eq!(offset_of!(KestrelPluginInfo, name), 16);
    assert_eq!(offset_of!(KestrelPluginInfo, plugin_version), 80);
    assert_eq!(offset_of!(KestrelPluginInfo, vendor), 112);
    assert_eq!(offset_of!(KestrelPluginInfo, arch), 144);
    assert_eq!(offset_of!(KestrelPluginInfo, feature_mask), 176);
    assert_eq!(offset_of!(KestrelPluginInfo, reserved0), 184);
    assert_eq!(offset_of!(KestrelPluginInfo, reserved1), 188);
}

#[test]
fn extension_info_layout() {
    assert_eq!(align_of::<KestrelExtensionInfo>(), 8);
    assert_eq!(size_of::<KestrelExtensionInfo>(), 24);
    assert_eq!(offset_of!(KestrelExtensionInfo, struct_size), 0);
    assert_eq!(offset_of!(KestrelExtensionInfo, version), 4);
    assert_eq!(offset_of!(KestrelExtensionInfo, vtable), 8);
    assert_eq!(offset_of!(KestrelExtensionInfo, vtable_size), 16);
    assert_eq!(offset_of!(KestrelExtensionInfo, reserved0), 20);
}

#[test]
fn embedding_args_layout() {
    assert_eq!(align_of::<KestrelEmbeddingArgs>(), 8);
    assert_eq!(size_of::<KestrelEmbeddingArgs>(), 272);
    assert_eq!(offset_of!(KestrelEmbeddingArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelEmbeddingArgs, flags), 4);
    assert_eq!(offset_of!(KestrelEmbeddingArgs, weight), 8);
    assert_eq!(offset_of!(KestrelEmbeddingArgs, token_ids), 16);
    assert_eq!(offset_of!(KestrelEmbeddingArgs, out), 144);
}

#[test]
fn rms_norm_args_layout() {
    assert_eq!(align_of::<KestrelRmsNormArgs>(), 8);
    assert_eq!(size_of::<KestrelRmsNormArgs>(), 400);
    assert_eq!(offset_of!(KestrelRmsNormArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelRmsNormArgs, flags), 4);
    assert_eq!(offset_of!(KestrelRmsNormArgs, input), 8);
    assert_eq!(offset_of!(KestrelRmsNormArgs, weight), 136);
    assert_eq!(offset_of!(KestrelRmsNormArgs, out), 264);
    assert_eq!(offset_of!(KestrelRmsNormArgs, eps), 392);
    assert_eq!(offset_of!(KestrelRmsNormArgs, reserved0), 396);
}

#[test]
fn add_args_layout() {
    assert_eq!(align_of::<KestrelAddArgs>(), 8);
    assert_eq!(size_of::<KestrelAddArgs>(), 392);
    assert_eq!(offset_of!(KestrelAddArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelAddArgs, flags), 4);
    assert_eq!(offset_of!(KestrelAddArgs, a), 8);
    assert_eq!(offset_of!(KestrelAddArgs, b), 136);
    assert_eq!(offset_of!(KestrelAddArgs, out), 264);
}

#[test]
fn silu_mul_args_layout() {
    assert_eq!(align_of::<KestrelSiluMulArgs>(), 8);
    assert_eq!(size_of::<KestrelSiluMulArgs>(), 264);
    assert_eq!(offset_of!(KestrelSiluMulArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelSiluMulArgs, flags), 4);
    assert_eq!(offset_of!(KestrelSiluMulArgs, input), 8);
    assert_eq!(offset_of!(KestrelSiluMulArgs, out), 136);
}

#[test]
fn rope_args_layout() {
    assert_eq!(align_of::<KestrelRopeArgs>(), 8);
    assert_eq!(size_of::<KestrelRopeArgs>(), 528);
    assert_eq!(offset_of!(KestrelRopeArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelRopeArgs, flags), 4);
    assert_eq!(offset_of!(KestrelRopeArgs, q), 8);
    assert_eq!(offset_of!(KestrelRopeArgs, k), 136);
    assert_eq!(offset_of!(KestrelRopeArgs, positions), 264);
    assert_eq!(offset_of!(KestrelRopeArgs, cos_sin_cache), 392);
    assert_eq!(offset_of!(KestrelRopeArgs, rotary_dim), 520);
    assert_eq!(offset_of!(KestrelRopeArgs, reserved0), 524);
}

#[test]
fn kv_write_args_layout() {
    assert_eq!(align_of::<KestrelKvWriteArgs>(), 8);
    assert_eq!(size_of::<KestrelKvWriteArgs>(), 648);
    assert_eq!(offset_of!(KestrelKvWriteArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelKvWriteArgs, flags), 4);
    assert_eq!(offset_of!(KestrelKvWriteArgs, k_cache), 8);
    assert_eq!(offset_of!(KestrelKvWriteArgs, v_cache), 136);
    assert_eq!(offset_of!(KestrelKvWriteArgs, k), 264);
    assert_eq!(offset_of!(KestrelKvWriteArgs, v), 392);
    assert_eq!(offset_of!(KestrelKvWriteArgs, slot_mapping), 520);
}

#[test]
fn attention_args_layout() {
    assert_eq!(align_of::<KestrelAttentionArgs>(), 8);
    assert_eq!(size_of::<KestrelAttentionArgs>(), 936);
    assert_eq!(offset_of!(KestrelAttentionArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelAttentionArgs, flags), 4);
    assert_eq!(offset_of!(KestrelAttentionArgs, q), 8);
    assert_eq!(offset_of!(KestrelAttentionArgs, k_cache), 136);
    assert_eq!(offset_of!(KestrelAttentionArgs, v_cache), 264);
    assert_eq!(offset_of!(KestrelAttentionArgs, out), 392);
    assert_eq!(offset_of!(KestrelAttentionArgs, block_table), 520);
    assert_eq!(offset_of!(KestrelAttentionArgs, seq_lens), 648);
    assert_eq!(offset_of!(KestrelAttentionArgs, query_lens), 776);
    assert_eq!(offset_of!(KestrelAttentionArgs, softmax_scale), 904);
    assert_eq!(offset_of!(KestrelAttentionArgs, sliding_window), 908);
    assert_eq!(offset_of!(KestrelAttentionArgs, num_q_heads), 912);
    assert_eq!(offset_of!(KestrelAttentionArgs, num_kv_heads), 916);
    assert_eq!(offset_of!(KestrelAttentionArgs, head_dim), 920);
    assert_eq!(offset_of!(KestrelAttentionArgs, block_size), 924);
    assert_eq!(offset_of!(KestrelAttentionArgs, reserved0), 928);
    assert_eq!(offset_of!(KestrelAttentionArgs, reserved1), 932);
}

#[test]
fn gemm_args_layout() {
    assert_eq!(align_of::<KestrelGemmArgs>(), 8);
    assert_eq!(size_of::<KestrelGemmArgs>(), 416);
    assert_eq!(offset_of!(KestrelGemmArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelGemmArgs, flags), 4);
    assert_eq!(offset_of!(KestrelGemmArgs, a), 8);
    assert_eq!(offset_of!(KestrelGemmArgs, weight), 136);
    assert_eq!(offset_of!(KestrelGemmArgs, c), 144);
    assert_eq!(offset_of!(KestrelGemmArgs, bias), 272);
    assert_eq!(offset_of!(KestrelGemmArgs, alpha), 400);
    assert_eq!(offset_of!(KestrelGemmArgs, beta), 404);
    assert_eq!(offset_of!(KestrelGemmArgs, reserved0), 408);
    assert_eq!(offset_of!(KestrelGemmArgs, reserved1), 412);
}

#[test]
fn argmax_args_layout() {
    assert_eq!(align_of::<KestrelArgmaxArgs>(), 8);
    assert_eq!(size_of::<KestrelArgmaxArgs>(), 392);
    assert_eq!(offset_of!(KestrelArgmaxArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelArgmaxArgs, flags), 4);
    assert_eq!(offset_of!(KestrelArgmaxArgs, logits), 8);
    assert_eq!(offset_of!(KestrelArgmaxArgs, out_indices), 136);
    assert_eq!(offset_of!(KestrelArgmaxArgs, out_values), 264);
}

#[test]
fn sample_args_layout() {
    assert_eq!(align_of::<KestrelSampleArgs>(), 8);
    assert_eq!(size_of::<KestrelSampleArgs>(), 312);
    assert_eq!(offset_of!(KestrelSampleArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelSampleArgs, flags), 4);
    assert_eq!(offset_of!(KestrelSampleArgs, logits), 8);
    assert_eq!(offset_of!(KestrelSampleArgs, out_tokens), 136);
    assert_eq!(offset_of!(KestrelSampleArgs, temperatures), 264);
    assert_eq!(offset_of!(KestrelSampleArgs, top_p), 272);
    assert_eq!(offset_of!(KestrelSampleArgs, top_k), 280);
    assert_eq!(offset_of!(KestrelSampleArgs, seeds), 288);
    assert_eq!(offset_of!(KestrelSampleArgs, num_rows), 296);
    assert_eq!(offset_of!(KestrelSampleArgs, reserved0), 300);
    assert_eq!(offset_of!(KestrelSampleArgs, min_p), 304);
}

#[test]
fn moe_forward_args_layout() {
    assert_eq!(align_of::<KestrelMoeForwardArgs>(), 8);
    assert_eq!(size_of::<KestrelMoeForwardArgs>(), 336);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, hidden), 8);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, out), 136);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, router_weight), 264);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, expert_gate_up), 272);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, expert_down), 280);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, shared_gate_up), 288);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, shared_down), 296);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, shared_gate_weight), 304);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, num_experts), 312);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, top_k), 316);
    assert_eq!(
        offset_of!(KestrelMoeForwardArgs, moe_intermediate_size),
        320
    );
    assert_eq!(
        offset_of!(KestrelMoeForwardArgs, shared_intermediate_size),
        324
    );
    assert_eq!(offset_of!(KestrelMoeForwardArgs, hidden_size), 328);
    assert_eq!(offset_of!(KestrelMoeForwardArgs, reserved0), 332);
}

#[test]
fn sigmoid_mul_args_layout() {
    assert_eq!(align_of::<KestrelSigmoidMulArgs>(), 8);
    assert_eq!(size_of::<KestrelSigmoidMulArgs>(), 392);
    assert_eq!(offset_of!(KestrelSigmoidMulArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelSigmoidMulArgs, flags), 4);
    assert_eq!(offset_of!(KestrelSigmoidMulArgs, value), 8);
    assert_eq!(offset_of!(KestrelSigmoidMulArgs, gate), 136);
    assert_eq!(offset_of!(KestrelSigmoidMulArgs, out), 264);
}

#[test]
fn topk_args_layout() {
    assert_eq!(align_of::<KestrelTopkArgs>(), 8);
    assert_eq!(size_of::<KestrelTopkArgs>(), 408);
    assert_eq!(offset_of!(KestrelTopkArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelTopkArgs, flags), 4);
    assert_eq!(offset_of!(KestrelTopkArgs, logits), 8);
    assert_eq!(offset_of!(KestrelTopkArgs, out_indices), 136);
    assert_eq!(offset_of!(KestrelTopkArgs, out_values), 264);
    assert_eq!(offset_of!(KestrelTopkArgs, rows), 392);
    assert_eq!(offset_of!(KestrelTopkArgs, vocab), 396);
    assert_eq!(offset_of!(KestrelTopkArgs, k), 400);
    assert_eq!(offset_of!(KestrelTopkArgs, reserved0), 404);
}

#[test]
fn host_quant_matrix_layout() {
    assert_eq!(align_of::<KestrelHostQuantMatrix>(), 8);
    assert_eq!(size_of::<KestrelHostQuantMatrix>(), 64);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, struct_size), 0);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, quant_kind), 4);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, rows), 8);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, cols), 12);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, group_size), 16);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, reserved0), 20);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, cache_key), 24);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, data), 32);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, scales), 40);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, data_bytes), 48);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, scales_bytes), 56);
}

#[test]
fn expert_upload_layout() {
    assert_eq!(align_of::<KestrelExpertUpload>(), 8);
    assert_eq!(size_of::<KestrelExpertUpload>(), 136);
    assert_eq!(offset_of!(KestrelExpertUpload, struct_size), 0);
    assert_eq!(offset_of!(KestrelExpertUpload, slot), 4);
    assert_eq!(offset_of!(KestrelExpertUpload, gate_up), 8);
    assert_eq!(offset_of!(KestrelExpertUpload, down), 72);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, data), 32);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, scales), 40);
}

#[test]
fn moe_route_args_layout() {
    assert_eq!(align_of::<KestrelMoeRouteArgs>(), 8);
    assert_eq!(size_of::<KestrelMoeRouteArgs>(), 416);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, hidden), 8);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, router_weight), 136);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, selected_idx), 144);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, selected_prob), 272);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, num_experts), 400);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, top_k), 404);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, hidden_size), 408);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, reserved0), 412);
}

#[test]
fn moe_forward_cached_args_layout() {
    assert_eq!(align_of::<KestrelMoeForwardCachedArgs>(), 8);
    assert_eq!(size_of::<KestrelMoeForwardCachedArgs>(), 704);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, flags), 4);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, hidden), 8);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, out), 136);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, selected_idx), 264);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, selected_prob), 392);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, expert_slots), 520);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, shared_gate_up), 648);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, shared_down), 656);
    assert_eq!(
        offset_of!(KestrelMoeForwardCachedArgs, shared_gate_weight),
        664
    );
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, pool), 672);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, num_experts), 680);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, top_k), 684);
    assert_eq!(
        offset_of!(KestrelMoeForwardCachedArgs, moe_intermediate_size),
        688
    );
    assert_eq!(
        offset_of!(KestrelMoeForwardCachedArgs, shared_intermediate_size),
        692
    );
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, hidden_size), 696);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, reserved0), 700);
}

#[test]
fn backend_api_layout() {
    assert_eq!(align_of::<KestrelBackendApi>(), 8);
    assert_eq!(size_of::<KestrelBackendApi>(), 400);
    assert_eq!(offset_of!(KestrelBackendApi, struct_size), 0);
    assert_eq!(offset_of!(KestrelBackendApi, abi_major), 4);
    assert_eq!(offset_of!(KestrelBackendApi, abi_minor), 8);
    assert_eq!(offset_of!(KestrelBackendApi, reserved0), 12);
    assert_eq!(offset_of!(KestrelBackendApi, plugin_release), 16);
    assert_eq!(offset_of!(KestrelBackendApi, plugin_device_count), 24);
    assert_eq!(offset_of!(KestrelBackendApi, plugin_device_caps), 32);
    assert_eq!(offset_of!(KestrelBackendApi, context_create), 40);
    assert_eq!(offset_of!(KestrelBackendApi, context_destroy), 48);
    assert_eq!(offset_of!(KestrelBackendApi, buffer_alloc), 56);
    assert_eq!(offset_of!(KestrelBackendApi, buffer_free), 64);
    assert_eq!(offset_of!(KestrelBackendApi, pinned_host_alloc), 72);
    assert_eq!(offset_of!(KestrelBackendApi, pinned_host_free), 80);
    assert_eq!(offset_of!(KestrelBackendApi, stream_create), 88);
    assert_eq!(offset_of!(KestrelBackendApi, stream_destroy), 96);
    assert_eq!(offset_of!(KestrelBackendApi, stream_sync), 104);
    assert_eq!(offset_of!(KestrelBackendApi, event_create), 112);
    assert_eq!(offset_of!(KestrelBackendApi, event_destroy), 120);
    assert_eq!(offset_of!(KestrelBackendApi, event_record), 128);
    assert_eq!(offset_of!(KestrelBackendApi, stream_wait_event), 136);
    assert_eq!(offset_of!(KestrelBackendApi, event_elapsed_ns), 144);
    assert_eq!(offset_of!(KestrelBackendApi, copy_h2d), 152);
    assert_eq!(offset_of!(KestrelBackendApi, copy_d2h), 160);
    assert_eq!(offset_of!(KestrelBackendApi, copy_d2d), 168);
    assert_eq!(offset_of!(KestrelBackendApi, memset_bytes), 176);
    assert_eq!(offset_of!(KestrelBackendApi, prepare_weight), 184);
    assert_eq!(offset_of!(KestrelBackendApi, prepared_weight_destroy), 192);
    assert_eq!(offset_of!(KestrelBackendApi, embedding_lookup), 200);
    assert_eq!(offset_of!(KestrelBackendApi, rms_norm), 208);
    assert_eq!(offset_of!(KestrelBackendApi, add), 216);
    assert_eq!(offset_of!(KestrelBackendApi, silu_and_mul), 224);
    assert_eq!(offset_of!(KestrelBackendApi, rope), 232);
    assert_eq!(offset_of!(KestrelBackendApi, kv_cache_write), 240);
    assert_eq!(offset_of!(KestrelBackendApi, paged_attention_prefill), 248);
    assert_eq!(offset_of!(KestrelBackendApi, paged_attention_decode), 256);
    assert_eq!(offset_of!(KestrelBackendApi, gemm), 264);
    assert_eq!(offset_of!(KestrelBackendApi, argmax), 272);
    assert_eq!(offset_of!(KestrelBackendApi, sample), 280);
    assert_eq!(offset_of!(KestrelBackendApi, query_extension), 288);
    assert_eq!(offset_of!(KestrelBackendApi, sigmoid_mul), 296);
    assert_eq!(offset_of!(KestrelBackendApi, topk), 304);
    assert_eq!(offset_of!(KestrelBackendApi, moe_forward), 312);
    assert_eq!(offset_of!(KestrelBackendApi, moe_route), 320);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_create), 328);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_destroy), 336);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_upload), 344);
    assert_eq!(offset_of!(KestrelBackendApi, moe_forward_cached), 352);
    assert_eq!(offset_of!(KestrelBackendApi, stream_begin_capture), 360);
    assert_eq!(offset_of!(KestrelBackendApi, stream_end_capture), 368);
    assert_eq!(offset_of!(KestrelBackendApi, graph_launch), 376);
    assert_eq!(offset_of!(KestrelBackendApi, graph_destroy), 384);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_upload_batch), 392);
}

#[test]
fn abi_constants_match_contract() {
    assert_eq!(KESTREL_BACKEND_ABI_MAJOR, 1);
    assert_eq!(KESTREL_BACKEND_ABI_MINOR, 0);
    assert_eq!(KESTREL_BACKEND_API_SIZE, 400);
    assert_eq!(KESTREL_EXTENSION_INFO_SIZE, 24);
    assert_eq!(KESTREL_DEVICE_CAPS_VERSION, 1);
    assert_eq!(KESTREL_MAX_TENSOR_RANK, 4);
    assert_eq!(
        size_of::<KestrelBackendApi>() as u32,
        KESTREL_BACKEND_API_SIZE
    );
    assert_eq!(size_of::<KestrelExpertUpload>() as u32, 136);
    assert_eq!(
        size_of::<KestrelExtensionInfo>() as u32,
        KESTREL_EXTENSION_INFO_SIZE
    );

    assert_eq!(KESTREL_OK, 0);
    assert_eq!(KESTREL_ERR_INVALID_ARG, 1);
    assert_eq!(KESTREL_ERR_UNSUPPORTED, 2);
    assert_eq!(KESTREL_ERR_OUT_OF_MEMORY, 3);
    assert_eq!(KESTREL_ERR_DEVICE, 4);
    assert_eq!(KESTREL_ERR_CANCELLED, 5);
    assert_eq!(KESTREL_ERR_ABORTED, 6);
    assert_eq!(KESTREL_ERR_INTERNAL, 7);
    assert_eq!(KESTREL_ERR_NOT_FOUND, 8);
    assert_eq!(KESTREL_ERR_BUFFER_TOO_SMALL, 9);

    assert_eq!(KESTREL_DTYPE_UNKNOWN, 0);
    assert_eq!(KESTREL_DTYPE_F32, 1);
    assert_eq!(KESTREL_DTYPE_F16, 2);
    assert_eq!(KESTREL_DTYPE_BF16, 3);
    assert_eq!(KESTREL_DTYPE_FP8_E4M3, 4);
    assert_eq!(KESTREL_DTYPE_FP8_E5M2, 5);
    assert_eq!(KESTREL_DTYPE_INT8, 6);
    assert_eq!(KESTREL_DTYPE_UINT8, 7);
    assert_eq!(KESTREL_DTYPE_INT32, 8);
    assert_eq!(KESTREL_DTYPE_UINT32, 9);
    assert_eq!(KESTREL_DTYPE_INT64, 10);
    assert_eq!(KESTREL_DTYPE_UINT64, 11);
    assert_eq!(KESTREL_DTYPE_INT4, 12);
    assert_eq!(KESTREL_DTYPE_UINT4, 13);
    assert_eq!(KESTREL_DTYPE_NVFP4, 14);
    assert_eq!(KESTREL_DTYPE_MXFP4, 15);
    assert_eq!(KESTREL_DTYPE_MXFP8, 16);
    assert_eq!(dtype_bit(KESTREL_DTYPE_UNKNOWN), 1u64 << 0);
    assert_eq!(dtype_bit(KESTREL_DTYPE_MXFP8), 1u64 << 16);

    assert_eq!(KESTREL_QUANT_NONE, 0);
    assert_eq!(KESTREL_QUANT_PER_TENSOR, 1);
    assert_eq!(KESTREL_QUANT_PER_CHANNEL, 2);
    assert_eq!(KESTREL_QUANT_PER_GROUP, 3);
    assert_eq!(KESTREL_QUANT_BLOCK_SCALED, 4);
    assert_eq!(KESTREL_QUANT_GGUF_Q4_0, 5);
    assert_eq!(KESTREL_QUANT_GGUF_Q4_1, 6);
    assert_eq!(KESTREL_QUANT_GGUF_Q5_0, 7);
    assert_eq!(KESTREL_QUANT_GGUF_Q5_1, 8);
    assert_eq!(KESTREL_QUANT_GGUF_Q8_0, 9);
    assert_eq!(KESTREL_QUANT_GGUF_Q8_1, 10);
    assert_eq!(KESTREL_QUANT_GGUF_Q2_K, 11);
    assert_eq!(KESTREL_QUANT_GGUF_Q3_K, 12);
    assert_eq!(KESTREL_QUANT_GGUF_Q4_K, 13);
    assert_eq!(KESTREL_QUANT_GGUF_Q5_K, 14);
    assert_eq!(KESTREL_QUANT_GGUF_Q6_K, 15);
    assert_eq!(KESTREL_QUANT_GGUF_Q8_K, 16);
    assert_eq!(KESTREL_QUANT_GGUF_IQ4_NL, 17);
    assert_eq!(KESTREL_QUANT_GGUF_IQ4_XS, 18);
    assert_eq!(KESTREL_QUANT_MXFP4, 19);
    assert_eq!(KESTREL_QUANT_MXFP8_E4M3, 20);
    assert_eq!(KESTREL_QUANT_MXFP8_E5M2, 21);
    assert_eq!(KESTREL_QUANT_GGUF_IQ3_XXS, 22);
    assert_eq!(KESTREL_QUANT_GGUF_IQ3_S, 23);
    assert_eq!(KESTREL_QUANT_GGUF_IQ2_XXS, 24);
    assert_eq!(KESTREL_QUANT_GGUF_IQ2_XS, 25);
    assert_eq!(KESTREL_QUANT_GGUF_IQ2_S, 26);
    assert_eq!(KESTREL_QUANT_GGUF_IQ1_S, 27);
    assert_eq!(KESTREL_QUANT_GGUF_IQ1_M, 28);
    assert_eq!(KESTREL_QUANT_NVFP4, 29);
    assert_eq!(quant_bit(KESTREL_QUANT_NONE), 1u64 << 0);
    assert_eq!(quant_bit(KESTREL_QUANT_BLOCK_SCALED), 1u64 << 4);
    assert_eq!(quant_bit(KESTREL_QUANT_GGUF_Q4_0), 1u64 << 5);
    assert_eq!(quant_bit(KESTREL_QUANT_GGUF_IQ4_XS), 1u64 << 18);
    assert_eq!(quant_bit(KESTREL_QUANT_MXFP4), 1u64 << 19);
    assert_eq!(quant_bit(KESTREL_QUANT_MXFP8_E5M2), 1u64 << 21);
    assert_eq!(quant_bit(KESTREL_QUANT_GGUF_IQ3_XXS), 1u64 << 22);
    assert_eq!(quant_bit(KESTREL_QUANT_GGUF_IQ1_M), 1u64 << 28);
    assert_eq!(quant_bit(KESTREL_QUANT_NVFP4), 1u64 << 29);
    assert_eq!(KESTREL_QUANT_FLAG_ASYMMETRIC, 1u32 << 0);
    assert_eq!(KESTREL_QUANT_FLAG_ZERO_POINT, 1u32 << 1);
    assert_eq!(KESTREL_QUANT_FLAG_2D_BLOCK, 1u32 << 2);

    assert_eq!(KESTREL_SOURCE_NONE, 0);
    assert_eq!(KESTREL_SOURCE_HOST, 1);
    assert_eq!(KESTREL_SOURCE_DEVICE, 2);
    assert_eq!(KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE, 1u32 << 0);

    assert_eq!(KESTREL_FEATURE_TENSOR_CORE, 1u64 << 0);
    assert_eq!(KESTREL_FEATURE_ASYNC_COPY, 1u64 << 1);
    assert_eq!(KESTREL_FEATURE_TMA, 1u64 << 2);
    assert_eq!(KESTREL_FEATURE_GRAPH, 1u64 << 3);
    assert_eq!(KESTREL_FEATURE_P2P, 1u64 << 4);
    assert_eq!(KESTREL_FEATURE_UNIFIED_MEMORY, 1u64 << 5);
    assert_eq!(KESTREL_FEATURE_COLLECTIVE, 1u64 << 6);
    assert_eq!(KESTREL_FEATURE_FP8, 1u64 << 7);
    assert_eq!(KESTREL_FEATURE_FP4, 1u64 << 8);
    assert_eq!(KESTREL_FEATURE_PINNED_HOST, 1u64 << 9);

    assert_eq!(KESTREL_ROPE_FLAG_INTERLEAVED, 1u32 << 0);
    assert_eq!(KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED, 1u32 << 1);
    assert_eq!(
        KESTREL_ROPE_FLAG_SUPPORTED_MASK,
        KESTREL_ROPE_FLAG_INTERLEAVED | KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED
    );
    assert_eq!(KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED, 1u32 << 1);
    assert_eq!(
        KESTREL_KV_WRITE_FLAG_SUPPORTED_MASK,
        KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED
    );
    assert_eq!(KESTREL_ATTENTION_FLAG_CAUSAL, 1u32 << 0);
    assert_eq!(KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED, 1u32 << 1);
    assert_eq!(
        KESTREL_ATTENTION_FLAG_SUPPORTED_MASK,
        KESTREL_ATTENTION_FLAG_CAUSAL | KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED
    );
    assert_eq!(KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED, 1u32 << 1);
    assert_eq!(
        KESTREL_EMBEDDING_FLAG_SUPPORTED_MASK,
        KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED
    );
    assert_eq!(KESTREL_MOE_FLAG_NORM_TOPK_PROB, 1u32 << 0);
    assert_eq!(KESTREL_TENSOR_FLAG_NONE, 0);
}

#[test]
fn entry_signatures_are_nullable_function_pointers() {
    assert_eq!(size_of::<KestrelPluginQueryV1Fn>(), size_of::<usize>());
    assert_eq!(size_of::<KestrelPluginOpenV1Fn>(), size_of::<usize>());
    assert_eq!(
        size_of::<Option<KestrelPluginQueryV1Fn>>(),
        size_of::<usize>()
    );
    assert_eq!(
        size_of::<Option<KestrelPluginOpenV1Fn>>(),
        size_of::<usize>()
    );
}
