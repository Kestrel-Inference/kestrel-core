#include "kestrel_backend_v1.h"

#define KESTREL_STATIC_ASSERT_SIZE(type, expected) \
    typedef char kestrel_assert_size_##type[(sizeof(type) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_OFFSET(type, field, expected) \
    typedef char kestrel_assert_offset_##type##_##field[ \
        (offsetof(type, field) == (expected)) ? 1 : -1]

#define KESTREL_STATIC_ASSERT_CONST(name, expected) \
    typedef char kestrel_assert_const_##name[(expected) ? 1 : -1]

KESTREL_STATIC_ASSERT_SIZE(KestrelStatus, 4);
KESTREL_STATIC_ASSERT_SIZE(KestrelDType, 4);
KESTREL_STATIC_ASSERT_CONST(backend_abi_major, KESTREL_BACKEND_ABI_MAJOR == 1u);
KESTREL_STATIC_ASSERT_CONST(backend_abi_minor, KESTREL_BACKEND_ABI_MINOR == 0u);
KESTREL_STATIC_ASSERT_CONST(api_v1_0_size, KESTREL_BACKEND_API_SIZE == 400u);
KESTREL_STATIC_ASSERT_CONST(extension_info_size, KESTREL_EXTENSION_INFO_SIZE == 24u);
KESTREL_STATIC_ASSERT_CONST(device_caps_version, KESTREL_DEVICE_CAPS_VERSION == 1u);
KESTREL_STATIC_ASSERT_CONST(max_tensor_rank, KESTREL_MAX_TENSOR_RANK == 4u);
KESTREL_STATIC_ASSERT_CONST(err_buffer_too_small, KESTREL_ERR_BUFFER_TOO_SMALL == 9u);
KESTREL_STATIC_ASSERT_CONST(rope_flag_interleaved, KESTREL_ROPE_FLAG_INTERLEAVED == (1u << 0));
KESTREL_STATIC_ASSERT_CONST(rope_flag_inputs_prevalidated, KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED == (1u << 1));
KESTREL_STATIC_ASSERT_CONST(rope_flag_supported_mask, KESTREL_ROPE_FLAG_SUPPORTED_MASK == ((1u << 0) | (1u << 1)));
KESTREL_STATIC_ASSERT_CONST(kv_write_flag_inputs_prevalidated, KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED == (1u << 1));
KESTREL_STATIC_ASSERT_CONST(kv_write_flag_supported_mask, KESTREL_KV_WRITE_FLAG_SUPPORTED_MASK == (1u << 1));
KESTREL_STATIC_ASSERT_CONST(embedding_flag_inputs_prevalidated, KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED == (1u << 1));
KESTREL_STATIC_ASSERT_CONST(embedding_flag_supported_mask, KESTREL_EMBEDDING_FLAG_SUPPORTED_MASK == (1u << 1));
KESTREL_STATIC_ASSERT_CONST(attention_flag_inputs_prevalidated, KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED == (1u << 1));
KESTREL_STATIC_ASSERT_CONST(attention_flag_supported_mask, KESTREL_ATTENTION_FLAG_SUPPORTED_MASK == ((1u << 0) | (1u << 1)));
KESTREL_STATIC_ASSERT_CONST(attention_flag_causal, KESTREL_ATTENTION_FLAG_CAUSAL == (1u << 0));
KESTREL_STATIC_ASSERT_CONST(moe_flag_norm_topk_prob, KESTREL_MOE_FLAG_NORM_TOPK_PROB == (1u << 0));
KESTREL_STATIC_ASSERT_CONST(tensor_flag_none, KESTREL_TENSOR_FLAG_NONE == 0u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q4_0, KESTREL_QUANT_GGUF_Q4_0 == 5u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q4_1, KESTREL_QUANT_GGUF_Q4_1 == 6u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q5_0, KESTREL_QUANT_GGUF_Q5_0 == 7u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q5_1, KESTREL_QUANT_GGUF_Q5_1 == 8u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q8_0, KESTREL_QUANT_GGUF_Q8_0 == 9u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q8_1, KESTREL_QUANT_GGUF_Q8_1 == 10u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q2_k, KESTREL_QUANT_GGUF_Q2_K == 11u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q3_k, KESTREL_QUANT_GGUF_Q3_K == 12u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q4_k, KESTREL_QUANT_GGUF_Q4_K == 13u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q5_k, KESTREL_QUANT_GGUF_Q5_K == 14u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q6_k, KESTREL_QUANT_GGUF_Q6_K == 15u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_q8_k, KESTREL_QUANT_GGUF_Q8_K == 16u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_iq4_nl, KESTREL_QUANT_GGUF_IQ4_NL == 17u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_iq4_xs, KESTREL_QUANT_GGUF_IQ4_XS == 18u);
KESTREL_STATIC_ASSERT_CONST(quant_mxfp4, KESTREL_QUANT_MXFP4 == 19u);
KESTREL_STATIC_ASSERT_CONST(quant_mxfp8_e4m3, KESTREL_QUANT_MXFP8_E4M3 == 20u);
KESTREL_STATIC_ASSERT_CONST(quant_mxfp8_e5m2, KESTREL_QUANT_MXFP8_E5M2 == 21u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_iq3_xxs, KESTREL_QUANT_GGUF_IQ3_XXS == 22u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_iq3_s, KESTREL_QUANT_GGUF_IQ3_S == 23u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_iq2_xxs, KESTREL_QUANT_GGUF_IQ2_XXS == 24u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_iq2_xs, KESTREL_QUANT_GGUF_IQ2_XS == 25u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_iq2_s, KESTREL_QUANT_GGUF_IQ2_S == 26u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_iq1_s, KESTREL_QUANT_GGUF_IQ1_S == 27u);
KESTREL_STATIC_ASSERT_CONST(quant_gguf_iq1_m, KESTREL_QUANT_GGUF_IQ1_M == 28u);
KESTREL_STATIC_ASSERT_CONST(quant_nvfp4, KESTREL_QUANT_NVFP4 == 29u);
KESTREL_STATIC_ASSERT_CONST(quant_bit_q4_k, KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q4_K) == (1ULL << 13));
KESTREL_STATIC_ASSERT_CONST(quant_bit_mxfp8_e5m2, KESTREL_QUANT_BIT(KESTREL_QUANT_MXFP8_E5M2) == (1ULL << 21));
KESTREL_STATIC_ASSERT_CONST(quant_bit_iq3_xxs, KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ3_XXS) == (1ULL << 22));
KESTREL_STATIC_ASSERT_CONST(quant_bit_iq1_m, KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ1_M) == (1ULL << 28));
KESTREL_STATIC_ASSERT_CONST(quant_bit_nvfp4, KESTREL_QUANT_BIT(KESTREL_QUANT_NVFP4) == (1ULL << 29));

KESTREL_STATIC_ASSERT_SIZE(KestrelQuantSchema, 32);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQuantSchema, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQuantSchema, kind, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQuantSchema, storage_dtype, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQuantSchema, scale_dtype, 12);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQuantSchema, zero_point_dtype, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQuantSchema, group_size, 20);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQuantSchema, flags, 24);
KESTREL_STATIC_ASSERT_OFFSET(KestrelQuantSchema, reserved0, 28);

KESTREL_STATIC_ASSERT_SIZE(KestrelDataSource, 48);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDataSource, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDataSource, kind, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDataSource, host_data, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDataSource, host_bytes, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDataSource, buffer, 24);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDataSource, byte_offset, 32);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDataSource, byte_length, 40);

KESTREL_STATIC_ASSERT_SIZE(KestrelTensorView, 128);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTensorView, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTensorView, dtype, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTensorView, quant, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTensorView, buffer, 40);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTensorView, byte_offset, 48);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTensorView, rank, 56);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTensorView, flags, 60);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTensorView, shape, 64);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTensorView, strides, 96);

KESTREL_STATIC_ASSERT_SIZE(KestrelWeightView, 256);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, dtype, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, quant, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, rank, 40);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, flags, 44);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, shape, 48);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, strides, 80);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, data, 112);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, scales, 160);
KESTREL_STATIC_ASSERT_OFFSET(KestrelWeightView, zero_points, 208);

KESTREL_STATIC_ASSERT_SIZE(KestrelDeviceCaps, 280);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, caps_version, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, vendor, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, device_name, 40);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, arch, 168);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, compute_major, 200);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, compute_minor, 204);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, vram_total_bytes, 208);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, vram_free_bytes, 216);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, memory_bandwidth_bytes_per_sec, 224);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, compute_units, 232);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, max_shared_mem_per_block, 236);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, warp_size, 240);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, concurrency_flags, 244);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, dtype_mask, 248);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, quant_mask, 256);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, feature_mask, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, max_concurrency_hint, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelDeviceCaps, reserved0, 276);

KESTREL_STATIC_ASSERT_SIZE(KestrelPluginInfo, 192);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, abi_major, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, abi_minor, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, device_count, 12);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, name, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, plugin_version, 80);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, vendor, 112);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, arch, 144);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, feature_mask, 176);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, reserved0, 184);
KESTREL_STATIC_ASSERT_OFFSET(KestrelPluginInfo, reserved1, 188);

KESTREL_STATIC_ASSERT_SIZE(KestrelExtensionInfo, 24);
KESTREL_STATIC_ASSERT_OFFSET(KestrelExtensionInfo, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelExtensionInfo, version, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelExtensionInfo, vtable, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelExtensionInfo, vtable_size, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelExtensionInfo, reserved0, 20);

KESTREL_STATIC_ASSERT_SIZE(KestrelEmbeddingArgs, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelEmbeddingArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelEmbeddingArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelEmbeddingArgs, weight, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelEmbeddingArgs, token_ids, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelEmbeddingArgs, out, 144);

KESTREL_STATIC_ASSERT_SIZE(KestrelRmsNormArgs, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRmsNormArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRmsNormArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRmsNormArgs, input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRmsNormArgs, weight, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRmsNormArgs, out, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRmsNormArgs, eps, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRmsNormArgs, reserved0, 396);

KESTREL_STATIC_ASSERT_SIZE(KestrelAddArgs, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAddArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAddArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAddArgs, a, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAddArgs, b, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAddArgs, out, 264);

KESTREL_STATIC_ASSERT_SIZE(KestrelSiluMulArgs, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSiluMulArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSiluMulArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSiluMulArgs, input, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSiluMulArgs, out, 136);

KESTREL_STATIC_ASSERT_SIZE(KestrelRopeArgs, 528);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRopeArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRopeArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRopeArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRopeArgs, k, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRopeArgs, positions, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRopeArgs, cos_sin_cache, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRopeArgs, rotary_dim, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelRopeArgs, reserved0, 524);

KESTREL_STATIC_ASSERT_SIZE(KestrelKvWriteArgs, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelKvWriteArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelKvWriteArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelKvWriteArgs, k_cache, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelKvWriteArgs, v_cache, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelKvWriteArgs, k, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelKvWriteArgs, v, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelKvWriteArgs, slot_mapping, 520);

KESTREL_STATIC_ASSERT_SIZE(KestrelAttentionArgs, 936);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, q, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, k_cache, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, v_cache, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, out, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, block_table, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, seq_lens, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, query_lens, 776);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, softmax_scale, 904);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, sliding_window, 908);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, num_q_heads, 912);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, num_kv_heads, 916);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, head_dim, 920);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, block_size, 924);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, reserved0, 928);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAttentionArgs, reserved1, 932);

KESTREL_STATIC_ASSERT_SIZE(KestrelGemmArgs, 416);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, a, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, weight, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, c, 144);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, bias, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, alpha, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, beta, 404);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, reserved0, 408);
KESTREL_STATIC_ASSERT_OFFSET(KestrelGemmArgs, reserved1, 412);

KESTREL_STATIC_ASSERT_SIZE(KestrelArgmaxArgs, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelArgmaxArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelArgmaxArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelArgmaxArgs, logits, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelArgmaxArgs, out_indices, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelArgmaxArgs, out_values, 264);

KESTREL_STATIC_ASSERT_SIZE(KestrelSampleArgs, 312);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, logits, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, out_tokens, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, temperatures, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, top_p, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, top_k, 280);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, seeds, 288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, num_rows, 296);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, reserved0, 300);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSampleArgs, min_p, 304);

KESTREL_STATIC_ASSERT_SIZE(KestrelMoeForwardArgs, 336);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, hidden, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, out, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, router_weight, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, expert_gate_up, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, expert_down, 280);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, shared_gate_up, 288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, shared_down, 296);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, shared_gate_weight, 304);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, num_experts, 312);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, top_k, 316);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, moe_intermediate_size, 320);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, shared_intermediate_size, 324);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, hidden_size, 328);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardArgs, reserved0, 332);

KESTREL_STATIC_ASSERT_SIZE(KestrelSigmoidMulArgs, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSigmoidMulArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSigmoidMulArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSigmoidMulArgs, value, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSigmoidMulArgs, gate, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelSigmoidMulArgs, out, 264);

KESTREL_STATIC_ASSERT_SIZE(KestrelTopkArgs, 408);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTopkArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTopkArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTopkArgs, logits, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTopkArgs, out_indices, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTopkArgs, out_values, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTopkArgs, rows, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTopkArgs, vocab, 396);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTopkArgs, k, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelTopkArgs, reserved0, 404);

KESTREL_STATIC_ASSERT_SIZE(KestrelHostQuantMatrix, 64);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, quant_kind, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, rows, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, cols, 12);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, group_size, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, reserved0, 20);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, cache_key, 24);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, data, 32);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, scales, 40);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, data_bytes, 48);
KESTREL_STATIC_ASSERT_OFFSET(KestrelHostQuantMatrix, scales_bytes, 56);

typedef struct KestrelAlignProbeKestrelExpertUpload {
    char prefix;
    KestrelExpertUpload value;
} KestrelAlignProbeKestrelExpertUpload;

KESTREL_STATIC_ASSERT_SIZE(KestrelExpertUpload, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelExpertUpload, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelExpertUpload, slot, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelExpertUpload, gate_up, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelExpertUpload, down, 72);
KESTREL_STATIC_ASSERT_OFFSET(KestrelAlignProbeKestrelExpertUpload, value, 8);
KESTREL_STATIC_ASSERT_SIZE(KestrelAlignProbeKestrelExpertUpload, 144);

KESTREL_STATIC_ASSERT_SIZE(KestrelMoeRouteArgs, 416);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, hidden, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, router_weight, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, selected_idx, 144);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, selected_prob, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, num_experts, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, top_k, 404);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, hidden_size, 408);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeRouteArgs, reserved0, 412);

KESTREL_STATIC_ASSERT_SIZE(KestrelMoeForwardCachedArgs, 704);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, flags, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, hidden, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, out, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, selected_idx, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, selected_prob, 392);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, expert_slots, 520);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, shared_gate_up, 648);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, shared_down, 656);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, shared_gate_weight, 664);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, pool, 672);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, num_experts, 680);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, top_k, 684);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, moe_intermediate_size, 688);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, shared_intermediate_size, 692);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, hidden_size, 696);
KESTREL_STATIC_ASSERT_OFFSET(KestrelMoeForwardCachedArgs, reserved0, 700);

KESTREL_STATIC_ASSERT_SIZE(KestrelBackendApi, 400);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, struct_size, 0);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, abi_major, 4);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, abi_minor, 8);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, reserved0, 12);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, plugin_release, 16);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, plugin_device_count, 24);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, plugin_device_caps, 32);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, context_create, 40);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, context_destroy, 48);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, buffer_alloc, 56);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, buffer_free, 64);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, pinned_host_alloc, 72);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, pinned_host_free, 80);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, stream_create, 88);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, stream_destroy, 96);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, stream_sync, 104);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, event_create, 112);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, event_destroy, 120);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, event_record, 128);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, stream_wait_event, 136);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, event_elapsed_ns, 144);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, copy_h2d, 152);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, copy_d2h, 160);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, copy_d2d, 168);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, memset_bytes, 176);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, prepare_weight, 184);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, prepared_weight_destroy, 192);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, embedding_lookup, 200);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, rms_norm, 208);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, add, 216);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, silu_and_mul, 224);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, rope, 232);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, kv_cache_write, 240);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, paged_attention_prefill, 248);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, paged_attention_decode, 256);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, gemm, 264);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, argmax, 272);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, sample, 280);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, query_extension, 288);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, sigmoid_mul, 296);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, topk, 304);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, moe_forward, 312);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, moe_route, 320);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, expert_pool_create, 328);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, expert_pool_destroy, 336);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, expert_pool_upload, 344);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, moe_forward_cached, 352);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, stream_begin_capture, 360);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, stream_end_capture, 368);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, graph_launch, 376);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, graph_destroy, 384);
KESTREL_STATIC_ASSERT_OFFSET(KestrelBackendApi, expert_pool_upload_batch, 392);

void kestrel_abi_layout_probe_entry_points(void)
{
    KestrelStatus (*query)(uint32_t, uint32_t, KestrelPluginInfo *) =
        &kestrel_plugin_query_v1;
    KestrelStatus (*open)(uint32_t, uint32_t, const KestrelPluginInfo *,
                         KestrelPlugin **, const KestrelBackendApi **) =
        &kestrel_plugin_open_v1;
    KestrelPluginQueryV1Fn query_typedef = &kestrel_plugin_query_v1;
    KestrelPluginOpenV1Fn open_typedef = &kestrel_plugin_open_v1;

    (void)query;
    (void)open;
    (void)query_typedef;
    (void)open_typedef;
}