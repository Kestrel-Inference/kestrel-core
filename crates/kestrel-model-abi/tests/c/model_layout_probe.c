#include "kestrel_model_v1.h"

#define KESTREL_MODEL_STATIC_ASSERT_SIZE(type, expected) \
    typedef char kestrel_model_assert_size_##type[(sizeof(type) == (expected)) ? 1 : -1]

#define KESTREL_MODEL_STATIC_ASSERT_OFFSET(type, field, expected) \
    typedef char kestrel_model_assert_offset_##type##_##field[ \
        (offsetof(type, field) == (expected)) ? 1 : -1]

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelStatus, 4);
KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelDType, 4);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelBytes, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBytes, data, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBytes, length, 8);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelBuffer, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBuffer, data, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBuffer, capacity, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBuffer, length, 16);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelTokenSpan, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelTokenSpan, data, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelTokenSpan, length, 8);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelTokenBuffer, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelTokenBuffer, data, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelTokenBuffer, capacity, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelTokenBuffer, length, 16);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelPluginInfo, 256);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, abi_major, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, abi_minor, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, reserved0, 12);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, name, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, package_version, 80);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, model_family, 112);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, architecture, 176);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, capability_mask, 240);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelPluginInfo, reserved1, 248);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelCreateArgs, 72);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, model_dir, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, backend_plugin_path, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, device_index, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, compute_dtype, 28);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, max_context, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, max_sequences, 36);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, block_size, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, kv_blocks, 44);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, reserved0, 48);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelCreateArgs, options_json, 56);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelProtocolCreateArgs, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelProtocolCreateArgs, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelProtocolCreateArgs, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelProtocolCreateArgs, model_dir, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelProtocolCreateArgs, options_json, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelProtocolCreateArgs, reserved0, 32);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelTokenizeArgs, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelTokenizeArgs, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelTokenizeArgs, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelTokenizeArgs, text, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelTokenizeArgs, reserved0, 24);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelDetokenizeArgs, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelDetokenizeArgs, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelDetokenizeArgs, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelDetokenizeArgs, tokens, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelDetokenizeArgs, reserved0, 24);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelMediaInfo, 48);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, media_index, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, kind, 12);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, width, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, height, 20);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, frame_count, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, reserved0, 28);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, content_hash, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaInfo, reserved1, 40);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelChatArgs, 48);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatArgs, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatArgs, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatArgs, request_json, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatArgs, reserved0, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatArgs, media, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatArgs, media_count, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatArgs, reserved1, 44);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelChatOutput, 88);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatOutput, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatOutput, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatOutput, thinking_budget_max, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatOutput, thinking_close_token_id, 12);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatOutput, tokens, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatOutput, metadata_json, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelChatOutput, error_text, 64);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelParserArgs, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserArgs, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserArgs, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserArgs, options_json, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserArgs, reserved0, 24);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelParserPushArgs, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserPushArgs, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserPushArgs, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserPushArgs, tokens, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserPushArgs, reserved0, 24);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelParserOutput, 56);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserOutput, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserOutput, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserOutput, events_json, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelParserOutput, error_text, 32);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelMediaItem, 96);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, media_index, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, kind, 12);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, width, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, height, 20);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, frame_count, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, grid_t, 28);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, grid_h, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, grid_w, 36);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, token_offset, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, token_count, 44);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, visual_token_count, 48);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, reserved0, 52);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, content_hash, 56);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, pixels, 64);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelMediaItem, visual_token_positions, 80);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelRequest, 88);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, prompt, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, prompt_len, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, max_new_tokens, 20);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, temperature, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, top_p, 28);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, top_k, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, reserved0, 36);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, seed, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, stop_tokens, 48);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, stop_len, 56);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, reserved1, 60);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, min_p, 64);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, reserved2, 68);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, media, 72);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, media_count, 80);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRequest, reserved3, 84);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelOutput, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelOutput, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelOutput, finish_reason, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelOutput, tokens, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelOutput, tokens_capacity, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelOutput, tokens_len, 20);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelOutput, reserved0, 24);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelBatchArgs, 72);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, num_requests, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, requests, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, outputs, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, on_token, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, user_data, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, reserved0, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, reserved1, 44);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, session_ids, 48);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, thinking_budget_max, 56);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelBatchArgs, thinking_close_tokens, 64);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelRoundAdmit, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundAdmit, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundAdmit, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundAdmit, index, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundAdmit, max_count, 12);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundAdmit, count, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundAdmit, reserved0, 20);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelRoundBatchArgs, 96);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, capacity, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, num_requests, 12);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, requests, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, outputs, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, on_token, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, user_data, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, on_finish, 48);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, session_ids, 56);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, thinking_budget_max, 64);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, thinking_close_tokens, 72);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, admit_requests, 80);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelRoundBatchArgs, admit_user_data, 88);

typedef char kestrel_model_assert_round_args_size[
    (KESTREL_MODEL_ROUND_ARGS_SIZE == 96u && KESTREL_MODEL_ROUND_ADMIT_SIZE == 24u) ? 1 : -1];

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelStats, 304);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, flags, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, draft_rounds, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, draft_proposed, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, draft_accepted, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, verified_tokens, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, delivered_tokens, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, trimmed_tokens, 48);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_cache_available, 56);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_hits, 64);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_misses, 72);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_cached_blocks, 80);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_matched_tokens, 88);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_slot_capacity, 96);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_free_slots, 104);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_endpoint_count, 112);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_fork_count, 120);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_periodic_count, 128);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_superseded_count, 136);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_periodic_reserve, 144);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, prefix_evictions, 152);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, expert_offload_available, 160);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, expert_hits, 168);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, expert_misses, 176);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, expert_uploads, 184);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, expert_evictions, 192);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, expert_upload_bytes, 200);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, expert_cpu_fallbacks, 208);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, expert_resident_slots, 216);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, expert_max_slots, 224);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, kv_tier_available, 232);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, kv_page_reads, 240);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, kv_page_writes, 248);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, kv_cache_hits, 256);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, kv_cache_misses, 264);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, kv_evictions, 272);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, kv_staged_tokens, 280);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, kv_attention_calls, 288);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelStats, kv_quant_mode, 296);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelApi, 136);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, struct_size, 0);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, abi_major, 4);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, abi_minor, 8);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, flags, 12);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, plugin_release, 16);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, engine_create, 24);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, engine_destroy, 32);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, engine_generate, 40);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, engine_stats, 48);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, protocol_create, 56);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, protocol_destroy, 64);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, protocol_model_info, 72);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, protocol_tokenize, 80);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, protocol_detokenize, 88);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, protocol_chat_render, 96);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, protocol_output_parser_create, 104);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, output_parser_destroy, 112);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, output_parser_push, 120);
KESTREL_MODEL_STATIC_ASSERT_OFFSET(KestrelModelApi, engine_generate_round, 128);

KESTREL_MODEL_STATIC_ASSERT_SIZE(KestrelModelTokenCallback, sizeof(void (*)(void *, uint32_t, uint32_t)));

typedef char kestrel_model_assert_api_size[
    (KESTREL_MODEL_API_SIZE == 136u) ? 1 : -1];
typedef char kestrel_model_assert_minor[(KESTREL_MODEL_ABI_MINOR == 1u) ? 1 : -1];
typedef char kestrel_model_assert_plugin_info_size[
    (KESTREL_MODEL_PLUGIN_INFO_SIZE == 256u) ? 1 : -1];
typedef char kestrel_model_assert_create_args_size[
    (KESTREL_MODEL_CREATE_ARGS_SIZE == 72u) ? 1 : -1];
typedef char kestrel_model_assert_request_size[
    (KESTREL_MODEL_REQUEST_SIZE == 88u &&
     KESTREL_MODEL_CHAT_ARGS_SIZE == 48u) ? 1 : -1];
typedef char kestrel_model_assert_output_size[
    (KESTREL_MODEL_OUTPUT_SIZE == 32u) ? 1 : -1];
typedef char kestrel_model_assert_batch_args_size[
    (KESTREL_MODEL_BATCH_ARGS_SIZE == 72u) ? 1 : -1];
typedef char kestrel_model_assert_stats_size[
    (KESTREL_MODEL_STATS_SIZE == 304u) ? 1 : -1];
typedef char kestrel_model_assert_capabilities[
    (KESTREL_MODEL_CAP_DRAFTER_DFLASH2 == (1ULL << 0) &&
     KESTREL_MODEL_CAP_QSA == (1ULL << 1) &&
     KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS == (1ULL << 2) &&
     KESTREL_MODEL_CAP_TOKENIZER == (1ULL << 3) &&
     KESTREL_MODEL_CAP_CHAT == (1ULL << 4) &&
     KESTREL_MODEL_CAP_TOOLS == (1ULL << 5) &&
     KESTREL_MODEL_CAP_REASONING == (1ULL << 6) &&
     KESTREL_MODEL_CAP_VISION == (1ULL << 7) &&
     KESTREL_MODEL_MEDIA_IMAGE == 0u &&
     KESTREL_MODEL_MEDIA_VIDEO == 1u &&
     KESTREL_MODEL_MEDIA_AUDIO == 2u) ? 1 : -1];
typedef char kestrel_model_assert_buffer_too_small[
    (KESTREL_ERR_BUFFER_TOO_SMALL == 9u) ? 1 : -1];
typedef char kestrel_model_assert_major[
    (KESTREL_MODEL_ABI_MAJOR == 1u) ? 1 : -1];


void kestrel_model_layout_probe_entry_points(void)
{
    KestrelStatus (*query)(uint32_t, uint32_t, KestrelModelPluginInfo *) =
        &kestrel_model_plugin_query_v1;
    KestrelStatus (*open)(uint32_t, uint32_t, KestrelModelPlugin **,
                         const KestrelModelApi **) =
        &kestrel_model_plugin_open_v1;
    KestrelModelPluginQueryV1Fn query_typedef = &kestrel_model_plugin_query_v1;
    KestrelModelPluginOpenV1Fn open_typedef = &kestrel_model_plugin_open_v1;
    KestrelModelProtocol *protocol = NULL;
    KestrelModelOutputParser *parser = NULL;
    KestrelModelApi *api = NULL;
    KestrelModelChatOutput *chat_output = NULL;
    KestrelModelParserOutput *parser_output = NULL;

    (void)query;
    (void)open;
    (void)query_typedef;
    (void)open_typedef;
    (void)protocol;
    (void)parser;
    (void)api;
    (void)chat_output;
    (void)parser_output;
}