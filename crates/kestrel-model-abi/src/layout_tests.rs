use core::mem::{align_of, offset_of, size_of};

use crate::{
    KESTREL_DTYPE_F32, KESTREL_DTYPE_UNKNOWN, KESTREL_ERR_ABORTED, KESTREL_ERR_BUFFER_TOO_SMALL,
    KESTREL_ERR_CANCELLED, KESTREL_ERR_DEVICE, KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG,
    KESTREL_ERR_NOT_FOUND, KESTREL_ERR_OUT_OF_MEMORY, KESTREL_ERR_UNSUPPORTED,
    KESTREL_MODEL_ABI_MAJOR, KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_API_SIZE,
    KESTREL_MODEL_BATCH_ARGS_SIZE, KESTREL_MODEL_CAP_CHAT, KESTREL_MODEL_CAP_DRAFTER_DFLASH2,
    KESTREL_MODEL_CAP_QSA, KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS, KESTREL_MODEL_CAP_REASONING,
    KESTREL_MODEL_CAP_TOKENIZER, KESTREL_MODEL_CAP_TOOLS, KESTREL_MODEL_CAP_VISION,
    KESTREL_MODEL_CHAT_ARGS_SIZE, KESTREL_MODEL_CREATE_ARGS_SIZE, KESTREL_MODEL_FINISH_LENGTH,
    KESTREL_MODEL_FINISH_STOP_TOKEN, KESTREL_MODEL_MEDIA_AUDIO, KESTREL_MODEL_MEDIA_IMAGE,
    KESTREL_MODEL_MEDIA_VIDEO, KESTREL_MODEL_OUTPUT_SIZE, KESTREL_MODEL_PLUGIN_INFO_SIZE,
    KESTREL_MODEL_REQUEST_SIZE, KESTREL_MODEL_ROUND_ADMIT_SIZE, KESTREL_MODEL_ROUND_ARGS_SIZE,
    KESTREL_MODEL_STATS_SIZE, KESTREL_OK, KestrelModelApi, KestrelModelBatchArgs,
    KestrelModelBuffer, KestrelModelBytes, KestrelModelChatArgs, KestrelModelChatOutput,
    KestrelModelCreateArgs, KestrelModelDetokenizeArgs, KestrelModelMediaInfo,
    KestrelModelMediaItem, KestrelModelOutput, KestrelModelOutputParser, KestrelModelParserArgs,
    KestrelModelParserOutput, KestrelModelParserPushArgs, KestrelModelPluginInfo,
    KestrelModelPluginOpenV1Fn, KestrelModelPluginQueryV1Fn, KestrelModelProtocol,
    KestrelModelProtocolCreateArgs, KestrelModelRequest, KestrelModelRoundAdmit,
    KestrelModelRoundBatchArgs, KestrelModelStats, KestrelModelTokenBuffer,
    KestrelModelTokenCallback, KestrelModelTokenSpan, KestrelModelTokenizeArgs, KestrelStatus,
    empty_model_batch_args, empty_model_buffer, empty_model_bytes, empty_model_chat_args,
    empty_model_chat_output, empty_model_create_args, empty_model_detokenize_args,
    empty_model_media_info, empty_model_media_item, empty_model_output, empty_model_parser_args,
    empty_model_parser_output, empty_model_parser_push_args, empty_model_plugin_info,
    empty_model_protocol_create_args, empty_model_request, empty_model_round_admit,
    empty_model_round_batch_args, empty_model_stats, empty_model_token_buffer,
    empty_model_token_span, empty_model_tokenize_args, fixed_str_bytes, status_is_ok,
};

#[test]
fn plugin_info_layout() {
    assert_eq!(align_of::<KestrelModelPluginInfo>(), 8);
    assert_eq!(size_of::<KestrelModelPluginInfo>(), 256);
    assert_eq!(
        size_of::<KestrelModelPluginInfo>() as u32,
        KESTREL_MODEL_PLUGIN_INFO_SIZE
    );
    assert_eq!(offset_of!(KestrelModelPluginInfo, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelPluginInfo, abi_major), 4);
    assert_eq!(offset_of!(KestrelModelPluginInfo, abi_minor), 8);
    assert_eq!(offset_of!(KestrelModelPluginInfo, reserved0), 12);
    assert_eq!(offset_of!(KestrelModelPluginInfo, name), 16);
    assert_eq!(offset_of!(KestrelModelPluginInfo, package_version), 80);
    assert_eq!(offset_of!(KestrelModelPluginInfo, model_family), 112);
    assert_eq!(offset_of!(KestrelModelPluginInfo, architecture), 176);
    assert_eq!(offset_of!(KestrelModelPluginInfo, capability_mask), 240);
    assert_eq!(offset_of!(KestrelModelPluginInfo, reserved1), 248);
}

#[test]
fn create_args_layout() {
    assert_eq!(align_of::<KestrelModelCreateArgs>(), 8);
    assert_eq!(size_of::<KestrelModelCreateArgs>(), 72);
    assert_eq!(
        size_of::<KestrelModelCreateArgs>() as u32,
        KESTREL_MODEL_CREATE_ARGS_SIZE
    );
    assert_eq!(offset_of!(KestrelModelCreateArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelCreateArgs, flags), 4);
    assert_eq!(offset_of!(KestrelModelCreateArgs, model_dir), 8);
    assert_eq!(offset_of!(KestrelModelCreateArgs, backend_plugin_path), 16);
    assert_eq!(offset_of!(KestrelModelCreateArgs, device_index), 24);
    assert_eq!(offset_of!(KestrelModelCreateArgs, compute_dtype), 28);
    assert_eq!(offset_of!(KestrelModelCreateArgs, max_context), 32);
    assert_eq!(offset_of!(KestrelModelCreateArgs, max_sequences), 36);
    assert_eq!(offset_of!(KestrelModelCreateArgs, block_size), 40);
    assert_eq!(offset_of!(KestrelModelCreateArgs, kv_blocks), 44);
    assert_eq!(offset_of!(KestrelModelCreateArgs, reserved0), 48);
    assert_eq!(offset_of!(KestrelModelCreateArgs, options_json), 56);
    assert_eq!(
        offset_of!(KestrelModelCreateArgs, options_json)
            - offset_of!(KestrelModelCreateArgs, reserved0),
        8
    );
}

#[test]
fn bytes_and_buffer_layouts() {
    assert_eq!(align_of::<KestrelModelBytes>(), 8);
    assert_eq!(size_of::<KestrelModelBytes>(), 16);
    assert_eq!(offset_of!(KestrelModelBytes, data), 0);
    assert_eq!(offset_of!(KestrelModelBytes, length), 8);

    assert_eq!(align_of::<KestrelModelBuffer>(), 8);
    assert_eq!(size_of::<KestrelModelBuffer>(), 24);
    assert_eq!(offset_of!(KestrelModelBuffer, data), 0);
    assert_eq!(offset_of!(KestrelModelBuffer, capacity), 8);
    assert_eq!(offset_of!(KestrelModelBuffer, length), 16);

    assert_eq!(align_of::<KestrelModelTokenSpan>(), 8);
    assert_eq!(size_of::<KestrelModelTokenSpan>(), 16);
    assert_eq!(offset_of!(KestrelModelTokenSpan, data), 0);
    assert_eq!(offset_of!(KestrelModelTokenSpan, length), 8);

    assert_eq!(align_of::<KestrelModelTokenBuffer>(), 8);
    assert_eq!(size_of::<KestrelModelTokenBuffer>(), 24);
    assert_eq!(offset_of!(KestrelModelTokenBuffer, data), 0);
    assert_eq!(offset_of!(KestrelModelTokenBuffer, capacity), 8);
    assert_eq!(offset_of!(KestrelModelTokenBuffer, length), 16);
}

#[test]
fn protocol_create_args_layout() {
    assert_eq!(align_of::<KestrelModelProtocolCreateArgs>(), 8);
    assert_eq!(size_of::<KestrelModelProtocolCreateArgs>(), 40);
    assert_eq!(offset_of!(KestrelModelProtocolCreateArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelProtocolCreateArgs, flags), 4);
    assert_eq!(offset_of!(KestrelModelProtocolCreateArgs, model_dir), 8);
    assert_eq!(offset_of!(KestrelModelProtocolCreateArgs, options_json), 16);
    assert_eq!(offset_of!(KestrelModelProtocolCreateArgs, reserved0), 32);
}

#[test]
fn tokenize_and_detokenize_args_layouts() {
    assert_eq!(align_of::<KestrelModelTokenizeArgs>(), 8);
    assert_eq!(size_of::<KestrelModelTokenizeArgs>(), 32);
    assert_eq!(offset_of!(KestrelModelTokenizeArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelTokenizeArgs, flags), 4);
    assert_eq!(offset_of!(KestrelModelTokenizeArgs, text), 8);
    assert_eq!(offset_of!(KestrelModelTokenizeArgs, reserved0), 24);

    assert_eq!(align_of::<KestrelModelDetokenizeArgs>(), 8);
    assert_eq!(size_of::<KestrelModelDetokenizeArgs>(), 32);
    assert_eq!(offset_of!(KestrelModelDetokenizeArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelDetokenizeArgs, flags), 4);
    assert_eq!(offset_of!(KestrelModelDetokenizeArgs, tokens), 8);
    assert_eq!(offset_of!(KestrelModelDetokenizeArgs, reserved0), 24);
}

#[test]
fn media_structs_layout() {
    assert_eq!(align_of::<KestrelModelMediaInfo>(), 8);
    assert_eq!(size_of::<KestrelModelMediaInfo>(), 48);
    assert_eq!(offset_of!(KestrelModelMediaInfo, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelMediaInfo, flags), 4);
    assert_eq!(offset_of!(KestrelModelMediaInfo, media_index), 8);
    assert_eq!(offset_of!(KestrelModelMediaInfo, kind), 12);
    assert_eq!(offset_of!(KestrelModelMediaInfo, width), 16);
    assert_eq!(offset_of!(KestrelModelMediaInfo, height), 20);
    assert_eq!(offset_of!(KestrelModelMediaInfo, frame_count), 24);
    assert_eq!(offset_of!(KestrelModelMediaInfo, reserved0), 28);
    assert_eq!(offset_of!(KestrelModelMediaInfo, content_hash), 32);
    assert_eq!(offset_of!(KestrelModelMediaInfo, reserved1), 40);

    assert_eq!(align_of::<KestrelModelMediaItem>(), 8);
    assert_eq!(size_of::<KestrelModelMediaItem>(), 96);
    assert_eq!(offset_of!(KestrelModelMediaItem, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelMediaItem, flags), 4);
    assert_eq!(offset_of!(KestrelModelMediaItem, media_index), 8);
    assert_eq!(offset_of!(KestrelModelMediaItem, kind), 12);
    assert_eq!(offset_of!(KestrelModelMediaItem, width), 16);
    assert_eq!(offset_of!(KestrelModelMediaItem, height), 20);
    assert_eq!(offset_of!(KestrelModelMediaItem, frame_count), 24);
    assert_eq!(offset_of!(KestrelModelMediaItem, grid_t), 28);
    assert_eq!(offset_of!(KestrelModelMediaItem, grid_h), 32);
    assert_eq!(offset_of!(KestrelModelMediaItem, grid_w), 36);
    assert_eq!(offset_of!(KestrelModelMediaItem, token_offset), 40);
    assert_eq!(offset_of!(KestrelModelMediaItem, token_count), 44);
    assert_eq!(offset_of!(KestrelModelMediaItem, visual_token_count), 48);
    assert_eq!(offset_of!(KestrelModelMediaItem, reserved0), 52);
    assert_eq!(offset_of!(KestrelModelMediaItem, content_hash), 56);
    assert_eq!(offset_of!(KestrelModelMediaItem, pixels), 64);
    assert_eq!(
        offset_of!(KestrelModelMediaItem, visual_token_positions),
        80
    );
}

#[test]
fn chat_args_and_output_layouts() {
    assert_eq!(align_of::<KestrelModelChatArgs>(), 8);
    assert_eq!(size_of::<KestrelModelChatArgs>(), 48);
    assert_eq!(
        size_of::<KestrelModelChatArgs>() as u32,
        KESTREL_MODEL_CHAT_ARGS_SIZE
    );
    assert_eq!(offset_of!(KestrelModelChatArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelChatArgs, flags), 4);
    assert_eq!(offset_of!(KestrelModelChatArgs, request_json), 8);
    assert_eq!(offset_of!(KestrelModelChatArgs, reserved0), 24);
    assert_eq!(offset_of!(KestrelModelChatArgs, media), 32);
    assert_eq!(offset_of!(KestrelModelChatArgs, media_count), 40);
    assert_eq!(offset_of!(KestrelModelChatArgs, reserved1), 44);

    assert_eq!(align_of::<KestrelModelChatOutput>(), 8);
    assert_eq!(size_of::<KestrelModelChatOutput>(), 88);
    assert_eq!(offset_of!(KestrelModelChatOutput, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelChatOutput, flags), 4);
    assert_eq!(offset_of!(KestrelModelChatOutput, thinking_budget_max), 8);
    assert_eq!(
        offset_of!(KestrelModelChatOutput, thinking_close_token_id),
        12
    );
    assert_eq!(offset_of!(KestrelModelChatOutput, tokens), 16);
    assert_eq!(offset_of!(KestrelModelChatOutput, metadata_json), 40);
    assert_eq!(offset_of!(KestrelModelChatOutput, error_text), 64);
}

#[test]
fn parser_args_and_output_layouts() {
    assert_eq!(align_of::<KestrelModelParserArgs>(), 8);
    assert_eq!(size_of::<KestrelModelParserArgs>(), 32);
    assert_eq!(offset_of!(KestrelModelParserArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelParserArgs, flags), 4);
    assert_eq!(offset_of!(KestrelModelParserArgs, options_json), 8);
    assert_eq!(offset_of!(KestrelModelParserArgs, reserved0), 24);

    assert_eq!(align_of::<KestrelModelParserPushArgs>(), 8);
    assert_eq!(size_of::<KestrelModelParserPushArgs>(), 32);
    assert_eq!(offset_of!(KestrelModelParserPushArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelParserPushArgs, flags), 4);
    assert_eq!(offset_of!(KestrelModelParserPushArgs, tokens), 8);
    assert_eq!(offset_of!(KestrelModelParserPushArgs, reserved0), 24);

    assert_eq!(align_of::<KestrelModelParserOutput>(), 8);
    assert_eq!(size_of::<KestrelModelParserOutput>(), 56);
    assert_eq!(offset_of!(KestrelModelParserOutput, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelParserOutput, flags), 4);
    assert_eq!(offset_of!(KestrelModelParserOutput, events_json), 8);
    assert_eq!(offset_of!(KestrelModelParserOutput, error_text), 32);
}

#[test]
fn request_layout() {
    assert_eq!(align_of::<KestrelModelRequest>(), 8);
    assert_eq!(size_of::<KestrelModelRequest>(), 88);
    assert_eq!(
        size_of::<KestrelModelRequest>() as u32,
        KESTREL_MODEL_REQUEST_SIZE
    );
    assert_eq!(offset_of!(KestrelModelRequest, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelRequest, flags), 4);
    assert_eq!(offset_of!(KestrelModelRequest, prompt), 8);
    assert_eq!(offset_of!(KestrelModelRequest, prompt_len), 16);
    assert_eq!(offset_of!(KestrelModelRequest, max_new_tokens), 20);
    assert_eq!(offset_of!(KestrelModelRequest, temperature), 24);
    assert_eq!(offset_of!(KestrelModelRequest, top_p), 28);
    assert_eq!(offset_of!(KestrelModelRequest, top_k), 32);
    assert_eq!(offset_of!(KestrelModelRequest, reserved0), 36);
    assert_eq!(offset_of!(KestrelModelRequest, seed), 40);
    assert_eq!(offset_of!(KestrelModelRequest, stop_tokens), 48);
    assert_eq!(offset_of!(KestrelModelRequest, stop_len), 56);
    assert_eq!(offset_of!(KestrelModelRequest, reserved1), 60);
    assert_eq!(offset_of!(KestrelModelRequest, min_p), 64);
    assert_eq!(offset_of!(KestrelModelRequest, reserved2), 68);
    assert_eq!(offset_of!(KestrelModelRequest, media), 72);
    assert_eq!(offset_of!(KestrelModelRequest, media_count), 80);
    assert_eq!(offset_of!(KestrelModelRequest, reserved3), 84);
}

#[test]
fn output_layout() {
    assert_eq!(align_of::<KestrelModelOutput>(), 8);
    assert_eq!(size_of::<KestrelModelOutput>(), 32);
    assert_eq!(
        size_of::<KestrelModelOutput>() as u32,
        KESTREL_MODEL_OUTPUT_SIZE
    );
    assert_eq!(offset_of!(KestrelModelOutput, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelOutput, finish_reason), 4);
    assert_eq!(offset_of!(KestrelModelOutput, tokens), 8);
    assert_eq!(offset_of!(KestrelModelOutput, tokens_capacity), 16);
    assert_eq!(offset_of!(KestrelModelOutput, tokens_len), 20);
    assert_eq!(offset_of!(KestrelModelOutput, reserved0), 24);
}

#[test]
fn batch_args_layout() {
    assert_eq!(align_of::<KestrelModelBatchArgs>(), 8);
    assert_eq!(size_of::<KestrelModelBatchArgs>(), 72);
    assert_eq!(
        size_of::<KestrelModelBatchArgs>() as u32,
        KESTREL_MODEL_BATCH_ARGS_SIZE
    );
    assert_eq!(offset_of!(KestrelModelBatchArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelBatchArgs, num_requests), 4);
    assert_eq!(offset_of!(KestrelModelBatchArgs, requests), 8);
    assert_eq!(offset_of!(KestrelModelBatchArgs, outputs), 16);
    assert_eq!(offset_of!(KestrelModelBatchArgs, on_token), 24);
    assert_eq!(offset_of!(KestrelModelBatchArgs, user_data), 32);
    assert_eq!(offset_of!(KestrelModelBatchArgs, reserved0), 40);
    assert_eq!(offset_of!(KestrelModelBatchArgs, reserved1), 44);
    assert_eq!(offset_of!(KestrelModelBatchArgs, session_ids), 48);
    assert_eq!(offset_of!(KestrelModelBatchArgs, thinking_budget_max), 56);
    assert_eq!(offset_of!(KestrelModelBatchArgs, thinking_close_tokens), 64);
}

#[test]
fn stats_layout() {
    assert_eq!(align_of::<KestrelModelStats>(), 8);
    assert_eq!(size_of::<KestrelModelStats>(), 304);
    assert_eq!(
        size_of::<KestrelModelStats>() as u32,
        KESTREL_MODEL_STATS_SIZE
    );
    assert_eq!(offset_of!(KestrelModelStats, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelStats, flags), 4);
    assert_eq!(offset_of!(KestrelModelStats, draft_rounds), 8);
    assert_eq!(offset_of!(KestrelModelStats, draft_proposed), 16);
    assert_eq!(offset_of!(KestrelModelStats, draft_accepted), 24);
    assert_eq!(offset_of!(KestrelModelStats, verified_tokens), 32);
    assert_eq!(offset_of!(KestrelModelStats, delivered_tokens), 40);
    assert_eq!(offset_of!(KestrelModelStats, trimmed_tokens), 48);
    assert_eq!(offset_of!(KestrelModelStats, prefix_cache_available), 56);
    assert_eq!(offset_of!(KestrelModelStats, prefix_hits), 64);
    assert_eq!(offset_of!(KestrelModelStats, prefix_misses), 72);
    assert_eq!(offset_of!(KestrelModelStats, prefix_cached_blocks), 80);
    assert_eq!(offset_of!(KestrelModelStats, prefix_matched_tokens), 88);
    assert_eq!(offset_of!(KestrelModelStats, prefix_slot_capacity), 96);
    assert_eq!(offset_of!(KestrelModelStats, prefix_free_slots), 104);
    assert_eq!(offset_of!(KestrelModelStats, prefix_endpoint_count), 112);
    assert_eq!(offset_of!(KestrelModelStats, prefix_fork_count), 120);
    assert_eq!(offset_of!(KestrelModelStats, prefix_periodic_count), 128);
    assert_eq!(offset_of!(KestrelModelStats, prefix_superseded_count), 136);
    assert_eq!(offset_of!(KestrelModelStats, prefix_periodic_reserve), 144);
    assert_eq!(offset_of!(KestrelModelStats, prefix_evictions), 152);
    assert_eq!(offset_of!(KestrelModelStats, expert_offload_available), 160);
    assert_eq!(offset_of!(KestrelModelStats, expert_hits), 168);
    assert_eq!(offset_of!(KestrelModelStats, expert_misses), 176);
    assert_eq!(offset_of!(KestrelModelStats, expert_uploads), 184);
    assert_eq!(offset_of!(KestrelModelStats, expert_evictions), 192);
    assert_eq!(offset_of!(KestrelModelStats, expert_upload_bytes), 200);
    assert_eq!(offset_of!(KestrelModelStats, expert_cpu_fallbacks), 208);
    assert_eq!(offset_of!(KestrelModelStats, expert_resident_slots), 216);
    assert_eq!(offset_of!(KestrelModelStats, expert_max_slots), 224);
    assert_eq!(offset_of!(KestrelModelStats, kv_tier_available), 232);
    assert_eq!(offset_of!(KestrelModelStats, kv_page_reads), 240);
    assert_eq!(offset_of!(KestrelModelStats, kv_page_writes), 248);
    assert_eq!(offset_of!(KestrelModelStats, kv_cache_hits), 256);
    assert_eq!(offset_of!(KestrelModelStats, kv_cache_misses), 264);
    assert_eq!(offset_of!(KestrelModelStats, kv_evictions), 272);
    assert_eq!(offset_of!(KestrelModelStats, kv_staged_tokens), 280);
    assert_eq!(offset_of!(KestrelModelStats, kv_attention_calls), 288);
    assert_eq!(offset_of!(KestrelModelStats, kv_quant_mode), 296);
}

#[test]
fn model_api_layout() {
    assert_eq!(align_of::<KestrelModelApi>(), 8);
    assert_eq!(size_of::<KestrelModelApi>(), 136);
    assert_eq!(size_of::<KestrelModelApi>() as u32, KESTREL_MODEL_API_SIZE);
    assert_eq!(offset_of!(KestrelModelApi, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelApi, abi_major), 4);
    assert_eq!(offset_of!(KestrelModelApi, abi_minor), 8);
    assert_eq!(offset_of!(KestrelModelApi, flags), 12);
    assert_eq!(offset_of!(KestrelModelApi, plugin_release), 16);
    assert_eq!(offset_of!(KestrelModelApi, engine_create), 24);
    assert_eq!(offset_of!(KestrelModelApi, engine_destroy), 32);
    assert_eq!(offset_of!(KestrelModelApi, engine_generate), 40);
    assert_eq!(offset_of!(KestrelModelApi, engine_stats), 48);
    assert_eq!(offset_of!(KestrelModelApi, protocol_create), 56);
    assert_eq!(offset_of!(KestrelModelApi, protocol_destroy), 64);
    assert_eq!(offset_of!(KestrelModelApi, protocol_model_info), 72);
    assert_eq!(offset_of!(KestrelModelApi, protocol_tokenize), 80);
    assert_eq!(offset_of!(KestrelModelApi, protocol_detokenize), 88);
    assert_eq!(offset_of!(KestrelModelApi, protocol_chat_render), 96);
    assert_eq!(
        offset_of!(KestrelModelApi, protocol_output_parser_create),
        104
    );
    assert_eq!(offset_of!(KestrelModelApi, output_parser_destroy), 112);
    assert_eq!(offset_of!(KestrelModelApi, output_parser_push), 120);
    assert_eq!(offset_of!(KestrelModelApi, engine_generate_round), 128);
}

#[test]
fn round_admit_layout() {
    assert_eq!(align_of::<KestrelModelRoundAdmit>(), 4);
    assert_eq!(size_of::<KestrelModelRoundAdmit>(), 24);
    assert_eq!(
        size_of::<KestrelModelRoundAdmit>() as u32,
        KESTREL_MODEL_ROUND_ADMIT_SIZE
    );
    assert_eq!(offset_of!(KestrelModelRoundAdmit, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelRoundAdmit, flags), 4);
    assert_eq!(offset_of!(KestrelModelRoundAdmit, index), 8);
    assert_eq!(offset_of!(KestrelModelRoundAdmit, max_count), 12);
    assert_eq!(offset_of!(KestrelModelRoundAdmit, count), 16);
    assert_eq!(offset_of!(KestrelModelRoundAdmit, reserved0), 20);
}

#[test]
fn round_batch_args_layout() {
    assert_eq!(align_of::<KestrelModelRoundBatchArgs>(), 8);
    assert_eq!(size_of::<KestrelModelRoundBatchArgs>(), 96);
    assert_eq!(
        size_of::<KestrelModelRoundBatchArgs>() as u32,
        KESTREL_MODEL_ROUND_ARGS_SIZE
    );
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, struct_size), 0);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, flags), 4);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, capacity), 8);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, num_requests), 12);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, requests), 16);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, outputs), 24);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, on_token), 32);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, user_data), 40);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, on_finish), 48);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, session_ids), 56);
    assert_eq!(
        offset_of!(KestrelModelRoundBatchArgs, thinking_budget_max),
        64
    );
    assert_eq!(
        offset_of!(KestrelModelRoundBatchArgs, thinking_close_tokens),
        72
    );
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, admit_requests), 80);
    assert_eq!(offset_of!(KestrelModelRoundBatchArgs, admit_user_data), 88);
}

#[test]
fn abi_constants_match_contract() {
    assert_eq!(KESTREL_MODEL_ABI_MAJOR, 1);
    assert_eq!(KESTREL_MODEL_ABI_MINOR, 1);
    assert_eq!(KESTREL_MODEL_API_SIZE, 136);
    assert_eq!(KESTREL_MODEL_PLUGIN_INFO_SIZE, 256);
    assert_eq!(KESTREL_MODEL_CREATE_ARGS_SIZE, 72);
    assert_eq!(KESTREL_MODEL_REQUEST_SIZE, 88);
    assert_eq!(KESTREL_MODEL_CHAT_ARGS_SIZE, 48);
    assert_eq!(KESTREL_MODEL_OUTPUT_SIZE, 32);
    assert_eq!(KESTREL_MODEL_BATCH_ARGS_SIZE, 72);
    assert_eq!(KESTREL_MODEL_STATS_SIZE, 304);

    assert_eq!(KESTREL_MODEL_CAP_DRAFTER_DFLASH2, 1u64 << 0);
    assert_eq!(KESTREL_MODEL_CAP_QSA, 1u64 << 1);
    assert_eq!(KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS, 1u64 << 2);
    assert_eq!(KESTREL_MODEL_CAP_TOKENIZER, 1u64 << 3);
    assert_eq!(KESTREL_MODEL_CAP_CHAT, 1u64 << 4);
    assert_eq!(KESTREL_MODEL_CAP_TOOLS, 1u64 << 5);
    assert_eq!(KESTREL_MODEL_CAP_REASONING, 1u64 << 6);
    assert_eq!(KESTREL_MODEL_CAP_VISION, 1u64 << 7);
    assert_eq!(KESTREL_MODEL_MEDIA_IMAGE, 0);
    assert_eq!(KESTREL_MODEL_MEDIA_VIDEO, 1);
    assert_eq!(KESTREL_MODEL_MEDIA_AUDIO, 2);
    assert_eq!(KESTREL_MODEL_FINISH_LENGTH, 0);
    assert_eq!(KESTREL_MODEL_FINISH_STOP_TOKEN, 1);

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
}

#[test]
fn entry_signatures_are_nullable_function_pointers() {
    assert_eq!(size_of::<KestrelModelPluginQueryV1Fn>(), size_of::<usize>());
    assert_eq!(size_of::<KestrelModelPluginOpenV1Fn>(), size_of::<usize>());
    assert_eq!(
        size_of::<Option<KestrelModelPluginQueryV1Fn>>(),
        size_of::<usize>()
    );
    assert_eq!(
        size_of::<Option<KestrelModelPluginOpenV1Fn>>(),
        size_of::<usize>()
    );
    assert_eq!(
        size_of::<Option<KestrelModelTokenCallback>>(),
        size_of::<usize>()
    );
    assert_eq!(
        size_of::<Option<unsafe extern "C" fn(*mut KestrelModelProtocol) -> KestrelStatus>>(),
        size_of::<usize>()
    );
    assert_eq!(
        size_of::<Option<unsafe extern "C" fn(*mut KestrelModelOutputParser) -> KestrelStatus>>(),
        size_of::<usize>()
    );
}

#[test]
fn constructors_initialize_struct_size_and_zeroed_payload() {
    let info = empty_model_plugin_info();
    assert_eq!(info.struct_size, size_of::<KestrelModelPluginInfo>() as u32);
    assert_eq!(info.abi_major, KESTREL_MODEL_ABI_MAJOR);
    assert_eq!(info.abi_minor, KESTREL_MODEL_ABI_MINOR);
    assert_eq!(info.reserved0, 0);
    assert!(info.name.iter().all(|&byte| byte == 0));
    assert!(info.package_version.iter().all(|&byte| byte == 0));
    assert!(info.model_family.iter().all(|&byte| byte == 0));
    assert!(info.architecture.iter().all(|&byte| byte == 0));
    assert_eq!(info.capability_mask, 0);
    assert_eq!(info.reserved1, 0);

    let bytes = empty_model_bytes();
    assert!(bytes.data.is_null());
    assert_eq!(bytes.length, 0);

    let buffer = empty_model_buffer();
    assert!(buffer.data.is_null());
    assert_eq!(buffer.capacity, 0);
    assert_eq!(buffer.length, 0);

    let span = empty_model_token_span();
    assert!(span.data.is_null());
    assert_eq!(span.length, 0);

    let token_buffer = empty_model_token_buffer();
    assert!(token_buffer.data.is_null());
    assert_eq!(token_buffer.capacity, 0);
    assert_eq!(token_buffer.length, 0);

    let create = empty_model_create_args();
    assert_eq!(
        create.struct_size,
        size_of::<KestrelModelCreateArgs>() as u32
    );
    assert_eq!(create.struct_size, KESTREL_MODEL_CREATE_ARGS_SIZE);
    assert_eq!(create.flags, 0);
    assert!(create.model_dir.is_null());
    assert!(create.backend_plugin_path.is_null());
    assert_eq!(create.device_index, 0);
    assert_eq!(create.compute_dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(create.max_context, 0);
    assert_eq!(create.max_sequences, 0);
    assert_eq!(create.block_size, 0);
    assert_eq!(create.kv_blocks, 0);
    assert_eq!(create.reserved0, 0);
    assert!(create.options_json.data.is_null());
    assert_eq!(create.options_json.length, 0);

    let protocol_create = empty_model_protocol_create_args();
    assert_eq!(protocol_create.struct_size, 40);
    assert_eq!(protocol_create.flags, 0);
    assert!(protocol_create.model_dir.is_null());
    assert!(protocol_create.options_json.data.is_null());
    assert_eq!(protocol_create.options_json.length, 0);
    assert_eq!(protocol_create.reserved0, 0);

    let tokenize = empty_model_tokenize_args();
    assert_eq!(tokenize.struct_size, 32);
    assert_eq!(tokenize.flags, 0);
    assert!(tokenize.text.data.is_null());
    assert_eq!(tokenize.text.length, 0);
    assert_eq!(tokenize.reserved0, 0);

    let detokenize = empty_model_detokenize_args();
    assert_eq!(detokenize.struct_size, 32);
    assert_eq!(detokenize.flags, 0);
    assert!(detokenize.tokens.data.is_null());
    assert_eq!(detokenize.tokens.length, 0);
    assert_eq!(detokenize.reserved0, 0);

    let media_info = empty_model_media_info();
    assert_eq!(
        media_info.struct_size,
        size_of::<KestrelModelMediaInfo>() as u32
    );
    assert_eq!(media_info.struct_size, 48);
    assert_eq!(media_info.flags, 0);
    assert_eq!(media_info.kind, 0);
    assert_eq!(media_info.frame_count, 0);
    assert_eq!(media_info.content_hash, 0);

    let media_item = empty_model_media_item();
    assert_eq!(
        media_item.struct_size,
        size_of::<KestrelModelMediaItem>() as u32
    );
    assert_eq!(media_item.struct_size, 96);
    assert_eq!(media_item.flags, 0);
    assert_eq!(media_item.grid_t, 0);
    assert_eq!(media_item.reserved0, 0);
    assert_eq!(media_item.content_hash, 0);
    assert!(media_item.pixels.data.is_null());
    assert_eq!(media_item.pixels.length, 0);
    assert!(media_item.visual_token_positions.data.is_null());
    assert_eq!(media_item.visual_token_positions.length, 0);

    let chat_args = empty_model_chat_args();
    assert_eq!(chat_args.struct_size, 48);
    assert_eq!(chat_args.struct_size, KESTREL_MODEL_CHAT_ARGS_SIZE);
    assert_eq!(chat_args.flags, 0);
    assert!(chat_args.request_json.data.is_null());
    assert_eq!(chat_args.request_json.length, 0);
    assert_eq!(chat_args.reserved0, 0);
    assert!(chat_args.media.is_null());
    assert_eq!(chat_args.media_count, 0);
    assert_eq!(chat_args.reserved1, 0);

    let chat_output = empty_model_chat_output();
    assert_eq!(chat_output.struct_size, 88);
    assert_eq!(chat_output.flags, 0);
    assert_eq!(chat_output.thinking_budget_max, 0);
    assert_eq!(chat_output.thinking_close_token_id, 0);
    assert!(chat_output.tokens.data.is_null());
    assert_eq!(chat_output.tokens.capacity, 0);
    assert_eq!(chat_output.tokens.length, 0);
    assert!(chat_output.metadata_json.data.is_null());
    assert_eq!(chat_output.metadata_json.capacity, 0);
    assert_eq!(chat_output.metadata_json.length, 0);
    assert!(chat_output.error_text.data.is_null());
    assert_eq!(chat_output.error_text.capacity, 0);
    assert_eq!(chat_output.error_text.length, 0);

    let parser_args = empty_model_parser_args();
    assert_eq!(parser_args.struct_size, 32);
    assert_eq!(parser_args.flags, 0);
    assert!(parser_args.options_json.data.is_null());
    assert_eq!(parser_args.options_json.length, 0);
    assert_eq!(parser_args.reserved0, 0);

    let parser_push = empty_model_parser_push_args();
    assert_eq!(parser_push.struct_size, 32);
    assert_eq!(parser_push.flags, 0);
    assert!(parser_push.tokens.data.is_null());
    assert_eq!(parser_push.tokens.length, 0);
    assert_eq!(parser_push.reserved0, 0);

    let parser_output = empty_model_parser_output();
    assert_eq!(parser_output.struct_size, 56);
    assert_eq!(parser_output.flags, 0);
    assert!(parser_output.events_json.data.is_null());
    assert_eq!(parser_output.events_json.capacity, 0);
    assert_eq!(parser_output.events_json.length, 0);
    assert!(parser_output.error_text.data.is_null());
    assert_eq!(parser_output.error_text.capacity, 0);
    assert_eq!(parser_output.error_text.length, 0);

    let request = empty_model_request();
    assert_eq!(request.struct_size, size_of::<KestrelModelRequest>() as u32);
    assert_eq!(request.flags, 0);
    assert!(request.prompt.is_null());
    assert_eq!(request.prompt_len, 0);
    assert_eq!(request.max_new_tokens, 0);
    assert_eq!(request.temperature.to_bits(), 0);
    assert_eq!(request.top_p.to_bits(), 0);
    assert_eq!(request.top_k, 0);
    assert_eq!(request.reserved0, 0);
    assert_eq!(request.seed, 0);
    assert!(request.stop_tokens.is_null());
    assert_eq!(request.stop_len, 0);
    assert_eq!(request.reserved1, 0);
    assert_eq!(request.min_p.to_bits(), 0);
    assert_eq!(request.reserved2, 0);
    assert!(request.media.is_null());
    assert_eq!(request.media_count, 0);
    assert_eq!(request.reserved3, 0);

    let output = empty_model_output();
    assert_eq!(output.struct_size, size_of::<KestrelModelOutput>() as u32);
    assert_eq!(output.finish_reason, 0);
    assert!(output.tokens.is_null());
    assert_eq!(output.tokens_capacity, 0);
    assert_eq!(output.tokens_len, 0);
    assert_eq!(output.reserved0, 0);

    let batch = empty_model_batch_args();
    assert_eq!(batch.struct_size, size_of::<KestrelModelBatchArgs>() as u32);
    assert_eq!(batch.struct_size, KESTREL_MODEL_BATCH_ARGS_SIZE);
    assert_eq!(batch.num_requests, 0);
    assert!(batch.requests.is_null());
    assert!(batch.outputs.is_null());
    assert!(batch.on_token.is_none());
    assert!(batch.user_data.is_null());
    assert_eq!(batch.reserved0, 0);
    assert_eq!(batch.reserved1, 0);
    assert!(batch.session_ids.is_null());
    assert!(batch.thinking_budget_max.is_null());
    assert!(batch.thinking_close_tokens.is_null());

    let round = empty_model_round_batch_args();
    assert_eq!(
        round.struct_size,
        size_of::<KestrelModelRoundBatchArgs>() as u32
    );
    assert_eq!(round.struct_size, KESTREL_MODEL_ROUND_ARGS_SIZE);
    assert_eq!(round.flags, 0);
    assert_eq!(round.capacity, 0);
    assert_eq!(round.num_requests, 0);
    assert!(round.requests.is_null());
    assert!(round.outputs.is_null());
    assert!(round.on_token.is_none());
    assert!(round.user_data.is_null());
    assert!(round.on_finish.is_none());
    assert!(round.session_ids.is_null());
    assert!(round.thinking_budget_max.is_null());
    assert!(round.thinking_close_tokens.is_null());
    assert!(round.admit_requests.is_none());
    assert!(round.admit_user_data.is_null());

    let admit = empty_model_round_admit();
    assert_eq!(
        admit.struct_size,
        size_of::<KestrelModelRoundAdmit>() as u32
    );
    assert_eq!(admit.struct_size, KESTREL_MODEL_ROUND_ADMIT_SIZE);
    assert_eq!(admit.flags, 0);
    assert_eq!(admit.index, 0);
    assert_eq!(admit.max_count, 0);
    assert_eq!(admit.count, 0);
    assert_eq!(admit.reserved0, 0);

    let stats = empty_model_stats();
    assert_eq!(stats.struct_size, size_of::<KestrelModelStats>() as u32);
    assert_eq!(stats.struct_size, KESTREL_MODEL_STATS_SIZE);
    assert_eq!(stats.flags, 0);
    assert_eq!(stats.draft_rounds, 0);
    assert_eq!(stats.draft_proposed, 0);
    assert_eq!(stats.draft_accepted, 0);
    assert_eq!(stats.verified_tokens, 0);
    assert_eq!(stats.delivered_tokens, 0);
    assert_eq!(stats.trimmed_tokens, 0);
    assert_eq!(stats.prefix_cache_available, 0);
    assert_eq!(stats.prefix_hits, 0);
    assert_eq!(stats.prefix_misses, 0);
    assert_eq!(stats.prefix_cached_blocks, 0);
    assert_eq!(stats.prefix_matched_tokens, 0);
    assert_eq!(stats.prefix_slot_capacity, 0);
    assert_eq!(stats.prefix_free_slots, 0);
    assert_eq!(stats.prefix_endpoint_count, 0);
    assert_eq!(stats.prefix_fork_count, 0);
    assert_eq!(stats.prefix_periodic_count, 0);
    assert_eq!(stats.prefix_superseded_count, 0);
    assert_eq!(stats.prefix_periodic_reserve, 0);
    assert_eq!(stats.prefix_evictions, 0);
    assert_eq!(stats.expert_offload_available, 0);
    assert_eq!(stats.expert_hits, 0);
    assert_eq!(stats.expert_misses, 0);
    assert_eq!(stats.expert_uploads, 0);
    assert_eq!(stats.expert_evictions, 0);
    assert_eq!(stats.expert_upload_bytes, 0);
    assert_eq!(stats.expert_cpu_fallbacks, 0);
    assert_eq!(stats.expert_resident_slots, 0);
    assert_eq!(stats.expert_max_slots, 0);
    assert_eq!(stats.kv_tier_available, 0);
    assert_eq!(stats.kv_page_reads, 0);
    assert_eq!(stats.kv_page_writes, 0);
    assert_eq!(stats.kv_cache_hits, 0);
    assert_eq!(stats.kv_cache_misses, 0);
    assert_eq!(stats.kv_evictions, 0);
    assert_eq!(stats.kv_staged_tokens, 0);
    assert_eq!(stats.kv_attention_calls, 0);
    assert_eq!(stats.kv_quant_mode, 0);
}

#[test]
fn model_api_new_initializes_versioned_empty_vtable() {
    let api = KestrelModelApi::new();
    assert_eq!(api.struct_size, size_of::<KestrelModelApi>() as u32);
    assert_eq!(api.struct_size, KESTREL_MODEL_API_SIZE);
    assert_eq!(api.abi_major, KESTREL_MODEL_ABI_MAJOR);
    assert_eq!(api.abi_minor, KESTREL_MODEL_ABI_MINOR);
    assert_eq!(api.flags, 0);
    assert!(api.plugin_release.is_none());
    assert!(api.engine_create.is_none());
    assert!(api.engine_destroy.is_none());
    assert!(api.engine_generate.is_none());
    assert!(api.engine_stats.is_none());
    assert!(api.protocol_create.is_none());
    assert!(api.protocol_destroy.is_none());
    assert!(api.protocol_model_info.is_none());
    assert!(api.protocol_tokenize.is_none());
    assert!(api.protocol_detokenize.is_none());
    assert!(api.protocol_chat_render.is_none());
    assert!(api.protocol_output_parser_create.is_none());
    assert!(api.output_parser_destroy.is_none());
    assert!(api.output_parser_push.is_none());
    assert!(api.engine_generate_round.is_none());
    let default_api = KestrelModelApi::default();
    assert_eq!(default_api.struct_size, api.struct_size);
    assert_eq!(default_api.abi_major, api.abi_major);
    assert_eq!(default_api.abi_minor, api.abi_minor);
}

#[test]
fn fixed_str_bytes_returns_prefix_before_first_nul() {
    assert_eq!(fixed_str_bytes(b""), b"");
    assert_eq!(fixed_str_bytes(b"abc\0def"), b"abc");
    assert_eq!(fixed_str_bytes(b"\0abc"), b"");
    assert_eq!(fixed_str_bytes(b"full-width"), b"full-width");
    assert!(status_is_ok(KESTREL_OK));
    assert!(!status_is_ok(KESTREL_ERR_INVALID_ARG));
    assert!(!status_is_ok(KESTREL_ERR_BUFFER_TOO_SMALL));
}
