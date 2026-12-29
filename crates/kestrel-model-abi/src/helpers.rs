use crate::consts::*;
use crate::types::*;
use crate::vtable::KestrelModelApi;

pub const fn empty_model_plugin_info() -> KestrelModelPluginInfo {
    KestrelModelPluginInfo {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelPluginInfo>(),
        abi_major: KESTREL_MODEL_ABI_MAJOR,
        abi_minor: KESTREL_MODEL_ABI_MINOR,
        reserved0: 0,
        name: [0; 64],
        package_version: [0; 32],
        model_family: [0; 64],
        architecture: [0; 64],
        capability_mask: 0,
        reserved1: 0,
    }
}

pub const fn empty_model_bytes() -> KestrelModelBytes {
    KestrelModelBytes {
        data: core::ptr::null(),
        length: 0,
    }
}

pub const fn empty_model_buffer() -> KestrelModelBuffer {
    KestrelModelBuffer {
        data: core::ptr::null_mut(),
        capacity: 0,
        length: 0,
    }
}

pub const fn empty_model_token_span() -> KestrelModelTokenSpan {
    KestrelModelTokenSpan {
        data: core::ptr::null(),
        length: 0,
    }
}

pub const fn empty_model_token_buffer() -> KestrelModelTokenBuffer {
    KestrelModelTokenBuffer {
        data: core::ptr::null_mut(),
        capacity: 0,
        length: 0,
    }
}

pub const fn empty_model_create_args() -> KestrelModelCreateArgs {
    KestrelModelCreateArgs {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelCreateArgs>(),
        flags: 0,
        model_dir: core::ptr::null(),
        backend_plugin_path: core::ptr::null(),
        device_index: 0,
        compute_dtype: KESTREL_DTYPE_UNKNOWN,
        max_context: 0,
        max_sequences: 0,
        block_size: 0,
        kv_blocks: 0,
        reserved0: 0,
        options_json: empty_model_bytes(),
    }
}

pub const fn empty_model_protocol_create_args() -> KestrelModelProtocolCreateArgs {
    KestrelModelProtocolCreateArgs {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelProtocolCreateArgs>(),
        flags: 0,
        model_dir: core::ptr::null(),
        options_json: empty_model_bytes(),
        reserved0: 0,
    }
}

pub const fn empty_model_tokenize_args() -> KestrelModelTokenizeArgs {
    KestrelModelTokenizeArgs {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelTokenizeArgs>(),
        flags: 0,
        text: empty_model_bytes(),
        reserved0: 0,
    }
}

pub const fn empty_model_detokenize_args() -> KestrelModelDetokenizeArgs {
    KestrelModelDetokenizeArgs {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelDetokenizeArgs>(),
        flags: 0,
        tokens: empty_model_token_span(),
        reserved0: 0,
    }
}

pub const fn empty_model_media_info() -> KestrelModelMediaInfo {
    KestrelModelMediaInfo {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelMediaInfo>(),
        flags: 0,
        media_index: 0,
        kind: 0,
        width: 0,
        height: 0,
        frame_count: 0,
        reserved0: 0,
        content_hash: 0,
        reserved1: 0,
    }
}

pub const fn empty_model_media_item() -> KestrelModelMediaItem {
    KestrelModelMediaItem {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelMediaItem>(),
        flags: 0,
        media_index: 0,
        kind: 0,
        width: 0,
        height: 0,
        frame_count: 0,
        grid_t: 0,
        grid_h: 0,
        grid_w: 0,
        token_offset: 0,
        token_count: 0,
        visual_token_count: 0,
        reserved0: 0,
        content_hash: 0,
        pixels: empty_model_bytes(),
        visual_token_positions: empty_model_token_span(),
    }
}

pub const fn empty_model_chat_args() -> KestrelModelChatArgs {
    KestrelModelChatArgs {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelChatArgs>(),
        flags: 0,
        request_json: empty_model_bytes(),
        reserved0: 0,
        media: core::ptr::null(),
        media_count: 0,
        reserved1: 0,
    }
}

pub const fn empty_model_chat_output() -> KestrelModelChatOutput {
    KestrelModelChatOutput {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelChatOutput>(),
        flags: 0,
        thinking_budget_max: 0,
        thinking_close_token_id: 0,
        tokens: empty_model_token_buffer(),
        metadata_json: empty_model_buffer(),
        error_text: empty_model_buffer(),
    }
}

pub const fn empty_model_parser_args() -> KestrelModelParserArgs {
    KestrelModelParserArgs {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelParserArgs>(),
        flags: 0,
        options_json: empty_model_bytes(),
        reserved0: 0,
    }
}

pub const fn empty_model_parser_push_args() -> KestrelModelParserPushArgs {
    KestrelModelParserPushArgs {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelParserPushArgs>(),
        flags: 0,
        tokens: empty_model_token_span(),
        reserved0: 0,
    }
}

pub const fn empty_model_parser_output() -> KestrelModelParserOutput {
    KestrelModelParserOutput {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelParserOutput>(),
        flags: 0,
        events_json: empty_model_buffer(),
        error_text: empty_model_buffer(),
    }
}

pub const fn empty_model_request() -> KestrelModelRequest {
    KestrelModelRequest {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelRequest>(),
        flags: 0,
        prompt: core::ptr::null(),
        prompt_len: 0,
        max_new_tokens: 0,
        temperature: 0.0,
        top_p: 0.0,
        top_k: 0,
        reserved0: 0,
        seed: 0,
        stop_tokens: core::ptr::null(),
        stop_len: 0,
        reserved1: 0,
        min_p: 0.0,
        reserved2: 0,
        media: core::ptr::null(),
        media_count: 0,
        reserved3: 0,
    }
}

pub const fn empty_model_output() -> KestrelModelOutput {
    KestrelModelOutput {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelOutput>(),
        finish_reason: 0,
        tokens: core::ptr::null_mut(),
        tokens_capacity: 0,
        tokens_len: 0,
        reserved0: 0,
    }
}

pub const fn empty_model_batch_args() -> KestrelModelBatchArgs {
    KestrelModelBatchArgs {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelBatchArgs>(),
        num_requests: 0,
        requests: core::ptr::null(),
        outputs: core::ptr::null_mut(),
        on_token: None,
        user_data: core::ptr::null_mut(),
        reserved0: 0,
        reserved1: 0,
        session_ids: core::ptr::null(),
        thinking_budget_max: core::ptr::null(),
        thinking_close_tokens: core::ptr::null(),
    }
}

pub const fn empty_model_round_batch_args() -> KestrelModelRoundBatchArgs {
    KestrelModelRoundBatchArgs {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelRoundBatchArgs>(),
        flags: 0,
        capacity: 0,
        num_requests: 0,
        requests: core::ptr::null(),
        outputs: core::ptr::null_mut(),
        on_token: None,
        user_data: core::ptr::null_mut(),
        on_finish: None,
        session_ids: core::ptr::null(),
        thinking_budget_max: core::ptr::null(),
        thinking_close_tokens: core::ptr::null(),
        admit_requests: None,
        admit_user_data: core::ptr::null_mut(),
    }
}

pub const fn empty_model_round_admit() -> KestrelModelRoundAdmit {
    KestrelModelRoundAdmit {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelRoundAdmit>(),
        flags: 0,
        index: 0,
        max_count: 0,
        count: 0,
        reserved0: 0,
    }
}

pub const fn empty_model_stats() -> KestrelModelStats {
    KestrelModelStats {
        struct_size: kestrel_backend_abi::abi_size::<KestrelModelStats>(),
        flags: 0,
        draft_rounds: 0,
        draft_proposed: 0,
        draft_accepted: 0,
        verified_tokens: 0,
        delivered_tokens: 0,
        trimmed_tokens: 0,
        prefix_cache_available: 0,
        prefix_hits: 0,
        prefix_misses: 0,
        prefix_cached_blocks: 0,
        prefix_matched_tokens: 0,
        prefix_slot_capacity: 0,
        prefix_free_slots: 0,
        prefix_endpoint_count: 0,
        prefix_fork_count: 0,
        prefix_periodic_count: 0,
        prefix_superseded_count: 0,
        prefix_periodic_reserve: 0,
        prefix_evictions: 0,
        expert_offload_available: 0,
        expert_hits: 0,
        expert_misses: 0,
        expert_uploads: 0,
        expert_evictions: 0,
        expert_upload_bytes: 0,
        expert_cpu_fallbacks: 0,
        expert_resident_slots: 0,
        expert_max_slots: 0,
        kv_tier_available: 0,
        kv_page_reads: 0,
        kv_page_writes: 0,
        kv_cache_hits: 0,
        kv_cache_misses: 0,
        kv_evictions: 0,
        kv_staged_tokens: 0,
        kv_attention_calls: 0,
        kv_quant_mode: 0,
    }
}

impl KestrelModelApi {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            abi_major: KESTREL_MODEL_ABI_MAJOR,
            abi_minor: KESTREL_MODEL_ABI_MINOR,
            flags: 0,
            plugin_release: None,
            engine_create: None,
            engine_destroy: None,
            engine_generate: None,
            engine_stats: None,
            protocol_create: None,
            protocol_destroy: None,
            protocol_model_info: None,
            protocol_tokenize: None,
            protocol_detokenize: None,
            protocol_chat_render: None,
            protocol_output_parser_create: None,
            output_parser_destroy: None,
            output_parser_push: None,
            engine_generate_round: None,
        }
    }
}

impl Default for KestrelModelApi {
    fn default() -> Self {
        Self::new()
    }
}

pub use kestrel_backend_abi::{fixed_str_bytes, status_is_ok};
