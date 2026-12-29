use core::ffi::{c_char, c_void};

use crate::consts::KestrelStatus;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelPlugin {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelEngine {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelProtocol {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelOutputParser {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelPluginInfo {
    pub struct_size: u32,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub reserved0: u32,
    pub name: [u8; 64],
    pub package_version: [u8; 32],
    pub model_family: [u8; 64],
    pub architecture: [u8; 64],
    pub capability_mask: u64,
    pub reserved1: u64,
}

/// Borrowed byte buffer: `length` is in bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelBytes {
    pub data: *const u8,
    pub length: u64,
}

/// Caller-provided output byte buffer: `capacity` and `length` are in bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelBuffer {
    pub data: *mut u8,
    pub capacity: u64,
    pub length: u64,
}

/// Borrowed token span: `length` is in tokens.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelTokenSpan {
    pub data: *const u32,
    pub length: u64,
}

/// Caller-provided output token buffer: `capacity` and `length` are in tokens.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelTokenBuffer {
    pub data: *mut u32,
    pub capacity: u64,
    pub length: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelCreateArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub model_dir: *const c_char,
    pub backend_plugin_path: *const c_char,
    pub device_index: u32,
    pub compute_dtype: u32,
    pub max_context: u32,
    pub max_sequences: u32,
    pub block_size: u32,
    pub kv_blocks: u32,
    pub reserved0: u64,
    pub options_json: KestrelModelBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelProtocolCreateArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub model_dir: *const c_char,
    pub options_json: KestrelModelBytes,
    pub reserved0: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelTokenizeArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub text: KestrelModelBytes,
    pub reserved0: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelDetokenizeArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub tokens: KestrelModelTokenSpan,
    pub reserved0: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelMediaInfo {
    pub struct_size: u32,
    pub flags: u32,
    pub media_index: u32,
    pub kind: u32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub reserved0: u32,
    pub content_hash: u64,
    pub reserved1: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelChatArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub request_json: KestrelModelBytes,
    pub reserved0: u64,
    pub media: *const KestrelModelMediaInfo,
    pub media_count: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelChatOutput {
    pub struct_size: u32,
    pub flags: u32,
    pub thinking_budget_max: u32,
    pub thinking_close_token_id: u32,
    pub tokens: KestrelModelTokenBuffer,
    pub metadata_json: KestrelModelBuffer,
    pub error_text: KestrelModelBuffer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelParserArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub options_json: KestrelModelBytes,
    pub reserved0: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelParserPushArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub tokens: KestrelModelTokenSpan,
    pub reserved0: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelParserOutput {
    pub struct_size: u32,
    pub flags: u32,
    pub events_json: KestrelModelBuffer,
    pub error_text: KestrelModelBuffer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelMediaItem {
    pub struct_size: u32,
    pub flags: u32,
    pub media_index: u32,
    pub kind: u32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub grid_t: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub token_offset: u32,
    pub token_count: u32,
    pub visual_token_count: u32,
    pub reserved0: u32,
    pub content_hash: u64,
    pub pixels: KestrelModelBytes,
    pub visual_token_positions: KestrelModelTokenSpan,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelRequest {
    pub struct_size: u32,
    pub flags: u32,
    pub prompt: *const u32,
    pub prompt_len: u32,
    pub max_new_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub reserved0: u32,
    pub seed: u64,
    pub stop_tokens: *const u32,
    pub stop_len: u32,
    pub reserved1: u32,
    pub min_p: f32,
    pub reserved2: u32,
    pub media: *const KestrelModelMediaItem,
    pub media_count: u32,
    pub reserved3: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelOutput {
    pub struct_size: u32,
    pub finish_reason: u32,
    pub tokens: *mut u32,
    pub tokens_capacity: u32,
    pub tokens_len: u32,
    /// v1.0 additive field (offset 24, still named `reserved0` in the C
    /// header): prompt tokens served from a prefix cache for this request.
    /// Packages without prefix caching leave it 0; hosts that predate the
    /// field ignore it. The layout and ABI version do not change.
    pub reserved0: u32,
}

pub type KestrelModelTokenCallback =
    unsafe extern "C" fn(user_data: *mut c_void, request_index: u32, token: u32);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelBatchArgs {
    pub struct_size: u32,
    pub num_requests: u32,
    pub requests: *const KestrelModelRequest,
    pub outputs: *mut KestrelModelOutput,
    pub on_token: Option<KestrelModelTokenCallback>,
    pub user_data: *mut c_void,
    pub reserved0: u32,
    pub reserved1: u32,
    pub session_ids: *const u64,
    pub thinking_budget_max: *const u32,
    pub thinking_close_tokens: *const u32,
}

/// Called after `outputs[request_index]` has been written and finalized:
/// exactly once per entry, with `request_index` its array index.
pub type KestrelModelFinishCallback =
    unsafe extern "C" fn(user_data: *mut c_void, request_index: u32, finish_reason: u32);

/// One window of free entry indices offered by a round-admission package at a
/// round boundary. The package owns the entry layout: it sets `index` and
/// `max_count` to a contiguous run of free entries in the batch arrays; the
/// host fills `count` entries starting at `index`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KestrelModelRoundAdmit {
    pub struct_size: u32,
    pub flags: u32,
    pub index: u32,
    pub max_count: u32,
    pub count: u32,
    pub reserved0: u32,
}

/// Host callback offered to a round-admission package at each round boundary.
/// The host fills `count` (0 when nothing is pending) entries starting at
/// `index` and returns `KESTREL_OK`, or a non-OK status to abort the batch.
pub type KestrelModelRoundAdmitCallback = unsafe extern "C" fn(
    user_data: *mut c_void,
    window: *mut KestrelModelRoundAdmit,
) -> KestrelStatus;

/// Round-admission batch arguments (ABI minor 1). Same entry arrays as
/// [`KestrelModelBatchArgs`] but sized `capacity >= num_requests`, with the
/// trailing entries filled by the host through `admit_requests` at round
/// boundaries while the batch runs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelRoundBatchArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub capacity: u32,
    pub num_requests: u32,
    pub requests: *const KestrelModelRequest,
    pub outputs: *mut KestrelModelOutput,
    pub on_token: Option<KestrelModelTokenCallback>,
    pub user_data: *mut c_void,
    pub on_finish: Option<KestrelModelFinishCallback>,
    pub session_ids: *const u64,
    pub thinking_budget_max: *const u32,
    pub thinking_close_tokens: *const u32,
    pub admit_requests: Option<KestrelModelRoundAdmitCallback>,
    pub admit_user_data: *mut c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KestrelModelStats {
    pub struct_size: u32,
    pub flags: u32,
    pub draft_rounds: u64,
    pub draft_proposed: u64,
    pub draft_accepted: u64,
    pub verified_tokens: u64,
    pub delivered_tokens: u64,
    pub trimmed_tokens: u64,
    pub prefix_cache_available: u64,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub prefix_cached_blocks: u64,
    pub prefix_matched_tokens: u64,
    pub prefix_slot_capacity: u64,
    pub prefix_free_slots: u64,
    pub prefix_endpoint_count: u64,
    pub prefix_fork_count: u64,
    pub prefix_periodic_count: u64,
    pub prefix_superseded_count: u64,
    pub prefix_periodic_reserve: u64,
    pub prefix_evictions: u64,
    pub expert_offload_available: u64,
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub expert_uploads: u64,
    pub expert_evictions: u64,
    pub expert_upload_bytes: u64,
    pub expert_cpu_fallbacks: u64,
    pub expert_resident_slots: u64,
    pub expert_max_slots: u64,
    pub kv_tier_available: u64,
    pub kv_page_reads: u64,
    pub kv_page_writes: u64,
    pub kv_cache_hits: u64,
    pub kv_cache_misses: u64,
    pub kv_evictions: u64,
    pub kv_staged_tokens: u64,
    pub kv_attention_calls: u64,
    pub kv_quant_mode: u64,
}
