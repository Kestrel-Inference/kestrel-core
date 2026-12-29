#ifndef KESTREL_MODEL_V1_H
#define KESTREL_MODEL_V1_H

#include "kestrel_backend_v1.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Kestrel model package C ABI, major version 1, minor version 0 (v1.0).
 *
 * Model packages are loadable cdylib/shared-library plugins that implement a
 * model family on top of the backend plugin ABI. This header includes
 * kestrel_backend_v1.h and reuses its KestrelStatus codes (including
 * KESTREL_ERR_BUFFER_TOO_SMALL = 9) and KestrelDType constants.
 *
 * Versioning and struct_size protocol:
 * - Every struct starts with uint32_t struct_size. The caller always sets it
 *   to the number of bytes it provides.
 * - All in-structs and out-structs require at least the current full v1.0
 *   struct size for that struct. Shorter structs are rejected with
 *   KESTREL_ERR_INVALID_ARG.
 * - Out-structs (KestrelModelPluginInfo, KestrelModelStats): the caller
 *   initializes struct_size to at least the current full size
 *   (KESTREL_MODEL_PLUGIN_INFO_SIZE, KESTREL_MODEL_STATS_SIZE). The callee
 *   writes the full current struct.
 * - In-structs (create args, protocol args, requests, outputs, batch args):
 *   the caller sets struct_size to at least the current full size; the callee
 *   requires the full current struct and reads all current fields.
 * - KestrelModelApi returned by kestrel_model_plugin_open_v1 must have
 *   api->struct_size >= KESTREL_MODEL_API_SIZE (136). All fifteen vtable
 *   entries (six engine entries plus nine protocol/parser entries) must be
 *   non-NULL for minor 1.
 * - Minor compatibility: a host accepts a package whose abi_minor <= the
 *   host's MINOR (a minor 0 package keeps working through engine_generate);
 *   a package is opened only by a host whose MINOR is at least its own.
 *
 * Common conventions:
 * - Fixed char arrays hold NUL-terminated UTF-8 strings (truncated to fit).
 * - All handles are plugin-owned opaque objects. Plugins must copy any input
 *   strings or token pointers they need beyond the call; pointers supplied in
 *   args structs are valid only for the duration of the call.
 * - No C++ exception, longjmp, or panic may cross the ABI boundary.
 * - Null required pointer arguments return KESTREL_ERR_INVALID_ARG.
 *
 * Query/open handshake (strict v1.0):
 * - The host calls kestrel_model_plugin_query_v1(1, 0, &info) and validates
 *   info.abi_major == 1 and info.abi_minor == 0; any other minor fails closed.
 * - The host then calls kestrel_model_plugin_open_v1(1, 0, &plugin, &api).
 * - A plugin instance is released by api->plugin_release(plugin) only after
 *   every KestrelModelEngine, KestrelModelProtocol and KestrelModelOutputParser
 *   created from it has been destroyed.
 *
 * Buffer protocol:
 * - KestrelModelBuffer carries byte buffers (length/capacity in bytes) and
 *   KestrelModelTokenBuffer carries token buffers (length/capacity in tokens).
 *   For output buffers the caller sets data and capacity (length = 0). The
 *   callee writes at most capacity bytes/tokens and sets length to the number
 *   written. If data is NULL or capacity is too small, the callee sets length
 *   to the required size and returns KESTREL_ERR_BUFFER_TOO_SMALL without
 *   writing past capacity. The host retries with a buffer of the reported
 *   size.
 * - KestrelModelBytes and KestrelModelTokenSpan are borrowed inputs: data is
 *   valid only for the duration of the call and may be NULL only when length
 *   is 0.
 * - KestrelModelBuffer error_text fields are best-effort UTF-8 error messages:
 *   the host supplies a reasonably sized buffer, the callee sets length to the
 *   number of bytes written (truncation is allowed).
 * - All JSON outputs are UTF-8 objects/arrays with camelCase keys. Malformed
 *   input returns a non-OK KestrelStatus.
 */

#if defined(_WIN32)
#  if defined(KESTREL_MODEL_PLUGIN_BUILD)
#    define KESTREL_MODEL_API __declspec(dllexport)
#  else
#    define KESTREL_MODEL_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define KESTREL_MODEL_API __attribute__((visibility("default")))
#else
#  define KESTREL_MODEL_API
#endif

#define KESTREL_MODEL_ABI_MAJOR 1u
#define KESTREL_MODEL_ABI_MINOR 1u
#define KESTREL_MODEL_API_SIZE 136u
#define KESTREL_MODEL_PLUGIN_INFO_SIZE 256u
#define KESTREL_MODEL_CREATE_ARGS_SIZE 72u
#define KESTREL_MODEL_REQUEST_SIZE 88u
#define KESTREL_MODEL_CHAT_ARGS_SIZE 48u
#define KESTREL_MODEL_OUTPUT_SIZE 32u
#define KESTREL_MODEL_BATCH_ARGS_SIZE 72u
#define KESTREL_MODEL_ROUND_ADMIT_SIZE 24u
#define KESTREL_MODEL_ROUND_ARGS_SIZE 96u
#define KESTREL_MODEL_STATS_SIZE 304u

/* Capability bits reported in KestrelModelPluginInfo.capability_mask. */
#define KESTREL_MODEL_CAP_DRAFTER_DFLASH2 (1ULL << 0)
#define KESTREL_MODEL_CAP_QSA (1ULL << 1)
#define KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS (1ULL << 2)
#define KESTREL_MODEL_CAP_TOKENIZER (1ULL << 3)
#define KESTREL_MODEL_CAP_CHAT (1ULL << 4)
#define KESTREL_MODEL_CAP_TOOLS (1ULL << 5)
#define KESTREL_MODEL_CAP_REASONING (1ULL << 6)
#define KESTREL_MODEL_CAP_VISION (1ULL << 7)

/* Media kinds used by KestrelModelMediaInfo / KestrelModelMediaItem. */
#define KESTREL_MODEL_MEDIA_IMAGE 0u
#define KESTREL_MODEL_MEDIA_VIDEO 1u
#define KESTREL_MODEL_MEDIA_AUDIO 2u

/* KestrelModelOutput.finish_reason values. */
#define KESTREL_MODEL_FINISH_LENGTH 0u
#define KESTREL_MODEL_FINISH_STOP_TOKEN 1u

typedef struct KestrelModelPlugin KestrelModelPlugin;
typedef struct KestrelModelEngine KestrelModelEngine;
typedef struct KestrelModelProtocol KestrelModelProtocol;
typedef struct KestrelModelOutputParser KestrelModelOutputParser;

/* Borrowed input byte buffer; length is in bytes. */
typedef struct KestrelModelBytes {
    const uint8_t *data;
    uint64_t length;
} KestrelModelBytes;

/* Caller-provided output byte buffer; capacity/length are in bytes. */
typedef struct KestrelModelBuffer {
    uint8_t *data;
    uint64_t capacity;
    uint64_t length;
} KestrelModelBuffer;

/* Borrowed input token span; length is in tokens. */
typedef struct KestrelModelTokenSpan {
    const uint32_t *data;
    uint64_t length;
} KestrelModelTokenSpan;

/* Caller-provided output token buffer; capacity/length are in tokens. */
typedef struct KestrelModelTokenBuffer {
    uint32_t *data;
    uint64_t capacity;
    uint64_t length;
} KestrelModelTokenBuffer;

/*
 * Model package description written by kestrel_model_plugin_query_v1.
 * name, package_version, model_family and architecture must be non-empty
 * NUL-terminated UTF-8. capability_mask uses KESTREL_MODEL_CAP_* bits.
 */
typedef struct KestrelModelPluginInfo {
    uint32_t struct_size;
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t reserved0;
    char name[64];
    char package_version[32];
    char model_family[64];
    char architecture[64];
    uint64_t capability_mask;
    uint64_t reserved1;
} KestrelModelPluginInfo;

/*
 * Engine creation arguments. flags must be 0. model_dir and
 * backend_plugin_path are required NUL-terminated UTF-8 paths. compute_dtype
 * is 0 for automatic selection or one of KESTREL_DTYPE_* values. kv_blocks is
 * 0 for automatic planning. The paths are valid only for the duration of the
 * engine_create call. options_json after reserved0 (offsets 56..72) is an
 * optional UTF-8 JSON object with host/plugin options; data may be NULL when
 * length is 0. The caller must provide at least
 * KESTREL_MODEL_CREATE_ARGS_SIZE (72) bytes.
 */
typedef struct KestrelModelCreateArgs {
    uint32_t struct_size;
    uint32_t flags;
    const char *model_dir;
    const char *backend_plugin_path;
    uint32_t device_index;
    uint32_t compute_dtype;
    uint32_t max_context;
    uint32_t max_sequences;
    uint32_t block_size;
    uint32_t kv_blocks;
    uint64_t reserved0;
    KestrelModelBytes options_json;
} KestrelModelCreateArgs;

/*
 * Protocol creation arguments. flags must be 0. model_dir is a required
 * NUL-terminated UTF-8 path. options_json is an optional UTF-8 JSON value
 * (data may be NULL when length is 0). Both are valid only for the duration
 * of the call. On success *protocol_out is a non-NULL protocol handle.
 */
typedef struct KestrelModelProtocolCreateArgs {
    uint32_t struct_size;
    uint32_t flags;
    const char *model_dir;
    KestrelModelBytes options_json;
    uint64_t reserved0;
} KestrelModelProtocolCreateArgs;

/*
 * Tokenization arguments. flags bit 0 requests add_special_tokens; other bits
 * must be 0. text is UTF-8 bytes. The output is a KestrelModelTokenBuffer with
 * length/capacity in tokens.
 */
typedef struct KestrelModelTokenizeArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelModelBytes text;
    uint64_t reserved0;
} KestrelModelTokenizeArgs;

/*
 * Detokenization arguments. flags bit 0 requests skip_special_tokens; other
 * bits must be 0. tokens is a token span. The output is a KestrelModelBuffer
 * of UTF-8 bytes.
 */
typedef struct KestrelModelDetokenizeArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelModelTokenSpan tokens;
    uint64_t reserved0;
} KestrelModelDetokenizeArgs;

/*
 * Media descriptor passed to protocol_chat_render. flags must be 0.
 * media_index is unique per chat request (normally 0..media_count-1), kind is
 * KESTREL_MODEL_MEDIA_IMAGE/VIDEO/AUDIO, width and height are positive pixel
 * dimensions for images/video, frame_count is >= 1 (1 for still images), and
 * content_hash is the FNV-1a 64-bit hash of the canonical media payload:
 * little-endian u64 width, little-endian u64 height, then the RGB8 pixel bytes
 * (identical to kestrel-vision's fnv1a_64_image for still images).
 */
typedef struct KestrelModelMediaInfo {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t media_index;
    uint32_t kind;
    uint32_t width;
    uint32_t height;
    uint32_t frame_count;
    uint32_t reserved0;
    uint64_t content_hash;
    uint64_t reserved1;
} KestrelModelMediaInfo;

/*
 * Chat rendering arguments. flags must be 0. request_json is a UTF-8 JSON
 * object carrying the OpenAI chat request protocol fields received by the
 * host (messages, tools, chat_template_kwargs, thinking_token_budget or its
 * aliases, thinking/enable_thinking/reasoning_effort, etc.). media and
 * media_count after reserved0 (offsets 32..48) are part of the current
 * v1.0 layout; the caller must provide at least
 * KESTREL_MODEL_CHAT_ARGS_SIZE (48) bytes. media
 * points to media_count KestrelModelMediaInfo entries borrowed for the call
 * duration and may be NULL when media_count == 0; every entry's media_index
 * must be unique. reserved1 must be 0.
 * Output tokens are returned in out->tokens (token buffer) and optional stop
 * metadata in out->metadata_json:
 *   {"stopTokenIds":[u32],"stopStrings":[string],"media":[ChatMediaPlan...]}
 * "media" is optional and omitted when there are no media plans; each plan is
 * {"mediaIndex":u32,"kind":u32,"tokenOffset":u32,"tokenCount":u32,
 *  "gridT":u32,"gridH":u32,"gridW":u32,"visualTokenPositions":[u32]}.
 * metadata_json may be left empty when there are no stops and no media plans.
 * flags bit 0 (output) is open_thinking. thinking_budget_max and
 * thinking_close_token_id carry optional thinking-budget enforcement; 0 means
 * none/ignored. On error error_text may carry a UTF-8 message and a non-OK
 * status is returned.
 */
typedef struct KestrelModelChatArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelModelBytes request_json;
    uint64_t reserved0;
    const KestrelModelMediaInfo *media;
    uint32_t media_count;
    uint32_t reserved1;
} KestrelModelChatArgs;

typedef struct KestrelModelChatOutput {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t thinking_budget_max;
    uint32_t thinking_close_token_id;
    KestrelModelTokenBuffer tokens;
    KestrelModelBuffer metadata_json;
    KestrelModelBuffer error_text;
} KestrelModelChatOutput;

/*
 * Output parser creation arguments. flags must be 0. options_json is a UTF-8
 * JSON object:
 *   {"mode":"chat"|"completion","openThinking":bool,
 *    "request":{...chat request protocol fields...}?,
 *    "stopTokenIds":[u32],"stopStrings":[string]}
 * On success *parser_out is non-NULL. On error *parser_out is NULL,
 * error_text is a best-effort UTF-8 message (when provided), and a non-OK
 * status is returned.
 */
typedef struct KestrelModelParserArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelModelBytes options_json;
    uint64_t reserved0;
} KestrelModelParserArgs;

/*
 * Output parser push arguments. flags bit 0 (input) is the final flush; other
 * bits must be 0. tokens are raw generated tokens emitted since the previous
 * push and may be empty (for example with final flush). The output flags use
 * bit 0 stopped (a user stop string was hit) and bit 1 has_tool_calls. The
 * events_json buffer must contain a UTF-8 JSON array of ordered events:
 *   {"type":"reasoning","text":string} |
 *   {"type":"content","text":string} |
 *   {"type":"toolCalls","calls":[{"index":u32,"id":string,"name":string,
 *                                 "arguments":string}]}
 * The final flush must flush all buffered text and tool calls. Callers push
 * with the final flag and then destroy the parser.
 */
typedef struct KestrelModelParserPushArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelModelTokenSpan tokens;
    uint64_t reserved0;
} KestrelModelParserPushArgs;

typedef struct KestrelModelParserOutput {
    uint32_t struct_size;
    uint32_t flags;
    KestrelModelBuffer events_json;
    KestrelModelBuffer error_text;
} KestrelModelParserOutput;

/*
 * Per-media payload passed to engine_generate. flags must be 0.
 * media_index is unique per request. kind is KESTREL_MODEL_MEDIA_IMAGE/VIDEO/
 * AUDIO; width, height and frame_count describe the decoded payload and
 * frame_count must be >= 1. grid_t/grid_h/grid_w are 0 for no grid or the
 * positive visual grid dimensions (grid_h and grid_w are both zero or both
 * positive; grid_t may be 0 for still images). token_offset/token_count are
 * the full placeholder span in prompt tokens including wrappers; token_count
 * must be positive and token_offset + token_count must not exceed prompt_len.
 * visual_token_count equals visual_token_positions.length. reserved0 must be
 * 0. content_hash is the FNV-1a 64-bit hash over little-endian u64 width,
 * little-endian u64 height, then the RGB8 pixel bytes. pixels is a borrowed
 * RGB8 tight-row buffer of exactly frame_count * width * height * 3 bytes
 * valid for the duration of the call. visual_token_positions is a borrowed
 * UINT32 array of prompt token offsets in visual output order; every offset
 * must be less than prompt_len.
 */
typedef struct KestrelModelMediaItem {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t media_index;
    uint32_t kind;
    uint32_t width;
    uint32_t height;
    uint32_t frame_count;
    uint32_t grid_t;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t token_offset;
    uint32_t token_count;
    uint32_t visual_token_count;
    uint32_t reserved0;
    uint64_t content_hash;
    KestrelModelBytes pixels;
    KestrelModelTokenSpan visual_token_positions;
} KestrelModelMediaItem;

/*
 * Per-request generation parameters. flags must be 0. prompt is a UINT32
 * array of prompt_len tokens; prompt may be NULL only when prompt_len == 0.
 * max_new_tokens must be >= 1. stop_tokens is a UINT32 array of stop_len
 * tokens; stop_tokens may be NULL only when stop_len == 0. temperature
 * (0 = greedy), top_p (1 disables), top_k (0 disables), min_p (0 disables,
 * finite in [0, 1]) and seed are sampling hints; deterministic plugins may
 * ignore them. The request struct_size must be at least
 * KESTREL_MODEL_REQUEST_SIZE (88 bytes); there is no compatibility
 * branch for shorter requests. min_p is at offset 64 and media/media_count/
 * reserved3 are at offsets 72..88 as part of the current v1.0 layout; media
 * points to media_count KestrelModelMediaItem entries borrowed
 * for the call duration and may be NULL when media_count == 0; reserved2 and
 * reserved3 must be 0. Packages must validate media spans/offsets/counts
 * against the prompt, exact pixel lengths, dimensions and content hashes, and
 * fail closed when they cannot execute media.
 */
typedef struct KestrelModelRequest {
    uint32_t struct_size;
    uint32_t flags;
    const uint32_t *prompt;
    uint32_t prompt_len;
    uint32_t max_new_tokens;
    float temperature;
    float top_p;
    uint32_t top_k;
    uint32_t reserved0;
    uint64_t seed;
    const uint32_t *stop_tokens;
    uint32_t stop_len;
    uint32_t reserved1;
    float min_p;
    uint32_t reserved2;
    const KestrelModelMediaItem *media;
    uint32_t media_count;
    uint32_t reserved3;
} KestrelModelRequest;

/*
 * Per-request output buffer. The caller allocates tokens with
 * tokens_capacity >= max_new_tokens and initializes struct_size,
 * tokens_capacity and tokens; tokens_len and finish_reason are initialized to
 * 0. The plugin writes tokens (up to tokens_capacity), sets tokens_len and
 * sets finish_reason to KESTREL_MODEL_FINISH_LENGTH or
 * KESTREL_MODEL_FINISH_STOP_TOKEN. A capacity smaller than max_new_tokens or
 * invalid pointers return KESTREL_ERR_INVALID_ARG.
 *
 * reserved0 (offset 24, v1.0 additive field): number of prompt tokens served
 * from a prefix cache for this request. Packages that do not track a prefix
 * cache leave it 0; hosts that predate the field ignore it. The layout,
 * struct size and ABI version are unchanged.
 */
typedef struct KestrelModelOutput {
    uint32_t struct_size;
    uint32_t finish_reason;
    uint32_t *tokens;
    uint32_t tokens_capacity;
    uint32_t tokens_len;
    uint32_t reserved0;
} KestrelModelOutput;

/*
 * Optional streaming callback. request_index is the zero-based index into
 * KestrelModelBatchArgs.requests. The callback must not unwind/throw across
 * the C ABI boundary and must not re-enter the engine.
 */
typedef void (*KestrelModelTokenCallback)(void *user_data,
                                         uint32_t request_index,
                                         uint32_t token);

/*
 * Batch generation arguments. num_requests == 0 is a no-op returning
 * KESTREL_OK (requests and outputs may be NULL). Otherwise requests and outputs
 * must point to arrays of num_requests entries. on_token may be NULL to
 * disable streaming; when non-NULL it is invoked once for each emitted token
 * with user_data, the request index and the emitted token.
 *
 * session_ids: optional uint64_t array of num_requests session ids. NULL
 * means 0/none for every request.
 * thinking_budget_max: optional uint32_t array of num_requests per-request
 * maximum thinking tokens. NULL disables thinking budgets for the batch; a
 * zero entry means no budget for that request.
 * thinking_close_tokens: optional uint32_t array of num_requests closing
 * token ids paired with thinking_budget_max. It must be non-NULL whenever
 * any thinking_budget_max entry is non-zero; otherwise KESTREL_ERR_INVALID_ARG
 * is returned.
 */
typedef struct KestrelModelBatchArgs {
    uint32_t struct_size;
    uint32_t num_requests;
    const KestrelModelRequest *requests;
    KestrelModelOutput *outputs;
    KestrelModelTokenCallback on_token;
    void *user_data;
    uint32_t reserved0;
    uint32_t reserved1;
    const uint64_t *session_ids;
    const uint32_t *thinking_budget_max;
    const uint32_t *thinking_close_tokens;
} KestrelModelBatchArgs;

/*
 * Called after outputs[request_index] has been written and finalized: once
 * per entry, with request_index its zero-based array index. Must not unwind
 * and must not re-enter the engine.
 */
typedef void (*KestrelModelFinishCallback)(void *user_data,
                                          uint32_t request_index,
                                          uint32_t finish_reason);

/*
 * One window of free entry indices offered by the package at a round
 * boundary. The package sets index and max_count to a contiguous run of free
 * entries in the round batch arrays; the host fills count (0 when nothing is
 * pending) entries starting at index. flags and reserved0 must be 0.
 */
typedef struct KestrelModelRoundAdmit {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t index;
    uint32_t max_count;
    uint32_t count;
    uint32_t reserved0;
} KestrelModelRoundAdmit;

/*
 * Host callback offered to the package at each round boundary. The host fills
 * count entries starting at index (requests, session_ids, thinking budget and
 * output buffers at the same indices) and returns KESTREL_OK, or a non-OK
 * status to abort the batch. Must not re-enter the engine.
 */
typedef KestrelStatus (*KestrelModelRoundAdmitCallback)(void *user_data,
                                                       KestrelModelRoundAdmit *window);

/*
 * Round-admission batch arguments (ABI minor 1). Same entry arrays as
 * KestrelModelBatchArgs, sized capacity >= num_requests: entries
 * [0, num_requests) are the initial batch, and entries
 * [num_requests, capacity) are filled by the host through admit_requests at
 * round boundaries while the batch runs. outputs must be initialized for every
 * entry in [0, capacity) (struct_size, tokens, tokens_capacity). flags must be
 * 0. on_token / on_finish may be NULL; on_finish is called exactly once per
 * entry after its output is final. admit_requests may be NULL, in which case
 * the call behaves like engine_generate over the initial requests.
 */
typedef struct KestrelModelRoundBatchArgs {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t capacity;
    uint32_t num_requests;
    const KestrelModelRequest *requests;
    KestrelModelOutput *outputs;
    KestrelModelTokenCallback on_token;
    void *user_data;
    KestrelModelFinishCallback on_finish;
    const uint64_t *session_ids;
    const uint32_t *thinking_budget_max;
    const uint32_t *thinking_close_tokens;
    KestrelModelRoundAdmitCallback admit_requests;
    void *admit_user_data;
} KestrelModelRoundBatchArgs;

/*
 * Engine telemetry snapshot. Out-struct protocol: the caller initializes
 * struct_size to at least KESTREL_MODEL_STATS_SIZE (304) and flags to 0;
 * the callee writes the full current struct.
 * Counters are cumulative since engine creation. draft_* / verified_tokens /
 * delivered_tokens / trimmed_tokens report speculative-decode telemetry.
 * prefix_cache_available is 1 when prefix-cache telemetry is active and 0
 * otherwise; the remaining prefix_* fields are zero when unavailable.
 * expert_offload_available / expert_* report tiered expert offload telemetry;
 * kv_tier_available / kv_* report tiered KV telemetry (kv_quant_mode encodes
 * the active KV quantization mode).
 */
typedef struct KestrelModelStats {
    uint32_t struct_size;
    uint32_t flags;
    uint64_t draft_rounds;
    uint64_t draft_proposed;
    uint64_t draft_accepted;
    uint64_t verified_tokens;
    uint64_t delivered_tokens;
    uint64_t trimmed_tokens;
    uint64_t prefix_cache_available;
    uint64_t prefix_hits;
    uint64_t prefix_misses;
    uint64_t prefix_cached_blocks;
    uint64_t prefix_matched_tokens;
    uint64_t prefix_slot_capacity;
    uint64_t prefix_free_slots;
    uint64_t prefix_endpoint_count;
    uint64_t prefix_fork_count;
    uint64_t prefix_periodic_count;
    uint64_t prefix_superseded_count;
    uint64_t prefix_periodic_reserve;
    uint64_t prefix_evictions;
    uint64_t expert_offload_available;
    uint64_t expert_hits;
    uint64_t expert_misses;
    uint64_t expert_uploads;
    uint64_t expert_evictions;
    uint64_t expert_upload_bytes;
    uint64_t expert_cpu_fallbacks;
    uint64_t expert_resident_slots;
    uint64_t expert_max_slots;
    uint64_t kv_tier_available;
    uint64_t kv_page_reads;
    uint64_t kv_page_writes;
    uint64_t kv_cache_hits;
    uint64_t kv_cache_misses;
    uint64_t kv_evictions;
    uint64_t kv_staged_tokens;
    uint64_t kv_attention_calls;
    uint64_t kv_quant_mode;
} KestrelModelStats;

/*
 * Versioned dispatch table. All entries return KestrelStatus and must be
 * non-NULL for a v1.1 table (struct_size >= KESTREL_MODEL_API_SIZE = 136).
 * Offsets:
 *   16 plugin_release, 24 engine_create, 32 engine_destroy,
 *   40 engine_generate, 48 engine_stats, 56 protocol_create,
 *   64 protocol_destroy, 72 protocol_model_info, 80 protocol_tokenize,
 *   88 protocol_detokenize, 96 protocol_chat_render,
 *   104 protocol_output_parser_create, 112 output_parser_destroy,
 *   120 output_parser_push, 128 engine_generate_round.
 * engine_stats writes a KestrelModelStats snapshot.
 * protocol_create creates a model protocol handle (tokenizer/chat/parser).
 * protocol_model_info writes ModelInfo JSON:
 *   {"modelFamily":string,"architecture":string,"vocabSize":u64,
 *    "contextLength":u64,"defaults":{"temperature":f32?,"topP":f32?,
 *    "topK":u32?,"minP":f32?},"stopTokenIds":[u32],"stopStrings":[string],
 *    "capabilities":[string]}
 * protocol_tokenize/detokenize implement the model-owned tokenizer.
 * protocol_chat_render renders a chat request to prompt tokens + stop hints.
 * protocol_output_parser_create creates a streaming output parser; on failure
 * it sets *parser_out to NULL and writes error_text.
 * output_parser_destroy releases a parser. output_parser_push consumes raw
 * generated tokens and returns ordered output events.
 * engine_generate_round runs a batch that admits further requests at round
 * boundaries (KestrelModelRoundBatchArgs).
 */
typedef struct KestrelModelApi {
    uint32_t struct_size;
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t flags;
    KestrelStatus (*plugin_release)(KestrelModelPlugin *plugin);
    KestrelStatus (*engine_create)(KestrelModelPlugin *plugin,
                                  const KestrelModelCreateArgs *args,
                                  KestrelModelEngine **engine_out);
    KestrelStatus (*engine_destroy)(KestrelModelEngine *engine);
    KestrelStatus (*engine_generate)(KestrelModelEngine *engine,
                                    const KestrelModelBatchArgs *args);
    KestrelStatus (*engine_stats)(KestrelModelEngine *engine,
                                 KestrelModelStats *out);
    KestrelStatus (*protocol_create)(KestrelModelPlugin *plugin,
                                    const KestrelModelProtocolCreateArgs *args,
                                    KestrelModelProtocol **protocol_out);
    KestrelStatus (*protocol_destroy)(KestrelModelProtocol *protocol);
    KestrelStatus (*protocol_model_info)(KestrelModelProtocol *protocol,
                                        KestrelModelBuffer *out);
    KestrelStatus (*protocol_tokenize)(KestrelModelProtocol *protocol,
                                      const KestrelModelTokenizeArgs *args,
                                      KestrelModelTokenBuffer *out);
    KestrelStatus (*protocol_detokenize)(KestrelModelProtocol *protocol,
                                        const KestrelModelDetokenizeArgs *args,
                                        KestrelModelBuffer *out);
    KestrelStatus (*protocol_chat_render)(KestrelModelProtocol *protocol,
                                         const KestrelModelChatArgs *args,
                                         KestrelModelChatOutput *out);
    KestrelStatus (*protocol_output_parser_create)(
        KestrelModelProtocol *protocol, const KestrelModelParserArgs *args,
        KestrelModelOutputParser **parser_out, KestrelModelBuffer *error_text);
    KestrelStatus (*output_parser_destroy)(KestrelModelOutputParser *parser);
    KestrelStatus (*output_parser_push)(KestrelModelOutputParser *parser,
                                       const KestrelModelParserPushArgs *args,
                                       KestrelModelParserOutput *out);
    KestrelStatus (*engine_generate_round)(KestrelModelEngine *engine,
                                           const KestrelModelRoundBatchArgs *args);
} KestrelModelApi;

typedef KestrelStatus (*KestrelModelPluginQueryV1Fn)(uint32_t want_major,
                                                   uint32_t want_minor,
                                                   KestrelModelPluginInfo *out);
typedef KestrelStatus (*KestrelModelPluginOpenV1Fn)(uint32_t abi_major,
                                                  uint32_t abi_minor,
                                                  KestrelModelPlugin **plugin_out,
                                                  const KestrelModelApi **api_out);

/*
 * Model package entry points.
 *
 * Query: want_major must equal 1 and want_minor must equal 0; otherwise
 * KESTREL_ERR_UNSUPPORTED. out must be non-NULL with out->struct_size >=
 * KESTREL_MODEL_PLUGIN_INFO_SIZE; otherwise KESTREL_ERR_INVALID_ARG. On
 * success writes the full info struct with abi_major = 1, abi_minor = 0,
 * fields and capability_mask populated.
 *
 * Open: requires abi_major == 1 and abi_minor == 0 (otherwise
 * KESTREL_ERR_UNSUPPORTED) and non-NULL plugin_out and api_out (otherwise
 * KESTREL_ERR_INVALID_ARG). On success returns a plugin instance and its v1.0
 * vtable following the struct_size protocol above.
 */
KESTREL_MODEL_API KestrelStatus kestrel_model_plugin_query_v1(
    uint32_t want_major, uint32_t want_minor, KestrelModelPluginInfo *out);
KESTREL_MODEL_API KestrelStatus kestrel_model_plugin_open_v1(
    uint32_t abi_major, uint32_t abi_minor, KestrelModelPlugin **plugin_out,
    const KestrelModelApi **api_out);

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_MODEL_V1_H */