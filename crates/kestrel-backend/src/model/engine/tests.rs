// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicUsize, Ordering};

use kestrel_model_abi::{
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_MODEL_BATCH_ARGS_SIZE,
    KESTREL_MODEL_CREATE_ARGS_SIZE, KESTREL_MODEL_FINISH_LENGTH, KESTREL_MODEL_FINISH_STOP_TOKEN,
    KESTREL_MODEL_REQUEST_SIZE, KESTREL_MODEL_STATS_SIZE, KESTREL_OK, KestrelModelApi,
    KestrelModelBatchArgs, KestrelModelEngine, KestrelModelPlugin, KestrelModelStats,
    KestrelStatus, empty_model_stats,
};

use super::{
    ModelEngine, ModelFinishReason, ModelGenerateRequest, ModelStats, ModelThinkingBudget,
    decode_finish_reason,
};
use crate::error::BackendError;
use crate::model::package::ModelPackageInner;

static GENERATE_CALLS: AtomicUsize = AtomicUsize::new(0);
static GENERATE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static CREATE_CAPTURE: std::sync::Mutex<Option<(u32, Vec<u8>)>> = std::sync::Mutex::new(None);
static MIN_P_CAPTURE: std::sync::Mutex<Option<u32>> = std::sync::Mutex::new(None);

unsafe extern "C" fn fake_engine_generate(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    GENERATE_CALLS.fetch_add(1, Ordering::SeqCst);
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes a fully initialized batch args struct for the call duration.
    let args = unsafe { &*args };
    if args.num_requests == 0 {
        return KESTREL_OK;
    }
    if args.requests.is_null() || args.outputs.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: arrays contain num_requests entries for the call duration.
    let requests = unsafe { std::slice::from_raw_parts(args.requests, args.num_requests as usize) };
    // SAFETY: outputs are caller-allocated writable entries for the call duration.
    let outputs =
        unsafe { std::slice::from_raw_parts_mut(args.outputs, args.num_requests as usize) };
    for (index, (request, output)) in requests.iter().zip(outputs.iter_mut()).enumerate() {
        let prompt = if request.prompt_len == 0 {
            &[][..]
        } else {
            // SAFETY: host guarantees prompt points to prompt_len tokens when nonempty.
            unsafe { std::slice::from_raw_parts(request.prompt, request.prompt_len as usize) }
        };
        let stops = if request.stop_len == 0 {
            &[][..]
        } else {
            // SAFETY: host guarantees stop_tokens points to stop_len tokens when nonempty.
            unsafe { std::slice::from_raw_parts(request.stop_tokens, request.stop_len as usize) }
        };
        let mut emitted = 0u32;
        let mut finish_reason = KESTREL_MODEL_FINISH_LENGTH;
        for i in 0..request.max_new_tokens {
            let base = if prompt.is_empty() {
                1u32
            } else {
                prompt[(i as usize) % prompt.len()]
            };
            let token = base.wrapping_add(i);
            if stops.contains(&token) {
                finish_reason = KESTREL_MODEL_FINISH_STOP_TOKEN;
                break;
            }
            // SAFETY: host guarantees tokens_capacity >= max_new_tokens.
            unsafe { *output.tokens.add(emitted as usize) = token };
            emitted += 1;
            if let Some(callback) = args.on_token {
                // SAFETY: host supplies a valid callback and user_data for the call.
                unsafe { callback(args.user_data, index as u32, token) };
            }
        }
        output.tokens_len = emitted;
        output.finish_reason = finish_reason;
    }
    KESTREL_OK
}

unsafe extern "C" fn capture_min_p_generate(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes a fully initialized batch args struct for the call duration.
    let args = unsafe { &*args };
    if args.requests.is_null() || args.outputs.is_null() || args.num_requests != 1 {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: arrays contain num_requests entries for the call duration.
    let request = unsafe { &*args.requests };
    if request.struct_size != KESTREL_MODEL_REQUEST_SIZE {
        return KESTREL_ERR_INVALID_ARG;
    }
    let output = unsafe { &mut *args.outputs };
    *MIN_P_CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(request.min_p.to_bits());
    if output.tokens_capacity < 1 || output.tokens.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host guarantees tokens_capacity >= 1.
    unsafe { *output.tokens = 7 };
    output.tokens_len = 1;
    output.finish_reason = KESTREL_MODEL_FINISH_LENGTH;
    KESTREL_OK
}

pub(super) fn make_engine(api: KestrelModelApi) -> ModelEngine {
    let inner = ModelPackageInner::for_test_with_api(api);
    ModelEngine::new(inner, std::ptr::null_mut())
}

pub(super) fn fake_api() -> KestrelModelApi {
    let mut api = KestrelModelApi::new();
    api.engine_generate = Some(fake_engine_generate);
    api
}

pub(super) fn request(
    prompt: Vec<u32>,
    max_new_tokens: usize,
    stop_tokens: Vec<u32>,
) -> ModelGenerateRequest {
    ModelGenerateRequest {
        prompt,
        max_new_tokens,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: 0,
        stop_tokens,
        session_id: 0,
        thinking_budget: None,
        media: Vec::new(),
    }
}

#[test]
fn empty_requests_return_empty_without_calling_ffi() {
    let _guard = GENERATE_TEST_LOCK.lock().expect("test lock");
    let mut engine = make_engine(fake_api());
    GENERATE_CALLS.store(0, Ordering::SeqCst);
    let outputs = engine.generate(&[]).expect("empty requests");
    assert!(outputs.is_empty());
    assert_eq!(GENERATE_CALLS.load(Ordering::SeqCst), 0);
}

#[test]
fn generate_matches_fake_formula_and_finish_reasons() {
    let _guard = GENERATE_TEST_LOCK.lock().expect("test lock");
    let mut engine = make_engine(fake_api());
    let outputs = engine
        .generate(&[
            request(vec![10, 20, 30], 5, Vec::new()),
            request(Vec::new(), 3, Vec::new()),
            request(vec![7], 5, vec![9]),
            request(vec![7], 5, vec![7]),
        ])
        .expect("generate");
    assert_eq!(outputs.len(), 4);
    assert_eq!(outputs[0].tokens, vec![10, 21, 32, 13, 24]);
    assert_eq!(outputs[0].finish_reason, ModelFinishReason::Length);
    assert_eq!(outputs[1].tokens, vec![1, 2, 3]);
    assert_eq!(outputs[1].finish_reason, ModelFinishReason::Length);
    assert_eq!(outputs[2].tokens, vec![7, 8]);
    assert_eq!(outputs[2].finish_reason, ModelFinishReason::StopToken);
    assert!(outputs[3].tokens.is_empty());
    assert_eq!(outputs[3].finish_reason, ModelFinishReason::StopToken);
}

#[test]
fn generate_rejects_invalid_request_and_config_shapes() {
    let mut engine = make_engine(fake_api());
    let error = engine
        .generate(&[request(vec![1], 0, Vec::new())])
        .expect_err("max_new_tokens zero");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));

    let error = engine
        .generate(&[request(vec![1], usize::MAX, Vec::new())])
        .expect_err("max_new_tokens overflow");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
}

#[test]
fn generate_requires_engine_generate_pointer() {
    let mut engine = make_engine(KestrelModelApi::new());
    let error = engine
        .generate(&[request(vec![1], 1, Vec::new())])
        .expect_err("missing engine_generate");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("engine_generate"));
}

#[test]
fn generate_forwards_min_p_and_rejects_invalid_values() {
    for invalid in [-0.1f32, 1.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut engine = make_engine(fake_api());
        let mut bad = request(vec![1], 1, Vec::new());
        bad.min_p = invalid;
        let error = engine
            .generate(&[bad])
            .expect_err("invalid min_p must be rejected");
        assert!(
            matches!(error, BackendError::InvalidArgument { .. }),
            "min_p {invalid}: {error:?}"
        );
    }

    let mut api = KestrelModelApi::new();
    api.engine_generate = Some(capture_min_p_generate);
    let mut engine = make_engine(api);
    let mut sampled = request(vec![1], 1, Vec::new());
    sampled.min_p = 0.25;
    *MIN_P_CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    let outputs = engine.generate(&[sampled]).expect("generate with min_p");
    assert_eq!(outputs[0].tokens, vec![7]);
    assert_eq!(
        *MIN_P_CAPTURE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        Some(0.25f32.to_bits())
    );
}

#[test]
fn streaming_reports_tokens_with_request_index() {
    let _guard = GENERATE_TEST_LOCK.lock().expect("test lock");
    let mut engine = make_engine(fake_api());
    let mut seen = Vec::new();
    let outputs = engine
        .generate_streaming(
            &[
                request(vec![5], 2, Vec::new()),
                request(vec![100], 2, Vec::new()),
            ],
            |request_index, token| seen.push((request_index, token)),
        )
        .expect("streaming");
    assert_eq!(seen, vec![(0, 5), (0, 6), (1, 100), (1, 101)]);
    assert_eq!(outputs[0].tokens, vec![5, 6]);
    assert_eq!(outputs[1].tokens, vec![100, 101]);
}

#[test]
fn streaming_callback_panic_is_caught_and_reported() {
    let _guard = GENERATE_TEST_LOCK.lock().expect("test lock");
    let mut engine = make_engine(fake_api());
    let error = engine
        .generate_streaming(&[request(vec![5], 3, Vec::new())], |_, _| {
            panic!("callback boom");
        })
        .expect_err("panic must not cross the ABI");
    match error {
        BackendError::Abi { message } => assert!(message.contains("panicked")),
        other => panic!("expected Abi error, got {other:?}"),
    }
    let outputs = engine
        .generate(&[request(vec![5], 2, Vec::new())])
        .expect("engine remains usable after caught callback panic");
    assert_eq!(outputs[0].tokens, vec![5, 6]);
}

#[test]
fn finish_reason_decoding_validates_values() {
    assert_eq!(
        decode_finish_reason(KESTREL_MODEL_FINISH_LENGTH).expect("length"),
        ModelFinishReason::Length
    );
    assert_eq!(
        decode_finish_reason(KESTREL_MODEL_FINISH_STOP_TOKEN).expect("stop"),
        ModelFinishReason::StopToken
    );
    assert!(matches!(
        decode_finish_reason(99),
        Err(BackendError::Abi { .. })
    ));
}

unsafe extern "C" fn bad_tokens_len_generate(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes valid arrays for the call.
    let args = unsafe { &*args };
    if args.num_requests == 0 || args.outputs.is_null() {
        return KESTREL_OK;
    }
    // SAFETY: outputs contains num_requests writable entries.
    let outputs =
        unsafe { std::slice::from_raw_parts_mut(args.outputs, args.num_requests as usize) };
    outputs[0].tokens_len = outputs[0].tokens_capacity.saturating_add(1);
    outputs[0].finish_reason = KESTREL_MODEL_FINISH_LENGTH;
    KESTREL_OK
}

unsafe extern "C" fn bad_finish_reason_generate(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes valid arrays for the call.
    let args = unsafe { &*args };
    if args.num_requests == 0 || args.outputs.is_null() {
        return KESTREL_OK;
    }
    // SAFETY: outputs contains num_requests writable entries.
    let outputs =
        unsafe { std::slice::from_raw_parts_mut(args.outputs, args.num_requests as usize) };
    outputs[0].finish_reason = 42;
    KESTREL_OK
}

#[test]
fn output_validation_rejects_bad_tokens_len_and_finish_reason() {
    let mut api = KestrelModelApi::new();
    api.engine_generate = Some(bad_tokens_len_generate);
    let mut engine = make_engine(api);
    let error = engine
        .generate(&[request(vec![1], 2, Vec::new())])
        .expect_err("tokens_len over capacity");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("tokens_len"));

    let mut api = KestrelModelApi::new();
    api.engine_generate = Some(bad_finish_reason_generate);
    let mut engine = make_engine(api);
    let error = engine
        .generate(&[request(vec![1], 2, Vec::new())])
        .expect_err("invalid finish reason");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("finish_reason"));
}

#[test]
fn create_engine_requires_ffi_and_validates_path_conversion() {
    let mut api = KestrelModelApi::new();
    api.engine_create = Some(fake_engine_create);
    let inner = ModelPackageInner::for_test_with_api(api);
    let package = crate::model::package::ModelPackage::for_test(inner);
    let config = super::ModelCreateConfig {
        model_dir: std::path::PathBuf::from("models"),
        backend_plugin_path: std::path::PathBuf::from("backend.so"),
        device_index: 0,
        compute_dtype: None,
        max_context: 16,
        max_sequences: 1,
        block_size: 4,
        kv_blocks: None,
        options: serde_json::Map::new(),
    };
    let mut cfg = config;
    cfg.model_dir = std::path::PathBuf::from("bad\0path");
    let error = package
        .create_engine(&cfg)
        .expect_err("interior NUL path rejected");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));

    let mut overflow = super::ModelCreateConfig {
        model_dir: std::path::PathBuf::from("models"),
        backend_plugin_path: std::path::PathBuf::from("backend.so"),
        device_index: 0,
        compute_dtype: Some(1),
        max_context: usize::MAX,
        max_sequences: 1,
        block_size: 4,
        kv_blocks: None,
        options: serde_json::Map::new(),
    };
    let error = package
        .create_engine(&overflow)
        .expect_err("overflow max_context rejected");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
    overflow.max_context = 16;
    overflow.kv_blocks = Some(usize::MAX);
    let error = package
        .create_engine(&overflow)
        .expect_err("overflow kv_blocks rejected");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));

    let inner = ModelPackageInner::for_test_with_api(fake_api());
    let package = crate::model::package::ModelPackage::for_test(inner);
    let error = package
        .create_engine(&cfg)
        .expect_err("engine_create pointer missing");
    assert!(matches!(error, BackendError::Abi { .. }));
}

unsafe extern "C" fn fake_engine_create(
    _plugin: *mut KestrelModelPlugin,
    args: *const kestrel_model_abi::KestrelModelCreateArgs,
    out: *mut *mut KestrelModelEngine,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is a valid out pointer supplied by the host call.
    unsafe { *out = std::ptr::NonNull::<KestrelModelEngine>::dangling().as_ptr() };
    if !args.is_null() {
        // SAFETY: host passes a valid create args struct for the call duration.
        let args = unsafe { &*args };
        if args.struct_size != KESTREL_MODEL_CREATE_ARGS_SIZE {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    KESTREL_OK
}

unsafe extern "C" fn capturing_engine_create(
    _plugin: *mut KestrelModelPlugin,
    args: *const kestrel_model_abi::KestrelModelCreateArgs,
    out: *mut *mut KestrelModelEngine,
) -> KestrelStatus {
    if args.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes a valid create args struct for the call duration.
    let args = unsafe { &*args };
    if args.options_json.length > 0 && args.options_json.data.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let length = usize::try_from(args.options_json.length).unwrap_or(usize::MAX);
    let options = if length == 0 {
        Vec::new()
    } else {
        // SAFETY: options_json data points to length bytes for the call.
        unsafe { std::slice::from_raw_parts(args.options_json.data, length) }.to_vec()
    };
    *CREATE_CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((args.struct_size, options));
    // SAFETY: out is a valid out pointer supplied by the host call.
    unsafe { *out = std::ptr::NonNull::<KestrelModelEngine>::dangling().as_ptr() };
    KESTREL_OK
}

#[test]
fn create_engine_sends_current_size_and_serialized_options() {
    let mut api = KestrelModelApi::new();
    api.engine_create = Some(capturing_engine_create);
    let package =
        crate::model::package::ModelPackage::for_test(ModelPackageInner::for_test_with_api(api));
    let mut options = serde_json::Map::new();
    options.insert("quant".to_owned(), serde_json::json!("w4"));
    options.insert("max_slots".to_owned(), serde_json::json!(4));
    let config = super::ModelCreateConfig {
        model_dir: std::path::PathBuf::from("models"),
        backend_plugin_path: std::path::PathBuf::from("backend.so"),
        device_index: 1,
        compute_dtype: Some(6),
        max_context: 32,
        max_sequences: 2,
        block_size: 8,
        kv_blocks: Some(4),
        options,
    };
    *CREATE_CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    let engine = package.create_engine(&config).expect("create engine");
    let captured = CREATE_CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
        .expect("captured create args");
    assert_eq!(captured.0, KESTREL_MODEL_CREATE_ARGS_SIZE);
    let parsed: serde_json::Value =
        serde_json::from_slice(&captured.1).expect("options_json is valid JSON");
    assert_eq!(parsed, serde_json::json!({"quant": "w4", "max_slots": 4}));
    drop(engine);
}

unsafe extern "C" fn verify_session_arrays_generate(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes a fully initialized batch args struct for the call duration.
    let args = unsafe { &*args };
    if args.struct_size != KESTREL_MODEL_BATCH_ARGS_SIZE || args.num_requests != 2 {
        return KESTREL_ERR_INVALID_ARG;
    }
    if args.session_ids.is_null()
        || args.thinking_budget_max.is_null()
        || args.thinking_close_tokens.is_null()
    {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: each trailing array contains num_requests entries for the call duration.
    let ids = unsafe { std::slice::from_raw_parts(args.session_ids, 2) };
    // SAFETY: same as above.
    let max = unsafe { std::slice::from_raw_parts(args.thinking_budget_max, 2) };
    // SAFETY: same as above.
    let close = unsafe { std::slice::from_raw_parts(args.thinking_close_tokens, 2) };
    if ids != [7, 0] || max != [32, 0] || close != [151643, 0] {
        return KESTREL_ERR_INTERNAL;
    }
    KESTREL_OK
}

unsafe extern "C" fn verify_absent_arrays_generate(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes a fully initialized batch args struct for the call duration.
    let args = unsafe { &*args };
    if args.struct_size != KESTREL_MODEL_BATCH_ARGS_SIZE
        || args.num_requests != 1
        || !args.session_ids.is_null()
        || !args.thinking_budget_max.is_null()
        || !args.thinking_close_tokens.is_null()
    {
        return KESTREL_ERR_INVALID_ARG;
    }
    KESTREL_OK
}

#[test]
fn generate_forwards_session_ids_and_thinking_budget() {
    let mut api = KestrelModelApi::new();
    api.engine_generate = Some(verify_session_arrays_generate);
    let mut engine = make_engine(api);
    let mut first = request(vec![1], 1, Vec::new());
    first.session_id = 7;
    first.thinking_budget = Some(ModelThinkingBudget {
        max_tokens: 32,
        close_token: 151643,
    });
    let second = request(vec![2], 1, Vec::new());
    let outputs = engine
        .generate(&[first, second])
        .expect("generate with batch args");
    assert_eq!(outputs.len(), 2);
}

#[test]
fn generate_omits_optional_arrays_when_all_defaults() {
    let mut api = KestrelModelApi::new();
    api.engine_generate = Some(verify_absent_arrays_generate);
    let mut engine = make_engine(api);
    let outputs = engine
        .generate(&[request(vec![1], 1, Vec::new())])
        .expect("generate with absent optional arrays");
    assert_eq!(outputs.len(), 1);
}

unsafe extern "C" fn fake_engine_stats(
    _engine: *mut KestrelModelEngine,
    out: *mut KestrelModelStats,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host supplies a writable stats struct for the call duration.
    let out = unsafe { &mut *out };
    if out.struct_size != KESTREL_MODEL_STATS_SIZE {
        return KESTREL_ERR_INVALID_ARG;
    }
    out.struct_size = KESTREL_MODEL_STATS_SIZE + 8;
    out.draft_rounds = 11;
    out.draft_proposed = 12;
    out.draft_accepted = 13;
    out.verified_tokens = 14;
    out.delivered_tokens = 15;
    out.trimmed_tokens = 16;
    out.prefix_cache_available = 1;
    out.prefix_hits = 17;
    out.prefix_misses = 18;
    out.prefix_cached_blocks = 19;
    out.prefix_matched_tokens = 20;
    out.prefix_slot_capacity = 21;
    out.prefix_free_slots = 22;
    out.prefix_endpoint_count = 23;
    out.prefix_fork_count = 24;
    out.prefix_periodic_count = 25;
    out.prefix_superseded_count = 26;
    out.prefix_periodic_reserve = 27;
    out.prefix_evictions = 28;
    out.expert_offload_available = 1;
    out.expert_hits = 29;
    out.expert_misses = 30;
    out.expert_uploads = 31;
    out.expert_evictions = 32;
    out.expert_upload_bytes = 33;
    out.expert_cpu_fallbacks = 34;
    out.expert_resident_slots = 35;
    out.expert_max_slots = 36;
    out.kv_tier_available = 1;
    out.kv_page_reads = 37;
    out.kv_page_writes = 38;
    out.kv_cache_hits = 39;
    out.kv_cache_misses = 40;
    out.kv_evictions = 41;
    out.kv_staged_tokens = 42;
    out.kv_attention_calls = 43;
    out.kv_quant_mode = 44;
    KESTREL_OK
}

#[test]
fn stats_requires_engine_stats_entry() {
    let engine = make_engine(KestrelModelApi::new());
    let error = engine.stats().expect_err("missing engine_stats");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("engine_stats"));
}

#[test]
fn stats_maps_current_fields_and_tolerates_larger_callee_struct() {
    let mut api = KestrelModelApi::new();
    api.engine_stats = Some(fake_engine_stats);
    let engine = make_engine(api);
    let stats = engine.stats().expect("stats");
    assert_eq!(
        stats,
        ModelStats {
            draft_rounds: 11,
            draft_proposed: 12,
            draft_accepted: 13,
            verified_tokens: 14,
            delivered_tokens: 15,
            trimmed_tokens: 16,
            prefix_cache_available: true,
            prefix_hits: 17,
            prefix_misses: 18,
            prefix_cached_blocks: 19,
            prefix_matched_tokens: 20,
            prefix_slot_capacity: 21,
            prefix_free_slots: 22,
            prefix_endpoint_count: 23,
            prefix_fork_count: 24,
            prefix_periodic_count: 25,
            prefix_superseded_count: 26,
            prefix_periodic_reserve: 27,
            prefix_evictions: 28,
            expert_offload_available: true,
            expert_hits: 29,
            expert_misses: 30,
            expert_uploads: 31,
            expert_evictions: 32,
            expert_upload_bytes: 33,
            expert_cpu_fallbacks: 34,
            expert_resident_slots: 35,
            expert_max_slots: 36,
            kv_tier_available: true,
            kv_page_reads: 37,
            kv_page_writes: 38,
            kv_cache_hits: 39,
            kv_cache_misses: 40,
            kv_evictions: 41,
            kv_staged_tokens: 42,
            kv_attention_calls: 43,
            kv_quant_mode: 44,
        }
    );
}

unsafe extern "C" fn stats_error(
    _engine: *mut KestrelModelEngine,
    _out: *mut KestrelModelStats,
) -> KestrelStatus {
    KESTREL_ERR_INTERNAL
}

unsafe extern "C" fn stats_small_struct(
    _engine: *mut KestrelModelEngine,
    out: *mut KestrelModelStats,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host supplies a writable stats struct for the call duration.
    let out = unsafe { &mut *out };
    out.struct_size = 8;
    KESTREL_OK
}

unsafe extern "C" fn stats_bad_flags(
    _engine: *mut KestrelModelEngine,
    out: *mut KestrelModelStats,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host supplies a writable stats struct for the call duration.
    let out = unsafe { &mut *out };
    *out = empty_model_stats();
    out.flags = 1;
    KESTREL_OK
}

#[test]
fn stats_reports_status_and_malformed_outputs() {
    let mut api = KestrelModelApi::new();
    api.engine_stats = Some(stats_error);
    let engine = make_engine(api);
    let error = engine.stats().expect_err("status error");
    assert!(matches!(error, BackendError::Status { .. }));

    let mut api = KestrelModelApi::new();
    api.engine_stats = Some(stats_small_struct);
    let engine = make_engine(api);
    let error = engine.stats().expect_err("small struct_size");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("struct_size"));

    let mut api = KestrelModelApi::new();
    api.engine_stats = Some(stats_bad_flags);
    let engine = make_engine(api);
    let error = engine.stats().expect_err("nonzero flags");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("flags"));
}

#[test]
fn default_request_has_zero_session_and_no_thinking_budget() {
    let default = ModelGenerateRequest::default();
    assert_eq!(default.session_id, 0);
    assert_eq!(default.thinking_budget, None);
    assert_eq!(default.min_p, 0.0);
}

unsafe extern "C" fn reserved0_generate(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes valid arrays for the call.
    let args = unsafe { &*args };
    if args.num_requests == 0 || args.outputs.is_null() {
        return KESTREL_OK;
    }
    // SAFETY: outputs contains num_requests writable entries.
    let outputs =
        unsafe { std::slice::from_raw_parts_mut(args.outputs, args.num_requests as usize) };
    for (index, output) in outputs.iter_mut().enumerate() {
        output.tokens_len = 0;
        output.finish_reason = KESTREL_MODEL_FINISH_LENGTH;
        output.reserved0 = 7 + index as u32;
    }
    KESTREL_OK
}

#[test]
fn generate_maps_output_reserved0_to_cached_prompt_tokens() {
    let mut api = KestrelModelApi::new();
    api.engine_generate = Some(reserved0_generate);
    let mut engine = make_engine(api);
    let outputs = engine
        .generate(&[
            request(vec![1], 1, Vec::new()),
            request(vec![2], 1, Vec::new()),
        ])
        .expect("generate");
    assert_eq!(outputs[0].cached_prompt_tokens, 7);
    assert_eq!(outputs[1].cached_prompt_tokens, 8);
}
