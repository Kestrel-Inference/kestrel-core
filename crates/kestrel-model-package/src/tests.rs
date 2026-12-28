// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the shared ABI glue helpers.

use std::ptr::null_mut;

use kestrel_engine::{EngineError, GenerateOutput, GenerateRequest, ThinkingBudget};
use kestrel_model_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_ABI_MAJOR,
    KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_BATCH_ARGS_SIZE, KESTREL_MODEL_CREATE_ARGS_SIZE,
    KESTREL_MODEL_REQUEST_SIZE, KESTREL_OK, KestrelModelApi, KestrelModelBatchArgs,
    KestrelModelBytes, KestrelModelCreateArgs, KestrelModelPlugin, KestrelModelProtocol,
    KestrelModelRequest, KestrelModelStats, empty_model_create_args, empty_model_plugin_info,
    empty_model_request, empty_model_stats,
};
use kestrel_model_protocol::{ModelProtocol, ProtocolError};

use crate::engine::{EngineCreateParams, PackageEngine};
use crate::plugin::{Package, PackageInfo, api, open_v1, query_v1, release};
use crate::request::{
    options_bytes, parse_request, read_create_args, read_model_batch_args, write_output,
};

fn raw_request() -> KestrelModelRequest {
    let mut request = empty_model_request();
    request.struct_size = KESTREL_MODEL_REQUEST_SIZE;
    request.max_new_tokens = 2;
    request
}

#[test]
fn parse_request_requires_v1_0_full_size_and_validates_min_p() {
    let mut raw = raw_request();
    raw.min_p = 0.25;
    let parsed = parse_request(&raw, 0, None).expect("min_p request");
    assert_eq!(parsed.sampling.min_p, 0.25);
    for invalid in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
        raw.min_p = invalid;
        assert_eq!(
            parse_request(&raw, 0, None).expect_err("invalid min_p"),
            KESTREL_ERR_INVALID_ARG
        );
    }
    let mut short = raw_request();
    short.struct_size = KESTREL_MODEL_REQUEST_SIZE - 1;
    assert_eq!(
        parse_request(&short, 0, None).expect_err("short request"),
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn parse_request_carries_session_and_thinking_budget() {
    let budget = ThinkingBudget {
        max_tokens: 8,
        close_token: 3,
    };
    let parsed = parse_request(&raw_request(), 42, Some(budget)).expect("valid request");
    assert_eq!(parsed.session_id, 42);
    assert_eq!(parsed.thinking_budget, Some(budget));
    assert_eq!(parsed.max_new_tokens, 2);
    let plain = parse_request(&raw_request(), 0, None).expect("valid request");
    assert_eq!(plain.session_id, 0);
    assert_eq!(plain.thinking_budget, None);
}

#[test]
fn read_batch_args_requires_full_v1_0_struct_and_preserves_pointers() {
    let session_ids = [7u64];
    let budget_max = [4u32];
    let close_tokens = [9u32];
    let mut args = kestrel_model_abi::empty_model_batch_args();
    args.struct_size = KESTREL_MODEL_BATCH_ARGS_SIZE;
    args.num_requests = 1;
    args.session_ids = session_ids.as_ptr();
    args.thinking_budget_max = budget_max.as_ptr();
    args.thinking_close_tokens = close_tokens.as_ptr();
    let copied =
        read_model_batch_args(&args as *const KestrelModelBatchArgs).expect("full batch args");
    assert_eq!(copied.struct_size, KESTREL_MODEL_BATCH_ARGS_SIZE);
    assert_eq!(copied.num_requests, 1);
    assert_eq!(copied.session_ids, session_ids.as_ptr());
    assert_eq!(copied.thinking_budget_max, budget_max.as_ptr());
    assert_eq!(copied.thinking_close_tokens, close_tokens.as_ptr());
}

#[test]
fn read_batch_args_rejects_null_and_small_struct() {
    assert_eq!(
        read_model_batch_args(core::ptr::null()).expect_err("null args"),
        KESTREL_ERR_INVALID_ARG
    );
    let mut args = kestrel_model_abi::empty_model_batch_args();
    for short in [48u32, KESTREL_MODEL_BATCH_ARGS_SIZE - 1] {
        args.struct_size = short;
        assert_eq!(
            read_model_batch_args(&args as *const KestrelModelBatchArgs)
                .expect_err("small struct_size"),
            KESTREL_ERR_INVALID_ARG
        );
    }
}

#[test]
fn read_create_args_requires_full_v1_0_struct_and_reads_options() {
    let options = b"{\"prefixStateSlots\":2}";
    let mut args = empty_model_create_args();
    args.max_context = 128;
    args.options_json = KestrelModelBytes {
        data: options.as_ptr(),
        length: options.len() as u64,
    };
    args.struct_size = KESTREL_MODEL_CREATE_ARGS_SIZE;
    let copied =
        read_create_args(&args as *const KestrelModelCreateArgs).expect("full create args");
    assert_eq!(copied.max_context, 128);
    assert_eq!(copied.options_json.length, options.len() as u64);
    assert_eq!(copied.options_json.data, options.as_ptr());
    for short in [56u32, KESTREL_MODEL_CREATE_ARGS_SIZE - 1] {
        args.struct_size = short;
        assert_eq!(
            read_create_args(&args as *const KestrelModelCreateArgs)
                .expect_err("short create args"),
            KESTREL_ERR_INVALID_ARG
        );
    }
}

#[test]
fn options_bytes_validates_pointer_and_length() {
    let empty = empty_model_create_args();
    assert!(options_bytes(&empty).expect("empty options").is_empty());
    let mut null_data = empty_model_create_args();
    null_data.options_json = KestrelModelBytes {
        data: core::ptr::null(),
        length: 4,
    };
    assert_eq!(
        options_bytes(&null_data).expect_err("null data with length"),
        KESTREL_ERR_INVALID_ARG
    );
    let bytes = b"{}";
    let mut valid = empty_model_create_args();
    valid.options_json = KestrelModelBytes {
        data: bytes.as_ptr(),
        length: bytes.len() as u64,
    };
    assert_eq!(options_bytes(&valid).expect("valid slice"), bytes);
}

#[test]
fn parse_request_copies_media_items_and_validates_payloads() {
    use kestrel_model_abi::{KestrelModelMediaItem, KestrelModelTokenSpan, empty_model_media_item};
    let pixels = vec![1u8, 2, 3];
    let hash = kestrel_model_protocol::fnv1a_64_rgb_image(1, 1, &pixels);
    let positions = [1u32];
    let empty_positions: [u32; 0] = [];
    let prompt = [5u32, 6];
    let mut media = empty_model_media_item();
    media.media_index = 0;
    media.kind = 0;
    media.width = 1;
    media.height = 1;
    media.frame_count = 1;
    media.grid_h = 1;
    media.grid_w = 1;
    media.token_count = 2;
    media.visual_token_count = 1;
    media.content_hash = hash;
    media.pixels = KestrelModelBytes {
        data: pixels.as_ptr(),
        length: pixels.len() as u64,
    };
    media.visual_token_positions = KestrelModelTokenSpan {
        data: positions.as_ptr(),
        length: 1,
    };
    let mut raw = raw_request();
    raw.prompt = prompt.as_ptr();
    raw.prompt_len = prompt.len() as u32;
    raw.media = &media;
    raw.media_count = 1;
    let parsed = parse_request(&raw, 0, None).expect("valid media request");
    assert_eq!(parsed.media.len(), 1);
    assert_eq!(parsed.media[0].pixels, pixels);
    assert_eq!(parsed.media[0].visual_token_positions, positions);
    let bad_hash = KestrelModelMediaItem {
        content_hash: hash.wrapping_add(1),
        ..media
    };
    raw.media = &bad_hash;
    assert_eq!(
        parse_request(&raw, 0, None).expect_err("bad hash"),
        KESTREL_ERR_INVALID_ARG
    );
    let bad_positions = KestrelModelMediaItem {
        visual_token_positions: KestrelModelTokenSpan {
            data: empty_positions.as_ptr(),
            length: 0,
        },
        ..media
    };
    raw.media = &bad_positions;
    assert_eq!(
        parse_request(&raw, 0, None).expect_err("position count mismatch"),
        KESTREL_ERR_INVALID_ARG
    );
}

struct TestPackage;

struct TestEngine;

impl PackageEngine for TestEngine {
    fn generate_batch(
        &mut self,
        requests: &[GenerateRequest],
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        let _ = requests;
        Ok(Vec::new())
    }

    fn stats(&self) -> KestrelModelStats {
        empty_model_stats()
    }
}

impl Package for TestPackage {
    const INFO: PackageInfo = PackageInfo {
        name: b"kestrel-model-test",
        package_version: b"1.0.0",
        model_family: b"test_family",
        architecture: b"TestArch",
        capability_mask: 3,
    };
    type Engine = TestEngine;

    fn load_engine(_params: EngineCreateParams<'_>) -> Result<Self::Engine, EngineError> {
        Err(EngineError::Unsupported("test package".to_string()))
    }

    fn create_protocol(
        _model_dir: &std::path::Path,
    ) -> Result<Box<dyn ModelProtocol>, ProtocolError> {
        Err(ProtocolError::unsupported("test package"))
    }
}

#[test]
fn query_reports_package_identity_and_validates_versions() {
    let mut info = empty_model_plugin_info();
    let status = unsafe {
        query_v1::<TestPackage>(KESTREL_MODEL_ABI_MAJOR, KESTREL_MODEL_ABI_MINOR, &mut info)
    };
    assert_eq!(status, KESTREL_OK);
    assert_eq!(&info.name[..18], b"kestrel-model-test");
    assert_eq!(info.name[18], 0);
    assert_eq!(info.capability_mask, 3);
    assert_eq!(
        unsafe { query_v1::<TestPackage>(2, 0, &mut info) },
        KESTREL_ERR_UNSUPPORTED
    );
    let mut short = empty_model_plugin_info();
    short.struct_size = 32;
    assert_eq!(
        unsafe {
            query_v1::<TestPackage>(KESTREL_MODEL_ABI_MAJOR, KESTREL_MODEL_ABI_MINOR, &mut short)
        },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn api_table_is_complete_and_open_returns_model_api() {
    let table: KestrelModelApi = api::<TestPackage>();
    assert_eq!(table.struct_size, kestrel_model_abi::KESTREL_MODEL_API_SIZE);
    assert!(table.plugin_release.is_some());
    assert!(table.engine_create.is_some());
    assert!(table.engine_destroy.is_some());
    assert!(table.engine_generate.is_some());
    assert!(table.engine_stats.is_some());
    assert!(table.protocol_create.is_some());
    assert!(table.protocol_destroy.is_some());
    assert!(table.protocol_model_info.is_some());
    assert!(table.protocol_tokenize.is_some());
    assert!(table.protocol_detokenize.is_some());
    assert!(table.protocol_chat_render.is_some());
    assert!(table.protocol_output_parser_create.is_some());
    assert!(table.output_parser_destroy.is_some());
    assert!(table.output_parser_push.is_some());
    static MODEL_API: KestrelModelApi = api::<TestPackage>();
    let mut plugin: *mut KestrelModelPlugin = null_mut();
    let mut model_api: *const KestrelModelApi = null_mut();
    let status = unsafe {
        open_v1(
            &MODEL_API,
            KESTREL_MODEL_ABI_MAJOR,
            KESTREL_MODEL_ABI_MINOR,
            &mut plugin,
            &mut model_api,
        )
    };
    assert_eq!(status, KESTREL_OK);
    assert!(!plugin.is_null());
    assert_eq!(model_api, &MODEL_API as *const KestrelModelApi);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
    assert!(
        unsafe { open_v1(&MODEL_API, 2, 0, &mut plugin, &mut model_api) }
            == KESTREL_ERR_UNSUPPORTED
    );
    let mut protocol: *mut KestrelModelProtocol = null_mut();
    assert_eq!(
        unsafe { table.protocol_destroy.unwrap()(protocol) },
        KESTREL_ERR_INVALID_ARG
    );
    protocol = null_mut();
    let _ = protocol;
}

crate::export_model_package!(TestPackage);

#[test]
fn export_model_package_macro_exports_v1_entry_points() {
    let mut info = empty_model_plugin_info();
    let status = unsafe {
        kestrel_model_plugin_query_v1(KESTREL_MODEL_ABI_MAJOR, KESTREL_MODEL_ABI_MINOR, &mut info)
    };
    assert_eq!(status, KESTREL_OK);
    assert_eq!(&info.name[..18], b"kestrel-model-test");
    assert_eq!(
        unsafe { kestrel_model_plugin_query_v1(2, 0, &mut info) },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        MODEL_API.struct_size,
        kestrel_model_abi::KESTREL_MODEL_API_SIZE
    );
    let mut plugin: *mut KestrelModelPlugin = null_mut();
    let mut model_api: *const KestrelModelApi = null_mut();
    let status = unsafe {
        kestrel_model_plugin_open_v1(
            KESTREL_MODEL_ABI_MAJOR,
            KESTREL_MODEL_ABI_MINOR,
            &mut plugin,
            &mut model_api,
        )
    };
    assert_eq!(status, KESTREL_OK);
    assert_eq!(model_api, &MODEL_API as *const KestrelModelApi);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}

#[test]
fn write_output_publishes_cached_prompt_tokens_in_reserved0() {
    use kestrel_engine::FinishReason;
    use kestrel_model_abi::empty_model_output;
    let mut buffer = [0u32; 4];
    let mut raw = empty_model_output();
    raw.tokens = buffer.as_mut_ptr();
    raw.tokens_capacity = buffer.len() as u32;
    let output = GenerateOutput {
        tokens: vec![11, 12],
        finish_reason: FinishReason::Length,
        cached_prompt_tokens: 24,
    };
    // SAFETY: raw points to a writable output and buffer has capacity 4.
    unsafe { write_output(&mut raw, &output, 4) }.expect("write output");
    assert_eq!(raw.tokens_len, 2);
    assert_eq!(raw.reserved0, 24);
    assert_eq!(&buffer[..2], &[11, 12]);
}
