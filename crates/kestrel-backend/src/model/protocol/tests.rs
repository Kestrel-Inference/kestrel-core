// SPDX-License-Identifier: Apache-2.0

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG,
    KESTREL_ERR_UNSUPPORTED, KESTREL_OK, KestrelModelApi, KestrelModelBuffer, KestrelModelChatArgs,
    KestrelModelChatOutput, KestrelModelDetokenizeArgs, KestrelModelMediaInfo,
    KestrelModelOutputParser, KestrelModelParserArgs, KestrelModelParserOutput,
    KestrelModelParserPushArgs, KestrelModelPlugin, KestrelModelProtocol,
    KestrelModelProtocolCreateArgs, KestrelModelTokenBuffer, KestrelModelTokenizeArgs,
    KestrelStatus,
};
use kestrel_model_protocol::{
    ChatMediaInfo, ChatMediaPlan, ModelProtocol, OutputEvent, OutputParserOptions, ParserMode,
    ProtocolErrorKind,
};
use serde_json::{Map, Value, json};

use crate::model::package::{ModelPackage, ModelPackageInner};

const PROTOCOL_HANDLE: usize = 0x1000;
const PARSER_HANDLE: usize = 0x2000;

const MODEL_INFO_JSON: &[u8] = br#"{"modelFamily":"fake","architecture":"fake-arch","vocabSize":128,"contextLength":512,"defaults":{"temperature":0.5,"topP":0.75,"topK":4},"stopTokenIds":[1,2],"stopStrings":["END"],"capabilities":["tokenizer","chat"]}"#;
const CHAT_METADATA_JSON: &[u8] = br#"{"stopTokenIds":[9],"stopStrings":["END"]}"#;
const CHAT_MEDIA_METADATA_JSON: &[u8] = br#"{"stopTokenIds":[9],"stopStrings":["END"],"media":[{"mediaIndex":0,"kind":0,"tokenOffset":0,"tokenCount":1,"gridT":1,"gridH":1,"gridW":1,"visualTokenPositions":[0]}]}"#;

static TEST_LOCK: Mutex<()> = Mutex::new(());
static PROTOCOL_DESTROYS: AtomicUsize = AtomicUsize::new(0);
static PARSER_DESTROYS: AtomicUsize = AtomicUsize::new(0);
static LAST_PROTOCOL_OPTIONS: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static LAST_CHAT_MEDIA: Mutex<Vec<ChatMediaInfo>> = Mutex::new(Vec::new());

fn lock_test() -> MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn lock_options() -> MutexGuard<'static, Vec<u8>> {
    LAST_PROTOCOL_OPTIONS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn lock_chat_media() -> MutexGuard<'static, Vec<ChatMediaInfo>> {
    LAST_CHAT_MEDIA
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

unsafe fn write_byte_output(out: *mut KestrelModelBuffer, bytes: &[u8]) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out points to a valid KestrelModelBuffer for this call.
    let out = unsafe { &mut *out };
    if out.data.is_null() || out.capacity < bytes.len() as u64 {
        out.length = bytes.len() as u64;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    if !bytes.is_empty() {
        // SAFETY: the caller-provided buffer has capacity >= bytes.len().
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.data, bytes.len()) };
    }
    out.length = bytes.len() as u64;
    KESTREL_OK
}

unsafe fn write_token_output(out: *mut KestrelModelTokenBuffer, tokens: &[u32]) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out points to a valid KestrelModelTokenBuffer for this call.
    let out = unsafe { &mut *out };
    if out.data.is_null() || out.capacity < tokens.len() as u64 {
        out.length = tokens.len() as u64;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    if !tokens.is_empty() {
        // SAFETY: the caller-provided buffer has capacity >= tokens.len().
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), out.data, tokens.len()) };
    }
    out.length = tokens.len() as u64;
    KESTREL_OK
}

unsafe fn write_error_text(out: *mut KestrelModelBuffer, message: &str) {
    if out.is_null() {
        return;
    }
    // SAFETY: out points to a valid KestrelModelBuffer for this call.
    let out = unsafe { &mut *out };
    let bytes = message.as_bytes();
    let copy = usize::try_from(out.capacity).unwrap_or(0).min(bytes.len());
    if !out.data.is_null() && copy > 0 {
        // SAFETY: the buffer has capacity >= copy.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.data, copy) };
    }
    out.length = copy as u64;
}

unsafe extern "C" fn fake_protocol_create(
    _plugin: *mut KestrelModelPlugin,
    args: *const KestrelModelProtocolCreateArgs,
    protocol_out: *mut *mut KestrelModelProtocol,
) -> KestrelStatus {
    if args.is_null() || protocol_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the host provides valid args and out pointers for this call.
    let args = unsafe { &*args };
    if args.struct_size != 40 || args.flags != 0 || args.model_dir.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let mut options = Vec::new();
    if args.options_json.length > 0 {
        if args.options_json.data.is_null() {
            return KESTREL_ERR_INVALID_ARG;
        }
        let len = usize::try_from(args.options_json.length).unwrap_or(usize::MAX);
        // SAFETY: data points to `len` valid bytes for the call.
        options = unsafe { std::slice::from_raw_parts(args.options_json.data, len) }.to_vec();
    }
    *lock_options() = options;
    // SAFETY: protocol_out is a valid out pointer.
    unsafe { *protocol_out = PROTOCOL_HANDLE as *mut KestrelModelProtocol };
    KESTREL_OK
}

unsafe extern "C" fn fake_protocol_destroy(protocol: *mut KestrelModelProtocol) -> KestrelStatus {
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    PROTOCOL_DESTROYS.fetch_add(1, Ordering::SeqCst);
    KESTREL_OK
}

unsafe extern "C" fn fake_protocol_model_info(
    protocol: *mut KestrelModelProtocol,
    out: *mut KestrelModelBuffer,
) -> KestrelStatus {
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is a valid host output buffer.
    unsafe { write_byte_output(out, MODEL_INFO_JSON) }
}

unsafe extern "C" fn fake_protocol_tokenize(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelTokenizeArgs,
    out: *mut KestrelModelTokenBuffer,
) -> KestrelStatus {
    if protocol.is_null() || args.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the host provides valid args and out pointers for this call.
    let args = unsafe { &*args };
    if args.struct_size != 32 || args.flags & !1u32 != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    if args.text.length > 0 && args.text.data.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let len = usize::try_from(args.text.length).unwrap_or(usize::MAX);
    // SAFETY: text data points to `len` valid bytes for the call.
    let text = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(args.text.data, len) }
    };
    let mut tokens = Vec::new();
    if args.flags & 1 != 0 {
        tokens.push(7u32);
    }
    tokens.extend(text.iter().map(|&byte| u32::from(byte)));
    // SAFETY: out is a valid host token buffer.
    unsafe { write_token_output(out, &tokens) }
}

unsafe extern "C" fn fake_protocol_detokenize(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelDetokenizeArgs,
    out: *mut KestrelModelBuffer,
) -> KestrelStatus {
    if protocol.is_null() || args.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the host provides valid args and out pointers for this call.
    let args = unsafe { &*args };
    if args.struct_size != 32 || args.flags & !1u32 != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    if args.tokens.length > 0 && args.tokens.data.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let len = usize::try_from(args.tokens.length).unwrap_or(usize::MAX);
    // SAFETY: token data points to `len` valid u32 values for the call.
    let tokens = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(args.tokens.data, len) }
    };
    let mut bytes = Vec::new();
    for &token in tokens {
        if token == 7 && args.flags & 1 != 0 {
            continue;
        }
        if token > 0xFF {
            return KESTREL_ERR_INVALID_ARG;
        }
        bytes.push(token as u8);
    }
    // SAFETY: out is a valid host output buffer.
    unsafe { write_byte_output(out, &bytes) }
}

unsafe extern "C" fn fake_protocol_chat_render(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelChatArgs,
    out: *mut KestrelModelChatOutput,
) -> KestrelStatus {
    if protocol.is_null() || args.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the host provides valid args and out pointers for this call.
    let args = unsafe { &*args };
    // SAFETY: the host provides a valid out struct.
    let out = unsafe { &mut *out };
    if out.struct_size != 88 || args.struct_size != 48 || args.flags != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    if args.media_count > 0 && args.media.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let mut captured_media = Vec::with_capacity(args.media_count as usize);
    if args.media_count > 0 {
        // SAFETY: the host provides media_count entries for the call duration.
        let raw_media =
            unsafe { std::slice::from_raw_parts(args.media, args.media_count as usize) };
        for item in raw_media {
            if item.struct_size != std::mem::size_of::<KestrelModelMediaInfo>() as u32
                || item.flags != 0
                || item.reserved0 != 0
                || item.reserved1 != 0
            {
                return KESTREL_ERR_INVALID_ARG;
            }
            captured_media.push(ChatMediaInfo {
                media_index: item.media_index,
                kind: item.kind,
                width: item.width,
                height: item.height,
                frame_count: item.frame_count,
                content_hash: item.content_hash,
            });
        }
    }
    *lock_chat_media() = captured_media;
    if args.request_json.length > 0 && args.request_json.data.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let len = usize::try_from(args.request_json.length).unwrap_or(usize::MAX);
    // SAFETY: request data points to `len` valid bytes for the call.
    let request_bytes = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(args.request_json.data, len) }
    };
    if request_bytes
        .windows(b"fail".len())
        .any(|window| window == b"fail")
    {
        // SAFETY: out.error_text is a valid host buffer.
        unsafe {
            write_error_text(
                &mut out.error_text as *mut KestrelModelBuffer,
                "chat failed",
            )
        };
        return KESTREL_ERR_UNSUPPORTED;
    }
    let metadata_json: &[u8] = if args.media_count > 0 {
        CHAT_MEDIA_METADATA_JSON
    } else {
        CHAT_METADATA_JSON
    };
    let tokens: Vec<u32> = request_bytes.iter().map(|&byte| u32::from(byte)).collect();
    let tokens_fit = !out.tokens.data.is_null() && out.tokens.capacity >= tokens.len() as u64;
    let metadata_fit = !out.metadata_json.data.is_null()
        && out.metadata_json.capacity >= metadata_json.len() as u64;
    if !tokens_fit || !metadata_fit {
        out.tokens.length = tokens.len() as u64;
        out.metadata_json.length = metadata_json.len() as u64;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    if !tokens.is_empty() {
        // SAFETY: tokens buffer capacity was checked above.
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), out.tokens.data, tokens.len()) };
    }
    // SAFETY: metadata buffer capacity was checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(
            metadata_json.as_ptr(),
            out.metadata_json.data,
            metadata_json.len(),
        )
    };
    out.tokens.length = tokens.len() as u64;
    out.metadata_json.length = metadata_json.len() as u64;
    out.flags = 1;
    out.thinking_budget_max = 64;
    out.thinking_close_token_id = 5;
    KESTREL_OK
}

unsafe extern "C" fn fake_protocol_output_parser_create(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelParserArgs,
    parser_out: *mut *mut KestrelModelOutputParser,
    error_text: *mut KestrelModelBuffer,
) -> KestrelStatus {
    if protocol.is_null() || args.is_null() || parser_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: parser_out is a valid out pointer provided by the host.
    unsafe { *parser_out = std::ptr::null_mut() };
    // SAFETY: the host provides valid args for this call.
    let args = unsafe { &*args };
    if args.struct_size != 32 || args.flags != 0 {
        // SAFETY: error_text is a host-provided buffer (or null, handled by helper).
        unsafe { write_error_text(error_text, "invalid parser args") };
        return KESTREL_ERR_INVALID_ARG;
    }
    if args.options_json.length > 0 && args.options_json.data.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let len = usize::try_from(args.options_json.length).unwrap_or(usize::MAX);
    // SAFETY: options data points to `len` valid bytes for the call.
    let options = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(args.options_json.data, len) }
    };
    if options
        .windows(b"\"completion\"".len())
        .any(|window| window == b"\"completion\"")
    {
        // SAFETY: error_text is a host-provided buffer (or null, handled by helper).
        unsafe { write_error_text(error_text, "completion parser unsupported") };
        return KESTREL_ERR_UNSUPPORTED;
    }
    // SAFETY: parser_out is a valid out pointer.
    unsafe { *parser_out = PARSER_HANDLE as *mut KestrelModelOutputParser };
    KESTREL_OK
}

unsafe extern "C" fn fake_output_parser_destroy(
    parser: *mut KestrelModelOutputParser,
) -> KestrelStatus {
    if parser.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    PARSER_DESTROYS.fetch_add(1, Ordering::SeqCst);
    KESTREL_OK
}

unsafe extern "C" fn fake_output_parser_push(
    parser: *mut KestrelModelOutputParser,
    args: *const KestrelModelParserPushArgs,
    out: *mut KestrelModelParserOutput,
) -> KestrelStatus {
    if parser.is_null() || args.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the host provides valid args and out pointers for this call.
    let args = unsafe { &*args };
    // SAFETY: the host provides a valid out struct.
    let out = unsafe { &mut *out };
    if out.struct_size != 56 || args.struct_size != 32 || args.flags & !1u32 != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    if args.tokens.length > 0 && args.tokens.data.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let len = usize::try_from(args.tokens.length).unwrap_or(usize::MAX);
    // SAFETY: token data points to `len` valid u32 values for the call.
    let tokens = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(args.tokens.data, len) }
    };
    if tokens.contains(&42) {
        // SAFETY: out.error_text is a valid host buffer.
        unsafe {
            write_error_text(
                &mut out.error_text as *mut KestrelModelBuffer,
                "parser boom",
            )
        };
        return KESTREL_ERR_INTERNAL;
    }
    let final_flush = args.flags & 1 != 0;
    let events = if final_flush {
        String::from(r#"[{"type":"content","text":"final"}]"#)
    } else {
        let text: String = tokens
            .iter()
            .filter_map(|&token| u8::try_from(token).ok().map(char::from))
            .collect();
        format!(r#"[{{"type":"content","text":"{text}"}}]"#)
    };
    out.flags = if final_flush { 1 | 2 } else { 0 };
    // SAFETY: out.events_json is a valid host buffer.
    unsafe {
        write_byte_output(
            &mut out.events_json as *mut KestrelModelBuffer,
            events.as_bytes(),
        )
    }
}

fn fake_api() -> KestrelModelApi {
    let mut api = KestrelModelApi::new();
    api.protocol_create = Some(fake_protocol_create);
    api.protocol_destroy = Some(fake_protocol_destroy);
    api.protocol_model_info = Some(fake_protocol_model_info);
    api.protocol_tokenize = Some(fake_protocol_tokenize);
    api.protocol_detokenize = Some(fake_protocol_detokenize);
    api.protocol_chat_render = Some(fake_protocol_chat_render);
    api.protocol_output_parser_create = Some(fake_protocol_output_parser_create);
    api.output_parser_destroy = Some(fake_output_parser_destroy);
    api.output_parser_push = Some(fake_output_parser_push);
    api
}

fn fake_package(api: KestrelModelApi) -> ModelPackage {
    ModelPackage::for_test(ModelPackageInner::for_test_with_api(api))
}

#[test]
fn create_protocol_passes_model_dir_and_serialized_options() {
    let _guard = lock_test();
    PROTOCOL_DESTROYS.store(0, Ordering::SeqCst);
    let package = fake_package(fake_api());
    let options = json!({"alpha": 1, "mode": "chat"});
    let protocol = package
        .create_protocol(Path::new("model-dir"), Some(&options))
        .expect("create protocol with options");
    let captured: Value =
        serde_json::from_slice(&lock_options()).expect("captured options are valid JSON");
    assert_eq!(captured, options);

    let protocol_without_options = package
        .create_protocol(Path::new("model-dir"), None)
        .expect("create protocol without options");
    assert!(lock_options().is_empty());

    drop(protocol);
    drop(protocol_without_options);
    assert_eq!(PROTOCOL_DESTROYS.load(Ordering::SeqCst), 2);

    let error = package
        .create_protocol(Path::new("bad\0dir"), None)
        .expect_err("interior NUL model_dir rejected");
    assert!(matches!(
        error,
        crate::error::BackendError::InvalidArgument { .. }
    ));
}

#[test]
fn protocol_operations_retry_buffers_and_parse_results() {
    let _guard = lock_test();
    PROTOCOL_DESTROYS.store(0, Ordering::SeqCst);
    PARSER_DESTROYS.store(0, Ordering::SeqCst);
    let package = fake_package(fake_api());
    let protocol = package
        .create_protocol(Path::new("model-dir"), None)
        .expect("create protocol");

    let info = protocol.info().expect("model info");
    assert_eq!(info.model_family, "fake");
    assert_eq!(info.architecture, "fake-arch");
    assert_eq!(info.vocab_size, 128);
    assert_eq!(info.context_length, 512);
    assert_eq!(info.defaults.temperature, Some(0.5));
    assert_eq!(info.defaults.top_p, Some(0.75));
    assert_eq!(info.defaults.top_k, Some(4));
    assert_eq!(info.stop_token_ids, vec![1, 2]);
    assert_eq!(info.stop_strings, vec!["END".to_owned()]);
    assert_eq!(
        info.capabilities,
        vec!["tokenizer".to_owned(), "chat".to_owned()]
    );

    assert_eq!(
        protocol.tokenize("hi", false).expect("tokenize"),
        vec![104, 105]
    );
    assert_eq!(
        protocol.tokenize("hi", true).expect("tokenize special"),
        vec![7, 104, 105]
    );
    assert_eq!(
        protocol
            .detokenize(&[7, 104, 105], false)
            .expect("detokenize"),
        "\u{7}hi"
    );
    assert_eq!(
        protocol
            .detokenize(&[7, 104, 105], true)
            .expect("detokenize skip special"),
        "hi"
    );

    let mut request = Map::new();
    request.insert(
        "messages".to_owned(),
        json!([{"role": "user", "content": "hi"}]),
    );
    let rendered = protocol.chat_render(&request).expect("chat render");
    let expected_json = serde_json::to_vec(&request).expect("request json");
    assert_eq!(
        rendered.tokens,
        expected_json
            .iter()
            .map(|&byte| u32::from(byte))
            .collect::<Vec<_>>()
    );
    assert!(rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, Some(64));
    assert_eq!(rendered.thinking_close_token_id, Some(5));
    assert_eq!(rendered.stop_token_ids, vec![9]);
    assert_eq!(rendered.stop_strings, vec!["END".to_owned()]);

    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: Some(request.clone()),
        stop_token_ids: vec![9],
        stop_strings: vec!["END".to_owned()],
    };
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create output parser");
    let pushed = parser
        .push(&[u32::from(b'h'), u32::from(b'i')], false)
        .expect("parser push");
    assert_eq!(
        pushed.events,
        vec![OutputEvent::Content {
            text: "hi".to_owned()
        }]
    );
    assert!(!pushed.stopped);
    assert!(!pushed.has_tool_calls);

    let flushed = parser.push(&[], true).expect("parser final flush");
    assert_eq!(
        flushed.events,
        vec![OutputEvent::Content {
            text: "final".to_owned()
        }]
    );
    assert!(flushed.stopped);
    assert!(flushed.has_tool_calls);

    let error = parser.push(&[42], false).expect_err("parser error");
    assert_eq!(error.kind, ProtocolErrorKind::Internal);
    assert!(error.message.contains("parser boom"));
    drop(parser);
    assert_eq!(PARSER_DESTROYS.load(Ordering::SeqCst), 1);

    let mut failing_request = Map::new();
    failing_request.insert("fail".to_owned(), json!(true));
    let error = protocol
        .chat_render(&failing_request)
        .expect_err("chat render error");
    assert_eq!(error.kind, ProtocolErrorKind::Unsupported);
    assert!(error.message.contains("chat failed"));

    let completion = OutputParserOptions {
        mode: ParserMode::Completion,
        open_thinking: false,
        request: None,
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
    };
    let error = match protocol.create_output_parser(&completion) {
        Ok(_) => panic!("completion parser must be rejected"),
        Err(error) => error,
    };
    assert_eq!(error.kind, ProtocolErrorKind::Unsupported);
    assert!(error.message.contains("completion parser unsupported"));

    drop(protocol);
    assert_eq!(PROTOCOL_DESTROYS.load(Ordering::SeqCst), 1);
}

#[test]
fn protocol_retains_package_after_drop() {
    let _guard = lock_test();
    PROTOCOL_DESTROYS.store(0, Ordering::SeqCst);
    let protocol = {
        let package = fake_package(fake_api());
        package
            .create_protocol(Path::new("model-dir"), None)
            .expect("create protocol")
    };
    let info = protocol.info().expect("protocol survives package drop");
    assert_eq!(info.model_family, "fake");
    drop(protocol);
    assert_eq!(PROTOCOL_DESTROYS.load(Ordering::SeqCst), 1);
}

#[test]
fn chat_render_with_media_forwards_descriptors_and_parses_plans() {
    let _guard = lock_test();
    let package = fake_package(fake_api());
    let protocol = package
        .create_protocol(Path::new("model-dir"), None)
        .expect("create protocol");
    let mut request = Map::new();
    request.insert(
        "messages".to_owned(),
        json!([{"role": "user", "content": "hi"}]),
    );
    let media = [ChatMediaInfo {
        media_index: 0,
        kind: 0,
        width: 4,
        height: 4,
        frame_count: 1,
        content_hash: 42,
    }];
    let rendered = protocol
        .chat_render_with_media(&request, &media)
        .expect("media chat render");
    let expected_json = serde_json::to_vec(&request).expect("request json");
    assert_eq!(
        rendered.tokens,
        expected_json
            .iter()
            .map(|&byte| u32::from(byte))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        rendered.media,
        vec![ChatMediaPlan {
            media_index: 0,
            kind: 0,
            token_offset: 0,
            token_count: 1,
            grid_t: 1,
            grid_h: 1,
            grid_w: 1,
            visual_token_positions: vec![0],
        }]
    );
    assert_eq!(*lock_chat_media(), media);

    // Empty media uses the same v1.0 chat args path and clears the captured array.
    *lock_chat_media() = vec![media[0]];
    let rendered = protocol.chat_render(&request).expect("text chat render");
    assert!(rendered.media.is_empty());
    assert!(lock_chat_media().is_empty());

    for bad in [
        vec![ChatMediaInfo {
            kind: 9,
            ..media[0]
        }],
        vec![ChatMediaInfo {
            width: 0,
            ..media[0]
        }],
        vec![ChatMediaInfo {
            frame_count: 0,
            ..media[0]
        }],
        vec![media[0], media[0]],
    ] {
        let error = protocol
            .chat_render_with_media(&request, &bad)
            .expect_err("invalid media descriptors must be rejected");
        assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    }
    drop(protocol);
}

#[test]
fn protocol_reports_missing_vtable_entries() {
    let _guard = lock_test();
    let mut api = KestrelModelApi::new();
    api.protocol_create = Some(fake_protocol_create);
    let package = fake_package(api);
    let protocol = package
        .create_protocol(Path::new("model-dir"), None)
        .expect("create protocol");
    let error = protocol.info().expect_err("missing protocol_model_info");
    assert_eq!(error.kind, ProtocolErrorKind::Abi);
    assert!(error.message.contains("protocol_model_info"));

    let error = protocol
        .tokenize("hi", false)
        .expect_err("missing protocol_tokenize");
    assert_eq!(error.kind, ProtocolErrorKind::Abi);
    assert!(error.message.contains("protocol_tokenize"));

    drop(protocol);

    let package = fake_package(KestrelModelApi::new());
    let error = package
        .create_protocol(Path::new("model-dir"), None)
        .expect_err("missing protocol_create");
    assert!(matches!(error, crate::error::BackendError::Abi { .. }));
    assert!(error.to_string().contains("protocol_create"));
}
