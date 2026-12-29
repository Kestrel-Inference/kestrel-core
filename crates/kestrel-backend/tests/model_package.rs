// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use kestrel_backend::{
    BackendError, ModelCreateConfig, ModelFinishReason, ModelGenerateRequest, ModelManifest,
    ModelPackage, ModelStats, ModelThinkingBudget,
};
use kestrel_model_abi::{
    KESTREL_MODEL_CAP_CHAT, KESTREL_MODEL_CAP_REASONING, KESTREL_MODEL_CAP_TOKENIZER,
    KESTREL_MODEL_CAP_TOOLS,
};
use kestrel_model_protocol::{ModelProtocol, OutputEvent, OutputParserOptions, ParserMode};

fn request(prompt: Vec<u32>, max_new_tokens: usize, stop_tokens: Vec<u32>) -> ModelGenerateRequest {
    ModelGenerateRequest {
        prompt,
        max_new_tokens,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: 42,
        stop_tokens,
        session_id: 0,
        thinking_budget: None,
        media: Vec::new(),
    }
}

#[test]
#[ignore = "requires KESTREL_MODEL_PLUGIN_MANIFEST pointing at a built example model package"]
fn example_model_package_end_to_end() {
    let Some(manifest_path) = std::env::var_os("KESTREL_MODEL_PLUGIN_MANIFEST")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
    else {
        eprintln!("skipping model package e2e: KESTREL_MODEL_PLUGIN_MANIFEST is not set");
        return;
    };

    let manifest = ModelManifest::load(&manifest_path).expect("load model manifest");
    let library_path = manifest
        .library_path(&manifest_path)
        .expect("resolve model library path");
    let package = ModelPackage::load(&manifest_path).expect("load model package by manifest");
    let metadata = package.metadata();
    assert_eq!(metadata.name, "kestrel-example-model");
    assert_eq!(metadata.package_version, "1.0.0");
    assert_eq!(metadata.abi_major, 1);
    assert_eq!(
        metadata.abi_minor,
        kestrel_model_abi::KESTREL_MODEL_ABI_MINOR
    );
    assert_eq!(metadata.model_family, "example");
    assert_eq!(metadata.architecture, "echo");
    assert_eq!(
        metadata.capabilities,
        KESTREL_MODEL_CAP_TOKENIZER
            | KESTREL_MODEL_CAP_CHAT
            | KESTREL_MODEL_CAP_TOOLS
            | KESTREL_MODEL_CAP_REASONING
    );

    let parent = manifest_path.parent().expect("manifest parent directory");
    let directory_package = ModelPackage::load(parent).expect("load model package by directory");
    assert_eq!(directory_package.metadata(), metadata);
    let library_package =
        ModelPackage::load_library(&library_path).expect("load model library directly");
    assert_eq!(library_package.metadata(), metadata);

    let protocol = package
        .create_protocol(parent, None)
        .expect("create model protocol");
    let info = protocol.info().expect("protocol model info");
    assert_eq!(info.model_family, "example");
    assert_eq!(info.architecture, "echo");
    assert_eq!(info.vocab_size, 256);
    assert_eq!(info.context_length, 4096);
    assert_eq!(info.defaults.temperature, Some(0.0));
    assert_eq!(info.defaults.top_p, Some(1.0));
    assert_eq!(info.defaults.top_k, Some(0));
    assert!(info.stop_token_ids.is_empty());
    assert!(info.stop_strings.is_empty());
    assert_eq!(
        info.capabilities,
        vec![
            "tokenizer".to_owned(),
            "chat".to_owned(),
            "tools".to_owned(),
            "reasoning".to_owned(),
        ]
    );

    assert_eq!(
        protocol.tokenize("hi", false).expect("tokenize"),
        vec![u32::from(b'h'), u32::from(b'i')]
    );
    assert_eq!(
        protocol.tokenize("hi", true).expect("tokenize special"),
        vec![u32::from(b'h'), u32::from(b'i')]
    );
    assert_eq!(
        protocol
            .detokenize(&[u32::from(b'h'), u32::from(b'i')], false)
            .expect("detokenize"),
        "hi"
    );
    assert_eq!(
        protocol.detokenize(&[], true).expect("detokenize empty"),
        ""
    );

    let mut chat_request = serde_json::Map::new();
    chat_request.insert(
        "messages".to_owned(),
        serde_json::json!([{"role": "user", "content": "hi"}]),
    );
    let rendered = protocol.chat_render(&chat_request).expect("chat render");
    let rendered_json = serde_json::to_vec(&chat_request).expect("serialize request");
    assert_eq!(
        rendered.tokens,
        rendered_json
            .iter()
            .map(|&byte| u32::from(byte))
            .collect::<Vec<_>>()
    );
    assert!(!rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, None);
    assert_eq!(rendered.thinking_close_token_id, None);
    assert!(rendered.stop_token_ids.is_empty());
    assert!(rendered.stop_strings.is_empty());

    let parser_options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: false,
        request: Some(chat_request.clone()),
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
    };
    let mut parser = protocol
        .create_output_parser(&parser_options)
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

    let escaped = parser
        .push(
            &[
                u32::from(b'a'),
                u32::from(b'"'),
                u32::from(b'\\'),
                u32::from(b'\n'),
                u32::from(b'b'),
            ],
            false,
        )
        .expect("parser push escaping");
    assert_eq!(
        escaped.events,
        vec![OutputEvent::Content {
            text: "a\"\\\nb".to_owned()
        }]
    );

    let flushed = parser.push(&[], true).expect("parser final flush");
    assert!(flushed.events.is_empty());
    assert!(!flushed.stopped);
    assert!(!flushed.has_tool_calls);
    drop(parser);

    let customized = package
        .create_protocol(
            parent,
            Some(&serde_json::json!({"chatTemplate": "example"})),
        )
        .expect("protocol with options");
    assert_eq!(
        customized.info().expect("customized info").model_family,
        "example"
    );
    drop(customized);

    let error = package
        .create_protocol(std::path::Path::new("bad\0dir"), None)
        .expect_err("interior NUL path rejected");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));

    let mut options = serde_json::Map::new();
    options.insert("exampleOption".to_owned(), serde_json::json!(true));
    let config = ModelCreateConfig {
        model_dir: parent.to_path_buf(),
        backend_plugin_path: library_path,
        device_index: 0,
        compute_dtype: None,
        max_context: 1024,
        max_sequences: 4,
        block_size: 16,
        kv_blocks: None,
        options,
    };
    let mut engine = package.create_engine(&config).expect("create model engine");

    let outputs = engine
        .generate(&[
            request(vec![10, 20, 30], 5, Vec::new()),
            request(Vec::new(), 3, Vec::new()),
        ])
        .expect("generate batch");
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].tokens, vec![10, 21, 32, 13, 24]);
    assert_eq!(outputs[0].finish_reason, ModelFinishReason::Length);
    assert_eq!(outputs[1].tokens, vec![1, 2, 3]);
    assert_eq!(outputs[1].finish_reason, ModelFinishReason::Length);

    let mut streamed = Vec::new();
    let outputs = engine
        .generate_streaming(
            &[
                request(vec![5], 2, Vec::new()),
                request(vec![100], 2, Vec::new()),
            ],
            |request_index, token| streamed.push((request_index, token)),
        )
        .expect("streaming generate");
    assert_eq!(streamed, vec![(0, 5), (0, 6), (1, 100), (1, 101)]);
    assert_eq!(outputs[0].tokens, vec![5, 6]);
    assert_eq!(outputs[1].tokens, vec![100, 101]);
    assert_eq!(outputs[0].finish_reason, ModelFinishReason::Length);

    let outputs = engine
        .generate(&[request(vec![7], 5, vec![9]), request(vec![7], 5, vec![7])])
        .expect("generate with stop tokens");
    assert_eq!(outputs[0].tokens, vec![7, 8]);
    assert_eq!(outputs[0].finish_reason, ModelFinishReason::StopToken);
    assert!(outputs[1].tokens.is_empty());
    assert_eq!(outputs[1].finish_reason, ModelFinishReason::StopToken);

    let mut stop_streamed = Vec::new();
    let outputs = engine
        .generate_streaming(&[request(vec![7], 5, vec![9])], |index, token| {
            stop_streamed.push((index, token));
        })
        .expect("streaming with stop token");
    assert_eq!(stop_streamed, vec![(0, 7), (0, 8)]);
    assert_eq!(outputs[0].tokens, vec![7, 8]);
    assert_eq!(outputs[0].finish_reason, ModelFinishReason::StopToken);

    let empty = engine.generate(&[]).expect("empty batch");
    assert!(empty.is_empty());

    let stats = engine.stats().expect("example engine stats");
    assert_eq!(stats, ModelStats::default());

    let mut extended = request(vec![3], 2, Vec::new());
    extended.session_id = 9;
    extended.thinking_budget = Some(ModelThinkingBudget {
        max_tokens: 4,
        close_token: 5,
    });
    let outputs = engine
        .generate(&[extended])
        .expect("batch args accepted by example plugin");
    assert_eq!(outputs[0].tokens, vec![3, 4]);
    assert_eq!(outputs[0].finish_reason, ModelFinishReason::Length);

    let error = engine
        .generate(&[request(vec![1], 0, Vec::new())])
        .expect_err("max_new_tokens zero");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
    if let Ok(too_large) = usize::try_from(u64::from(u32::MAX) + 1) {
        let error = engine
            .generate(&[request(vec![1], too_large, Vec::new())])
            .expect_err("max_new_tokens overflow");
        assert!(matches!(error, BackendError::InvalidArgument { .. }));
    }

    let error = engine
        .generate_streaming(&[request(vec![5], 2, Vec::new())], |_, _| {
            panic!("callback panic");
        })
        .expect_err("callback panic must be caught");
    assert!(matches!(error, BackendError::Abi { .. }));
    let outputs = engine
        .generate(&[request(vec![2], 2, Vec::new())])
        .expect("engine usable after caught callback panic");
    assert_eq!(outputs[0].tokens, vec![2, 3]);

    // The engine and protocol retain the package/library alive; dropping the
    // package handles must not invalidate either one.
    drop(package);
    drop(directory_package);
    drop(library_package);
    let outputs = engine
        .generate(&[request(vec![4], 2, Vec::new())])
        .expect("engine outlives package handle");
    assert_eq!(outputs[0].tokens, vec![4, 5]);
    assert_eq!(
        protocol
            .info()
            .expect("protocol outlives package")
            .model_family,
        "example"
    );
    let mut late_parser = protocol
        .create_output_parser(&parser_options)
        .expect("parser created after package drop");
    let late = late_parser
        .push(&[u32::from(b'o'), u32::from(b'k')], false)
        .expect("late parser push");
    assert_eq!(
        late.events,
        vec![OutputEvent::Content {
            text: "ok".to_owned()
        }]
    );
    drop(late_parser);
    drop(protocol);
    drop(engine);

    eprintln!("example model package e2e: PASS");
}
