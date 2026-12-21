use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Error;
use clap::Parser;
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_engine::SpecDecodeStats;
use serde_json::Value;

use super::{
    PreparedPrompt, build_engine_config, build_generate_request, build_sampling_params,
    load_engine, merge_stop_tokens, prepare_prompt, spec_stats_line, strip_trailing_eos,
};
use crate::cli_args::{Cli, Commands, GenerateArgs, build_model_options};

const TEST_EOS_TOKEN_ID: u32 = 2;
const TEST_ENDOFTEXT_ID: u32 = 3;
const TEST_HELLO_ID: u32 = 4;
const TEST_WORLD_ID: u32 = 5;
const TEST_TOKENIZER_JSON: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<unk>": 0,
      "<|im_start|>": 1,
      "<|im_end|>": 2,
      "<|endoftext|>": 3,
      "hello": 4,
      "world": 5
    },
    "unk_token": "<unk>"
  }
}"#;

static NEXT_DIRECTORY_ID: AtomicU64 = AtomicU64::new(0);

struct TestModelDir {
    path: PathBuf,
}

impl TestModelDir {
    fn with_tokenizer_and_eos() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let sequence = NEXT_DIRECTORY_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-cli-generate-test-{}-{nanos}-{sequence}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create test model directory");
        fs::write(path.join("tokenizer.json"), TEST_TOKENIZER_JSON).expect("write tokenizer.json");
        fs::write(
            path.join("config.json"),
            format!(r#"{{"max_position_embeddings":1048576,"eos_token_id": [{TEST_EOS_TOKEN_ID}, {TEST_ENDOFTEXT_ID}]}}"#),
        )
        .expect("write config.json");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn parse_generate(argv: &[&str]) -> GenerateArgs {
    let cli = Cli::try_parse_from(argv).expect("parse CLI arguments");
    match cli.command {
        Commands::Generate(args) => args,
        Commands::Doctor(_) | Commands::Conformance(_) | Commands::Plan(_) | Commands::Serve(_) => {
            panic!("expected generate command")
        }
    }
}

fn prompt_ids_args(extra: &[&str]) -> GenerateArgs {
    let mut argv = vec![
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--prompt-ids",
        "1,2,3",
    ];
    argv.extend_from_slice(extra);
    parse_generate(&argv)
}

fn prepare(args: &GenerateArgs) -> Result<PreparedPrompt, Error> {
    let options = build_model_options(&args.model_options, args.vram_reserve_mb)?;
    prepare_prompt(args, &options)
}

fn expect_prompt_error(args: &GenerateArgs) -> Error {
    match prepare(args) {
        Ok(_) => panic!("expected prompt preparation to fail"),
        Err(error) => error,
    }
}

fn model_option<'a>(config: &'a kestrel_engine::EngineConfig, key: &str) -> Option<&'a Value> {
    config.model_options.get(key)
}

#[test]
fn build_engine_config_maps_defaults() {
    let args = prompt_ids_args(&[]);
    let config = build_engine_config(&args, None).expect("valid engine config");
    assert_eq!(config.max_context, 256);
    assert_eq!(config.max_sequences, 1);
    assert_eq!(config.block_size, 16);
    assert_eq!(config.compute_dtype, None);
    assert_eq!(config.kv_blocks_override, None);
    assert_eq!(config.post_load_vram_reserve_bytes, 512 * 1024 * 1024);
    assert!(config.model_options.is_empty());
}

#[test]
fn build_engine_config_maps_overrides() {
    let args = prompt_ids_args(&[
        "--max-context",
        "512",
        "--max-sequences",
        "2",
        "--block-size",
        "8",
        "--compute-dtype",
        "bf16",
        "--kv-blocks",
        "64",
        "--model-option",
        "prefillChunkTokens=128",
        "--model-option",
        "disableDflash2=true",
        "--vram-reserve-mb",
        "1024",
    ]);
    let config = build_engine_config(&args, None).expect("valid engine config");
    assert_eq!(config.max_context, 512);
    assert_eq!(config.max_sequences, 2);
    assert_eq!(config.block_size, 8);
    assert_eq!(config.compute_dtype, Some(KESTREL_DTYPE_BF16));
    assert_eq!(config.kv_blocks_override, Some(64));
    assert_eq!(config.post_load_vram_reserve_bytes, 1024 * 1024 * 1024);
    assert_eq!(config.model_options.len(), 3);
    assert_eq!(
        model_option(&config, "prefillChunkTokens"),
        Some(&Value::String("128".to_string()))
    );
    assert_eq!(
        model_option(&config, "disableDflash2"),
        Some(&Value::String("true".to_string()))
    );
    assert_eq!(
        model_option(&config, "vramReserveBytes"),
        Some(&Value::String("1073741824".to_string()))
    );
}

#[test]
fn build_engine_config_allows_zero_vram_reserve() {
    let args = prompt_ids_args(&["--vram-reserve-mb", "0"]);
    let config = build_engine_config(&args, None).expect("zero disables guard");
    assert_eq!(config.post_load_vram_reserve_bytes, 0);
    assert_eq!(
        model_option(&config, "vramReserveBytes"),
        Some(&Value::String("0".to_string()))
    );
}

#[test]
fn build_engine_config_allows_zero_model_option_values() {
    let args = prompt_ids_args(&["--model-option", "prefillChunkTokens=0"]);
    let config = build_engine_config(&args, None).expect("zero model option");
    assert_eq!(
        model_option(&config, "prefillChunkTokens"),
        Some(&Value::String("0".to_string()))
    );
}

#[test]
fn build_engine_config_rejects_invalid_model_options_and_vram_overflow() {
    let overflow = u64::MAX.to_string();
    let args = prompt_ids_args(&["--vram-reserve-mb", overflow.as_str()]);
    let error = build_engine_config(&args, None).expect_err("overflow must fail");
    assert!(
        error.to_string().contains("overflows"),
        "unexpected error: {error:#}"
    );
    for (flag, value, fragment) in [
        ("--model-option", "missing_equals", "KEY=VALUE"),
        ("--model-option", "=value", "key must not be empty"),
    ] {
        let args = prompt_ids_args(&[flag, value]);
        let error = build_engine_config(&args, None).expect_err("invalid model option must fail");
        assert!(
            error.to_string().contains(fragment),
            "unexpected error for {value}: {error:#}"
        );
    }
    let args = prompt_ids_args(&["--model-option", "dup=1", "--model-option", "dup=2"]);
    let error = build_engine_config(&args, None).expect_err("duplicate model option must fail");
    assert!(
        error.to_string().contains("duplicate"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn build_engine_config_maps_compute_dtypes() {
    for (raw, expected) in [
        ("f32", KESTREL_DTYPE_F32),
        ("f16", KESTREL_DTYPE_F16),
        ("bf16", KESTREL_DTYPE_BF16),
    ] {
        let args = prompt_ids_args(&["--compute-dtype", raw]);
        let config = build_engine_config(&args, None).expect("valid compute dtype");
        assert_eq!(config.compute_dtype, Some(expected));
    }
}

#[test]
fn build_engine_config_rejects_invalid_compute_dtype() {
    let args = prompt_ids_args(&["--compute-dtype", "int8"]);
    let error = build_engine_config(&args, None).expect_err("invalid compute dtype must fail");
    assert!(
        error.to_string().contains("unsupported compute dtype"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn build_sampling_params_maps_overrides() {
    let args = prompt_ids_args(&[
        "--temperature",
        "0.7",
        "--top-p",
        "0.9",
        "--top-k",
        "40",
        "--min-p",
        "0.05",
        "--seed",
        "42",
    ]);
    let sampling = build_sampling_params(&args);
    assert_eq!(sampling.temperature, 0.7);
    assert_eq!(sampling.top_p, 0.9);
    assert_eq!(sampling.top_k, 40);
    assert_eq!(sampling.min_p, 0.05);
    assert_eq!(sampling.seed, 42);
}

#[test]
fn prepare_prompt_parses_token_ids_without_protocol() {
    let args = prompt_ids_args(&[]);
    let PreparedPrompt {
        tokens, protocol, ..
    } = prepare(&args).expect("valid prompt ids");
    assert_eq!(tokens, vec![1, 2, 3]);
    assert!(protocol.is_none());
    let config = build_engine_config(&args, None).expect("ID context");
    let request = build_generate_request(&args, tokens, &[], Vec::new(), config.max_context)
        .expect("ID request");
    assert_eq!(request.max_new_tokens, 253);
    assert!(request.stop_tokens.is_empty());
}

#[test]
fn prepare_prompt_rejects_empty_prompt_text() {
    for text in ["", "   ", "\t\n"] {
        let args = parse_generate(&[
            "kestrel",
            "generate",
            "--plugin",
            "plugin.dll",
            "--model",
            "model-dir",
            "--prompt",
            text,
        ]);
        let error = expect_prompt_error(&args);
        assert!(
            error.to_string().contains("prompt text must not be empty"),
            "unexpected error for {text:?}: {error:#}"
        );
    }
}

#[test]
fn prepare_prompt_rejects_image_with_prompt_ids() {
    let directory = TestModelDir::with_tokenizer_and_eos();
    let image = directory.path().join("tiny.ppm");
    std::fs::write(&image, b"P6\n1 1\n255\n\xff\x00\x00").expect("write image");
    let model = directory.path().to_string_lossy().into_owned();
    let image = image.to_string_lossy().into_owned();
    let args = parse_generate(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        &model,
        "--prompt-ids",
        "1,2",
        "--image",
        &image,
    ]);
    let error = expect_prompt_error(&args);
    assert!(
        error
            .to_string()
            .contains("--image cannot be used with --prompt-ids"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn prepare_prompt_decodes_image_and_reports_unsupported_protocol() {
    let directory = TestModelDir::with_tokenizer_and_eos();
    let image = directory.path().join("tiny.ppm");
    std::fs::write(&image, b"P6\n1 1\n255\n\xff\x00\x00").expect("write image");
    let model = directory.path().to_string_lossy().into_owned();
    let image = image.to_string_lossy().into_owned();
    let args = parse_generate(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        &model,
        "--prompt",
        "hello",
        "--image",
        &image,
    ]);
    let error = expect_prompt_error(&args);
    assert!(
        error.to_string().contains("does not support media"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn prepare_prompt_rejects_invalid_token_ids() {
    let args = parse_generate(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--prompt-ids",
        "1,,2",
    ]);
    let error = expect_prompt_error(&args);
    assert!(
        error
            .to_string()
            .contains("prompt ids must not contain empty entries"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn prepare_prompt_rejects_both_prompt_sources() {
    let mut args = prompt_ids_args(&[]);
    args.prompt = Some("hello".to_string());
    let error = expect_prompt_error(&args);
    assert!(
        error
            .to_string()
            .contains("--prompt and --prompt-ids cannot be used together"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn prepare_prompt_rejects_missing_prompt_source() {
    let mut args = prompt_ids_args(&[]);
    args.prompt_ids = None;
    let error = expect_prompt_error(&args);
    assert!(
        error
            .to_string()
            .contains("either --prompt or --prompt-ids is required"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn strip_trailing_eos_removes_repeated_matching_ids_only_at_end() {
    assert_eq!(strip_trailing_eos(&[4, 5, 2], &[2]), &[4, 5]);
    assert_eq!(strip_trailing_eos(&[4, 2, 2], &[2, 3]), &[4]);
    assert_eq!(strip_trailing_eos(&[2, 2], &[2]), &[] as &[u32]);
    assert_eq!(strip_trailing_eos(&[4, 2, 5], &[2]), &[4, 2, 5]);
    assert_eq!(strip_trailing_eos(&[], &[2]), &[] as &[u32]);
    assert_eq!(strip_trailing_eos(&[4, 5], &[]), &[4, 5]);
}

#[test]
fn parses_generate_device_index_and_rejects_stage_plugin_conflict() {
    let args = parse_generate(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--prompt-ids",
        "1",
        "--device-index",
        "3",
    ]);
    assert_eq!(args.device_index, 3);
    let error = Cli::try_parse_from([
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--device-index",
        "1",
        "--stage-plugin",
        "stage.dll",
        "--model",
        "model-dir",
        "--prompt-ids",
        "1",
    ])
    .expect_err("device index with stage plugins must conflict");
    let message = error.to_string();
    assert!(
        message.contains("--device-index") && message.contains("--stage-plugin"),
        "unexpected error: {message}"
    );
}

#[test]
fn parses_generate_args_with_stage_plugins() {
    let args = parse_generate(&[
        "kestrel",
        "generate",
        "--stage-plugin",
        "stage-a.dll",
        "--stage-plugin",
        "stage-b.dll@1",
        "--model",
        "model-dir",
        "--prompt-ids",
        "1",
    ]);
    assert_eq!(args.plugin, None);
    assert_eq!(
        args.stage_plugin,
        vec!["stage-a.dll".to_string(), "stage-b.dll@1".to_string()]
    );
}

#[test]
fn load_engine_rejects_invalid_stage_plugin_spec() {
    let args = parse_generate(&[
        "kestrel",
        "generate",
        "--stage-plugin",
        "stage.dll@4294967296",
        "--model",
        "model-dir",
        "--prompt-ids",
        "1",
    ]);
    let config = build_engine_config(&args, None).expect("valid engine config");
    let error = load_engine(&args, config)
        .err()
        .expect("invalid stage spec must fail");
    assert!(
        error.to_string().contains("invalid device index"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn load_engine_package_requires_single_backend_stage() {
    let args = parse_generate(&[
        "kestrel",
        "generate",
        "--stage-plugin",
        "stage-a.dll",
        "--stage-plugin",
        "stage-b.dll",
        "--model",
        "model-dir",
        "--model-package",
        "package-dir",
        "--prompt-ids",
        "1",
    ]);
    let config = build_engine_config(&args, None).expect("valid engine config");
    let error = load_engine(&args, config)
        .err()
        .expect("multi-stage package must fail");
    assert!(
        error
            .to_string()
            .contains("model packages support exactly one backend stage"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn merge_stop_tokens_keeps_default_then_explicit_order_without_duplicates() {
    assert!(merge_stop_tokens(&[], &[]).is_empty());
    assert_eq!(merge_stop_tokens(&[2, 3], &[]), vec![2, 3]);
    assert_eq!(merge_stop_tokens(&[], &[5, 2, 5]), vec![5, 2]);
    assert_eq!(merge_stop_tokens(&[2, 3], &[3, 9, 2, 7]), vec![2, 3, 9, 7]);
}

#[test]
fn output_budget_preserves_zero_and_checks_the_window_before_loading() {
    for (extra, expected) in [
        (vec!["--max-context", "512"], Some(509)),
        (vec!["--max-context", "3"], Some(0)),
        (vec!["--max-new-tokens", "0"], Some(0)),
        (vec!["--max-context", "2"], None),
        (vec!["--max-context", "3", "--max-new-tokens", "1"], None),
    ] {
        let args = prompt_ids_args(&extra);
        let config = build_engine_config(&args, None).expect("context");
        let request =
            build_generate_request(&args, vec![1, 2, 3], &[], Vec::new(), config.max_context);
        assert_eq!(
            request.ok().map(|r| r.max_new_tokens),
            expected,
            "{extra:?}"
        );
    }
    assert!(build_engine_config(&prompt_ids_args(&["--max-context", "0"]), None).is_err());
}

#[test]
fn explicit_context_respects_the_model_window() {
    let directory = TestModelDir::with_tokenizer_and_eos();
    let protocol = super::DenseProtocol::load(directory.path()).expect("protocol");
    let info = super::ModelProtocol::info(&protocol).expect("model info");
    for (budget, expected) in [("524288", 524_288), ("1048577", 1_048_576)] {
        let args = prompt_ids_args(&["--max-context", budget]);
        let config = build_engine_config(&args, Some(&info)).expect("model context");
        assert_eq!(config.max_context, expected);
    }
}

#[test]
fn build_generate_request_uses_explicit_stops_only_for_token_id_prompt() {
    let args = prompt_ids_args(&[
        "--stop-token",
        "5",
        "--stop-token",
        "2",
        "--stop-token",
        "5",
        "--max-new-tokens",
        "8",
        "--temperature",
        "0.5",
    ]);
    let PreparedPrompt {
        tokens, protocol, ..
    } = prepare(&args).expect("valid prompt ids");
    assert!(protocol.is_none());
    let config = build_engine_config(&args, None).expect("ID context");
    let request = build_generate_request(&args, tokens, &[], Vec::new(), config.max_context)
        .expect("ID request");
    assert_eq!(request.prompt, vec![1, 2, 3]);
    assert_eq!(request.max_new_tokens, 8);
    assert_eq!(request.sampling.temperature, 0.5);
    assert_eq!(request.stop_tokens, vec![5, 2]);
}

#[test]
fn build_generate_request_defaults_text_prompt_stops_to_protocol_info_stops() {
    let directory = TestModelDir::with_tokenizer_and_eos();
    let model = directory.path().to_string_lossy().into_owned();
    let args = parse_generate(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        &model,
        "--prompt",
        "hello world",
        "--stop-token",
        "5",
        "--stop-token",
        "2",
        "--stop-token",
        "9",
    ]);
    let PreparedPrompt {
        tokens, protocol, ..
    } = prepare(&args).expect("valid prompt");
    assert_eq!(tokens, vec![TEST_HELLO_ID, TEST_WORLD_ID]);
    let protocol = protocol.expect("text prompt loads a model protocol");
    assert_eq!(
        protocol
            .tokenize("hello world", false)
            .expect("protocol tokenizes"),
        vec![TEST_HELLO_ID, TEST_WORLD_ID]
    );
    assert_eq!(
        protocol
            .detokenize(&[TEST_HELLO_ID, TEST_WORLD_ID, TEST_EOS_TOKEN_ID], true)
            .expect("protocol detokenizes"),
        "hello world"
    );
    let info = protocol.info().expect("protocol info");
    assert_eq!(
        info.stop_token_ids,
        vec![TEST_EOS_TOKEN_ID, TEST_ENDOFTEXT_ID]
    );
    let config = build_engine_config(&args, Some(&info)).expect("model context");
    assert_eq!(config.max_context, 1_048_576);
    let request = build_generate_request(
        &args,
        tokens,
        &info.stop_token_ids,
        Vec::new(),
        config.max_context,
    )
    .expect("text request");
    assert_eq!(request.prompt, vec![TEST_HELLO_ID, TEST_WORLD_ID]);
    assert_eq!(request.max_new_tokens, 1_048_574);
    assert_eq!(
        request.stop_tokens,
        vec![TEST_EOS_TOKEN_ID, TEST_ENDOFTEXT_ID, TEST_WORLD_ID, 9]
    );
}

#[test]
fn spec_stats_line_omits_default_and_formats_nonzero_stats() {
    assert!(spec_stats_line(SpecDecodeStats::default()).is_none());
    let line = spec_stats_line(SpecDecodeStats {
        draft_rounds: 10,
        draft_proposed: 40,
        draft_accepted: 30,
        verified_tokens: 50,
        delivered_tokens: 33,
        trimmed_tokens: 10,
    })
    .expect("nonzero stats must render");
    assert_eq!(
        line,
        "spec: rounds=10 proposed=40 accepted=30 accept_ratio=0.750 verified=50 delivered=33 trimmed=10"
    );
}

#[test]
fn parses_generate_args_with_repeated_images() {
    let args = parse_generate(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--prompt",
        "hello",
        "--image",
        "one.png",
        "--image",
        "two.jpg",
    ]);
    assert_eq!(args.prompt.as_deref(), Some("hello"));
    assert_eq!(
        args.image,
        vec![PathBuf::from("one.png"), PathBuf::from("two.jpg")]
    );
}

#[test]
fn explicit_reserve_is_not_overwritten_by_cli_defaults() {
    let args = prompt_ids_args(&["--model-option", "vramReserveBytes=33554432"]);
    let config = build_engine_config(&args, None).unwrap();
    assert_eq!(config.post_load_vram_reserve_bytes, 33554432);
    assert_eq!(
        model_option(&config, "vramReserveBytes"),
        Some(&Value::String("33554432".into()))
    );
    let conflict = prompt_ids_args(&[
        "--model-option",
        "vramReserveBytes=0",
        "--vram-reserve-mb",
        "64",
    ]);
    assert!(build_engine_config(&conflict, None).is_err());
}
