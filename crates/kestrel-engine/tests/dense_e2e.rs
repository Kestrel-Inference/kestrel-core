// SPDX-License-Identifier: Apache-2.0

mod golden;

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{
    Engine, EngineConfig, EngineError, FinishReason, GenerateOutput, GenerateRequest,
    SamplingParams, StageBackend,
};
use kestrel_weights::{dtype_size_bytes, encode_f32_values};

use golden::{
    GoldenWeights, HEAD_DIM, HIDDEN_SIZE, INTERMEDIATE_SIZE, KV_DIM, MAX_POSITION_EMBEDDINGS,
    NUM_KV_HEADS, NUM_LAYERS, NUM_Q_HEADS, VOCAB_SIZE,
};

const MAX_CONTEXT: usize = 32;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 8;
const KV_BLOCKS_OVERRIDE: usize = 32;
const MAX_NEW_TOKENS: usize = 4;
const PREFIX_BLOCK_SIZE: usize = 4;
const PREFIX_MAX_CONTEXT: usize = 64;
const PREFIX_KV_BLOCKS: usize = 32;
const PREFIX_MAX_NEW_TOKENS: usize = 3;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn resolve_plugin_path() -> PathBuf {
    if let Some(path) = std::env::var_os("KESTREL_REF_PLUGIN_PATH") {
        return PathBuf::from(path);
    }
    let debug_dir = match std::env::var_os("CARGO_TARGET_DIR") {
        Some(target_dir) => PathBuf::from(target_dir).join("debug"),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("target")
            .join("debug"),
    };
    let library = if cfg!(target_os = "windows") {
        "kestrel_backend_cpu.dll"
    } else if cfg!(target_os = "macos") {
        "libkestrel_backend_cpu.dylib"
    } else {
        "libkestrel_backend_cpu.so"
    };
    debug_dir.join(library)
}

fn require_plugin_path() -> PathBuf {
    let plugin_path = resolve_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built kestrel-backend-cpu cdylib not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu`",
        plugin_path.display()
    );
    plugin_path
}

struct TempModelDir {
    path: PathBuf,
}

impl TempModelDir {
    fn create() -> Self {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let counter = NEXT_TEMP_ID.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!("kestrel-dense-e2e-{pid}-{nanos}-{counter}"));
        fs::create_dir_all(&path).expect("create temporary model directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn push_tensor(
    header: &mut serde_json::Map<String, serde_json::Value>,
    data: &mut Vec<u8>,
    name: &str,
    shape: &[u64],
    values: &[f32],
) {
    let start = data.len() as u64;
    let encoded = encode_f32_values(values, KESTREL_DTYPE_F32).expect("encode F32 tensor");
    data.extend_from_slice(&encoded);
    let end = data.len() as u64;
    header.insert(
        name.to_string(),
        serde_json::json!({
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [start, end],
        }),
    );
}

fn write_safetensors(path: &Path, weights: &GoldenWeights) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let hidden = HIDDEN_SIZE as u64;
    let intermediate = INTERMEDIATE_SIZE as u64;
    let kv_dim = KV_DIM as u64;
    push_tensor(
        &mut header,
        &mut data,
        "model.embed_tokens.weight",
        &[VOCAB_SIZE as u64, hidden],
        &weights.embed,
    );
    push_tensor(
        &mut header,
        &mut data,
        "model.norm.weight",
        &[hidden],
        &weights.final_norm,
    );
    for (index, layer) in weights.layers.iter().enumerate() {
        let prefix = format!("model.layers.{index}");
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.input_layernorm.weight"),
            &[hidden],
            &layer.input_norm,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.post_attention_layernorm.weight"),
            &[hidden],
            &layer.post_attn_norm,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.self_attn.q_proj.weight"),
            &[hidden, hidden],
            &layer.q_proj,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.self_attn.k_proj.weight"),
            &[kv_dim, hidden],
            &layer.k_proj,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.self_attn.v_proj.weight"),
            &[kv_dim, hidden],
            &layer.v_proj,
        );
        if let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) {
            push_tensor(
                &mut header,
                &mut data,
                &format!("{prefix}.self_attn.q_norm.weight"),
                &[HEAD_DIM as u64],
                q_norm,
            );
            push_tensor(
                &mut header,
                &mut data,
                &format!("{prefix}.self_attn.k_norm.weight"),
                &[HEAD_DIM as u64],
                k_norm,
            );
        }
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[hidden, hidden],
            &layer.o_proj,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.self_attn.q_proj.bias"),
            &[hidden],
            &layer.q_bias,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.self_attn.k_proj.bias"),
            &[kv_dim],
            &layer.k_bias,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.self_attn.v_proj.bias"),
            &[kv_dim],
            &layer.v_bias,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.mlp.gate_proj.weight"),
            &[intermediate, hidden],
            &layer.gate_proj,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.mlp.up_proj.weight"),
            &[intermediate, hidden],
            &layer.up_proj,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.mlp.down_proj.weight"),
            &[hidden, intermediate],
            &layer.down_proj,
        );
    }
    let header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header)).expect("serialize header");
    let mut file = File::create(path).expect("create model.safetensors");
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(&header_bytes).expect("write header");
    file.write_all(&data).expect("write tensor data");
}

fn fixture_config(model_type: &str, architecture: &str) -> serde_json::Value {
    serde_json::json!({
        "architectures": [architecture],
        "model_type": model_type,
        "vocab_size": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": NUM_Q_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": MAX_POSITION_EMBEDDINGS,
        "rms_norm_eps": 1e-5,
        "rope_theta": golden::ROPE_THETA,
        "tie_word_embeddings": true,
        "hidden_act": "silu",
    })
}

fn write_fixture(dir: &Path, weights: &GoldenWeights, config: &serde_json::Value) {
    fs::write(dir.join("config.json"), config.to_string()).expect("write config.json");
    write_safetensors(&dir.join("model.safetensors"), weights);
}

fn requests_for_prompts(prompts: &[Vec<u32>], max_new_tokens: usize) -> Vec<GenerateRequest> {
    prompts
        .iter()
        .map(|prompt| GenerateRequest {
            session_id: 0,
            thinking_budget: None,
            prompt: prompt.clone(),
            max_new_tokens,
            sampling: SamplingParams::greedy(),
            stop_tokens: Vec::new(),
            media: Vec::new(),
        })
        .collect()
}

fn assert_streaming_matches_unary(
    label: &str,
    engine: &mut Engine,
    requests: &[GenerateRequest],
    expected: &[GenerateOutput],
) {
    let mut callback_tokens = vec![Vec::new(); requests.len()];
    let streamed = engine
        .generate_batch_streaming(requests, |index, token| {
            callback_tokens[index].push(token);
        })
        .unwrap_or_else(|error| panic!("generate streaming {label}: {error}"));
    assert_eq!(streamed, expected, "{label} streaming outputs mismatch");
    assert_eq!(callback_tokens.len(), expected.len());
    for (index, (trace, output)) in callback_tokens.iter().zip(expected).enumerate() {
        assert_eq!(
            trace, &output.tokens,
            "{label} request {index} callback token sequence mismatch"
        );
    }
}

fn assert_dense_engine_matches_golden(
    label: &str,
    weights: &GoldenWeights,
    config: &serde_json::Value,
) {
    let plugin_path = require_plugin_path();
    let temp_dir = TempModelDir::create();
    write_fixture(temp_dir.path(), weights, config);
    let config = EngineConfig {
        post_load_vram_reserve_bytes: 0,
        model_options: Default::default(),
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS_OVERRIDE),
    };
    let mut stream_config = config.clone();
    stream_config
        .model_options
        .insert("streamLayers".into(), serde_json::Value::Bool(true));
    let mut streamed = Engine::load(&plugin_path, temp_dir.path(), stream_config).unwrap();
    assert!(streamed.streams_layers());
    let mut engine = Engine::load(&plugin_path, temp_dir.path(), config)
        .unwrap_or_else(|error| panic!("load {label} engine: {error}"));
    assert!(!engine.streams_layers());
    assert_eq!(engine.plan().max_context, MAX_CONTEXT);
    assert_eq!(engine.plan().max_sequences, MAX_SEQUENCES);
    assert_eq!(engine.plan().block_size, BLOCK_SIZE);
    assert_eq!(engine.plan().stages.len(), 1);
    assert_eq!(engine.plan().stages[0].compute_dtype, KESTREL_DTYPE_F32);
    assert_eq!(engine.plan().stages[0].num_kv_blocks, KV_BLOCKS_OVERRIDE);
    assert_eq!(engine.config().num_hidden_layers, NUM_LAYERS);
    assert_eq!(engine.config().num_key_value_heads, NUM_KV_HEADS);
    assert_eq!(engine.config().head_dim, HEAD_DIM);

    let prompts = vec![vec![1u32, 2, 3], vec![4u32, 5]];
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| golden::generate_greedy(weights, prompt, MAX_NEW_TOKENS))
        .collect();
    let outputs = engine
        .generate(&prompts, MAX_NEW_TOKENS, SamplingParams::greedy())
        .unwrap_or_else(|error| panic!("generate batched {label} prompts: {error}"));
    assert_eq!(outputs.len(), expected.len());
    for (output, expected_tokens) in outputs.iter().zip(&expected) {
        assert_eq!(output.tokens, *expected_tokens, "{label} token mismatch");
        assert_eq!(output.finish_reason, FinishReason::Length);
    }
    assert_eq!(
        streamed
            .generate(&prompts, MAX_NEW_TOKENS, SamplingParams::greedy())
            .unwrap(),
        outputs
    );
    let batch_requests = requests_for_prompts(&prompts, MAX_NEW_TOKENS);
    assert_streaming_matches_unary(label, &mut streamed, &batch_requests, &outputs);
    assert_streaming_matches_unary(label, &mut engine, &batch_requests, &outputs);

    let requests: Vec<GenerateRequest> = prompts
        .iter()
        .zip(&expected)
        .map(|(prompt, expected_tokens)| GenerateRequest {
            session_id: 0,
            thinking_budget: None,
            prompt: prompt.clone(),
            max_new_tokens: MAX_NEW_TOKENS,
            sampling: SamplingParams::greedy(),
            stop_tokens: vec![expected_tokens[0]],
            media: Vec::new(),
        })
        .collect();
    let stopped = engine
        .generate_batch(&requests)
        .unwrap_or_else(|error| panic!("generate {label} with stop tokens: {error}"));
    assert_eq!(stopped.len(), expected.len());
    for (output, expected_tokens) in stopped.iter().zip(&expected) {
        assert_eq!(output.tokens, vec![expected_tokens[0]]);
        assert_eq!(output.finish_reason, FinishReason::StopToken);
    }
    assert_streaming_matches_unary(label, &mut engine, &requests, &stopped);

    let zero_requests = [GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: vec![1, 2, 3],
        max_new_tokens: 0,
        sampling: SamplingParams::greedy(),
        stop_tokens: vec![expected[0][0]],
        media: Vec::new(),
    }];
    let zero = engine
        .generate_batch(&zero_requests)
        .expect("generate zero tokens");
    assert_eq!(zero.len(), 1);
    assert!(zero[0].tokens.is_empty());
    assert_eq!(zero[0].finish_reason, FinishReason::Length);
    assert_streaming_matches_unary(label, &mut engine, &zero_requests, &zero);

    let empty = engine.generate_batch(&[]).expect("empty batch");
    assert!(empty.is_empty());
    let mut empty_callback_called = false;
    let empty_streamed = engine
        .generate_batch_streaming(&[], |_, _| empty_callback_called = true)
        .expect("empty streaming batch");
    assert!(empty_streamed.is_empty());
    assert!(!empty_callback_called);

    let overflow_error = engine
        .generate(&[vec![1u32; MAX_CONTEXT]], 1, SamplingParams::greedy())
        .expect_err("context overflow must fail");
    assert!(matches!(overflow_error, EngineError::InvalidArgument(_)));
    let overflow_requests = [GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: vec![1u32; MAX_CONTEXT],
        max_new_tokens: 1,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }];
    let mut overflow_callback_called = false;
    let streaming_overflow = engine
        .generate_batch_streaming(&overflow_requests, |_, _| overflow_callback_called = true)
        .expect_err("streaming context overflow must fail");
    assert!(matches!(
        streaming_overflow,
        EngineError::InvalidArgument(_)
    ));
    assert!(!overflow_callback_called);
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run scripts/check.sh"]
fn dense_engine_matches_golden_and_stop_tokens() {
    assert_dense_engine_matches_golden(
        "qwen2",
        &golden::deterministic_weights(),
        &fixture_config("qwen2", "Qwen2ForCausalLM"),
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run scripts/check.sh"]
fn dense_engine_with_qk_norm_matches_golden() {
    assert_dense_engine_matches_golden(
        "qwen3",
        &golden::deterministic_weights_with_qk_norm(),
        &fixture_config("qwen3", "Qwen3ForCausalLM"),
    );
}

fn assert_dense_engine_prefix_cache_matches_golden(
    label: &str,
    weights: &GoldenWeights,
    config: &serde_json::Value,
) {
    let plugin_path = require_plugin_path();
    let temp_dir = TempModelDir::create();
    write_fixture(temp_dir.path(), weights, config);
    let engine_config = EngineConfig {
        post_load_vram_reserve_bytes: 0,
        model_options: Default::default(),
        max_context: PREFIX_MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: PREFIX_BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(PREFIX_KV_BLOCKS),
    };
    let mut engine = Engine::load(&plugin_path, temp_dir.path(), engine_config)
        .unwrap_or_else(|error| panic!("load {label} prefix-cache engine: {error}"));
    let prompt_a = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9];
    let prompt_b = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 10, 11];
    let expected_a = golden::generate_greedy(weights, &prompt_a, PREFIX_MAX_NEW_TOKENS);
    let expected_b = golden::generate_greedy(weights, &prompt_b, PREFIX_MAX_NEW_TOKENS);

    let first = engine
        .generate(
            std::slice::from_ref(&prompt_a),
            PREFIX_MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .unwrap_or_else(|error| panic!("generate cold {label} prompt: {error}"));
    assert_eq!(first[0].tokens, expected_a, "{label} cold prompt mismatch");
    assert_eq!(first[0].finish_reason, FinishReason::Length);

    let extended = engine
        .generate(
            std::slice::from_ref(&prompt_b),
            PREFIX_MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .unwrap_or_else(|error| panic!("generate prefix-extended {label} prompt: {error}"));
    assert_eq!(
        extended[0].tokens, expected_b,
        "{label} prefix-extended mismatch"
    );
    assert_eq!(extended[0].finish_reason, FinishReason::Length);

    let repeated = engine
        .generate(
            std::slice::from_ref(&prompt_a),
            PREFIX_MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .unwrap_or_else(|error| panic!("generate repeated {label} prompt: {error}"));
    assert_eq!(
        repeated[0].tokens, expected_a,
        "{label} repeated prompt mismatch"
    );
    assert_eq!(repeated[0].finish_reason, FinishReason::Length);

    let batched = engine
        .generate(
            &[prompt_a.clone(), prompt_b.clone()],
            PREFIX_MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .unwrap_or_else(|error| panic!("generate mixed cached {label} prompts: {error}"));
    assert_eq!(batched.len(), 2);
    assert_eq!(
        batched[0].tokens, expected_a,
        "{label} batched prompt A mismatch"
    );
    assert_eq!(
        batched[1].tokens, expected_b,
        "{label} batched prompt B mismatch"
    );
    assert_eq!(batched[0].finish_reason, FinishReason::Length);
    assert_eq!(batched[1].finish_reason, FinishReason::Length);

    let batch_requests = requests_for_prompts(&[prompt_a, prompt_b], PREFIX_MAX_NEW_TOKENS);
    assert_streaming_matches_unary(label, &mut engine, &batch_requests, &batched);
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run scripts/check.sh"]
fn dense_engine_prefix_cache_matches_golden() {
    assert_dense_engine_prefix_cache_matches_golden(
        "qwen2-prefix",
        &golden::deterministic_weights(),
        &fixture_config("qwen2", "Qwen2ForCausalLM"),
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run scripts/check.sh"]
fn pp_dense_engine_matches_golden_prefix_cache_and_streaming() {
    let plugin_path = require_plugin_path();
    let weights = golden::deterministic_weights();
    let model_config = fixture_config("qwen2", "Qwen2ForCausalLM");
    let temp_dir = TempModelDir::create();
    write_fixture(temp_dir.path(), &weights, &model_config);
    let engine_config = EngineConfig {
        post_load_vram_reserve_bytes: 0,
        model_options: Default::default(),
        max_context: PREFIX_MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: PREFIX_BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(PREFIX_KV_BLOCKS),
    };
    let backends = [
        StageBackend {
            plugin_path: plugin_path.clone(),
            device_index: 0,
        },
        StageBackend {
            plugin_path: plugin_path.clone(),
            device_index: 0,
        },
    ];
    let mut engine = Engine::load_stages(&backends, temp_dir.path(), engine_config.clone())
        .unwrap_or_else(|error| panic!("load two-stage pipeline engine: {error}"));
    assert_eq!(engine.plan().pipeline_size(), 2);
    assert_eq!(engine.plan().stages.len(), 2);
    assert_eq!(engine.plan().stages[0].start_layer, 0);
    assert_eq!(engine.plan().stages[0].end_layer, 1);
    assert_eq!(engine.plan().stages[1].start_layer, 1);
    assert_eq!(engine.plan().stages[1].end_layer, NUM_LAYERS);
    for stage in &engine.plan().stages {
        assert_eq!(stage.compute_dtype, KESTREL_DTYPE_F32);
        assert_eq!(stage.num_kv_blocks, PREFIX_KV_BLOCKS);
    }
    assert_eq!(engine.config().num_hidden_layers, NUM_LAYERS);

    let prompts = vec![vec![1u32, 2, 3], vec![4u32, 5]];
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| golden::generate_greedy(&weights, prompt, MAX_NEW_TOKENS))
        .collect();
    let outputs = engine
        .generate(&prompts, MAX_NEW_TOKENS, SamplingParams::greedy())
        .unwrap_or_else(|error| panic!("generate batched pipeline prompts: {error}"));
    assert_eq!(outputs.len(), expected.len());
    for (output, expected_tokens) in outputs.iter().zip(&expected) {
        assert_eq!(output.tokens, *expected_tokens, "pipeline token mismatch");
        assert_eq!(output.finish_reason, FinishReason::Length);
    }
    let batch_requests = requests_for_prompts(&prompts, MAX_NEW_TOKENS);
    assert_streaming_matches_unary("pipeline", &mut engine, &batch_requests, &outputs);

    let stop_requests: Vec<GenerateRequest> = prompts
        .iter()
        .zip(&expected)
        .map(|(prompt, expected_tokens)| GenerateRequest {
            session_id: 0,
            thinking_budget: None,
            prompt: prompt.clone(),
            max_new_tokens: MAX_NEW_TOKENS,
            sampling: SamplingParams::greedy(),
            stop_tokens: vec![expected_tokens[0]],
            media: Vec::new(),
        })
        .collect();
    let stopped = engine
        .generate_batch(&stop_requests)
        .unwrap_or_else(|error| panic!("generate pipeline stop tokens: {error}"));
    assert_eq!(stopped.len(), expected.len());
    for (output, expected_tokens) in stopped.iter().zip(&expected) {
        assert_eq!(output.tokens, vec![expected_tokens[0]]);
        assert_eq!(output.finish_reason, FinishReason::StopToken);
    }
    assert_streaming_matches_unary("pipeline-stop", &mut engine, &stop_requests, &stopped);

    let prompt_a = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9];
    let prompt_b = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 10, 11];
    let expected_a = golden::generate_greedy(&weights, &prompt_a, PREFIX_MAX_NEW_TOKENS);
    let expected_b = golden::generate_greedy(&weights, &prompt_b, PREFIX_MAX_NEW_TOKENS);
    let first = engine
        .generate(
            std::slice::from_ref(&prompt_a),
            PREFIX_MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .unwrap_or_else(|error| panic!("generate cold pipeline prompt: {error}"));
    assert_eq!(first[0].tokens, expected_a, "pipeline cold prompt mismatch");
    assert_eq!(first[0].finish_reason, FinishReason::Length);
    let extended = engine
        .generate(
            std::slice::from_ref(&prompt_b),
            PREFIX_MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .unwrap_or_else(|error| panic!("generate pipeline prefix-extended prompt: {error}"));
    assert_eq!(
        extended[0].tokens, expected_b,
        "pipeline prefix-extended mismatch"
    );
    assert_eq!(extended[0].finish_reason, FinishReason::Length);
    let repeated = engine
        .generate(
            std::slice::from_ref(&prompt_a),
            PREFIX_MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .unwrap_or_else(|error| panic!("generate repeated pipeline prompt: {error}"));
    assert_eq!(
        repeated[0].tokens, expected_a,
        "pipeline repeated prompt mismatch"
    );
    assert_eq!(repeated[0].finish_reason, FinishReason::Length);
    let batched = engine
        .generate(
            &[prompt_a.clone(), prompt_b.clone()],
            PREFIX_MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .unwrap_or_else(|error| panic!("generate mixed cached pipeline prompts: {error}"));
    assert_eq!(batched.len(), 2);
    assert_eq!(batched[0].tokens, expected_a, "pipeline batched A mismatch");
    assert_eq!(batched[1].tokens, expected_b, "pipeline batched B mismatch");
    assert_eq!(batched[0].finish_reason, FinishReason::Length);
    assert_eq!(batched[1].finish_reason, FinishReason::Length);
    let prefix_requests = requests_for_prompts(&[prompt_a, prompt_b], PREFIX_MAX_NEW_TOKENS);
    assert_streaming_matches_unary("pipeline-prefix", &mut engine, &prefix_requests, &batched);

    let empty_error = Engine::load_stages(&[], temp_dir.path(), engine_config.clone())
        .err()
        .expect("empty stage backends must fail");
    assert!(matches!(empty_error, EngineError::InvalidArgument(_)));
    let bad_device_error = Engine::load_stages(
        &[StageBackend {
            plugin_path,
            device_index: 1,
        }],
        temp_dir.path(),
        engine_config,
    )
    .err()
    .expect("out-of-range device index must fail");
    assert!(matches!(bad_device_error, EngineError::InvalidArgument(_)));
}

#[test]
fn tensor_encoding_helper_matches_f32_size() {
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_F32), Some(4));
    let encoded = encode_f32_values(&[1.0, -2.5], KESTREL_DTYPE_F32).expect("encode");
    assert_eq!(encoded.len(), 8);
}
