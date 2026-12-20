// SPDX-License-Identifier: Apache-2.0

mod golden;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use golden::{
    GoldenWeights, HEAD_DIM, HIDDEN_SIZE, INTERMEDIATE_SIZE, KV_DIM, MAX_POSITION_EMBEDDINGS,
    NUM_KV_HEADS, NUM_LAYERS, NUM_Q_HEADS, VOCAB_SIZE,
};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{Engine, EngineConfig, FinishReason, SamplingParams};
use kestrel_weights::encode_f32_values;

const ALIGNMENT: u64 = 32;
const MAX_CONTEXT: usize = 32;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 8;
const KV_BLOCKS: usize = 32;
const MAX_NEW_TOKENS: usize = 4;
const GGML_TYPE_F32: u32 = 0;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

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
        let path = std::env::temp_dir().join(format!("kestrel-gguf-e2e-{pid}-{nanos}-{counter}"));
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

struct GgufTensor {
    name: String,
    dims: Vec<u64>,
    data: Vec<u8>,
}

fn push_tensor(tensors: &mut Vec<GgufTensor>, name: String, hf_shape: &[u64], values: &[f32]) {
    let elements: u64 = hf_shape.iter().product();
    assert_eq!(
        elements as usize,
        values.len(),
        "tensor {name} shape mismatch"
    );
    let data = encode_f32_values(values, KESTREL_DTYPE_F32).expect("encode F32 tensor");
    tensors.push(GgufTensor {
        name,
        dims: hf_shape.iter().rev().copied().collect(),
        data,
    });
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn align_up(value: u64, alignment: u64) -> u64 {
    (value + alignment - 1) & !(alignment - 1)
}

fn build_gguf(weights: &GoldenWeights) -> Vec<u8> {
    let hidden = HIDDEN_SIZE as u64;
    let intermediate = INTERMEDIATE_SIZE as u64;
    let kv_dim = KV_DIM as u64;
    let head_dim = HEAD_DIM as u64;
    let vocab = VOCAB_SIZE as u64;

    let mut tensors = Vec::new();
    push_tensor(
        &mut tensors,
        "token_embd.weight".to_string(),
        &[vocab, hidden],
        &weights.embed,
    );
    push_tensor(
        &mut tensors,
        "output_norm.weight".to_string(),
        &[hidden],
        &weights.final_norm,
    );
    for (index, layer) in weights.layers.iter().enumerate() {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        push_tensor(
            &mut tensors,
            name("attn_norm.weight"),
            &[hidden],
            &layer.input_norm,
        );
        push_tensor(
            &mut tensors,
            name("ffn_norm.weight"),
            &[hidden],
            &layer.post_attn_norm,
        );
        push_tensor(
            &mut tensors,
            name("attn_q.weight"),
            &[hidden, hidden],
            &layer.q_proj,
        );
        push_tensor(
            &mut tensors,
            name("attn_k.weight"),
            &[kv_dim, hidden],
            &layer.k_proj,
        );
        push_tensor(
            &mut tensors,
            name("attn_v.weight"),
            &[kv_dim, hidden],
            &layer.v_proj,
        );
        push_tensor(
            &mut tensors,
            name("attn_output.weight"),
            &[hidden, hidden],
            &layer.o_proj,
        );
        push_tensor(&mut tensors, name("attn_q.bias"), &[hidden], &layer.q_bias);
        push_tensor(&mut tensors, name("attn_k.bias"), &[kv_dim], &layer.k_bias);
        push_tensor(&mut tensors, name("attn_v.bias"), &[kv_dim], &layer.v_bias);
        if let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) {
            push_tensor(
                &mut tensors,
                name("attn_q_norm.weight"),
                &[head_dim],
                q_norm,
            );
            push_tensor(
                &mut tensors,
                name("attn_k_norm.weight"),
                &[head_dim],
                k_norm,
            );
        }
        push_tensor(
            &mut tensors,
            name("ffn_gate.weight"),
            &[intermediate, hidden],
            &layer.gate_proj,
        );
        push_tensor(
            &mut tensors,
            name("ffn_up.weight"),
            &[intermediate, hidden],
            &layer.up_proj,
        );
        push_tensor(
            &mut tensors,
            name("ffn_down.weight"),
            &[hidden, intermediate],
            &layer.down_proj,
        );
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    write_string(&mut out, "general.alignment");
    out.extend_from_slice(&10u32.to_le_bytes());
    out.extend_from_slice(&ALIGNMENT.to_le_bytes());

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut next_offset = 0u64;
    for tensor in &tensors {
        write_string(&mut out, &tensor.name);
        out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for &dim in &tensor.dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
        let offset = align_up(next_offset, ALIGNMENT);
        out.extend_from_slice(&offset.to_le_bytes());
        next_offset = offset + tensor.data.len() as u64;
        offsets.push(offset);
    }

    let data_start = align_up(out.len() as u64, ALIGNMENT) as usize;
    out.resize(data_start, 0);
    for (tensor, offset) in tensors.iter().zip(offsets) {
        let start = data_start + offset as usize;
        if out.len() < start {
            out.resize(start, 0);
        }
        out.extend_from_slice(&tensor.data);
    }
    out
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

fn assert_gguf_model_matches_golden(
    label: &str,
    weights: &GoldenWeights,
    model_type: &str,
    architecture: &str,
) {
    let plugin_path = resolve_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built kestrel-backend-cpu cdylib not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu`",
        plugin_path.display()
    );
    let dir = TempModelDir::create();
    let config = fixture_config(model_type, architecture);
    fs::write(dir.path().join("config.json"), config.to_string()).expect("write config.json");
    fs::write(dir.path().join("model.gguf"), build_gguf(weights)).expect("write model.gguf");

    let engine_config = EngineConfig {
        post_load_vram_reserve_bytes: 0,
        model_options: Default::default(),
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
    };
    let mut engine = Engine::load(&plugin_path, dir.path(), engine_config)
        .unwrap_or_else(|error| panic!("load {label} GGUF engine: {error}"));
    assert_eq!(engine.plan().stages.len(), 1);
    assert_eq!(engine.config().num_hidden_layers, NUM_LAYERS);

    let prompts = vec![vec![1u32, 2, 3], vec![4u32, 5]];
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| golden::generate_greedy(weights, prompt, MAX_NEW_TOKENS))
        .collect();
    let outputs = engine
        .generate(&prompts, MAX_NEW_TOKENS, SamplingParams::greedy())
        .unwrap_or_else(|error| panic!("generate {label} GGUF prompts: {error}"));
    assert_eq!(outputs.len(), expected.len());
    for (output, expected_tokens) in outputs.iter().zip(&expected) {
        assert_eq!(
            output.tokens, *expected_tokens,
            "{label} GGUF token mismatch"
        );
        assert_eq!(output.finish_reason, FinishReason::Length);
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn qwen2_gguf_model_matches_golden() {
    assert_gguf_model_matches_golden(
        "qwen2-gguf",
        &golden::deterministic_weights(),
        "qwen2",
        "Qwen2ForCausalLM",
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn qwen3_gguf_model_with_qk_norm_matches_golden() {
    assert_gguf_model_matches_golden(
        "qwen3-gguf",
        &golden::deterministic_weights_with_qk_norm(),
        "qwen3",
        "Qwen3ForCausalLM",
    );
}
