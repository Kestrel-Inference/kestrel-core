// SPDX-License-Identifier: Apache-2.0
#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{FinishReason, GenerateOutput, GenerateRequest, SamplingParams};
use kestrel_weights::encode_f32_values;

use crate::golden::{GoldenShape, GoldenWeights, RMS_NORM_EPS, ROPE_THETA};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

pub fn resolve_plugin_path() -> PathBuf {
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

pub fn require_plugin_path() -> PathBuf {
    let plugin_path = resolve_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built kestrel-backend-cpu cdylib not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu`",
        plugin_path.display()
    );
    plugin_path
}

pub struct TempModelDir {
    path: PathBuf,
}

impl TempModelDir {
    pub fn create() -> Self {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let counter = NEXT_TEMP_ID.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("kestrel-engine-test-{pid}-{nanos}-{counter}"));
        fs::create_dir_all(&path).expect("create temporary model directory");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn fixture_config(
    shape: &GoldenShape,
    model_type: &str,
    architecture: &str,
) -> serde_json::Value {
    serde_json::json!({
        "architectures": [architecture],
        "model_type": model_type,
        "vocab_size": shape.vocab_size,
        "hidden_size": shape.hidden_size,
        "intermediate_size": shape.intermediate_size,
        "num_hidden_layers": shape.num_layers,
        "num_attention_heads": shape.num_q_heads,
        "num_key_value_heads": shape.num_kv_heads,
        "head_dim": shape.head_dim,
        "max_position_embeddings": shape.max_position_embeddings,
        "rms_norm_eps": RMS_NORM_EPS,
        "rope_theta": ROPE_THETA,
        "tie_word_embeddings": true,
        "hidden_act": "silu",
    })
}

pub fn write_config(dir: &Path, shape: &GoldenShape, model_type: &str, architecture: &str) {
    let config = fixture_config(shape, model_type, architecture);
    fs::write(dir.join("config.json"), config.to_string()).expect("write config.json");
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

pub fn write_safetensors(path: &Path, shape: &GoldenShape, weights: &GoldenWeights) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let hidden = shape.hidden_size as u64;
    let intermediate = shape.intermediate_size as u64;
    let q_dim = shape.q_dim() as u64;
    let kv_dim = shape.kv_dim() as u64;
    let head_dim = shape.head_dim as u64;
    let vocab = shape.vocab_size as u64;
    push_tensor(
        &mut header,
        &mut data,
        "model.embed_tokens.weight",
        &[vocab, hidden],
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
            &[q_dim, hidden],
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
                &[head_dim],
                q_norm,
            );
            push_tensor(
                &mut header,
                &mut data,
                &format!("{prefix}.self_attn.k_norm.weight"),
                &[head_dim],
                k_norm,
            );
        }
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[hidden, q_dim],
            &layer.o_proj,
        );
        push_tensor(
            &mut header,
            &mut data,
            &format!("{prefix}.self_attn.q_proj.bias"),
            &[q_dim],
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

pub fn write_dense_fixture(
    dir: &Path,
    shape: &GoldenShape,
    weights: &GoldenWeights,
    model_type: &str,
    architecture: &str,
) {
    write_config(dir, shape, model_type, architecture);
    write_safetensors(&dir.join("model.safetensors"), shape, weights);
}

pub fn generate_request(
    prompt: Vec<u32>,
    max_new_tokens: usize,
    stop_tokens: Vec<u32>,
) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt,
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens,
        media: Vec::new(),
    }
}

pub fn requests_for_prompts(prompts: &[Vec<u32>], max_new_tokens: usize) -> Vec<GenerateRequest> {
    prompts
        .iter()
        .map(|prompt| generate_request(prompt.clone(), max_new_tokens, Vec::new()))
        .collect()
}

pub fn assert_greedy_length_outputs(
    outputs: &[GenerateOutput],
    request_count: usize,
    max_new_tokens: usize,
    vocab_size: usize,
) {
    assert_eq!(outputs.len(), request_count);
    for output in outputs {
        assert_eq!(output.tokens.len(), max_new_tokens);
        assert_eq!(output.finish_reason, FinishReason::Length);
        assert!(
            output
                .tokens
                .iter()
                .all(|&token| (token as usize) < vocab_size),
            "token outside vocab {vocab_size}: {:?}",
            output.tokens
        );
    }
}
