// SPDX-License-Identifier: Apache-2.0

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_weights::encode_f32_values;

const VOCAB_SIZE: usize = 32;
pub(crate) const MAX_POSITION_EMBEDDINGS: usize = 64;
pub(crate) const EOS_TOKEN_ID: u32 = 0;
const HIDDEN_SIZE: usize = 16;
const INTERMEDIATE_SIZE: usize = 24;
const NUM_LAYERS: usize = 2;
const NUM_Q_HEADS: usize = 2;
const NUM_KV_HEADS: usize = 1;
const HEAD_DIM: usize = 8;
const RMS_NORM_EPS: f32 = 1e-5;
const ROPE_THETA: f64 = 10_000.0;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM;

const DEFAULT_SEED: u64 = 0x1234_5678_9abc_def0;
const LCG_MUL: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;
const WEIGHT_SCALE: f32 = 0.2;
const NORM_PERTURB_SCALE: f32 = 0.02;

const MODEL_CONFIG_FILE: &str = "config.json";
const MODEL_WEIGHTS_FILE: &str = "model.safetensors";
const TOKENIZER_FILE: &str = "tokenizer.json";
const TOKENIZER_CONFIG_FILE: &str = "tokenizer_config.json";
const UNK_TOKEN: &str = "t0";

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

pub(crate) fn resolve_plugin_path() -> PathBuf {
    if let Some(path) = std::env::var_os("KESTREL_REF_PLUGIN_PATH") {
        let path = PathBuf::from(path);
        return if path.is_absolute() {
            path
        } else {
            std::env::current_dir()
                .expect("resolve current directory")
                .join(path)
        };
    }
    let target_dir = match std::env::var_os("CARGO_TARGET_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("target"),
    };
    let library = if cfg!(target_os = "windows") {
        "kestrel_backend_cpu.dll"
    } else if cfg!(target_os = "macos") {
        "libkestrel_backend_cpu.dylib"
    } else {
        "libkestrel_backend_cpu.so"
    };
    target_dir.join("debug").join(library)
}

pub(crate) struct TempModelDir {
    path: PathBuf,
}

impl TempModelDir {
    pub(crate) fn with_fixture() -> Self {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let sequence = NEXT_TEMP_ID.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("kestrel-serve-http-e2e-{pid}-{nanos}-{sequence}"));
        fs::create_dir_all(&path).expect("create temporary model directory");
        let directory = Self { path };
        write_fixture(&directory.path);
        directory
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_fixture(dir: &Path) {
    write_config(dir);
    write_safetensors(&dir.join(MODEL_WEIGHTS_FILE), &deterministic_weights());
    fs::write(dir.join(TOKENIZER_FILE), tokenizer_json()).expect("write tokenizer.json");
    let tokenizer_config = serde_json::json!({"eos_token": UNK_TOKEN});
    fs::write(
        dir.join(TOKENIZER_CONFIG_FILE),
        tokenizer_config.to_string(),
    )
    .expect("write tokenizer_config.json");
}

fn write_config(dir: &Path) {
    let config = serde_json::json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": NUM_Q_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": MAX_POSITION_EMBEDDINGS,
        "rms_norm_eps": RMS_NORM_EPS,
        "rope_theta": ROPE_THETA,
        "tie_word_embeddings": true,
        "hidden_act": "silu",
        "eos_token_id": EOS_TOKEN_ID,
    });
    fs::write(dir.join(MODEL_CONFIG_FILE), config.to_string()).expect("write config.json");
}

fn tokenizer_json() -> Vec<u8> {
    let mut vocab = serde_json::Map::new();
    for id in 0..VOCAB_SIZE {
        vocab.insert(format!("t{id}"), serde_json::Value::from(id as u64));
    }
    serde_json::to_vec(&serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": UNK_TOKEN,
        },
    }))
    .expect("serialize tokenizer.json")
}

struct LayerWeights {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_bias: Vec<f32>,
    k_bias: Vec<f32>,
    v_bias: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

struct ModelWeights {
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
}

struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
        (self.state >> 32) as u32
    }

    fn next_signed_unit(&mut self) -> f32 {
        let unit = f64::from(self.next_u32()) / f64::from(u32::MAX);
        (unit * 2.0 - 1.0) as f32
    }

    fn weight(&mut self) -> f32 {
        self.next_signed_unit() * WEIGHT_SCALE
    }

    fn norm_weight(&mut self) -> f32 {
        1.0 + self.next_signed_unit() * NORM_PERTURB_SCALE
    }
}

fn deterministic_weights() -> ModelWeights {
    let mut rng = Lcg::new(DEFAULT_SEED);
    let embed = random_matrix(&mut rng, VOCAB_SIZE, HIDDEN_SIZE);
    let final_norm = random_norm(&mut rng, HIDDEN_SIZE);
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for _ in 0..NUM_LAYERS {
        layers.push(LayerWeights {
            input_norm: random_norm(&mut rng, HIDDEN_SIZE),
            post_attn_norm: random_norm(&mut rng, HIDDEN_SIZE),
            q_proj: random_matrix(&mut rng, HIDDEN_SIZE, HIDDEN_SIZE),
            k_proj: random_matrix(&mut rng, KV_DIM, HIDDEN_SIZE),
            v_proj: random_matrix(&mut rng, KV_DIM, HIDDEN_SIZE),
            o_proj: random_matrix(&mut rng, HIDDEN_SIZE, HIDDEN_SIZE),
            q_bias: random_vector(&mut rng, HIDDEN_SIZE),
            k_bias: random_vector(&mut rng, KV_DIM),
            v_bias: random_vector(&mut rng, KV_DIM),
            gate_proj: random_matrix(&mut rng, INTERMEDIATE_SIZE, HIDDEN_SIZE),
            up_proj: random_matrix(&mut rng, INTERMEDIATE_SIZE, HIDDEN_SIZE),
            down_proj: random_matrix(&mut rng, HIDDEN_SIZE, INTERMEDIATE_SIZE),
        });
    }
    ModelWeights {
        embed,
        final_norm,
        layers,
    }
}

fn random_matrix(rng: &mut Lcg, rows: usize, cols: usize) -> Vec<f32> {
    random_vector(rng, rows * cols)
}

fn random_vector(rng: &mut Lcg, width: usize) -> Vec<f32> {
    (0..width).map(|_| rng.weight()).collect()
}

fn random_norm(rng: &mut Lcg, width: usize) -> Vec<f32> {
    (0..width).map(|_| rng.norm_weight()).collect()
}

fn write_safetensors(path: &Path, weights: &ModelWeights) {
    let hidden = HIDDEN_SIZE as u64;
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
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
        push_layer_tensors(&mut header, &mut data, &prefix, layer);
    }
    let header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header)).expect("serialize header");
    let mut file = File::create(path).expect("create model.safetensors");
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(&header_bytes).expect("write header");
    file.write_all(&data).expect("write tensor data");
}

fn push_layer_tensors(
    header: &mut serde_json::Map<String, serde_json::Value>,
    data: &mut Vec<u8>,
    prefix: &str,
    layer: &LayerWeights,
) {
    let hidden = HIDDEN_SIZE as u64;
    let intermediate = INTERMEDIATE_SIZE as u64;
    let kv_dim = KV_DIM as u64;
    push_tensor(
        header,
        data,
        &format!("{prefix}.input_layernorm.weight"),
        &[hidden],
        &layer.input_norm,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.post_attention_layernorm.weight"),
        &[hidden],
        &layer.post_attn_norm,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.self_attn.q_proj.weight"),
        &[hidden, hidden],
        &layer.q_proj,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.self_attn.k_proj.weight"),
        &[kv_dim, hidden],
        &layer.k_proj,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.self_attn.v_proj.weight"),
        &[kv_dim, hidden],
        &layer.v_proj,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.self_attn.o_proj.weight"),
        &[hidden, hidden],
        &layer.o_proj,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.self_attn.q_proj.bias"),
        &[hidden],
        &layer.q_bias,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.self_attn.k_proj.bias"),
        &[kv_dim],
        &layer.k_bias,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.self_attn.v_proj.bias"),
        &[kv_dim],
        &layer.v_bias,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.mlp.gate_proj.weight"),
        &[intermediate, hidden],
        &layer.gate_proj,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.mlp.up_proj.weight"),
        &[intermediate, hidden],
        &layer.up_proj,
    );
    push_tensor(
        header,
        data,
        &format!("{prefix}.mlp.down_proj.weight"),
        &[hidden, intermediate],
        &layer.down_proj,
    );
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
