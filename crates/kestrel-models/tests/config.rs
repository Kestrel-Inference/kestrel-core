// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use kestrel_models::{DenseConfig, ModelError};
use serde_json::{Value, json};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-models-test-{}-{counter}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn base_value() -> Value {
    json!({
        "vocab_size": 32000,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "max_position_embeddings": 4096,
    })
}

fn parse(value: &Value) -> Result<DenseConfig, ModelError> {
    DenseConfig::from_json_str(&value.to_string())
}

fn assert_config_error(result: Result<DenseConfig, ModelError>) {
    assert!(
        matches!(result, Err(ModelError::Config(_))),
        "expected config error, got {result:?}"
    );
}

fn assert_unsupported(result: Result<DenseConfig, ModelError>) {
    assert!(
        matches!(result, Err(ModelError::Unsupported(_))),
        "expected unsupported error, got {result:?}"
    );
}

fn assert_unsupported_field(value: &Value, field: &str) {
    match parse(value) {
        Err(ModelError::Unsupported(message)) => assert!(
            message.contains(field),
            "unsupported message {message:?} should name field {field:?}"
        ),
        other => panic!("expected unsupported error naming {field:?}, got {other:?}"),
    }
}

#[test]
fn minimal_config_uses_hf_defaults() {
    let config = parse(&base_value()).expect("parse minimal config");
    assert_eq!(config.vocab_size, 32000);
    assert_eq!(config.hidden_size, 4096);
    assert_eq!(config.intermediate_size, 11008);
    assert_eq!(config.num_hidden_layers, 32);
    assert_eq!(config.num_attention_heads, 32);
    assert_eq!(config.num_key_value_heads, 32);
    assert_eq!(config.head_dim, 128);
    assert_eq!(config.max_position_embeddings, 4096);
    assert_eq!(config.rms_norm_eps, 1e-6_f32);
    assert_eq!(config.rope_theta, 10000.0);
    assert!(!config.tie_word_embeddings);
    assert_eq!(config.rotary_dim(), 128);
}

#[test]
fn explicit_fields_override_defaults() {
    let mut value = base_value();
    value["hidden_size"] = json!(2048);
    value["num_attention_heads"] = json!(32);
    value["num_key_value_heads"] = json!(4);
    value["head_dim"] = json!(128);
    value["rms_norm_eps"] = json!(1e-5);
    value["rope_theta"] = json!(1_000_000.0);
    value["tie_word_embeddings"] = json!(true);
    value["hidden_act"] = json!("silu");
    value["use_sliding_window"] = json!(false);
    value["sliding_window"] = Value::Null;
    value["architectures"] = json!(["CustomDenseForCausalLM"]);
    value["model_type"] = json!("custom_dense");

    let config = parse(&value).expect("parse explicit config");
    assert_eq!(config.hidden_size, 2048);
    assert_eq!(config.num_key_value_heads, 4);
    assert_eq!(config.head_dim, 128);
    assert_eq!(config.rms_norm_eps, 1e-5_f32);
    assert_eq!(config.rope_theta, 1_000_000.0);
    assert!(config.tie_word_embeddings);
    assert_eq!(config.rotary_dim(), 128);
}

#[test]
fn accepts_arbitrary_and_optional_model_type_and_architectures() {
    let cases = [
        (json!(["CustomDenseForCausalLM"]), json!("custom_dense")),
        (
            json!(["AnotherDenseModelForCausalLM"]),
            json!("another_dense"),
        ),
        (json!(["FutureArchForCausalLM"]), json!("future_arch")),
        (
            json!(["UnknownForCausalLM", "CustomForCausalLM"]),
            json!("custom"),
        ),
        (json!([]), json!("empty_architectures")),
    ];
    for (architectures, model_type) in cases {
        let mut value = base_value();
        value["architectures"] = architectures;
        value["model_type"] = model_type;
        parse(&value).expect("any valid generic dense config names are accepted");
    }

    let absent = base_value();
    parse(&absent).expect("model_type and architectures are optional");

    let mut null_names = base_value();
    null_names["architectures"] = Value::Null;
    null_names["model_type"] = Value::Null;
    parse(&null_names).expect("null model_type and architectures are accepted");
}

#[test]
fn accepts_camel_case_aliases() {
    let value = json!({
        "vocabSize": 100,
        "hiddenSize": 32,
        "intermediateSize": 64,
        "numHiddenLayers": 2,
        "numAttentionHeads": 4,
        "numKeyValueHeads": 2,
        "headDim": 8,
        "maxPositionEmbeddings": 128,
        "rmsNormEps": 1e-5,
        "ropeTheta": 500000.0,
        "tieWordEmbeddings": true,
    });
    let config = parse(&value).expect("parse camelCase config");
    assert_eq!(config.vocab_size, 100);
    assert_eq!(config.num_key_value_heads, 2);
    assert_eq!(config.head_dim, 8);
    assert_eq!(config.rms_norm_eps, 1e-5_f32);
    assert_eq!(config.rope_theta, 500000.0);
    assert!(config.tie_word_embeddings);
}

#[test]
fn rejects_missing_malformed_or_wrongly_typed_json() {
    for field in [
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "max_position_embeddings",
    ] {
        let mut value = base_value();
        value.as_object_mut().expect("object").remove(field);
        assert_config_error(parse(&value));
    }

    assert_config_error(DenseConfig::from_json_str("{"));
    assert_config_error(DenseConfig::from_json_str("[]"));
    assert_config_error(DenseConfig::from_json_str("null"));

    let mut wrong_type = base_value();
    wrong_type["vocab_size"] = json!("32000");
    assert_config_error(parse(&wrong_type));
}

#[test]
fn rejects_zero_dimensions() {
    for field in [
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "max_position_embeddings",
    ] {
        let mut value = base_value();
        value[field] = json!(0);
        assert_config_error(parse(&value));
    }

    let mut zero_kv = base_value();
    zero_kv["num_key_value_heads"] = json!(0);
    assert_config_error(parse(&zero_kv));

    let mut zero_head_dim = base_value();
    zero_head_dim["head_dim"] = json!(0);
    assert_config_error(parse(&zero_head_dim));

    let mut zero_heads = base_value();
    zero_heads["num_attention_heads"] = json!(0);
    zero_heads["hidden_size"] = json!(4096);
    assert_config_error(parse(&zero_heads));
}

#[test]
fn rejects_invalid_dimension_relations() {
    let mut not_divisible = base_value();
    not_divisible["hidden_size"] = json!(4097);
    assert_config_error(parse(&not_divisible));

    let mut kv_not_divisor = base_value();
    kv_not_divisor["num_key_value_heads"] = json!(5);
    assert_config_error(parse(&kv_not_divisor));

    let mut kv_larger_than_query = base_value();
    kv_larger_than_query["num_key_value_heads"] = json!(64);
    assert_config_error(parse(&kv_larger_than_query));

    let mut odd_head_dim = base_value();
    odd_head_dim["head_dim"] = json!(65);
    assert_config_error(parse(&odd_head_dim));

    let mut odd_derived_head_dim = base_value();
    odd_derived_head_dim["num_attention_heads"] = json!(16);
    odd_derived_head_dim["hidden_size"] = json!(100);
    assert_config_error(parse(&odd_derived_head_dim));
}

#[test]
fn rejects_invalid_scalar_parameters() {
    for theta in [0.0, -1.0] {
        let mut value = base_value();
        value["rope_theta"] = json!(theta);
        assert_config_error(parse(&value));
    }

    for eps in [-1e-6, -1.0, 1e-100, 1e100] {
        let mut value = base_value();
        value["rms_norm_eps"] = json!(eps);
        assert_config_error(parse(&value));
    }

    let mut zero_eps = base_value();
    zero_eps["rms_norm_eps"] = json!(0.0);
    parse(&zero_eps).expect("zero rms_norm_eps is allowed");
}

#[test]
fn rejects_unsupported_features() {
    let mut hidden_act = base_value();
    hidden_act["hidden_act"] = json!("gelu");
    assert_unsupported(parse(&hidden_act));

    let mut sliding = base_value();
    sliding["use_sliding_window"] = json!(true);
    sliding["sliding_window"] = json!(4096);
    assert_unsupported(parse(&sliding));

    let mut rope_scaling = base_value();
    rope_scaling["rope_scaling"] = json!({"type": "linear", "factor": 2.0});
    assert_unsupported(parse(&rope_scaling));
}

#[test]
fn rejects_non_null_rope_scaling_fields() {
    for field in ["rope_scaling", "rope_parameters"] {
        for value in [
            json!({"type": "linear", "factor": 2.0}),
            json!([1, 2]),
            json!("linear"),
            json!(2.0),
        ] {
            let mut config = base_value();
            config[field] = value;
            assert_unsupported_field(&config, field);
        }
        let mut null_config = base_value();
        null_config[field] = Value::Null;
        parse(&null_config).expect("null rope scaling field is accepted");
    }
}

#[test]
fn rejects_sliding_window_fields_unless_absent_or_null() {
    for value in [
        json!(4096),
        json!(0),
        json!("sliding"),
        json!({"window": 4}),
    ] {
        let mut config = base_value();
        config["sliding_window"] = value;
        assert_unsupported_field(&config, "sliding_window");
    }

    let mut use_sliding_window = base_value();
    use_sliding_window["use_sliding_window"] = json!(true);
    assert_unsupported_field(&use_sliding_window, "use_sliding_window");

    let mut null_config = base_value();
    null_config["sliding_window"] = Value::Null;
    null_config["use_sliding_window"] = json!(false);
    parse(&null_config).expect("null sliding_window and disabled flag are accepted");
}

#[test]
fn rejects_moe_config_fields_when_enabled() {
    let cases = [
        ("num_local_experts", json!(8)),
        ("num_experts", json!(8)),
        ("num_experts_per_tok", json!(2)),
        ("moe_intermediate_size", json!(1024)),
        ("decoder_sparse_step", json!(1)),
        ("decoder_sparse_step", json!(-1)),
        ("mlp_only_layers", json!([0, 1])),
    ];
    for (field, value) in cases {
        let mut config = base_value();
        config[field] = value;
        assert_unsupported_field(&config, field);
    }
}

#[test]
fn accepts_inactive_or_null_moe_fields() {
    let mut zero_config = base_value();
    for field in [
        "num_local_experts",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
    ] {
        zero_config[field] = json!(0);
    }
    zero_config["decoder_sparse_step"] = json!(0);
    zero_config["mlp_only_layers"] = json!([]);
    parse(&zero_config).expect("zero and empty MoE markers are accepted");

    let mut null_config = base_value();
    for field in [
        "num_local_experts",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "decoder_sparse_step",
        "mlp_only_layers",
        "rope_scaling",
        "rope_parameters",
        "sliding_window",
    ] {
        null_config[field] = Value::Null;
    }
    parse(&null_config).expect("null feature fields are accepted");
}

#[test]
fn accepts_biases_and_metadata_fields() {
    let value = json!({
        "architectures": ["CustomDenseForCausalLM"],
        "model_type": "custom_dense",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": false,
        "attention_bias": true,
        "mlp_bias": true,
        "use_cache": true,
        "torch_dtype": "bfloat16",
        "sliding_window": null,
        "rope_scaling": null,
    });
    let config = parse(&value).expect("generic dense config with biases parses");
    assert_eq!(config.vocab_size, 152064);
    assert_eq!(config.hidden_size, 3584);
    assert_eq!(config.num_key_value_heads, 4);
    assert_eq!(config.head_dim, 128);
    assert_eq!(config.rope_theta, 1_000_000.0);
    assert!(!config.tie_word_embeddings);
}

#[test]
fn from_file_and_from_dir_load_config() {
    let dir = TempDir::new();
    let json = base_value().to_string();
    let config_path = dir.path().join("config.json");
    fs::write(&config_path, &json).expect("write config");

    let expected = DenseConfig::from_json_str(&json).expect("parse reference config");
    assert_eq!(
        DenseConfig::from_dir(dir.path()).expect("load from dir"),
        expected
    );
    assert_eq!(
        DenseConfig::from_file(&config_path).expect("load from file"),
        expected
    );

    assert_config_error(DenseConfig::from_file(&dir.path().join("missing.json")));
    let empty_dir = TempDir::new();
    assert_config_error(DenseConfig::from_dir(empty_dir.path()));
}

#[test]
fn model_error_display_includes_kind() {
    assert_eq!(
        ModelError::Config("bad json".to_string()).to_string(),
        "model config error: bad json"
    );
    assert_eq!(
        ModelError::Weights("missing tensor".to_string()).to_string(),
        "model weight error: missing tensor"
    );
    assert_eq!(
        ModelError::Backend("device failed".to_string()).to_string(),
        "model backend error: device failed"
    );
    assert_eq!(
        ModelError::Unsupported("sliding window".to_string()).to_string(),
        "unsupported model feature: sliding window"
    );
    assert_eq!(
        ModelError::InvalidInput("empty tokens".to_string()).to_string(),
        "invalid forward input: empty tokens"
    );
}
