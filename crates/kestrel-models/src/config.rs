// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::ModelError;

const CONFIG_FILE_NAME: &str = "config.json";
const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
const DEFAULT_ROPE_THETA: f64 = 10000.0;
const DEFAULT_TIE_WORD_EMBEDDINGS: bool = false;
/// Activation accepted by the generic dense decoder; configs requesting any other
/// activation are rejected fail-closed.
const SUPPORTED_ACTIVATION: &str = "silu";

/// Generic dense decoder configuration shared by all model families.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    #[serde(alias = "vocabSize")]
    vocab_size: usize,
    #[serde(alias = "hiddenSize")]
    hidden_size: usize,
    #[serde(alias = "intermediateSize")]
    intermediate_size: usize,
    #[serde(alias = "numHiddenLayers")]
    num_hidden_layers: usize,
    #[serde(alias = "numAttentionHeads")]
    num_attention_heads: usize,
    #[serde(alias = "maxPositionEmbeddings")]
    max_position_embeddings: usize,
    #[serde(alias = "numKeyValueHeads")]
    num_key_value_heads: Option<usize>,
    #[serde(alias = "headDim")]
    head_dim: Option<usize>,
    #[serde(alias = "rmsNormEps")]
    rms_norm_eps: Option<f64>,
    #[serde(alias = "ropeTheta")]
    rope_theta: Option<f64>,
    #[serde(alias = "tieWordEmbeddings")]
    tie_word_embeddings: Option<bool>,
    #[serde(alias = "hiddenAct")]
    hidden_act: Option<String>,
    #[serde(alias = "useSlidingWindow")]
    use_sliding_window: Option<bool>,
    sliding_window: Option<Value>,
    rope_scaling: Option<Value>,
    rope_parameters: Option<Value>,
    num_local_experts: Option<u64>,
    num_experts: Option<u64>,
    num_experts_per_tok: Option<u64>,
    moe_intermediate_size: Option<u64>,
    decoder_sparse_step: Option<i64>,
    mlp_only_layers: Option<Vec<u64>>,
}

impl DenseConfig {
    pub fn from_json_str(json: &str) -> Result<Self, ModelError> {
        let raw: RawConfig = serde_json::from_str(json)
            .map_err(|error| ModelError::Config(format!("invalid config JSON: {error}")))?;
        Self::from_raw(raw)
    }

    pub fn from_file(path: &Path) -> Result<Self, ModelError> {
        let json = std::fs::read_to_string(path).map_err(|error| {
            ModelError::Config(format!(
                "failed to read config file {}: {error}",
                path.display()
            ))
        })?;
        Self::from_json_str(&json)
    }

    pub fn from_dir(dir: &Path) -> Result<Self, ModelError> {
        Self::from_file(&dir.join(CONFIG_FILE_NAME))
    }

    pub fn rotary_dim(&self) -> usize {
        self.head_dim
    }

    pub(crate) fn validate(&self) -> Result<(), ModelError> {
        require_positive(self.vocab_size, "vocab_size")?;
        require_positive(self.hidden_size, "hidden_size")?;
        require_positive(self.intermediate_size, "intermediate_size")?;
        require_positive(self.num_hidden_layers, "num_hidden_layers")?;
        require_positive(self.num_attention_heads, "num_attention_heads")?;
        require_positive(self.num_key_value_heads, "num_key_value_heads")?;
        require_positive(self.head_dim, "head_dim")?;
        require_positive(self.max_position_embeddings, "max_position_embeddings")?;
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(ModelError::Config(format!(
                "num_attention_heads {} must be divisible by num_key_value_heads {}",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(ModelError::Config(format!(
                "head_dim {} must be even for rotary embeddings",
                self.head_dim
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps < 0.0 {
            return Err(ModelError::Config(
                "rms_norm_eps must be finite and non-negative".to_string(),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(ModelError::Config(
                "rope_theta must be finite and positive".to_string(),
            ));
        }
        Ok(())
    }

    fn from_raw(raw: RawConfig) -> Result<Self, ModelError> {
        validate_supported_features(&raw)?;
        require_positive(raw.hidden_size, "hidden_size")?;
        require_positive(raw.num_attention_heads, "num_attention_heads")?;

        let num_key_value_heads = raw.num_key_value_heads.unwrap_or(raw.num_attention_heads);
        let head_dim = match raw.head_dim {
            Some(head_dim) => {
                require_positive(head_dim, "head_dim")?;
                head_dim
            }
            None => {
                if !raw.hidden_size.is_multiple_of(raw.num_attention_heads) {
                    return Err(ModelError::Config(format!(
                        "hidden_size {} is not divisible by num_attention_heads {}",
                        raw.hidden_size, raw.num_attention_heads
                    )));
                }
                raw.hidden_size / raw.num_attention_heads
            }
        };
        let eps = raw.rms_norm_eps.unwrap_or(DEFAULT_RMS_NORM_EPS);
        let rms_norm_eps = kestrel_weights::checked_f32(eps)
            .filter(|&v| v >= 0.0)
            .ok_or_else(|| {
                ModelError::Config(
                    "rms_norm_eps must be non-negative and representable in FP32".to_string(),
                )
            })?;
        let config = Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings: raw.max_position_embeddings,
            rms_norm_eps,
            rope_theta: raw.rope_theta.unwrap_or(DEFAULT_ROPE_THETA),
            tie_word_embeddings: raw
                .tie_word_embeddings
                .unwrap_or(DEFAULT_TIE_WORD_EMBEDDINGS),
        };
        config.validate()?;
        Ok(config)
    }
}

fn validate_supported_features(raw: &RawConfig) -> Result<(), ModelError> {
    if let Some(hidden_act) = &raw.hidden_act
        && hidden_act != SUPPORTED_ACTIVATION
    {
        return Err(ModelError::Unsupported(format!(
            "hidden_act '{hidden_act}' is not supported; expected '{SUPPORTED_ACTIVATION}'"
        )));
    }
    validate_no_rope_scaling(raw)?;
    validate_no_sliding_window(raw)?;
    validate_no_moe(raw)?;
    Ok(())
}

fn validate_no_rope_scaling(raw: &RawConfig) -> Result<(), ModelError> {
    let fields = [
        ("rope_scaling", raw.rope_scaling.as_ref()),
        ("rope_parameters", raw.rope_parameters.as_ref()),
    ];
    for (field, value) in fields {
        if value.is_some() {
            return Err(ModelError::Unsupported(format!(
                "rope scaling field '{field}' is not supported"
            )));
        }
    }
    Ok(())
}

fn validate_no_sliding_window(raw: &RawConfig) -> Result<(), ModelError> {
    if raw.use_sliding_window == Some(true) {
        return Err(ModelError::Unsupported(
            "sliding window attention (field 'use_sliding_window') is not supported".to_string(),
        ));
    }
    if raw.sliding_window.is_some() {
        return Err(ModelError::Unsupported(
            "sliding window attention (field 'sliding_window') is not supported".to_string(),
        ));
    }
    Ok(())
}

fn validate_no_moe(raw: &RawConfig) -> Result<(), ModelError> {
    let active_fields = [
        (
            "num_local_experts",
            raw.num_local_experts.is_some_and(|count| count > 0),
        ),
        (
            "num_experts",
            raw.num_experts.is_some_and(|count| count > 0),
        ),
        (
            "num_experts_per_tok",
            raw.num_experts_per_tok.is_some_and(|count| count > 0),
        ),
        (
            "moe_intermediate_size",
            raw.moe_intermediate_size.is_some_and(|size| size > 0),
        ),
        (
            "decoder_sparse_step",
            raw.decoder_sparse_step.is_some_and(|step| step != 0),
        ),
        (
            "mlp_only_layers",
            raw.mlp_only_layers
                .as_ref()
                .is_some_and(|layers| !layers.is_empty()),
        ),
    ];
    if let Some((field, _)) = active_fields.iter().find(|(_, active)| *active) {
        return Err(ModelError::Unsupported(format!(
            "MoE config field '{field}' is not supported"
        )));
    }
    Ok(())
}

fn require_positive(value: usize, name: &str) -> Result<(), ModelError> {
    if value == 0 {
        return Err(ModelError::Config(format!(
            "{name} must be positive, got 0"
        )));
    }
    Ok(())
}
