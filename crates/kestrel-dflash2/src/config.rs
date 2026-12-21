// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::error::DraftError;

pub const SUPPORTED_ARCHITECTURE: &str = "DFlash2DraftModel";

#[derive(Debug, Clone, PartialEq)]
pub struct DraftConfig {
    pub is_causal: bool,
    pub nvfp4: bool,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: i64,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
}

impl DraftConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, DraftError> {
        let path = dir.join("config.json");
        let text = fs::read_to_string(&path).map_err(|error| DraftError::Io {
            path: path.display().to_string(),
            message: error.to_string(),
        })?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(value: &str) -> Result<Self, DraftError> {
        let raw: RawConfig = serde_json::from_str(value)
            .map_err(|error| DraftError::Config(format!("invalid config JSON: {error}")))?;
        Self::from_raw(raw)
    }

    pub fn num_taps(&self) -> usize {
        self.target_layer_ids.len()
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn num_conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    fn from_raw(raw: RawConfig) -> Result<Self, DraftError> {
        validate_supported_features(&raw)?;
        let is_causal = raw
            .is_causal
            .ok_or_else(|| DraftError::Config("missing is_causal".into()))?;
        let nvfp4 = raw.quantization_config.is_some();

        let hidden_size = required_usize(raw.hidden_size, "hidden_size")?;
        let vocab_size = required_usize(raw.vocab_size, "vocab_size")?;
        let num_hidden_layers = required_usize(raw.num_hidden_layers, "num_hidden_layers")?;
        let num_attention_heads = required_usize(raw.num_attention_heads, "num_attention_heads")?;
        let num_key_value_heads = required_usize(raw.num_key_value_heads, "num_key_value_heads")?;
        let head_dim = required_usize(raw.head_dim, "head_dim")?;
        let intermediate_size = required_usize(raw.intermediate_size, "intermediate_size")?;
        let sliding_window = required_usize(raw.sliding_window, "sliding_window")?;
        let rms_norm_eps = required_f32(raw.rms_norm_eps, "rms_norm_eps")?;
        let rope_theta = required_f32(
            raw.rope_theta
                .or_else(|| raw.rope_parameters.as_ref()?.rope_theta),
            "rope_theta",
        )?;

        let dflash = raw
            .dflash_config
            .ok_or_else(|| DraftError::Config("missing config field: dflash_config".to_string()))?;
        let block_size = required_usize(dflash.block_size, "dflash_config.block_size")?;
        if let Some(top_level_block_size) = raw.block_size {
            let top_level_block_size = to_usize(top_level_block_size, "block_size")?;
            if top_level_block_size != block_size {
                return Err(DraftError::Config(format!(
                    "block_size mismatch: top-level {top_level_block_size} vs dflash_config {block_size}"
                )));
            }
        }

        let raw_target_layers = dflash.target_layer_ids.ok_or_else(|| {
            DraftError::Config("missing config field: dflash_config.target_layer_ids".to_string())
        })?;
        let mut target_layer_ids = Vec::with_capacity(raw_target_layers.len());
        for value in raw_target_layers {
            if value < 0 {
                return Err(DraftError::Config(
                    "dflash_config.target_layer_ids contains a negative id".to_string(),
                ));
            }
            target_layer_ids.push(usize::try_from(value).map_err(|_| {
                DraftError::Config("target layer id exceeds addressable size".to_string())
            })?);
        }
        if let Some(num_target_layers) = dflash.num_target_layers
            && to_usize(num_target_layers, "num_target_layers")? != target_layer_ids.len()
        {
            return Err(DraftError::Config(format!(
                "num_target_layers {num_target_layers} does not match target_layer_ids length {}",
                target_layer_ids.len()
            )));
        }

        let mask_token_id = dflash.mask_token_id.ok_or_else(|| {
            DraftError::Config("missing config field: dflash_config.mask_token_id".to_string())
        })?;
        let conv_kernel_size =
            required_usize(dflash.conv_kernel_size, "dflash_config.conv_kernel_size")?;
        let conv_group_size =
            required_usize(dflash.conv_group_size, "dflash_config.conv_group_size")?;
        let selector_rank = required_usize(dflash.selector_rank, "dflash_config.selector_rank")?;
        let selector_top_k = required_usize(dflash.selector_top_k, "dflash_config.selector_top_k")?;
        let output_multiplier = required_f32(
            dflash.output_multiplier.or((!is_causal).then_some(1.0)),
            "dflash_config.output_multiplier",
        )?;

        let config = Self {
            is_causal,
            nvfp4,
            hidden_size,
            vocab_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            sliding_window,
            block_size,
            target_layer_ids,
            mask_token_id,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            output_multiplier,
        };
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), DraftError> {
        require_positive(self.hidden_size, "hidden_size")?;
        require_positive(self.vocab_size, "vocab_size")?;
        require_positive(self.num_hidden_layers, "num_hidden_layers")?;
        require_positive(self.num_attention_heads, "num_attention_heads")?;
        require_positive(self.num_key_value_heads, "num_key_value_heads")?;
        require_positive(self.head_dim, "head_dim")?;
        require_positive(self.intermediate_size, "intermediate_size")?;
        require_positive(self.sliding_window, "sliding_window")?;
        require_positive(self.conv_kernel_size, "conv_kernel_size")?;
        require_positive(self.conv_group_size, "conv_group_size")?;
        require_positive(self.selector_rank, "selector_rank")?;
        require_positive(self.selector_top_k, "selector_top_k")?;
        require_positive(self.block_size, "block_size")?;
        if self.block_size < 2 {
            return Err(DraftError::Config(
                "block_size must be at least 2 to produce draft predictions".to_string(),
            ));
        }
        if self.num_taps() == 0 {
            return Err(DraftError::Config(
                "target_layer_ids must contain at least one layer".to_string(),
            ));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(DraftError::Unsupported(
                "odd head_dim is not supported by full rotary embeddings".to_string(),
            ));
        }
        let width = self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| DraftError::Config("query width overflows".into()))?;
        if self.nvfp4
            && [width, self.hidden_size, self.intermediate_size]
                .iter()
                .any(|n| !n.is_multiple_of(16))
        {
            return Err(DraftError::Config(
                "NVFP4 input widths must be divisible by 16".into(),
            ));
        }
        if self.is_causal && width != self.hidden_size {
            return Err(DraftError::Config(format!(
                "hidden_size {} does not equal num_attention_heads {} * head_dim {}",
                self.hidden_size, self.num_attention_heads, self.head_dim
            )));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(DraftError::Config(format!(
                "num_attention_heads {} is not divisible by num_key_value_heads {}",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if !self.hidden_size.is_multiple_of(self.conv_group_size) {
            return Err(DraftError::Config(format!(
                "hidden_size {} is not divisible by conv_group_size {}",
                self.hidden_size, self.conv_group_size
            )));
        }
        if self.conv_kernel_size > self.block_size {
            return Err(DraftError::Unsupported(format!(
                "conv_kernel_size {} exceeds block_size {}",
                self.conv_kernel_size, self.block_size
            )));
        }
        if self.selector_top_k > self.vocab_size {
            return Err(DraftError::Config(format!(
                "selector_top_k {} exceeds vocab_size {}",
                self.selector_top_k, self.vocab_size
            )));
        }
        if !usize::try_from(self.mask_token_id).is_ok_and(|id| id < self.vocab_size) {
            return Err(DraftError::Config(format!(
                "mask_token_id {} is outside vocab_size {}",
                self.mask_token_id, self.vocab_size
            )));
        }
        require_finite_positive(self.rms_norm_eps, "rms_norm_eps")?;
        require_finite_positive(self.rope_theta, "rope_theta")?;
        if !self.output_multiplier.is_finite() {
            return Err(DraftError::Config(
                "output_multiplier must be finite".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    hidden_size: Option<u64>,
    vocab_size: Option<u64>,
    num_hidden_layers: Option<u64>,
    num_attention_heads: Option<u64>,
    num_key_value_heads: Option<u64>,
    head_dim: Option<u64>,
    intermediate_size: Option<u64>,
    rms_norm_eps: Option<f64>,
    rope_theta: Option<f64>,
    sliding_window: Option<u64>,
    block_size: Option<u64>,
    model_type: Option<String>,
    quantization_config: Option<Quantization>,
    is_causal: Option<bool>,
    use_gemma_norm: Option<bool>,
    is_neox_style: Option<bool>,
    rope_is_neox_style: Option<bool>,
    partial_rotary_factor: Option<f64>,
    attention_bias: Option<bool>,
    hidden_act: Option<String>,
    rope_scaling: Option<RawRopeScaling>,
    rope_parameters: Option<RawRopeScaling>,
    dflash_config: Option<RawDflashConfig>,
    architectures: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct Quantization {
    quant_method: String,
    quant_algo: String,
    group_size: u64,
    kv_cache_quant_algo: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawRopeScaling {
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    rope_type: Option<String>,
    use_fope: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RawDflashConfig {
    block_size: Option<u64>,
    target_layer_ids: Option<Vec<i64>>,
    num_target_layers: Option<u64>,
    mask_token_id: Option<i64>,
    attention_mode: Option<String>,
    conv_kernel_size: Option<u64>,
    conv_group_size: Option<u64>,
    selector_rank: Option<u64>,
    selector_top_k: Option<u64>,
    output_multiplier: Option<f64>,
    final_logit_softcapping: Option<f64>,
    projector_type: Option<String>,
    attention_sink_bias: Option<bool>,
    attention_value_scale: Option<f64>,
}

fn validate_supported_features(raw: &RawConfig) -> Result<(), DraftError> {
    let block = raw.is_causal == Some(false);
    if block && (raw.model_type.as_deref() != Some("qwen3") || raw.architectures.is_none()) {
        return Err(DraftError::Unsupported(
            "block attention requires a qwen3 DFlash2 checkpoint".into(),
        ));
    }
    if let Some(q) = &raw.quantization_config
        && (q.quant_method != "modelopt"
            || q.quant_algo != "W4A16_NVFP4"
            || q.group_size != 16
            || q.kv_cache_quant_algo.is_some())
    {
        return Err(DraftError::Unsupported(
            "unsupported draft quantization".into(),
        ));
    }
    if raw.use_gemma_norm == Some(true) {
        return Err(DraftError::Unsupported(
            "use_gemma_norm=true is not supported".to_string(),
        ));
    }
    let neox_style = raw.is_neox_style.or(raw.rope_is_neox_style);
    if raw.is_neox_style == Some(false) || raw.rope_is_neox_style == Some(false) {
        return Err(DraftError::Unsupported(
            "non-NeoX rotary embedding is not supported".to_string(),
        ));
    }
    if !block && neox_style != Some(true) {
        return Err(DraftError::Config(
            "missing config field: is_neox_style/rope_is_neox_style".to_string(),
        ));
    }
    if let Some(factor) = raw.partial_rotary_factor
        && factor.to_bits() != 1.0_f64.to_bits()
    {
        return Err(DraftError::Unsupported(format!(
            "partial_rotary_factor={factor} is not supported"
        )));
    }
    if raw.attention_bias == Some(true) {
        return Err(DraftError::Unsupported(
            "attention_bias=true is not supported".to_string(),
        ));
    }
    if let Some(activation) = &raw.hidden_act
        && activation != "silu"
    {
        return Err(DraftError::Unsupported(format!(
            "hidden_act={activation:?} is not supported"
        )));
    }
    if let Some(architectures) = &raw.architectures
        && !architectures
            .iter()
            .any(|name| name == SUPPORTED_ARCHITECTURE)
    {
        return Err(DraftError::Unsupported(format!(
            "architectures {architectures:?} do not include {SUPPORTED_ARCHITECTURE}"
        )));
    }
    validate_rope_scaling(raw.rope_scaling.as_ref(), raw.rope_theta)?;
    validate_rope_scaling(raw.rope_parameters.as_ref(), raw.rope_theta)?;

    let dflash = raw
        .dflash_config
        .as_ref()
        .ok_or_else(|| DraftError::Config("missing config field: dflash_config".to_string()))?;
    match dflash.attention_mode.as_deref() {
        Some("gqa") => {}
        None if block => {}
        Some(other) => {
            return Err(DraftError::Unsupported(format!(
                "attention_mode={other:?} is not supported"
            )));
        }
        None => {
            return Err(DraftError::Config(
                "missing config field: dflash_config.attention_mode".to_string(),
            ));
        }
    }
    if dflash.final_logit_softcapping.is_some() {
        return Err(DraftError::Unsupported(
            "final_logit_softcapping is not supported".to_string(),
        ));
    }
    if dflash.projector_type.is_some() {
        return Err(DraftError::Unsupported(
            "projector_type is not supported".to_string(),
        ));
    }
    if dflash.attention_sink_bias == Some(true) {
        return Err(DraftError::Unsupported(
            "attention_sink_bias=true is not supported".to_string(),
        ));
    }
    if dflash.attention_value_scale.is_some() {
        return Err(DraftError::Unsupported(
            "attention_value_scale is not supported".to_string(),
        ));
    }
    Ok(())
}

fn validate_rope_scaling(
    scaling: Option<&RawRopeScaling>,
    rope_theta: Option<f64>,
) -> Result<(), DraftError> {
    let Some(scaling) = scaling else {
        return Ok(());
    };
    if let Some(rope_type) = &scaling.rope_type
        && rope_type != "default"
    {
        return Err(DraftError::Unsupported(format!(
            "rope_type={rope_type:?} is not supported"
        )));
    }
    if scaling.use_fope == Some(true) {
        return Err(DraftError::Unsupported(
            "use_fope=true is not supported".to_string(),
        ));
    }
    if let Some(factor) = scaling.partial_rotary_factor
        && factor.to_bits() != 1.0_f64.to_bits()
    {
        return Err(DraftError::Unsupported(format!(
            "rope partial_rotary_factor={factor} is not supported"
        )));
    }
    if let (Some(scaling_theta), Some(theta)) = (scaling.rope_theta, rope_theta)
        && scaling_theta.to_bits() != theta.to_bits()
    {
        return Err(DraftError::Config(format!(
            "rope_theta mismatch: top-level {theta} vs rope scaling {scaling_theta}"
        )));
    }
    Ok(())
}

fn required_u64(value: Option<u64>, field: &str) -> Result<u64, DraftError> {
    value.ok_or_else(|| DraftError::Config(format!("missing config field: {field}")))
}

fn to_usize(value: u64, field: &str) -> Result<usize, DraftError> {
    usize::try_from(value)
        .map_err(|_| DraftError::Config(format!("config field {field} exceeds addressable size")))
}

fn required_usize(value: Option<u64>, field: &str) -> Result<usize, DraftError> {
    to_usize(required_u64(value, field)?, field)
}

fn required_f32(value: Option<f64>, field: &str) -> Result<f32, DraftError> {
    let raw = value.ok_or_else(|| DraftError::Config(format!("missing config field: {field}")))?;
    kestrel_weights::checked_f32(raw).ok_or_else(|| {
        DraftError::Config(format!("config field {field} is outside the FP32 range"))
    })
}

fn require_positive(value: usize, field: &str) -> Result<(), DraftError> {
    if value == 0 {
        return Err(DraftError::Config(format!(
            "config field {field} must be positive"
        )));
    }
    Ok(())
}

fn require_finite_positive(value: f32, field: &str) -> Result<(), DraftError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(DraftError::Config(format!(
            "config field {field} must be finite and positive"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn base_config() -> Value {
        json!({
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "intermediate_size": 6144,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000,
            "sliding_window": 2048,
            "block_size": 8,
            "is_causal": true,
            "use_gemma_norm": false,
            "is_neox_style": true,
            "rope_is_neox_style": true,
            "partial_rotary_factor": 1.0,
            "attention_bias": false,
            "hidden_act": "silu",
            "rope_scaling": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 1.0,
                "rope_type": "default",
                "use_fope": false
            },
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "num_target_layers": null,
                "mask_token_id": 248077,
                "attention_mode": "gqa",
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "output_multiplier": 1.0,
                "final_logit_softcapping": null,
                "projector_type": null,
                "attention_sink_bias": false,
                "attention_value_scale": null
            }
        })
    }

    fn parse(value: &Value) -> Result<DraftConfig, DraftError> {
        DraftConfig::from_json_str(&value.to_string())
    }

    #[test]
    fn overflowing_attention_width_is_a_config_error() {
        let mut value = base_config();
        value["num_attention_heads"] = json!(usize::MAX - 1);
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));
    }

    #[test]
    fn parses_official_geometry() {
        let config = parse(&base_config()).expect("parse config");
        assert_eq!(config.hidden_size, 2048);
        assert_eq!(config.vocab_size, 248320);
        assert_eq!(config.num_hidden_layers, 5);
        assert_eq!(config.num_attention_heads, 16);
        assert_eq!(config.num_key_value_heads, 2);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.intermediate_size, 6144);
        assert_eq!(config.rms_norm_eps, 1e-6);
        assert_eq!(config.rope_theta, 1.0e7);
        assert_eq!(config.sliding_window, 2048);
        assert_eq!(config.block_size, 8);
        assert_eq!(config.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(config.mask_token_id, 248077);
        assert_eq!(config.conv_kernel_size, 2);
        assert_eq!(config.conv_group_size, 16);
        assert_eq!(config.selector_rank, 256);
        assert_eq!(config.selector_top_k, 16);
        assert_eq!(config.output_multiplier, 1.0);
        assert_eq!(config.q_dim(), 2048);
        assert_eq!(config.kv_dim(), 256);
        assert_eq!(config.num_conv_groups(), 128);
        assert_eq!(config.num_taps(), 5);
    }

    #[test]
    fn rejects_unsupported_features() {
        let mut cases = Vec::new();

        let mut value = base_config();
        value["is_causal"] = json!(false);
        cases.push(value);

        let mut value = base_config();
        value["use_gemma_norm"] = json!(true);
        cases.push(value);

        let mut value = base_config();
        value["is_neox_style"] = json!(false);
        cases.push(value);

        let mut value = base_config();
        value["partial_rotary_factor"] = json!(0.5);
        cases.push(value);

        let mut value = base_config();
        value["attention_bias"] = json!(true);
        cases.push(value);

        let mut value = base_config();
        value["hidden_act"] = json!("gelu");
        cases.push(value);

        let mut value = base_config();
        value["architectures"] = json!(["OtherModel"]);
        cases.push(value);

        let mut value = base_config();
        value["dflash_config"]["attention_mode"] = json!("mla");
        cases.push(value);

        let mut value = base_config();
        value["dflash_config"]["final_logit_softcapping"] = json!(30.0);
        cases.push(value);

        let mut value = base_config();
        value["dflash_config"]["projector_type"] = json!("linear");
        cases.push(value);

        let mut value = base_config();
        value["dflash_config"]["attention_sink_bias"] = json!(true);
        cases.push(value);

        let mut value = base_config();
        value["dflash_config"]["attention_value_scale"] = json!(0.5);
        cases.push(value);

        for value in cases {
            assert!(
                matches!(parse(&value), Err(DraftError::Unsupported(_))),
                "expected unsupported error for {value}"
            );
        }
    }

    #[test]
    fn output_multiplier_preserves_explicit_zero_and_rejects_underflow() {
        let mut config = base_config();
        config["dflash_config"]["output_multiplier"] = serde_json::json!(0.0);
        assert_eq!(
            parse(&config).expect("explicit zero").output_multiplier,
            0.0
        );
        config["dflash_config"]["output_multiplier"] = serde_json::json!(1e-100);
        assert!(parse(&config).is_err());
    }

    #[test]
    fn rejects_invalid_geometry_and_missing_fields() {
        let mut value = base_config();
        value["hidden_size"] = json!(2049);
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));

        let mut value = base_config();
        value["block_size"] = json!(4);
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));

        let mut value = base_config();
        value["dflash_config"]["target_layer_ids"] = json!([]);
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));

        let mut value = base_config();
        value["dflash_config"]["target_layer_ids"] = json!([19, -1]);
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));

        let mut value = base_config();
        value["dflash_config"]["selector_top_k"] = json!(999999);
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));

        let mut value = base_config();
        value["dflash_config"]["mask_token_id"] = json!(-1);
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));

        let mut value = base_config();
        value["dflash_config"]["conv_group_size"] = json!(0);
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));

        let mut value = base_config();
        value.as_object_mut().expect("object").remove("hidden_size");
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));

        let mut value = base_config();
        value
            .as_object_mut()
            .expect("object")
            .remove("dflash_config");
        assert!(matches!(parse(&value), Err(DraftError::Config(_))));
    }

    #[test]
    fn rejects_invalid_json() {
        assert!(matches!(
            DraftConfig::from_json_str("{"),
            Err(DraftError::Config(_))
        ));
        assert!(matches!(
            DraftConfig::from_json_str("[]"),
            Err(DraftError::Config(_))
        ));
    }

    #[test]
    fn parses_block_attention_with_projected_queries_and_packed_weights() {
        let value = json!({
            "architectures":["DFlash2DraftModel"],"model_type":"qwen3","is_causal":false,
            "hidden_size":6656,"vocab_size":202048,"num_hidden_layers":5,
            "num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
            "intermediate_size":19968,"rms_norm_eps":1e-5,"sliding_window":2048,
            "rope_parameters":{"rope_theta":500000.0,"rope_type":"default"},
            "quantization_config":{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16},
            "dflash_config":{"block_size":16,"mask_token_id":201818,"target_layer_ids":[1,13,25,37,49],
            "conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}
        });
        let c = parse(&value).unwrap();
        assert!(!c.is_causal && c.nvfp4);
        assert_eq!(c.q_dim(), 4096);
        assert_eq!(c.rope_theta, 500000.0);
        assert_eq!(c.output_multiplier, 1.0);
        let mut unaligned = c.clone();
        unaligned.intermediate_size += 1;
        assert!(unaligned.validate().is_err());
        let mut bad = value;
        bad["quantization_config"]["group_size"] = json!(32);
        assert!(parse(&bad).is_err());
    }
}
