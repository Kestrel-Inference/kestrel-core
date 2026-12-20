// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use kestrel_weights::WeightReader;

use crate::config::DraftConfig;
use crate::error::DraftError;

pub struct ConvWeights {
    pub kernel_projection: Vec<f32>,
    pub base_kernel: Vec<f32>,
}

pub struct AttentionWeights {
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub struct MlpWeights {
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

pub struct LayerWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub attention: AttentionWeights,
    pub attention_conv: ConvWeights,
    pub mlp: MlpWeights,
    pub mlp_conv: ConvWeights,
}

pub struct DraftWeights {
    pub fc: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    pub norm: Vec<f32>,
    pub selector_hidden_projection: Vec<f32>,
    pub predecessor_codebook: Vec<f32>,
    pub successor_codebook: Vec<f32>,
    pub layers: Vec<LayerWeights>,
}

impl DraftWeights {
    pub fn load(model_dir: &Path, config: &DraftConfig) -> Result<Self, DraftError> {
        let reader = WeightReader::open(model_dir)?;
        Self::from_reader(&reader, config)
    }

    pub fn from_reader(reader: &WeightReader, config: &DraftConfig) -> Result<Self, DraftError> {
        let hidden = config.hidden_size;
        let taps = config.num_taps();
        let rank = config.selector_rank;
        let vocab = config.vocab_size;

        let fc = read_tensor(reader, "fc.weight", &[hidden, taps * hidden])?;
        let hidden_norm = read_tensor(reader, "hidden_norm.weight", &[hidden])?;
        let norm = read_tensor(reader, "norm.weight", &[hidden])?;
        let selector_hidden_projection = read_tensor(
            reader,
            "candidate_selector.hidden_projection.weight",
            &[rank, hidden],
        )?;
        let predecessor_codebook = read_tensor(
            reader,
            "candidate_selector.predecessor_codebook",
            &[vocab, rank],
        )?;
        let successor_codebook = read_tensor(
            reader,
            "candidate_selector.successor_codebook",
            &[vocab, rank],
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_index in 0..config.num_hidden_layers {
            layers.push(load_layer(reader, config, layer_index)?);
        }

        let weights = Self {
            fc,
            hidden_norm,
            norm,
            selector_hidden_projection,
            predecessor_codebook,
            successor_codebook,
            layers,
        };
        weights.validate(config)?;
        Ok(weights)
    }

    pub fn validate(&self, config: &DraftConfig) -> Result<(), DraftError> {
        let hidden = config.hidden_size;
        let taps = config.num_taps();
        let rank = config.selector_rank;
        let vocab = config.vocab_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let head_dim = config.head_dim;
        let intermediate = config.intermediate_size;
        let conv_width = 2 * config.conv_kernel_size * config.num_conv_groups();
        let conv_kernel_shape = [2, config.conv_kernel_size, hidden];

        expect_len("fc.weight", self.fc.len(), &[hidden, taps * hidden])?;
        expect_len("hidden_norm.weight", self.hidden_norm.len(), &[hidden])?;
        expect_len("norm.weight", self.norm.len(), &[hidden])?;
        expect_len(
            "candidate_selector.hidden_projection.weight",
            self.selector_hidden_projection.len(),
            &[rank, hidden],
        )?;
        expect_len(
            "candidate_selector.predecessor_codebook",
            self.predecessor_codebook.len(),
            &[vocab, rank],
        )?;
        expect_len(
            "candidate_selector.successor_codebook",
            self.successor_codebook.len(),
            &[vocab, rank],
        )?;
        if self.layers.len() != config.num_hidden_layers {
            return Err(DraftError::Shape(format!(
                "expected {} layers of weights, got {}",
                config.num_hidden_layers,
                self.layers.len()
            )));
        }
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let prefix = format!("layers.{layer_index}");
            expect_len(
                &format!("{prefix}.input_layernorm.weight"),
                layer.input_layernorm.len(),
                &[hidden],
            )?;
            expect_len(
                &format!("{prefix}.post_attention_layernorm.weight"),
                layer.post_attention_layernorm.len(),
                &[hidden],
            )?;
            expect_len(
                &format!("{prefix}.self_attn.q_proj.weight"),
                layer.attention.q_proj.len(),
                &[q_dim, hidden],
            )?;
            expect_len(
                &format!("{prefix}.self_attn.k_proj.weight"),
                layer.attention.k_proj.len(),
                &[kv_dim, hidden],
            )?;
            expect_len(
                &format!("{prefix}.self_attn.v_proj.weight"),
                layer.attention.v_proj.len(),
                &[kv_dim, hidden],
            )?;
            expect_len(
                &format!("{prefix}.self_attn.o_proj.weight"),
                layer.attention.o_proj.len(),
                &[hidden, q_dim],
            )?;
            expect_len(
                &format!("{prefix}.self_attn.q_norm.weight"),
                layer.attention.q_norm.len(),
                &[head_dim],
            )?;
            expect_len(
                &format!("{prefix}.self_attn.k_norm.weight"),
                layer.attention.k_norm.len(),
                &[head_dim],
            )?;
            expect_len(
                &format!("{prefix}.mlp.gate_proj.weight"),
                layer.mlp.gate_proj.len(),
                &[intermediate, hidden],
            )?;
            expect_len(
                &format!("{prefix}.mlp.up_proj.weight"),
                layer.mlp.up_proj.len(),
                &[intermediate, hidden],
            )?;
            expect_len(
                &format!("{prefix}.mlp.down_proj.weight"),
                layer.mlp.down_proj.len(),
                &[hidden, intermediate],
            )?;
            expect_len(
                &format!("{prefix}.attention_conv.kernel_projection.weight"),
                layer.attention_conv.kernel_projection.len(),
                &[conv_width, hidden],
            )?;
            expect_len(
                &format!("{prefix}.attention_conv.base_kernel"),
                layer.attention_conv.base_kernel.len(),
                &conv_kernel_shape,
            )?;
            expect_len(
                &format!("{prefix}.mlp_conv.kernel_projection.weight"),
                layer.mlp_conv.kernel_projection.len(),
                &[conv_width, hidden],
            )?;
            expect_len(
                &format!("{prefix}.mlp_conv.base_kernel"),
                layer.mlp_conv.base_kernel.len(),
                &conv_kernel_shape,
            )?;
        }
        Ok(())
    }
}

fn load_layer(
    reader: &WeightReader,
    config: &DraftConfig,
    layer_index: usize,
) -> Result<LayerWeights, DraftError> {
    let prefix = format!("layers.{layer_index}");
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let head_dim = config.head_dim;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let conv_width = 2 * config.conv_kernel_size * config.num_conv_groups();
    let conv_kernel_shape = [2, config.conv_kernel_size, hidden];

    let input_layernorm = read_tensor(
        reader,
        &format!("{prefix}.input_layernorm.weight"),
        &[hidden],
    )?;
    let post_attention_layernorm = read_tensor(
        reader,
        &format!("{prefix}.post_attention_layernorm.weight"),
        &[hidden],
    )?;
    let attention = AttentionWeights {
        q_proj: read_tensor(
            reader,
            &format!("{prefix}.self_attn.q_proj.weight"),
            &[q_dim, hidden],
        )?,
        k_proj: read_tensor(
            reader,
            &format!("{prefix}.self_attn.k_proj.weight"),
            &[kv_dim, hidden],
        )?,
        v_proj: read_tensor(
            reader,
            &format!("{prefix}.self_attn.v_proj.weight"),
            &[kv_dim, hidden],
        )?,
        o_proj: read_tensor(
            reader,
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[hidden, q_dim],
        )?,
        q_norm: read_tensor(
            reader,
            &format!("{prefix}.self_attn.q_norm.weight"),
            &[head_dim],
        )?,
        k_norm: read_tensor(
            reader,
            &format!("{prefix}.self_attn.k_norm.weight"),
            &[head_dim],
        )?,
    };
    let attention_conv = load_conv(
        reader,
        &format!("{prefix}.attention_conv"),
        conv_width,
        hidden,
        &conv_kernel_shape,
    )?;
    let mlp = MlpWeights {
        gate_proj: read_tensor(
            reader,
            &format!("{prefix}.mlp.gate_proj.weight"),
            &[intermediate, hidden],
        )?,
        up_proj: read_tensor(
            reader,
            &format!("{prefix}.mlp.up_proj.weight"),
            &[intermediate, hidden],
        )?,
        down_proj: read_tensor(
            reader,
            &format!("{prefix}.mlp.down_proj.weight"),
            &[hidden, intermediate],
        )?,
    };
    let mlp_conv = load_conv(
        reader,
        &format!("{prefix}.mlp_conv"),
        conv_width,
        hidden,
        &conv_kernel_shape,
    )?;
    Ok(LayerWeights {
        input_layernorm,
        post_attention_layernorm,
        attention,
        attention_conv,
        mlp,
        mlp_conv,
    })
}

fn load_conv(
    reader: &WeightReader,
    prefix: &str,
    conv_width: usize,
    hidden: usize,
    kernel_shape: &[usize; 3],
) -> Result<ConvWeights, DraftError> {
    Ok(ConvWeights {
        kernel_projection: read_tensor(
            reader,
            &format!("{prefix}.kernel_projection.weight"),
            &[conv_width, hidden],
        )?,
        base_kernel: read_tensor(reader, &format!("{prefix}.base_kernel"), kernel_shape)?,
    })
}

fn read_tensor(
    reader: &WeightReader,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, DraftError> {
    let actual_shape = reader.shape(name)?;
    let matches = actual_shape.len() == expected_shape.len()
        && actual_shape
            .iter()
            .zip(expected_shape.iter())
            .all(|(&actual, &expected)| actual == expected as u64);
    if !matches {
        return Err(DraftError::Shape(format!(
            "tensor '{name}' has shape {actual_shape:?}, expected {expected_shape:?}"
        )));
    }
    let values = reader.read_f32(name)?;
    let expected_len = expected_shape.iter().product::<usize>();
    if values.len() != expected_len {
        return Err(DraftError::Shape(format!(
            "tensor '{name}' decoded {} values, expected {expected_len}",
            values.len()
        )));
    }
    Ok(values)
}

fn expect_len(name: &str, actual: usize, expected_shape: &[usize]) -> Result<(), DraftError> {
    let expected = expected_shape.iter().product::<usize>();
    if actual != expected {
        return Err(DraftError::Shape(format!(
            "weight '{name}' has {actual} values, expected shape {expected_shape:?} ({expected} values)"
        )));
    }
    Ok(())
}
