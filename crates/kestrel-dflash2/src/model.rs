// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use crate::attention::{AttentionArgs, AttentionTrace, gqa_attention};
use crate::config::DraftConfig;
use crate::conv::{ConvDims, conv_finish, conv_prepare};
use crate::error::DraftError;
use crate::ops::{linear, rmsnorm, silu};
use crate::selector::{
    SamplingParams, SelectorInput, SelectorOutput, SelectorSpec, SelectorWeights, select,
};
use crate::weights::DraftWeights;

#[derive(Debug, Clone)]
pub enum DraftContextInput<'a> {
    Taps(&'a [f32]),
    Projected(&'a [f32]),
}

#[derive(Debug, Clone)]
pub struct DraftBlockInput<'a> {
    pub context: DraftContextInput<'a>,
    pub context_positions: &'a [i64],
    pub block_embeddings: &'a [f32],
    pub block_positions: &'a [i64],
}

#[derive(Debug, Clone, PartialEq)]
pub struct DraftBlockOutput {
    pub context_projected: Vec<f32>,
    pub hidden_prenorm: Vec<f32>,
    pub hidden: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerTrace {
    pub attention_conv_output: Vec<f32>,
    pub attention_before_finish: Vec<f32>,
    pub attention_after_finish: Vec<f32>,
    pub after_attention: Vec<f32>,
    pub mlp_conv_output: Vec<f32>,
    pub mlp_before_finish: Vec<f32>,
    pub mlp_after_finish: Vec<f32>,
    pub hidden: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ForwardTrace {
    pub layers: Vec<LayerTrace>,
    pub layer0_attention: Option<AttentionTrace>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TopKResult {
    pub ids: Vec<i64>,
    pub logits: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DraftProposal {
    pub block: DraftBlockOutput,
    pub selector: SelectorOutput,
}

struct ProjectedContext {
    projected: Vec<f32>,
    active_indices: Vec<usize>,
    active_rows: Vec<f32>,
}

pub struct DraftModel {
    config: DraftConfig,
    weights: DraftWeights,
}

impl DraftModel {
    pub fn new(config: DraftConfig, weights: DraftWeights) -> Result<Self, DraftError> {
        config.validate()?;
        weights.validate(&config)?;
        Ok(Self { config, weights })
    }

    pub fn load(model_dir: &Path) -> Result<Self, DraftError> {
        let config = DraftConfig::from_dir(model_dir)?;
        let weights = DraftWeights::load(model_dir, &config)?;
        Self::new(config, weights)
    }

    pub fn config(&self) -> &DraftConfig {
        &self.config
    }

    pub fn weights(&self) -> &DraftWeights {
        &self.weights
    }

    pub fn context_projected(
        &self,
        context_taps: &[f32],
        num_tokens: usize,
    ) -> Result<Vec<f32>, DraftError> {
        let context = self.project_context_taps(context_taps, num_tokens)?;
        Ok(context.projected)
    }

    pub fn forward(&self, input: &DraftBlockInput<'_>) -> Result<DraftBlockOutput, DraftError> {
        let (output, _) = self.run_forward(input, false)?;
        Ok(output)
    }

    pub fn forward_traced(
        &self,
        input: &DraftBlockInput<'_>,
    ) -> Result<(DraftBlockOutput, ForwardTrace), DraftError> {
        self.run_forward(input, true)
    }

    pub fn select_candidates(
        &self,
        input: &SelectorInput<'_>,
        sampling: &SamplingParams<'_>,
    ) -> Result<SelectorOutput, DraftError> {
        let spec = SelectorSpec {
            hidden_size: self.config.hidden_size,
            rank: self.config.selector_rank,
            top_k: self.config.selector_top_k,
            vocab_size: self.config.vocab_size,
            output_multiplier: self.config.output_multiplier,
        };
        let weights = SelectorWeights {
            hidden_projection: &self.weights.selector_hidden_projection,
            predecessor_codebook: &self.weights.predecessor_codebook,
            successor_codebook: &self.weights.successor_codebook,
        };
        select(&weights, &spec, input, sampling)
    }

    pub fn propose_with_topk(
        &self,
        input: &DraftBlockInput<'_>,
        anchor_token_id: i64,
        topk: &TopKResult,
        sampling: &SamplingParams<'_>,
    ) -> Result<DraftProposal, DraftError> {
        let block = self.forward(input)?;
        let selector = self.select_from_block(&block, anchor_token_id, topk, sampling)?;
        Ok(DraftProposal { block, selector })
    }

    pub fn propose<F>(
        &self,
        input: &DraftBlockInput<'_>,
        anchor_token_id: i64,
        sampling: &SamplingParams<'_>,
        topk_provider: F,
    ) -> Result<DraftProposal, DraftError>
    where
        F: FnOnce(&[f32], usize) -> Result<TopKResult, DraftError>,
    {
        let block = self.forward(input)?;
        let hidden = self.config.hidden_size;
        let rows = self.config.block_size - 1;
        let hidden_rows = &block.hidden[hidden..];
        let topk = topk_provider(hidden_rows, rows)?;
        let selector = self.select_from_block(&block, anchor_token_id, &topk, sampling)?;
        Ok(DraftProposal { block, selector })
    }

    fn select_from_block(
        &self,
        block: &DraftBlockOutput,
        anchor_token_id: i64,
        topk: &TopKResult,
        sampling: &SamplingParams<'_>,
    ) -> Result<SelectorOutput, DraftError> {
        let hidden = self.config.hidden_size;
        let hidden_rows = &block.hidden[hidden..];
        self.select_candidates(
            &SelectorInput {
                hidden_rows,
                topk_ids: &topk.ids,
                topk_logits: &topk.logits,
                anchor_token_id,
            },
            sampling,
        )
    }

    fn run_forward(
        &self,
        input: &DraftBlockInput<'_>,
        capture_trace: bool,
    ) -> Result<(DraftBlockOutput, ForwardTrace), DraftError> {
        let hidden_size = self.config.hidden_size;
        let rows = self.config.block_size;
        let context = self.prepare_context(input)?;
        let conv_dims = ConvDims::from_config(&self.config);
        let eps = self.config.rms_norm_eps;
        let intermediate = self.config.intermediate_size;
        let mut hidden = input.block_embeddings.to_vec();
        let mut layer_traces = Vec::with_capacity(self.config.num_hidden_layers);
        let mut layer0_attention = None;

        for (layer_index, layer) in self.weights.layers.iter().enumerate() {
            let x = rmsnorm(&hidden, rows, hidden_size, &layer.input_layernorm, eps);
            let (x_conv, attention_side1) =
                conv_prepare(&x, rows, conv_dims, &layer.attention_conv);
            let capture_layer_attention = capture_trace && layer_index == 0;
            let (attention_before_finish, attention_trace) = gqa_attention(
                &self.config,
                &layer.attention,
                AttentionArgs {
                    x: &x_conv,
                    rows,
                    block_positions: input.block_positions,
                    context_active: &context.active_indices,
                    context_active_rows: &context.active_rows,
                    context_positions: input.context_positions,
                    capture_trace: capture_layer_attention,
                },
            );
            if capture_layer_attention {
                layer0_attention = attention_trace;
            }
            let attention_after_finish = conv_finish(
                &attention_before_finish,
                &attention_side1,
                rows,
                conv_dims,
                &layer.attention_conv,
            );
            let after_attention: Vec<f32> = hidden
                .iter()
                .zip(&attention_after_finish)
                .map(|(residual, update)| residual + update)
                .collect();
            let x2 = rmsnorm(
                &after_attention,
                rows,
                hidden_size,
                &layer.post_attention_layernorm,
                eps,
            );
            let (x2_conv, mlp_side1) = conv_prepare(&x2, rows, conv_dims, &layer.mlp_conv);
            let gate = linear(
                &x2_conv,
                rows,
                hidden_size,
                &layer.mlp.gate_proj,
                intermediate,
            );
            let up = linear(
                &x2_conv,
                rows,
                hidden_size,
                &layer.mlp.up_proj,
                intermediate,
            );
            let mut activated = vec![0.0f32; rows * intermediate];
            for index in 0..activated.len() {
                activated[index] = silu(gate[index]) * up[index];
            }
            let mlp_before_finish = linear(
                &activated,
                rows,
                intermediate,
                &layer.mlp.down_proj,
                hidden_size,
            );
            let mlp_after_finish = conv_finish(
                &mlp_before_finish,
                &mlp_side1,
                rows,
                conv_dims,
                &layer.mlp_conv,
            );
            let layer_hidden: Vec<f32> = after_attention
                .iter()
                .zip(&mlp_after_finish)
                .map(|(residual, update)| residual + update)
                .collect();
            if capture_trace {
                layer_traces.push(LayerTrace {
                    attention_conv_output: x_conv.clone(),
                    attention_before_finish: attention_before_finish.clone(),
                    attention_after_finish: attention_after_finish.clone(),
                    after_attention: after_attention.clone(),
                    mlp_conv_output: x2_conv.clone(),
                    mlp_before_finish: mlp_before_finish.clone(),
                    mlp_after_finish: mlp_after_finish.clone(),
                    hidden: layer_hidden.clone(),
                });
            }
            hidden = layer_hidden;
        }

        let hidden_prenorm = hidden;
        let final_hidden = rmsnorm(&hidden_prenorm, rows, hidden_size, &self.weights.norm, eps);
        let output = DraftBlockOutput {
            context_projected: context.projected,
            hidden_prenorm,
            hidden: final_hidden,
        };
        let trace = ForwardTrace {
            layers: layer_traces,
            layer0_attention,
        };
        Ok((output, trace))
    }

    fn prepare_context(&self, input: &DraftBlockInput<'_>) -> Result<ProjectedContext, DraftError> {
        let hidden_size = self.config.hidden_size;
        let rows = self.config.block_size;
        if input.block_positions.len() != rows {
            return Err(DraftError::Shape(format!(
                "block_positions length {} must equal block_size {rows}",
                input.block_positions.len()
            )));
        }
        if input.block_embeddings.len() != rows * hidden_size {
            return Err(DraftError::Shape(format!(
                "block_embeddings length {} must equal block_size {rows} * hidden_size {hidden_size}",
                input.block_embeddings.len()
            )));
        }
        match &input.context {
            DraftContextInput::Taps(taps) => {
                self.project_context_taps(taps, input.context_positions.len())
            }
            DraftContextInput::Projected(projected) => {
                self.analyze_projected_context(projected, input.context_positions.len())
            }
        }
    }

    fn project_context_taps(
        &self,
        context_taps: &[f32],
        num_tokens: usize,
    ) -> Result<ProjectedContext, DraftError> {
        let hidden = self.config.hidden_size;
        let num_taps = self.config.num_taps();
        let features_per_token = num_taps * hidden;
        let expected_len = num_tokens
            .checked_mul(features_per_token)
            .ok_or_else(|| DraftError::Shape("context_taps element count overflows".to_string()))?;
        if context_taps.len() != expected_len {
            return Err(DraftError::Shape(format!(
                "context_taps length {} must equal {num_tokens} tokens * {num_taps} taps * {hidden} hidden = {expected_len}",
                context_taps.len()
            )));
        }
        let mut active_indices = Vec::new();
        let mut active_taps = Vec::new();
        for token in 0..num_tokens {
            let row = &context_taps[token * features_per_token..(token + 1) * features_per_token];
            if row.iter().any(|&value| value != 0.0) {
                active_indices.push(token);
                active_taps.extend_from_slice(row);
            }
        }
        let active_count = active_indices.len();
        let projected_active = linear(
            &active_taps,
            active_count,
            features_per_token,
            &self.weights.fc,
            hidden,
        );
        let active_rows = rmsnorm(
            &projected_active,
            active_count,
            hidden,
            &self.weights.hidden_norm,
            self.config.rms_norm_eps,
        );
        let mut projected = vec![0.0f32; num_tokens * hidden];
        for (slot, &token) in active_indices.iter().enumerate() {
            projected[token * hidden..(token + 1) * hidden]
                .copy_from_slice(&active_rows[slot * hidden..(slot + 1) * hidden]);
        }
        Ok(ProjectedContext {
            projected,
            active_indices,
            active_rows,
        })
    }

    fn analyze_projected_context(
        &self,
        context: &[f32],
        num_tokens: usize,
    ) -> Result<ProjectedContext, DraftError> {
        let hidden = self.config.hidden_size;
        let expected_len = num_tokens
            .checked_mul(hidden)
            .ok_or_else(|| DraftError::Shape("context length overflows".to_string()))?;
        if context.len() != expected_len {
            return Err(DraftError::Shape(format!(
                "projected context length {} must equal {num_tokens} tokens * {hidden} hidden = {expected_len}",
                context.len()
            )));
        }
        let mut active_indices = Vec::new();
        let mut active_rows = Vec::new();
        for token in 0..num_tokens {
            let row = &context[token * hidden..(token + 1) * hidden];
            if row.iter().any(|&value| value != 0.0) {
                active_indices.push(token);
                active_rows.extend_from_slice(row);
            }
        }
        Ok(ProjectedContext {
            projected: context.to_vec(),
            active_indices,
            active_rows,
        })
    }
}
