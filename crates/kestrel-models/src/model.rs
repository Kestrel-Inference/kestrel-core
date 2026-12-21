// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_weights::WeightReader;

mod stage;
use crate::load::{Loader, ModelWeights};
use crate::validate::{compute_elem_size, validate_stage_layout};
use crate::{DenseConfig, ModelError};

#[derive(Debug)]
pub struct ForwardInput<'a> {
    pub token_ids: &'a [u32],
    pub positions: &'a [u32],
    pub slot_mapping: &'a [i32],
    pub block_table: &'a [i32],
    pub max_blocks_per_seq: usize,
    pub seq_lens: &'a [u32],
    pub query_lens: Option<&'a [u32]>,
    pub logit_token_indices: &'a [u32],
}

#[derive(Debug)]
pub struct ForwardOutput {
    pub logits: Buffer,
    pub rows: usize,
    pub vocab_size: usize,
}

#[derive(Debug)]
pub struct StageBatch<'a> {
    pub positions: &'a [u32],
    pub slot_mapping: &'a [i32],
    pub block_table: &'a [i32],
    pub max_blocks_per_seq: usize,
    pub seq_lens: &'a [u32],
    pub query_lens: Option<&'a [u32]>,
    pub logit_token_indices: &'a [u32],
}

#[derive(Debug)]
pub enum StageForwardInput<'a> {
    Tokens {
        token_ids: &'a [u32],
        batch: StageBatch<'a>,
    },
    Hidden {
        hidden: &'a Buffer,
        batch: StageBatch<'a>,
    },
}

#[derive(Debug)]
pub enum StageForwardOutput {
    Hidden(Buffer),
    Logits(ForwardOutput),
}

pub struct StageSettings {
    pub compute_dtype: u32,
    pub max_context: usize,
    pub block_size: usize,
    pub num_kv_blocks: usize,
    pub start_layer: usize,
    pub end_layer: usize,
    pub has_embed: bool,
    pub has_head: bool,
}

pub enum WeightSource<'a> {
    Resident(&'a WeightReader),
    Streamed(std::sync::Arc<WeightReader>),
}

pub struct DenseModel {
    config: DenseConfig,
    softmax_scale: f32,
    compute_dtype: u32,
    elem_size: u64,
    max_context: usize,
    block_size: usize,
    num_kv_blocks: usize,
    start_layer: usize,
    end_layer: usize,
    has_embed: bool,
    has_head: bool,
    weights: ModelWeights,
}

impl DenseModel {
    pub fn load_partition(
        ctx: &Context,
        stream: &Stream,
        config: DenseConfig,
        source: WeightSource<'_>,
        settings: StageSettings,
    ) -> Result<Self, ModelError> {
        let StageSettings {
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            start_layer,
            end_layer,
            has_embed,
            has_head,
        } = settings;
        config.validate()?;
        let softmax_scale = kestrel_weights::checked_f32(1.0 / (config.head_dim as f64).sqrt())
            .ok_or_else(|| ModelError::Config("invalid attention scale".into()))?;
        validate_stage_layout(&config, start_layer, end_layer, has_embed, has_head)?;
        let elem_size = compute_elem_size(compute_dtype)?;
        if max_context == 0 {
            return Err(ModelError::Backend(
                "max_context must be positive, got 0".to_string(),
            ));
        }
        if block_size == 0 {
            return Err(ModelError::Backend(
                "block_size must be positive, got 0".to_string(),
            ));
        }
        if num_kv_blocks == 0 {
            return Err(ModelError::Backend(
                "num_kv_blocks must be positive, got 0".to_string(),
            ));
        }
        let reader = match &source {
            WeightSource::Resident(reader) => *reader,
            WeightSource::Streamed(reader) => reader.as_ref(),
        };
        let weights = Loader::new(ctx, stream, reader, compute_dtype, elem_size)
            .load_weights(&config, &settings, &source)?;
        Ok(Self {
            config,
            softmax_scale,
            compute_dtype,
            elem_size,
            max_context,
            block_size,
            num_kv_blocks,
            start_layer,
            end_layer,
            has_embed,
            has_head,
            weights,
        })
    }

    pub fn config(&self) -> &DenseConfig {
        &self.config
    }

    pub fn compute_dtype(&self) -> u32 {
        self.compute_dtype
    }

    pub fn streams_layers(&self) -> bool {
        self.weights.streamed.is_some()
    }

    pub fn num_layers(&self) -> usize {
        self.weights.layers.len()
    }

    pub fn start_layer(&self) -> usize {
        self.start_layer
    }

    pub fn end_layer(&self) -> usize {
        self.end_layer
    }

    pub fn has_embed(&self) -> bool {
        self.has_embed
    }

    pub fn has_head(&self) -> bool {
        self.has_head
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn num_kv_blocks(&self) -> usize {
        self.num_kv_blocks
    }

    pub fn forward(
        &self,
        ctx: &Context,
        stream: &Stream,
        input: &ForwardInput<'_>,
    ) -> Result<ForwardOutput, ModelError> {
        if !self.has_embed
            || !self.has_head
            || self.start_layer != 0
            || self.end_layer != self.config.num_hidden_layers
        {
            return Err(ModelError::Unsupported(format!(
                "forward requires a full model stage; stage covers layers {}..{} (embed={}, head={})",
                self.start_layer, self.end_layer, self.has_embed, self.has_head
            )));
        }
        let batch = StageBatch {
            positions: input.positions,
            slot_mapping: input.slot_mapping,
            block_table: input.block_table,
            max_blocks_per_seq: input.max_blocks_per_seq,
            seq_lens: input.seq_lens,
            query_lens: input.query_lens,
            logit_token_indices: input.logit_token_indices,
        };
        let stage_input = StageForwardInput::Tokens {
            token_ids: input.token_ids,
            batch,
        };
        match self.forward_stage(ctx, stream, &stage_input)? {
            StageForwardOutput::Logits(output) => Ok(output),
            StageForwardOutput::Hidden(_) => Err(ModelError::Backend(
                "full model stage returned hidden activations".to_string(),
            )),
        }
    }
}
