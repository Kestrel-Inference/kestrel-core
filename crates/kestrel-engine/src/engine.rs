// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use kestrel_backend::{BackendError, Buffer, Context, Plugin, Stream};
use kestrel_kv::PagedKvPool;
use kestrel_models::{
    DenseConfig, DenseModel, ForwardInput, StageBatch, StageForwardInput, StageForwardOutput,
};
use kestrel_plan::{DeviceCandidate, ExecutionPlan, PlanModel, PlanRequest};
mod dense_plan;
use kestrel_weights::WeightReader;

use crate::batch::{
    ActiveSequence, BatchState, MultiStagePrefill, PrefillInputs, assemble_outputs,
    build_block_table, checked_u32, kv_error, prompt_to_i32, register_active_requests,
    register_active_requests_multi, validate_requests,
};
use crate::sampling::SampleScratch;
use crate::transfer::{HiddenEndpoint, HiddenTransfer, transfer_hidden};
use crate::types::{
    EngineConfig, EngineError, GenerateOutput, GenerateRequest, SamplingParams, StageBackend,
};
use crate::vram::validate_post_load_vram;
use crate::{KvCapacity, conservative_kv_capacity, min_stage_prefix_tokens};

struct StageRuntime {
    _plugin: Plugin,
    context: Context,
    stream: Stream,
    model: DenseModel,
    pool: PagedKvPool,
}

pub struct Engine {
    stages: Vec<StageRuntime>,
    plan: ExecutionPlan,
    config: DenseConfig,
    sample_scratch: SampleScratch,
}

struct StepInputs<'a> {
    seq_ids: &'a [u64],
    token_ids: &'a [u32],
    positions: &'a [u32],
    seq_lens: &'a [u32],
    query_lens: Option<&'a [u32]>,
    logit_token_indices: &'a [u32],
    stage_slot_mappings: &'a [&'a [i32]],
    max_blocks_per_seq: usize,
}

struct StepOutput {
    logits: Buffer,
    vocab_size: usize,
}

impl Engine {
    pub fn load(
        plugin_path: &Path,
        model_dir: &Path,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        let backend = StageBackend {
            plugin_path: plugin_path.to_path_buf(),
            device_index: 0,
        };
        Self::load_stages(&[backend], model_dir, config)
    }

    pub fn load_stages(
        backends: &[StageBackend],
        model_dir: &Path,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        validate_engine_config(&config)?;
        if backends.is_empty() {
            return Err(EngineError::InvalidArgument(
                "at least one stage backend is required".to_string(),
            ));
        }
        let model_config = DenseConfig::from_dir(model_dir)?;
        let reader = std::sync::Arc::new(WeightReader::open(model_dir)?);
        let mut plugins = Vec::with_capacity(backends.len());
        let mut candidates = Vec::with_capacity(backends.len());
        for (stage_index, backend) in backends.iter().enumerate() {
            let plugin = Plugin::load(&backend.plugin_path).map_err(backend_error)?;
            let device_count = plugin.device_count();
            if device_count == 0 {
                return Err(EngineError::Unsupported(format!(
                    "stage {stage_index} backend plugin exposes no devices"
                )));
            }
            if backend.device_index >= device_count {
                return Err(EngineError::InvalidArgument(format!(
                    "stage {stage_index} device_index {} is out of range for device count {device_count}",
                    backend.device_index
                )));
            }
            let caps = plugin
                .device_caps(backend.device_index)
                .map_err(backend_error)?;
            let plugin_name = plugin.metadata().name.clone();
            candidates.push(DeviceCandidate {
                plugin_id: plugin_name,
                device_index: backend.device_index,
                caps,
            });
            plugins.push(plugin);
        }
        let plan_request = PlanRequest {
            model: PlanModel {
                num_layers: model_config.num_hidden_layers,
                num_kv_layers: model_config.num_hidden_layers,
                num_kv_heads: model_config.num_key_value_heads,
                head_dim: model_config.head_dim,
                weight_bytes: reader.total_bytes(),
            },
            pipeline_stages: backends.len(),
            block_size: config.block_size,
            max_context: config.max_context,
            max_sequences: config.max_sequences,
            preferred_dtype: config.compute_dtype,
            kv_blocks_per_stage: config.kv_blocks_override,
            kv_cache_resident: true,
        };
        let (plan, streamed) =
            dense_plan::place(&candidates, plan_request, &model_config, &config, &reader)?;
        validate_stage_plan(&plan, backends.len(), model_config.num_hidden_layers)?;
        let stage_count = plan.stages.len();
        let mut stages = Vec::with_capacity(stage_count);
        for (stage_index, (plugin, backend)) in plugins.into_iter().zip(backends).enumerate() {
            let stage = &plan.stages[stage_index];
            if stage.device.plugin_id != plugin.metadata().name
                || stage.device.device_index != backend.device_index
            {
                return Err(EngineError::Unsupported(format!(
                    "execution plan stage {stage_index} device {}/{} does not match backend {}/{}",
                    stage.device.plugin_id,
                    stage.device.device_index,
                    plugin.metadata().name,
                    backend.device_index
                )));
            }
            let context = plugin
                .open_context(stage.device.device_index)
                .map_err(backend_error)?;
            let stream = context.create_stream().map_err(backend_error)?;
            let source = if streamed {
                kestrel_models::WeightSource::Streamed(std::sync::Arc::clone(&reader))
            } else {
                kestrel_models::WeightSource::Resident(&reader)
            };
            let model = DenseModel::load_partition(
                &context,
                &stream,
                model_config.clone(),
                source,
                kestrel_models::StageSettings {
                    compute_dtype: stage.compute_dtype,
                    max_context: plan.max_context,
                    block_size: plan.block_size,
                    num_kv_blocks: stage.num_kv_blocks,
                    start_layer: stage.start_layer,
                    end_layer: stage.end_layer,
                    has_embed: stage_index == 0,
                    has_head: stage_index + 1 == stage_count,
                },
            )?;
            let pool = PagedKvPool::new(stage.num_kv_blocks, plan.block_size, true);
            validate_post_load_vram(
                &plugin,
                backend.device_index,
                config.post_load_vram_reserve_bytes,
                &format!("stage {stage_index}"),
            )?;
            stages.push(StageRuntime {
                _plugin: plugin,
                context,
                stream,
                model,
                pool,
            });
        }
        Ok(Self {
            stages,
            plan,
            config: model_config,
            sample_scratch: SampleScratch::default(),
        })
    }

    pub fn streams_layers(&self) -> bool {
        self.stages.iter().any(|stage| stage.model.streams_layers())
    }

    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    pub fn config(&self) -> &DenseConfig {
        &self.config
    }

    /// Conservative KV capacity across pipeline stages (minimum across pools).
    pub fn kv_capacity(&self) -> KvCapacity {
        let pools = self
            .stages
            .iter()
            .map(|stage| (stage.pool.free_blocks(), stage.pool.total_blocks()));
        conservative_kv_capacity(self.plan.block_size, pools)
    }

    /// Conservative resident prefix tokens (minimum matched prefix across stages).
    pub fn resident_prefix_tokens(&self, prompt: &[u32]) -> usize {
        prompt_to_i32(prompt).map_or(0, |prompt_i32| {
            min_stage_prefix_tokens(self.stages.iter().map(|stage| {
                stage.pool.match_prompt_prefix_blocks(&prompt_i32) * stage.pool.block_size()
            }))
        })
    }

    pub fn generate(
        &mut self,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        let requests: Vec<GenerateRequest> = prompts
            .iter()
            .map(|prompt| GenerateRequest {
                session_id: 0,
                thinking_budget: None,
                prompt: prompt.clone(),
                max_new_tokens,
                sampling: sampling.clone(),
                stop_tokens: Vec::new(),
                media: Vec::new(),
            })
            .collect();
        self.generate_batch(&requests)
    }

    pub fn generate_batch(
        &mut self,
        requests: &[GenerateRequest],
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        self.generate_batch_with_callback(requests, |_, _| {})
    }

    pub fn generate_batch_streaming<F>(
        &mut self,
        requests: &[GenerateRequest],
        on_token: F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        self.generate_batch_with_callback(requests, on_token)
    }

    fn generate_batch_with_callback<F>(
        &mut self,
        requests: &[GenerateRequest],
        mut on_token: F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if requests.iter().any(|request| !request.media.is_empty()) {
            return Err(EngineError::Unsupported(
                "multimodal media is not supported by the dense engine".to_string(),
            ));
        }
        validate_requests(requests, &self.plan)?;
        if self.stages.is_empty() {
            return Err(EngineError::Unsupported(
                "execution plan has no stages".to_string(),
            ));
        }
        let last_stage =
            self.plan.stages.last().ok_or_else(|| {
                EngineError::Unsupported("execution plan has no stages".to_string())
            })?;
        let compute_dtype = last_stage.compute_dtype;
        let max_blocks_per_seq = self.plan.max_context.div_ceil(self.plan.block_size);
        let mut state = BatchState::new(compute_dtype, max_blocks_per_seq, requests.len());
        if self.stages.len() == 1 {
            let stage = self.stages.first_mut().ok_or_else(|| {
                EngineError::Unsupported("execution plan has no stages".to_string())
            })?;
            let (active, prefill) = register_active_requests(
                &mut stage.pool,
                requests,
                &mut state.finish_reasons,
                &mut state.cached_prompt_tokens,
            )?;
            state.active = active;
            if !state.active.is_empty() {
                let result = self
                    .run_prefill_single(&mut state, prefill, &mut on_token)
                    .and_then(|()| self.run_decode(&mut state, &mut on_token));
                if let Err(error) = result {
                    self.free_active_pools(&state.active);
                    return Err(error);
                }
            }
        } else {
            let registration = {
                let mut pool_refs: Vec<&mut PagedKvPool> = self
                    .stages
                    .iter_mut()
                    .map(|stage| &mut stage.pool)
                    .collect();
                register_active_requests_multi(
                    &mut pool_refs,
                    requests,
                    &mut state.finish_reasons,
                    &mut state.cached_prompt_tokens,
                )
            };
            let (active, prefill) = registration?;
            state.active = active;
            if !state.active.is_empty() {
                let result = self
                    .run_prefill_multi(&mut state, prefill, &mut on_token)
                    .and_then(|()| self.run_decode(&mut state, &mut on_token));
                if let Err(error) = result {
                    self.free_active_pools(&state.active);
                    return Err(error);
                }
            }
        }
        assemble_outputs(
            state.finish_reasons,
            state.generated,
            state.cached_prompt_tokens,
        )
    }

    fn run_prefill_single<F>(
        &mut self,
        state: &mut BatchState,
        prefill: PrefillInputs,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let seq_ids: Vec<u64> = state.active.iter().map(|seq| seq.seq_id).collect();
        let slot_mappings = [prefill.slot_mapping.as_slice()];
        let input = StepInputs {
            seq_ids: &seq_ids,
            token_ids: &prefill.token_ids,
            positions: &prefill.positions,
            seq_lens: &prefill.seq_lens,
            query_lens: Some(&prefill.query_lens),
            logit_token_indices: &prefill.logit_token_indices,
            stage_slot_mappings: &slot_mappings,
            max_blocks_per_seq: state.max_blocks_per_seq,
        };
        let output = self.forward_step(&input)?;
        self.sample_and_advance(state, &output.logits, output.vocab_size, on_token)
    }

    fn run_prefill_multi<F>(
        &mut self,
        state: &mut BatchState,
        prefill: MultiStagePrefill,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let seq_ids: Vec<u64> = state.active.iter().map(|seq| seq.seq_id).collect();
        let slot_mappings: Vec<&[i32]> = prefill
            .stage_slot_mappings
            .iter()
            .map(Vec::as_slice)
            .collect();
        let input = StepInputs {
            seq_ids: &seq_ids,
            token_ids: &prefill.token_ids,
            positions: &prefill.positions,
            seq_lens: &prefill.seq_lens,
            query_lens: Some(&prefill.query_lens),
            logit_token_indices: &prefill.logit_token_indices,
            stage_slot_mappings: &slot_mappings,
            max_blocks_per_seq: state.max_blocks_per_seq,
        };
        let output = self.forward_step(&input)?;
        self.sample_and_advance(state, &output.logits, output.vocab_size, on_token)
    }

    fn run_decode<F>(&mut self, state: &mut BatchState, on_token: &mut F) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let stage_count = self.stages.len();
        if stage_count == 0 {
            return Err(EngineError::Unsupported("engine has no stages".to_string()));
        }
        while !state.active.is_empty() {
            let rows = state.active.len();
            let mut token_ids = Vec::with_capacity(rows);
            let mut fed_tokens = Vec::with_capacity(rows);
            let mut positions = Vec::with_capacity(rows);
            let mut stage_slot_mappings: Vec<Vec<i32>> =
                (0..stage_count).map(|_| Vec::with_capacity(rows)).collect();
            let mut seq_lens = Vec::with_capacity(rows);
            let mut logit_indices = Vec::with_capacity(rows);
            for (row, seq) in state.active.iter_mut().enumerate() {
                let token = seq.pending_token.ok_or_else(|| {
                    EngineError::Backend(format!(
                        "active sequence {} has no pending token",
                        seq.seq_id
                    ))
                })?;
                let token_i32 = i32::try_from(token).map_err(|_| {
                    EngineError::InvalidArgument(format!(
                        "generated token {token} exceeds i32 range for KV bookkeeping"
                    ))
                })?;
                for stage_index in 0..stage_count {
                    let stage = self.stages.get_mut(stage_index).ok_or_else(|| {
                        EngineError::Unsupported(format!("missing stage {stage_index}"))
                    })?;
                    let slots = stage.pool.append_slots(seq.seq_id, 1).map_err(kv_error)?;
                    if slots.len() != 1 {
                        return Err(EngineError::Kv(format!(
                            "sequence {} allocated {} slots for 1 decode token on stage {stage_index}",
                            seq.seq_id,
                            slots.len()
                        )));
                    }
                    let mapping = stage_slot_mappings.get_mut(stage_index).ok_or_else(|| {
                        EngineError::InvalidArgument(format!(
                            "missing slot mapping for stage {stage_index}"
                        ))
                    })?;
                    mapping.push(slots[0]);
                }
                let position = checked_u32(seq.kv_len, "decode position")?;
                seq.kv_len += 1;
                let seq_len = checked_u32(seq.kv_len, "decode sequence length")?;
                token_ids.push(token);
                fed_tokens.push(token_i32);
                positions.push(position);
                seq_lens.push(seq_len);
                logit_indices.push(checked_u32(row, "decode row index")?);
            }
            let seq_ids: Vec<u64> = state.active.iter().map(|seq| seq.seq_id).collect();
            let slot_mappings: Vec<&[i32]> =
                stage_slot_mappings.iter().map(Vec::as_slice).collect();
            let input = StepInputs {
                seq_ids: &seq_ids,
                token_ids: &token_ids,
                positions: &positions,
                seq_lens: &seq_lens,
                query_lens: None,
                logit_token_indices: &logit_indices,
                stage_slot_mappings: &slot_mappings,
                max_blocks_per_seq: state.max_blocks_per_seq,
            };
            let output = self.forward_step(&input)?;
            for (seq, token) in state.active.iter_mut().zip(fed_tokens) {
                seq.kv_tokens.push(token);
            }
            self.sample_and_advance(state, &output.logits, output.vocab_size, on_token)?;
        }
        Ok(())
    }

    fn forward_step(&self, input: &StepInputs<'_>) -> Result<StepOutput, EngineError> {
        let stage_count = self.stages.len();
        if stage_count == 0 {
            return Err(EngineError::Unsupported("engine has no stages".to_string()));
        }
        if stage_count == 1 {
            let stage = self
                .stages
                .first()
                .ok_or_else(|| EngineError::Unsupported("engine has no stages".to_string()))?;
            let slot_mapping = input.stage_slot_mappings.first().copied().ok_or_else(|| {
                EngineError::InvalidArgument("missing slot mapping for stage 0".to_string())
            })?;
            let block_table =
                build_block_table(&stage.pool, input.seq_ids, input.max_blocks_per_seq)?;
            let forward_input = ForwardInput {
                token_ids: input.token_ids,
                positions: input.positions,
                slot_mapping,
                block_table: &block_table,
                max_blocks_per_seq: input.max_blocks_per_seq,
                seq_lens: input.seq_lens,
                query_lens: input.query_lens,
                logit_token_indices: input.logit_token_indices,
            };
            let output = stage
                .model
                .forward(&stage.context, &stage.stream, &forward_input)?;
            return Ok(StepOutput {
                logits: output.logits,
                vocab_size: output.vocab_size,
            });
        }
        let mut hidden_input: Option<Buffer> = None;
        for stage_index in 0..stage_count {
            let stage = self
                .stages
                .get(stage_index)
                .ok_or_else(|| EngineError::Unsupported(format!("missing stage {stage_index}")))?;
            let slot_mapping = input
                .stage_slot_mappings
                .get(stage_index)
                .copied()
                .ok_or_else(|| {
                    EngineError::InvalidArgument(format!(
                        "missing slot mapping for stage {stage_index}"
                    ))
                })?;
            let block_table =
                build_block_table(&stage.pool, input.seq_ids, input.max_blocks_per_seq)?;
            let batch = StageBatch {
                positions: input.positions,
                slot_mapping,
                block_table: &block_table,
                max_blocks_per_seq: input.max_blocks_per_seq,
                seq_lens: input.seq_lens,
                query_lens: input.query_lens,
                logit_token_indices: input.logit_token_indices,
            };
            let stage_input = match &hidden_input {
                Some(hidden) => StageForwardInput::Hidden { hidden, batch },
                None => StageForwardInput::Tokens {
                    token_ids: input.token_ids,
                    batch,
                },
            };
            let output = stage
                .model
                .forward_stage(&stage.context, &stage.stream, &stage_input)?;
            match output {
                StageForwardOutput::Hidden(hidden) => {
                    let next_index = stage_index + 1;
                    if next_index >= stage_count {
                        return Err(EngineError::Backend(
                            "final pipeline stage returned hidden activations without logits"
                                .to_string(),
                        ));
                    }
                    let next_stage = self.stages.get(next_index).ok_or_else(|| {
                        EngineError::Unsupported(format!("missing stage {next_index}"))
                    })?;
                    let transfer = HiddenTransfer {
                        from: HiddenEndpoint {
                            context: &stage.context,
                            stream: &stage.stream,
                            dtype: stage.model.compute_dtype(),
                        },
                        to: HiddenEndpoint {
                            context: &next_stage.context,
                            stream: &next_stage.stream,
                            dtype: next_stage.model.compute_dtype(),
                        },
                        hidden: &hidden,
                        rows: input.positions.len(),
                        hidden_size: self.config.hidden_size,
                    };
                    hidden_input = Some(transfer_hidden(&transfer)?);
                }
                StageForwardOutput::Logits(output) => {
                    if stage_index + 1 != stage_count {
                        return Err(EngineError::Backend(format!(
                            "stage {stage_index} returned logits before the final pipeline stage"
                        )));
                    }
                    return Ok(StepOutput {
                        logits: output.logits,
                        vocab_size: output.vocab_size,
                    });
                }
            }
        }
        Err(EngineError::Backend(
            "pipeline execution produced no logits".to_string(),
        ))
    }

    fn sample_and_advance<F>(
        &mut self,
        state: &mut BatchState,
        logits: &Buffer,
        vocab: usize,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let rows = state.active.len();
        let mut temperatures = Vec::with_capacity(rows);
        let mut top_p = Vec::with_capacity(rows);
        let mut top_k = Vec::with_capacity(rows);
        let mut seeds = Vec::with_capacity(rows);
        let mut min_p = Vec::with_capacity(rows);
        for seq in &state.active {
            temperatures.push(seq.sampling.temperature);
            top_p.push(seq.sampling.top_p);
            top_k.push(seq.sampling.top_k);
            seeds.push(seq.sampling.seed.wrapping_add(seq.output.len() as u64));
            min_p.push(seq.sampling.min_p);
        }
        let tokens = {
            let Self {
                stages,
                sample_scratch,
                ..
            } = self;
            let last_stage = stages
                .last()
                .ok_or_else(|| EngineError::Unsupported("engine has no stages".to_string()))?;
            sample_scratch
                .sample_rows(
                    &last_stage.context,
                    &last_stage.stream,
                    logits,
                    state.compute_dtype,
                    rows,
                    vocab,
                    &temperatures,
                    &top_p,
                    &top_k,
                    &seeds,
                    &min_p,
                )?
                .to_vec()
        };
        if tokens.len() != rows {
            return Err(EngineError::Backend(format!(
                "sample returned {} tokens for {rows} rows",
                tokens.len()
            )));
        }
        let mut kept = Vec::with_capacity(rows);
        let active = std::mem::take(&mut state.active);
        for (mut seq, token) in active.into_iter().zip(tokens) {
            let seq_id = seq.seq_id;
            let request_index = seq.request_index;
            let token = seq.constrain_token(token);
            on_token(request_index, token);
            if let Some(reason) = seq.record_token(token) {
                state.finish_reasons[request_index] = Some(reason);
                for stage in &mut self.stages {
                    stage.pool.commit_prefix_blocks(seq_id, &seq.kv_tokens);
                    stage.pool.free_sequence(seq_id);
                }
                state.generated[request_index] = seq.output;
            } else {
                kept.push(seq);
            }
        }
        state.active = kept;
        Ok(())
    }

    fn free_active_pools(&mut self, active: &[ActiveSequence]) {
        for stage in &mut self.stages {
            for sequence in active {
                stage.pool.free_sequence(sequence.seq_id);
            }
        }
    }
}

pub fn validate_stage_plan(
    plan: &ExecutionPlan,
    expected_stages: usize,
    total_layers: usize,
) -> Result<(), EngineError> {
    if plan.stages.len() != expected_stages {
        return Err(EngineError::Unsupported(format!(
            "execution plan has {} stages for {expected_stages} stage backends",
            plan.stages.len()
        )));
    }
    let mut expected_start = 0usize;
    for (index, stage) in plan.stages.iter().enumerate() {
        if stage.stage_index != index {
            return Err(EngineError::Unsupported(format!(
                "execution plan stage {index} has stage_index {}",
                stage.stage_index
            )));
        }
        if stage.start_layer != expected_start || stage.end_layer <= stage.start_layer {
            return Err(EngineError::Unsupported(format!(
                "execution plan stage {index} layer range {}..{} does not continue from layer {expected_start}",
                stage.start_layer, stage.end_layer
            )));
        }
        expected_start = stage.end_layer;
    }
    if expected_start != total_layers {
        return Err(EngineError::Unsupported(format!(
            "execution plan stages cover layers 0..{expected_start}, expected 0..{total_layers}"
        )));
    }
    Ok(())
}

pub fn validate_engine_config(config: &EngineConfig) -> Result<(), EngineError> {
    validate_runtime_limits(
        config.max_context,
        config.max_sequences,
        config.block_size,
        config.kv_blocks_override,
    )
}

/// Shared limit validation used by the dense host engine and model-package
/// engine configurations.
pub fn validate_runtime_limits(
    max_context: usize,
    max_sequences: usize,
    block_size: usize,
    kv_blocks_override: Option<usize>,
) -> Result<(), EngineError> {
    if max_context == 0 {
        return Err(EngineError::InvalidArgument(
            "max_context must be greater than 0".to_string(),
        ));
    }
    if max_sequences == 0 {
        return Err(EngineError::InvalidArgument(
            "max_sequences must be greater than 0".to_string(),
        ));
    }
    if block_size == 0 {
        return Err(EngineError::InvalidArgument(
            "block_size must be greater than 0".to_string(),
        ));
    }
    if kv_blocks_override == Some(0) {
        return Err(EngineError::InvalidArgument(
            "kv_blocks_override must be greater than 0 when set".to_string(),
        ));
    }
    Ok(())
}

pub fn backend_error(error: BackendError) -> EngineError {
    EngineError::Backend(error.to_string())
}

#[cfg(test)]
mod tests;
