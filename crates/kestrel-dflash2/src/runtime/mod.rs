// SPDX-License-Identifier: Apache-2.0

//! Generic host orchestration for the DFlash2 draft model on top of the
//! `dflash2.ops` backend extension: context projection from target taps,
//! per-slot ring KV caches, the draft layers (grouped dynamic conv,
//! sliding-window GQA, MLP), target lm_head top-k, and the candidate selector.
//!
//! Model packages provide the target hidden-state taps and target
//! embedding/lm_head prepared weights; this module owns the draft weights,
//! workspace, ring state, and block proposal execution.

mod common;
mod context;
mod error;
mod forward;
mod options;
mod planning;
mod weights;
mod workspace;

pub use error::DraftRuntimeError;
pub use options::{DENSE_QUANT_ENV, DraftDenseQuant, DraftLoadOptions};
pub use planning::{
    estimate_state_bytes, estimate_state_slot_bytes, estimate_weight_bytes,
    estimate_workspace_bytes,
};

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_model_dflash2_ext::Dflash2Ops;
use kestrel_weights::WeightReader;

use crate::DraftConfig;

/// Alignment of the per-layer draft sliding ring size in tokens.
pub const RING_ALIGN: usize = 16;

/// Borrowed view of the target tap buffer populated by the most recent target
/// forward pass.
///
/// The valid prefix is `[num_taps, rows, hidden]` contiguous in `dtype`, with
/// tap slot `i` corresponding to `layers[i]`. The underlying target workspace
/// buffer may be larger and is overwritten by the next forward pass.
#[derive(Debug, Clone, Copy)]
pub struct DraftTaps<'a> {
    pub buffer: &'a Buffer,
    pub dtype: u32,
    pub num_taps: usize,
    pub rows: usize,
    pub hidden: usize,
    pub layers: &'a [usize],
}

/// Sampled DFlash2 selector output for one draft block.
///
/// `proposals` has one entry per proposal row (`block_size - 1`).
/// `candidate_ids` and `q_probs` are row-major `[proposal_rows, top_k]`
/// selector outputs: the candidate token ids and their normalized proposal
/// probabilities `q` (also produced for greedy selection as a one-hot row at
/// the chosen candidate).
#[derive(Debug, Clone, PartialEq)]
pub struct DraftBlockProposal {
    pub proposals: Vec<u32>,
    pub candidate_ids: Vec<u32>,
    pub q_probs: Vec<f32>,
    pub top_k: usize,
}

impl DraftBlockProposal {
    pub fn rows(&self) -> usize {
        self.proposals.len()
    }

    /// Candidate ids and proposal probabilities for `row`, or `None` when the
    /// row is outside the block or the stored candidate matrices are missing.
    pub fn row_candidates(&self, row: usize) -> Option<(&[u32], &[f32])> {
        let start = row.checked_mul(self.top_k)?;
        let end = start.checked_add(self.top_k)?;
        Some((
            self.candidate_ids.get(start..end)?,
            self.q_probs.get(start..end)?,
        ))
    }
}

/// Generic DFlash2 draft runtime over a backend context.
pub struct DraftRuntime {
    config: DraftConfig,
    compute_dtype: u32,
    elem_size: u64,
    max_context: usize,
    ring_size: usize,
    ring_slot_bytes: u64,
    rope_max_positions: usize,
    active_slots: usize,
    prefix_slots: usize,
    load_options: DraftLoadOptions,
    dflash2_ops: Dflash2Ops,
    weights: weights::DraftWeights,
    workspace: workspace::DraftWorkspace,
    rings: Vec<workspace::RingKv>,
    context_ends: Vec<usize>,
}

impl DraftRuntime {
    /// Loads a draft model using the `KESTREL_DFLASH2_DENSE_QUANT` environment
    /// fallback for dense matrix storage.
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        active_slots: usize,
        max_context: usize,
    ) -> Result<Self, DraftRuntimeError> {
        let options = DraftLoadOptions::from_env()?;
        Self::load_with_options(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            active_slots,
            max_context,
            options,
        )
    }

    /// Loads a draft model with explicit load-time quantization options.
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load_with_options(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        active_slots: usize,
        max_context: usize,
        options: DraftLoadOptions,
    ) -> Result<Self, DraftRuntimeError> {
        Self::load_with_slots(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            active_slots,
            0,
            max_context,
            options,
        )
    }

    /// Loads a draft model with active request-visible slots plus additional
    /// cached prefix slots.
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load_with_prefix_slots(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        active_slots: usize,
        prefix_slots: usize,
        max_context: usize,
    ) -> Result<Self, DraftRuntimeError> {
        let options = DraftLoadOptions::from_env()?;
        Self::load_with_prefix_slots_and_options(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            active_slots,
            prefix_slots,
            max_context,
            options,
        )
    }

    /// Loads a draft model with active + prefix slots and explicit options.
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load_with_prefix_slots_and_options(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        active_slots: usize,
        prefix_slots: usize,
        max_context: usize,
        options: DraftLoadOptions,
    ) -> Result<Self, DraftRuntimeError> {
        Self::load_with_slots(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            active_slots,
            prefix_slots,
            max_context,
            options,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn load_with_slots(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        active_slots: usize,
        prefix_slots: usize,
        max_context: usize,
        options: DraftLoadOptions,
    ) -> Result<Self, DraftRuntimeError> {
        config.validate()?;
        if config.conv_kernel_size != 2 {
            return Err(DraftRuntimeError::Unsupported(format!(
                "dflash2 conv_kernel_size {} is not supported; expected 2",
                config.conv_kernel_size
            )));
        }
        if active_slots == 0 {
            return Err(DraftRuntimeError::Config(
                "dflash2 state_slots must be positive".to_string(),
            ));
        }
        let total_slots = active_slots.checked_add(prefix_slots).ok_or_else(|| {
            DraftRuntimeError::Config("dflash2 state slot count overflows".to_string())
        })?;
        if max_context == 0 {
            return Err(DraftRuntimeError::Config(
                "dflash2 max_context must be positive".to_string(),
            ));
        }
        let elem_size = common::compute_elem_size(compute_dtype)?;
        let dflash2_ops = Dflash2Ops::from_context(ctx).map_err(|error| {
            DraftRuntimeError::Backend(format!(
                "DFlash2 backend dflash2.ops extension is unavailable: {error}"
            ))
        })?;
        let ring_span = config
            .sliding_window
            .checked_add(config.block_size)
            .ok_or_else(|| DraftRuntimeError::Config("dflash2 ring size overflows".to_string()))?;
        let ring_size = ring_span
            .checked_add(RING_ALIGN - 1)
            .map(|value| value & !(RING_ALIGN - 1))
            .ok_or_else(|| DraftRuntimeError::Config("dflash2 ring size overflows".to_string()))?;
        let rope_max_positions = max_context.checked_add(config.block_size).ok_or_else(|| {
            DraftRuntimeError::Config("dflash2 rope capacity overflows".to_string())
        })?;
        let ring_slot_bytes = workspace::ring_slot_bytes(&config, elem_size, ring_size)?;
        let weights = weights::load(ctx, stream, reader, &config, compute_dtype, options)?;
        let workspace = workspace::allocate(ctx, stream, &config, elem_size, rope_max_positions)?;
        let rings = workspace::allocate_rings(ctx, &config, elem_size, ring_size, total_slots)?;
        let mut context_ends = Vec::new();
        context_ends.try_reserve_exact(total_slots).map_err(|_| {
            DraftRuntimeError::Backend("failed to allocate dflash2 slot state".to_string())
        })?;
        context_ends.resize(total_slots, 0);
        stream
            .sync()
            .map_err(|error| DraftRuntimeError::Backend(error.to_string()))?;
        Ok(Self {
            config,
            compute_dtype,
            elem_size,
            max_context,
            ring_size,
            ring_slot_bytes,
            rope_max_positions,
            active_slots,
            prefix_slots,
            load_options: options,
            dflash2_ops,
            weights,
            workspace,
            rings,
            context_ends,
        })
    }

    /// Load-time quantization options used for this draft model.
    pub fn load_options(&self) -> DraftLoadOptions {
        self.load_options
    }

    /// Storage format selected for DFlash2 draft matrices that use `gemm`.
    pub fn dense_quant(&self) -> DraftDenseQuant {
        self.load_options.dense
    }

    pub fn config(&self) -> &DraftConfig {
        &self.config
    }

    pub fn compute_dtype(&self) -> u32 {
        self.compute_dtype
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn ring_size(&self) -> usize {
        self.ring_size
    }

    pub fn active_slots(&self) -> usize {
        self.active_slots
    }

    pub fn prefix_slots(&self) -> usize {
        self.prefix_slots
    }

    pub fn total_slots(&self) -> usize {
        self.active_slots + self.prefix_slots
    }

    /// Total allocated state slots; equals `active_slots()` when no prefix
    /// slots are configured.
    pub fn slot_count(&self) -> usize {
        self.total_slots()
    }

    /// 0-based target decoder layers whose hidden taps feed the draft context,
    /// exactly as declared by the draft config (`target_layer_ids`, no offset).
    pub fn tap_layers(&self) -> Result<Vec<usize>, DraftRuntimeError> {
        let mut layers = Vec::with_capacity(self.config.target_layer_ids.len());
        for &layer in &self.config.target_layer_ids {
            layers.push(layer);
        }
        Ok(layers)
    }

    /// Borrowed raw `target_layer_ids` from the draft config.
    pub fn target_layer_ids(&self) -> &[usize] {
        &self.config.target_layer_ids
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), DraftRuntimeError> {
        if slot >= self.active_slots {
            return Err(dflash_slot_error(slot, self.active_slots));
        }
        self.context_ends[slot] = 0;
        Ok(())
    }

    pub fn context_end(&self, slot: usize) -> Option<usize> {
        self.context_ends.get(slot).copied()
    }

    /// Copies `context_end` and every per-layer ring K/V slot slice from
    /// `src_slot` to `dst_slot`.
    pub fn copy_slot(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        src_slot: usize,
        dst_slot: usize,
    ) -> Result<(), DraftRuntimeError> {
        let total_slots = self.total_slots();
        if src_slot >= total_slots {
            return Err(dflash_slot_error(src_slot, total_slots));
        }
        if dst_slot >= total_slots {
            return Err(dflash_slot_error(dst_slot, total_slots));
        }
        if src_slot != dst_slot {
            let src_offset = self.ring_offset(src_slot)?;
            let dst_offset = self.ring_offset(dst_slot)?;
            for ring in &self.rings {
                ctx.copy_d2d(
                    stream,
                    &ring.k,
                    dst_offset,
                    &ring.k,
                    src_offset,
                    self.ring_slot_bytes,
                )
                .map_err(common::backend_error)?;
                ctx.copy_d2d(
                    stream,
                    &ring.v,
                    dst_offset,
                    &ring.v,
                    src_offset,
                    self.ring_slot_bytes,
                )
                .map_err(common::backend_error)?;
            }
            let context_end = self.context_ends[src_slot];
            self.context_ends[dst_slot] = context_end;
        }
        stream.sync().map_err(common::backend_error)?;
        Ok(())
    }

    fn ring_offset(&self, slot: usize) -> Result<u64, DraftRuntimeError> {
        let slot_u64 = common::to_u64(slot, "dflash2 slot")?;
        common::checked_mul(slot_u64, self.ring_slot_bytes, "dflash2 ring offset")
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn append_context_taps(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
        taps: &DraftTaps<'_>,
        row_offset: usize,
        rows: usize,
        start_position: usize,
    ) -> Result<(), DraftRuntimeError> {
        context::append_context_taps(
            self,
            ctx,
            stream,
            slot,
            taps,
            row_offset,
            rows,
            start_position,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn propose_block(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
        anchor_token_id: u32,
        anchor_position: usize,
        target_embed: &PreparedWeight,
        target_lm_head: &PreparedWeight,
        temperature: f32,
        uniforms: Option<&[f32]>,
    ) -> Result<DraftBlockProposal, DraftRuntimeError> {
        forward::propose_block(
            self,
            ctx,
            stream,
            slot,
            anchor_token_id,
            anchor_position,
            target_embed,
            target_lm_head,
            temperature,
            uniforms,
        )
    }

    pub fn block_hidden(&self) -> &Buffer {
        &self.workspace.final_hidden
    }

    pub fn block_hidden_rows(&self) -> usize {
        self.config.block_size
    }

    pub fn context_chunk_capacity(&self) -> usize {
        self.workspace.chunk_capacity
    }
}

/// Compatibility alias for the generic runtime type.
pub type DFlash2Draft = DraftRuntime;
/// Compatibility alias for the generic load options type.
pub type DFlash2LoadOptions = DraftLoadOptions;

pub(super) fn dflash_slot_error(slot: usize, count: usize) -> DraftRuntimeError {
    DraftRuntimeError::InvalidInput(format!(
        "dflash2 state slot {slot} is outside slot count {count}"
    ))
}
