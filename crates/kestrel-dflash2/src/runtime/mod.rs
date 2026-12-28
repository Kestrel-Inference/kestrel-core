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
mod filter;
mod forward;
mod graph_cache;
mod options;
mod planning;
mod proposal;
mod restricted;
mod rope;
mod vocab;
mod vocab_context;
mod weights;
mod workspace;

pub use error::DraftRuntimeError;
pub use filter::ProposalFilter;
pub use forward::ProposalRequest;
pub use options::{DENSE_QUANT_ENV, DraftDenseQuant, DraftLoadOptions};
pub use planning::{
    estimate_state_bytes, estimate_state_slot_bytes, estimate_weight_bytes,
    estimate_workspace_bytes,
};
pub use vocab::DraftVocab;

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_model_dflash2_ext::{Dflash2FastOps, Dflash2Ops};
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
///
/// `generation` identifies the tap storage from the producer's perspective and
/// must change whenever the backing buffer is released or reallocated.
/// Captured draft-append graphs embed the buffer address, so callers that
/// rebuild tap storage must increment it to keep cached graphs valid.
#[derive(Debug, Clone, Copy)]
pub struct DraftTaps<'a> {
    pub buffer: &'a Buffer,
    pub dtype: u32,
    pub num_taps: usize,
    pub rows: usize,
    pub hidden: usize,
    pub layers: &'a [usize],
    pub generation: u64,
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

/// Restricted draft vocabulary and its prepared target-lm_head subset.
///
/// `head` has shape `[vocab.len(), hidden]` in the target head's dense
/// quantization; selector columns follow `vocab.ids()` order.
pub struct DraftHeadSubset {
    pub vocab: DraftVocab,
    pub head: PreparedWeight,
}

/// Loader inputs for one DFlash2 draft model instance.
pub struct DraftLoadRequest<'a> {
    pub config: DraftConfig,
    pub reader: &'a WeightReader,
    pub compute_dtype: u32,
    pub active_slots: usize,
    pub prefix_slots: usize,
    pub max_context: usize,
    pub options: DraftLoadOptions,
    pub subset: Option<DraftHeadSubset>,
}

/// Generic DFlash2 draft runtime over a backend context.
pub struct DraftRuntime {
    config: DraftConfig,
    softmax_scale: f32,
    compute_dtype: u32,
    elem_size: u64,
    max_context: usize,
    ring_size: usize,
    ring_slot_bytes: u64,
    active_slots: usize,
    prefix_slots: usize,
    load_options: DraftLoadOptions,
    dflash2_ops: Dflash2Ops,
    fast_ops: Option<Dflash2FastOps>,
    draft_graphs: graph_cache::DraftGraphCache,
    append_graphs: graph_cache::AppendGraphCache,
    weights: weights::DraftWeights,
    workspace: workspace::DraftWorkspace,
    rings: Vec<workspace::RingKv>,
    context_ends: Vec<usize>,
    vocab: Option<DraftVocab>,
    head_subset: Option<PreparedWeight>,
    context_rows: Option<vocab_context::DraftContextRows>,
}

const FAST_ENV: &str = "KESTREL_DFLASH2_FAST";

fn fast_path_enabled() -> bool {
    match std::env::var_os(FAST_ENV) {
        None => true,
        Some(value) => {
            let text = value.to_string_lossy();
            !matches!(
                text.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "none" | "disable" | "disabled"
            )
        }
    }
}

const GRAPH_ENV: &str = "KESTREL_DFLASH2_DRAFT_GRAPH";

fn draft_graph_enabled() -> bool {
    match std::env::var_os(GRAPH_ENV) {
        None => true,
        Some(value) => {
            let text = value.to_string_lossy();
            !matches!(
                text.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "none" | "disable" | "disabled"
            )
        }
    }
}

impl DraftRuntime {
    /// Loads a draft model with active + prefix slots, encoding options and an
    /// optional restricted vocabulary target-head subset.
    pub fn load_with_prefix_slots_and_options(
        ctx: &Context,
        stream: &Stream,
        request: DraftLoadRequest<'_>,
    ) -> Result<Self, DraftRuntimeError> {
        Self::load_with_slots(ctx, stream, request)
    }

    fn load_with_slots(
        ctx: &Context,
        stream: &Stream,
        request: DraftLoadRequest<'_>,
    ) -> Result<Self, DraftRuntimeError> {
        let DraftLoadRequest {
            config,
            reader,
            compute_dtype,
            active_slots,
            prefix_slots,
            max_context,
            options,
            subset,
        } = request;
        config.validate()?;
        let softmax_scale = kestrel_weights::checked_f32(1.0 / (config.head_dim as f64).sqrt())
            .ok_or_else(|| DraftRuntimeError::Config("invalid attention scale".into()))?;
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
        let fast_ops = if fast_path_enabled() {
            Dflash2FastOps::from_context(ctx).ok()
        } else {
            None
        };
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
        let (vocab, head_subset) = match subset {
            Some(subset) => {
                if subset.vocab.len() > config.vocab_size {
                    return Err(DraftRuntimeError::Config(format!(
                        "draft vocab has {} ids, more than vocab_size {}",
                        subset.vocab.len(),
                        config.vocab_size
                    )));
                }
                if subset.vocab.len() < config.selector_top_k {
                    return Err(DraftRuntimeError::Config(format!(
                        "draft vocab has {} ids, fewer than selector_top_k {}",
                        subset.vocab.len(),
                        config.selector_top_k
                    )));
                }
                (Some(subset.vocab), Some(subset.head))
            }
            None => (None, None),
        };
        let weights = weights::load(ctx, stream, reader, &config, compute_dtype, options)?;
        let workspace = workspace::allocate(ctx, stream, &config, elem_size, rope_max_positions)?;
        let rings = workspace::allocate_rings(ctx, &config, elem_size, ring_size, total_slots)?;
        let context_rows = match vocab.as_ref() {
            Some(vocab) => Some(vocab_context::DraftContextRows::new(
                ctx,
                stream,
                &config,
                active_slots,
                fast_ops.is_some(),
                Some(vocab.ids()),
            )?),
            None => None,
        };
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
            softmax_scale,
            compute_dtype,
            elem_size,
            max_context,
            ring_size,
            ring_slot_bytes,
            active_slots,
            prefix_slots,
            load_options: options,
            dflash2_ops,
            fast_ops,
            draft_graphs: graph_cache::DraftGraphCache::new(draft_graph_enabled()),
            append_graphs: graph_cache::AppendGraphCache::new(draft_graph_enabled()),
            weights,
            workspace,
            rings,
            context_ends,
            vocab,
            head_subset,
            context_rows,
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

    /// True when the draft runtime uses a restricted draft vocabulary. Only
    /// then must the caller feed the conversation context ring.
    pub fn draft_vocab_active(&self) -> bool {
        self.vocab.is_some()
    }

    /// Clears the per-slot dynamic context ring at the start of a request.
    pub fn reset_context_ring(&mut self, slot: usize) -> Result<(), DraftRuntimeError> {
        if let Some(rows) = self.context_rows.as_mut() {
            rows.reset(slot)?;
        }
        Ok(())
    }

    /// Seeds the ring from the latest 768 distinct unlisted prompt tokens.
    pub fn note_prompt_tokens(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), DraftRuntimeError> {
        let (Some(vocab), Some(rows)) = (self.vocab.as_ref(), self.context_rows.as_mut()) else {
            return Ok(());
        };
        let mut converted = Vec::new();
        converted.try_reserve_exact(tokens.len()).map_err(|_| {
            DraftRuntimeError::Backend("failed to allocate draft prompt context".into())
        })?;
        for &token in tokens {
            let token = u32::try_from(token).map_err(|_| {
                DraftRuntimeError::InvalidInput(format!("negative prompt token id {token}"))
            })?;
            converted.push(token);
        }
        rows.note_prompt(slot, &converted, vocab)
    }

    /// Adds unlisted generated tokens to the slot's context ring.
    pub fn note_context_tokens(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<(), DraftRuntimeError> {
        let (Some(vocab), Some(rows)) = (self.vocab.as_ref(), self.context_rows.as_mut()) else {
            return Ok(());
        };
        rows.note_tokens(slot, tokens, vocab)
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
