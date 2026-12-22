// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]
//! DFlash2 draft model: pure-Rust CPU reference (`DFlash2DraftModel`) plus the
//! generic host orchestration runtime (`runtime`) over the `dflash2.ops`
//! backend extension.
//!
//! The CPU reference implements config parsing, weight loading via
//! `kestrel-weights`, target-layer feature fusion, the draft GQA layers with
//! grouped dynamic convolutions and MLP blocks, final RMSNorm, and the candidate
//! selector lattice with greedy and inverse-CDF sampling walks. The host
//! runtime executes the same draft block from prepared weights and target taps
//! over a backend context.

mod attention;
mod config;
mod conv;
mod error;
mod model;
mod ops;
pub mod runtime;
mod selector;
mod weights;

pub use attention::AttentionTrace;
pub use config::DraftConfig;
pub use config::DraftConfig as DFlash2Config;
pub use error::DraftError;
pub use model::{
    DraftBlockInput, DraftBlockOutput, DraftContextInput, DraftModel, DraftProposal, ForwardTrace,
    LayerTrace, TopKResult,
};
pub use runtime::{
    DENSE_QUANT_ENV, DFlash2Draft, DFlash2LoadOptions, DraftBlockProposal, DraftDenseQuant,
    DraftHeadSubset, DraftLoadOptions, DraftLoadRequest, DraftRuntime, DraftRuntimeError,
    DraftTaps, DraftVocab, ProposalFilter, ProposalRequest, RING_ALIGN, estimate_state_bytes,
    estimate_state_slot_bytes, estimate_weight_bytes, estimate_workspace_bytes,
};
pub use selector::{SamplingParams, SelectorInput, SelectorOutput};
pub use weights::{AttentionWeights, ConvWeights, DraftWeights, LayerWeights, MlpWeights};
