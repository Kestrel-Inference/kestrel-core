// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::BackendError;
use kestrel_weights::WeightError;

/// Errors produced while parsing model configuration, loading weights, or
/// executing a forward pass.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("model config error: {0}")]
    Config(String),
    #[error("model weight error: {0}")]
    Weights(String),
    #[error("model backend error: {0}")]
    Backend(String),
    #[error("unsupported model feature: {0}")]
    Unsupported(String),
    #[error("invalid forward input: {0}")]
    InvalidInput(String),
}

pub fn backend_error(error: BackendError) -> ModelError {
    ModelError::Backend(error.to_string())
}

pub fn weight_error(error: WeightError) -> ModelError {
    ModelError::Weights(error.to_string())
}
