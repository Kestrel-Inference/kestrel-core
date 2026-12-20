// SPDX-License-Identifier: Apache-2.0

/// Generic host runtime errors for the backend-op DFlash2 draft orchestration.
///
/// This is deliberately independent of any model package error type; packages
/// map it onto their own error enums at the boundary.
#[derive(Debug, thiserror::Error)]
pub enum DraftRuntimeError {
    #[error("dflash2 config error: {0}")]
    Config(String),
    #[error("dflash2 unsupported feature: {0}")]
    Unsupported(String),
    #[error("dflash2 weight error: {0}")]
    Weights(String),
    #[error("dflash2 backend error: {0}")]
    Backend(String),
    #[error("dflash2 invalid input: {0}")]
    InvalidInput(String),
}

impl From<crate::DraftError> for DraftRuntimeError {
    fn from(error: crate::DraftError) -> Self {
        match error {
            crate::DraftError::Config(message) => Self::Config(message),
            crate::DraftError::Unsupported(message) => Self::Unsupported(message),
            crate::DraftError::Weight(error) => Self::Weights(error.to_string()),
            crate::DraftError::Shape(message) => Self::Weights(message),
            crate::DraftError::Io { path, message } => Self::Weights(format!("{path}: {message}")),
            crate::DraftError::Selector(message) => Self::InvalidInput(message),
        }
    }
}
