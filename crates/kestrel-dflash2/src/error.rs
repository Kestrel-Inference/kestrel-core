// SPDX-License-Identifier: Apache-2.0

#[derive(Debug, thiserror::Error)]
pub enum DraftError {
    #[error("dflash2 config error: {0}")]
    Config(String),
    #[error("dflash2 unsupported feature: {0}")]
    Unsupported(String),
    #[error("dflash2 weight error: {0}")]
    Weight(#[from] kestrel_weights::WeightError),
    #[error("dflash2 shape error: {0}")]
    Shape(String),
    #[error("dflash2 I/O error at {path}: {message}")]
    Io { path: String, message: String },
    #[error("dflash2 selector error: {0}")]
    Selector(String),
}
