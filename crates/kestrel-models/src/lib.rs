// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]
// Backend handles are thread-confined; Arc only shares the tied embedding weight.
#![allow(clippy::arc_with_non_send_sync)]

mod config;
pub mod device;
pub mod error;
mod load;
mod model;
pub mod validate;

pub use config::DenseConfig;
pub use error::ModelError;
pub use model::{
    DenseModel, ForwardInput, ForwardOutput, StageBatch, StageForwardInput, StageForwardOutput,
};
