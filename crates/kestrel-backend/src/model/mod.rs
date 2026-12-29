// SPDX-License-Identifier: Apache-2.0

//! Model package manifest parsing and safe loader for model packages
//! implementing the versioned C ABI v1.0 (`kestrel_model_v1.h`).

mod engine;
mod manifest;
mod package;
mod protocol;
mod round;

pub use engine::{
    ModelCreateConfig, ModelEngine, ModelFinishReason, ModelGenerateOutput, ModelGenerateRequest,
    ModelMediaItem, ModelStats, ModelThinkingBudget,
};
pub use manifest::{ModelLibrary, ModelManifest};
pub use package::{ModelPackage, ModelPackageMetadata};
pub use protocol::{PackageOutputParser, PackageProtocol};
pub use round::{ModelRoundWindow, RoundHandlers};
