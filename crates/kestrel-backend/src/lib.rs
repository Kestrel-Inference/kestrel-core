// SPDX-License-Identifier: Apache-2.0

//! Safe host facade, dynamic loader, RAII handles, and typed op API for
//! Kestrel Runtime backend plugins implementing the versioned C ABI v1.

#![deny(unsafe_op_in_unsafe_fn)]
// Raw FFI handles use Arc to enforce drop order while remaining thread-confined.
#![allow(
    clippy::arc_with_non_send_sync,
    reason = "Reference counted device handles have thread affinity"
)]

mod error;
mod extension;
mod ffi;
mod graph;
mod handles;
mod inner;
mod manifest;
mod model;
mod ops;
mod plugin;
mod view;

#[cfg(test)]
mod tests;

pub use error::{BackendError, check_backend_status};
pub use extension::copy_extension_table;
pub use graph::Graph;
pub use handles::{Buffer, Context, Event, HostBuffer, PreparedWeight, Stream};
pub use manifest::{PluginLibrary, PluginManifest, discover_manifest_paths};
pub use model::{
    ModelCreateConfig, ModelEngine, ModelFinishReason, ModelGenerateOutput, ModelGenerateRequest,
    ModelLibrary, ModelManifest, ModelMediaItem, ModelPackage, ModelPackageMetadata,
    ModelRoundWindow, ModelStats, ModelThinkingBudget, PackageOutputParser, PackageProtocol,
    RoundHandlers,
};
pub use ops::{
    AddArgs, ArgmaxArgs, EmbeddingArgs, ExpertPool, ExpertPoolLayout, ExpertUpload, GemmArgs,
    HostQuantKind, HostQuantMatrix, KvCacheWriteArgs, MoeForwardArgs, MoeForwardCachedArgs,
    MoeRouteArgs, PagedAttentionArgs, RmsNormArgs, RopeArgs, SampleArgs, SigmoidMulArgs,
    SiluAndMulArgs, TopkArgs,
};
pub use plugin::{DeviceCaps, ExtensionTable, Plugin, PluginMetadata};
pub use view::{TensorView, WeightDataSource, WeightView};
