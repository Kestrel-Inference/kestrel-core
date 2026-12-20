// SPDX-License-Identifier: Apache-2.0

//! Generic vision-tower backend extension contract (`kestrel.vision.ops` v1).
#![deny(unsafe_op_in_unsafe_fn)]

mod consts;
mod ops;
mod types;

pub use consts::*;
pub use ops::{
    GeluArgs, LayernormArgs, NormalizePatchifyArgs, Rope2dArgs, RowGatherArgs, ScatterEmbedArgs,
    SpatialMergeArgs, VarlenSdpaArgs, VisionOps,
};
pub use types::*;

#[cfg(test)]
mod layout_tests;
