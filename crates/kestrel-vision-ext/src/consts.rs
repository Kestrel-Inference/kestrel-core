// SPDX-License-Identifier: Apache-2.0

//! Generic vision-tower backend extension contract (`kestrel.vision.ops` v1).

use core::ffi::CStr;

pub const KESTREL_VISION_EXT_NAME: &CStr = c"kestrel.vision.ops";
pub const KESTREL_VISION_EXT_VERSION: u32 = 1;
pub const KESTREL_VISION_EXT_ABI_MAJOR: u32 = 1;
pub const KESTREL_VISION_EXT_ABI_MINOR: u32 = 1;
pub const KESTREL_VISION_EXT_V1_SIZE: u32 = 80;

pub const KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST: u32 = 1 << 0;
pub const KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER: u32 = 1 << 1;
pub const KESTREL_VISION_GELU_FLAG_TANH: u32 = 1 << 0;
pub const KESTREL_VISION_ROPE_FLAG_NEOX: u32 = 1 << 0;
pub const KESTREL_VISION_SDPA_FLAG_CAUSAL: u32 = 1 << 0;
pub const KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE: u32 = 1 << 0;
pub const KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE: u32 = 1 << 0;
pub const KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES: u32 = 1 << 0;
