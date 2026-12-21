// SPDX-License-Identifier: Apache-2.0

mod batch;
mod decode;
mod patches;
mod preprocess_config;
mod resize;
mod rgb_image;
mod rope_2d_tables;

pub use batch::{
    MediaStepItem, PreparedVisionBatch, prepare_media_step_batch, prepare_step_vision_batch,
    prepare_video_batch, prepare_vision_batch,
};
pub use decode::{
    MAX_IMAGE_DIM, MAX_IMAGE_PIXELS, decode_base64_data_url, decode_image_bytes,
    decode_image_data_url, decode_ppm, decode_raw_rgb, fnv1a_64_bytes, fnv1a_64_image,
};
pub use patches::{pack_rgb_patches, pack_rgb_video_slice};
pub use preprocess_config::PreprocessConfig;
pub use resize::{ResizedGrid, resize_rgb_bilinear, smart_resize_grid};
pub use rgb_image::RgbImage;
pub use rope_2d_tables::{Rope2DTables, build_rope_2d_tables};

// Both metadata and resize policies must supply an already integral cell count.
pub(super) fn grid_cells(value: f64) -> Option<usize> {
    if (0.0..2.0f64.powi(usize::BITS.cast_signed())).contains(&value) && value.fract() == 0.0 {
        Some(value as usize)
    } else {
        None
    }
}

#[cfg(test)]
mod tests;
