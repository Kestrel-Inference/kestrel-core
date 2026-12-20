// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust media preprocessing for Kestrel: image/video decoding, smart-resize grid,
//! patch packing, 3D M-RoPE positions, WAV decoding, and log-mel extraction.

#![forbid(unsafe_code)]

pub mod arch;
pub mod audio;
pub mod media;
pub mod media_tokens;
pub mod mrope;
pub mod preprocess;
mod preprocess_decode;
mod preprocess_video;

pub use arch::VisionAdapterConfig;
pub use audio::{
    AudioFeatures, AudioMelConfig, DEFAULT_AUDIO_SAMPLE_RATE, DecodedAudio, MAX_AUDIO_BYTES,
    MAX_AUDIO_SAMPLES, MAX_AUDIO_SECS, MelScale, decode_wav_mono_f32, decode_wav_mono_f32_to_rate,
    extract_log_mel_spectrogram,
};
pub use media::{
    AUDIO_END, AUDIO_PAD, AUDIO_PLACEHOLDER, AUDIO_START, ExpandedMediaPrompt, IMAGE_PAD,
    MediaExpansion, MediaKind, MediaTextSpan, VIDEO_PAD, VIDEO_PLACEHOLDER, VISION_END,
    VISION_PLACEHOLDER, VISION_START, expand_media_placeholders, split_media_placeholders,
    video_grid_t,
};
pub use media_tokens::{
    ExpandedMediaTokenSpan, ExpandedMediaTokens, MediaTokenIds, expand_media_token_ids,
};
pub use mrope::{build_mrope_3d_positions, default_mrope_section, resolve_mrope_config};
pub use preprocess::{
    MAX_IMAGE_DIM, MAX_IMAGE_PIXELS, MediaStepItem, PreparedVisionBatch, PreprocessConfig,
    ResizedGrid, RgbImage, Rope2DTables, build_rope_2d_tables, decode_base64_data_url,
    decode_image_bytes, decode_image_data_url, decode_ppm, decode_raw_rgb, fnv1a_64_bytes,
    fnv1a_64_image, pack_rgb_patches, pack_rgb_video_slice, prepare_media_step_batch,
    prepare_step_vision_batch, prepare_video_batch, prepare_vision_batch, resize_rgb_bilinear,
    smart_resize_grid,
};
