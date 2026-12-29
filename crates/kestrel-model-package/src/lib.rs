// SPDX-License-Identifier: Apache-2.0

//! Shared Model Package ABI v1.0 glue for model package cdylibs.
//!
//! A model package implements [`Package`] for its crate and exports the v1.0
//! entry points through the `export_model_package!` macro (or manually with
//! `api`, [`query_v1`] and [`open_v1`]). The repeated C ABI boundary code
//! (argument validation, buffer/retry protocol, panic containment, media
//! validation and output parsing) lives here once instead of being copied into
//! every model repository.
//!
//! `unsafe` is confined to this crate's audited ABI boundary: raw pointers
//! cross only the `extern "C"` callbacks and every dereference is guarded by
//! caller-provided `struct_size`, length and null checks.

#![deny(unsafe_op_in_unsafe_fn)]

mod buffers;
mod chat;
mod engine;
mod media;
pub mod options;
mod plugin;
mod protocol;
mod request;
mod round;

#[cfg(test)]
mod tests;

pub use buffers::{
    copy_fixed, map_engine_error, map_protocol_error, usize_to_u64, write_error_text,
};
pub use chat::protocol_chat_render;
pub use engine::{
    EngineCreateParams, PackageEngine, RoundAdmitWindow, engine_create, engine_destroy,
    engine_generate, engine_stats,
};
pub use media::{
    MediaIndexTracker, MediaRowLayout, UniqueMediaRows, chunk_local_positions,
    deduplicate_media_rows, media_row_layout, unique_row_offsets, validate_no_stray_media_tokens,
    validate_non_overlapping_spans, validate_single_frame_rgb, validate_unique_media_indices,
};
pub use plugin::{Package, PackageInfo, api, open_v1, query_v1};
pub use protocol::{
    output_parser_destroy, output_parser_push, protocol_create, protocol_destroy,
    protocol_detokenize, protocol_model_info, protocol_output_parser_create, protocol_tokenize,
};
pub use round::engine_generate_round;
