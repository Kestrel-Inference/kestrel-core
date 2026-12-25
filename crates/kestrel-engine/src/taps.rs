// SPDX-License-Identifier: Apache-2.0

//! Shared hidden-state tap validation and capture helpers for speculative
//! drafting (DFlash2 tap layers).

use std::collections::BTreeSet;

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_models::ModelError;
use kestrel_models::device;
use kestrel_models::error::backend_error;

/// Validates that tap layers are non-empty, in range, and unique.
pub fn validate_tap_layers(layers: &[usize], num_hidden_layers: usize) -> Result<(), ModelError> {
    if layers.is_empty() {
        return Err(ModelError::Config(
            "tap capture requires at least one layer".to_string(),
        ));
    }
    let mut seen = BTreeSet::new();
    for &layer in layers {
        if layer >= num_hidden_layers {
            return Err(ModelError::Config(format!(
                "tap layer {layer} is outside num_hidden_layers {num_hidden_layers}"
            )));
        }
        if !seen.insert(layer) {
            return Err(ModelError::Config(format!(
                "tap layer {layer} is duplicated"
            )));
        }
    }
    Ok(())
}

/// Returns the tap slot index for `layer_idx`, when that layer is captured.
pub fn tap_slot_for_layer(layers: &[usize], layer_idx: usize) -> Option<usize> {
    layers.iter().position(|&layer| layer == layer_idx)
}

/// Copy arguments for capturing one layer's packed hidden-state tap row.
pub struct TapCopyArgs<'a> {
    pub context: &'a Context,
    pub stream: &'a Stream,
    pub buffer: &'a Buffer,
    pub num_taps: usize,
    pub slot: usize,
    pub row_bytes: u64,
    pub token_count: u64,
    pub source: &'a Buffer,
}

/// Copies the packed tokens of one layer into tap slot `slot` inside the
/// `[num_taps, tokens, hidden]` tap buffer.
pub fn copy_tap_rows(args: TapCopyArgs<'_>) -> Result<(), ModelError> {
    let slot_bytes = device::checked_mul(args.token_count, args.row_bytes, "tap slot bytes")?;
    if slot_bytes == 0 {
        return Ok(());
    }
    let num_taps = device::to_u64(args.num_taps, "num_taps")?;
    let slot_u64 = device::to_u64(args.slot, "tap slot")?;
    let required = device::checked_mul(num_taps, slot_bytes, "tap buffer bytes")?;
    if required > args.buffer.len() {
        return Err(ModelError::Backend(format!(
            "tap buffer {} bytes is smaller than required {required}",
            args.buffer.len()
        )));
    }
    let dst_offset = device::checked_mul(slot_u64, slot_bytes, "tap offset")?;
    args.context
        .copy_d2d(
            args.stream,
            args.buffer,
            dst_offset,
            args.source,
            0,
            slot_bytes,
        )
        .map_err(backend_error)
}

#[cfg(test)]
mod tests {
    use super::{tap_slot_for_layer, validate_tap_layers};
    use kestrel_models::ModelError;

    #[test]
    fn tap_layer_validation_accepts_direct_layers_and_rejects_bad() {
        assert!(validate_tap_layers(&[0, 2, 5], 6).is_ok());
        assert!(matches!(
            validate_tap_layers(&[], 6),
            Err(ModelError::Config(_))
        ));
        assert!(matches!(
            validate_tap_layers(&[6], 6),
            Err(ModelError::Config(_))
        ));
        assert!(matches!(
            validate_tap_layers(&[1, 1], 6),
            Err(ModelError::Config(_))
        ));
        assert_eq!(tap_slot_for_layer(&[0, 2, 5], 2), Some(1));
        assert_eq!(tap_slot_for_layer(&[0, 2, 5], 3), None);
    }
}
