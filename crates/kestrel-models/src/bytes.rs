// SPDX-License-Identifier: Apache-2.0

//! Checked byte-size arithmetic and state-buffer checks shared by model state
//! geometry (prefix snapshots, workspace validation).

use kestrel_backend::Buffer;

use crate::ModelError;

/// Converts a `usize` byte count to `u64`, failing closed on overflow.
pub fn to_u64(value: usize, what: &str) -> Result<u64, ModelError> {
    u64::try_from(value).map_err(|_| ModelError::Config(format!("{what} exceeds u64")))
}

/// Multiplies two byte counts, failing closed on overflow.
pub fn checked_mul(left: u64, right: u64, what: &str) -> Result<u64, ModelError> {
    left.checked_mul(right)
        .ok_or_else(|| ModelError::Config(format!("{what} overflows u64")))
}

/// Adds two byte counts, failing closed on overflow.
pub fn checked_add(left: u64, right: u64, what: &str) -> Result<u64, ModelError> {
    left.checked_add(right)
        .ok_or_else(|| ModelError::Config(format!("{what} overflows u64")))
}

/// Validates that a device/host state buffer matches the geometry-derived byte
/// length.
pub fn expect_buffer_len(buffer: &Buffer, expected: u64, what: &str) -> Result<(), ModelError> {
    if buffer.len() != expected {
        return Err(ModelError::Backend(format!(
            "prefix cache state buffer '{what}' has {} bytes, expected {expected} from config geometry",
            buffer.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{checked_add, checked_mul, to_u64};

    #[test]
    fn byte_arithmetic_fails_closed_on_overflow() {
        assert_eq!(to_u64(4, "x").expect("fits"), 4);
        assert_eq!(checked_mul(2, 3, "x").expect("fits"), 6);
        assert!(checked_mul(u64::MAX, 2, "x").is_err());
        assert_eq!(checked_add(2, 3, "x").expect("fits"), 5);
        assert!(checked_add(u64::MAX, 1, "x").is_err());
    }
}
