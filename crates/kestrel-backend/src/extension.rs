// SPDX-License-Identifier: Apache-2.0

//! Shared copying and validation of model-owned extension vtables.

use crate::error::BackendError;
use crate::plugin::ExtensionTable;

/// Copies and validates a versioned model extension vtable.
///
/// Checks the queried version, vtable byte size, null pointer and leading
/// `struct_size`, copies the full v1 table, then runs `validate` on the copy.
/// Validation details are reported as `{name} extension table {detail}`.
pub fn copy_extension_table<T: Copy>(
    name: &str,
    expected_version: u32,
    expected_size: u32,
    table: &ExtensionTable,
    validate: impl FnOnce(&T) -> Result<(), String>,
) -> Result<T, BackendError> {
    let version = table.version();
    if version != expected_version {
        return Err(BackendError::abi(format!(
            "{name} extension version {version} does not match expected {expected_version}"
        )));
    }
    let vtable_size = table.vtable_size();
    if vtable_size < expected_size {
        return Err(BackendError::abi(format!(
            "{name} extension vtable_size {vtable_size} is smaller than {expected_size}"
        )));
    }
    let vtable_ptr = table.raw_vtable_ptr();
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(format!(
            "{name} extension returned a null vtable pointer"
        )));
    }
    // SAFETY: vtable_size >= expected_size guarantees the leading u32
    // struct_size is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < expected_size {
        return Err(BackendError::abi(format!(
            "{name} extension table struct_size {header_size} is smaller than {expected_size}"
        )));
    }
    // SAFETY: the table is at least expected_size bytes as validated above;
    // read_unaligned reads a fully initialized v1 prefix.
    let copied = unsafe { vtable_ptr.cast::<T>().read_unaligned() };
    validate(&copied)
        .map_err(|detail| BackendError::abi(format!("{name} extension table {detail}")))?;
    Ok(copied)
}
