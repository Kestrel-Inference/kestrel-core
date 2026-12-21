// SPDX-License-Identifier: Apache-2.0

//! Physical IDs share the backend's non-negative signed 32-bit namespace.

use std::collections::VecDeque;

/// Infallible pool constructors cannot report configuration errors. Reserve no
/// slots for an invalid range so that allocation fails before exposing any IDs.
pub(crate) fn free_ids(first: i32, count: usize) -> VecDeque<i32> {
    if first < 0 || count > (i32::MAX - first) as usize + 1 {
        return VecDeque::new();
    }
    (first..=i32::MAX).take(count).collect()
}
