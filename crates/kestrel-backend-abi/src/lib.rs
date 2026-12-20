#![forbid(unsafe_code)]

//! Versioned C ABI v1 for Kestrel Runtime backend plugins.

mod consts;
mod helpers;
mod types;
mod vtable;

pub use consts::*;
pub use helpers::*;
pub use types::*;
pub use vtable::*;

#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod layout_tests_helpers;
