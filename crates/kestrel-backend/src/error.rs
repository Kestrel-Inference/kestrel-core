// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use kestrel_backend_abi::{
    KESTREL_ERR_ABORTED, KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_CANCELLED, KESTREL_ERR_DEVICE,
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_NOT_FOUND,
    KESTREL_ERR_OUT_OF_MEMORY, KESTREL_ERR_UNSUPPORTED, KESTREL_OK, KestrelStatus, status_is_ok,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("failed to load plugin manifest {}: {message}", .path.display())]
    Manifest { path: PathBuf, message: String },
    #[error("invalid plugin manifest {}: {message}", .path.display())]
    ManifestInvalid { path: PathBuf, message: String },
    #[error("failed to load plugin library {}: {message}", .path.display())]
    Library { path: PathBuf, message: String },
    #[error("failed to resolve plugin symbol: {message}")]
    Symbol { message: String },
    #[error("plugin ABI violation: {message}")]
    Abi { message: String },
    #[error("backend operation {operation} failed with {name} (code {code})")]
    Status {
        operation: &'static str,
        code: u32,
        name: &'static str,
    },
    #[error("invalid argument: {message}")]
    InvalidArgument { message: String },
    #[error("not found: {}", .path.display())]
    NotFound { path: PathBuf },
}

impl BackendError {
    pub fn status(operation: &'static str, code: KestrelStatus) -> Self {
        Self::Status {
            operation,
            code,
            name: status_name(code),
        }
    }

    pub fn abi(message: impl Into<String>) -> Self {
        Self::Abi {
            message: message.into(),
        }
    }

    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::InvalidArgument {
            message: message.into(),
        }
    }
}

/// Converts a raw backend ABI status code into a [`BackendError`], keeping the
/// operation name for diagnostics.
pub fn check_backend_status(
    operation: &'static str,
    status: KestrelStatus,
) -> Result<(), BackendError> {
    if status_is_ok(status) {
        Ok(())
    } else {
        Err(BackendError::status(operation, status))
    }
}

pub(crate) fn status_name(code: KestrelStatus) -> &'static str {
    match code {
        KESTREL_OK => "KESTREL_OK",
        KESTREL_ERR_INVALID_ARG => "KESTREL_ERR_INVALID_ARG",
        KESTREL_ERR_UNSUPPORTED => "KESTREL_ERR_UNSUPPORTED",
        KESTREL_ERR_OUT_OF_MEMORY => "KESTREL_ERR_OUT_OF_MEMORY",
        KESTREL_ERR_DEVICE => "KESTREL_ERR_DEVICE",
        KESTREL_ERR_CANCELLED => "KESTREL_ERR_CANCELLED",
        KESTREL_ERR_ABORTED => "KESTREL_ERR_ABORTED",
        KESTREL_ERR_INTERNAL => "KESTREL_ERR_INTERNAL",
        KESTREL_ERR_NOT_FOUND => "KESTREL_ERR_NOT_FOUND",
        KESTREL_ERR_BUFFER_TOO_SMALL => "KESTREL_ERR_BUFFER_TOO_SMALL",
        _ => "UNKNOWN",
    }
}

#[cfg(test)]
mod tests;
