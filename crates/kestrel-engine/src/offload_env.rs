// SPDX-License-Identifier: Apache-2.0

//! Load-time host-expert offload environment configuration shared by model
//! packages.
//!
//! `KESTREL_EXPERT_VRAM_MB` enables offload with a bounded device expert
//! cache; `KESTREL_EXPERT_STORE_DIR` selects an optional file-backed host
//! store (the directory is created when it does not exist). Environment
//! variables are read only during model loading, never on a forward hot path.

use std::ffi::OsString;
use std::path::PathBuf;

use kestrel_models::ModelError;

/// Parsed load-time offload environment configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffloadEnvConfig {
    /// Device bytes reserved for cached routed-expert slots.
    pub vram_cache_bytes: u64,
    /// Directory for the file-backed packed expert store.
    pub store_dir: Option<PathBuf>,
}

/// Parses one MiB environment value into bytes with overflow checking.
pub fn parse_vram_mb_named(text: &str, env_name: &str) -> Result<u64, ModelError> {
    let trimmed = text.trim();
    let mb: u64 = trimmed.parse().map_err(|_| {
        ModelError::Config(format!(
            "{env_name} must be a non-negative integer number of MiB, got '{text}'"
        ))
    })?;
    mb.checked_mul(1024 * 1024)
        .ok_or_else(|| ModelError::Config(format!("{env_name} value {mb} MiB overflows u64 bytes")))
}

/// Resolves the offload configuration from explicit environment entries.
/// Returns `Ok(None)` when the VRAM entry is unset or not valid UTF-8 is
/// handled as an error when set.
pub fn offload_config_from_env_entries(
    vram_entry: Option<(&'static str, OsString)>,
    store_entry: Option<(&'static str, OsString)>,
) -> Result<Option<OffloadEnvConfig>, ModelError> {
    let Some((vram_env, raw_mb)) = vram_entry else {
        return Ok(None);
    };
    let text = raw_mb
        .to_str()
        .ok_or_else(|| ModelError::Config(format!("{vram_env} is not valid UTF-8")))?;
    let vram_cache_bytes = parse_vram_mb_named(text, vram_env)?;
    let store_dir = match store_entry {
        None => None,
        Some((store_env, raw_dir)) => {
            let path = PathBuf::from(raw_dir);
            if path.as_os_str().is_empty() {
                return Err(ModelError::Config(format!("{store_env} must not be empty")));
            }
            std::fs::create_dir_all(&path).map_err(|error| {
                ModelError::Config(format!(
                    "failed to create {store_env} directory '{}': {error}",
                    path.display()
                ))
            })?;
            Some(path)
        }
    };
    Ok(Some(OffloadEnvConfig {
        vram_cache_bytes,
        store_dir,
    }))
}

/// Reads the offload environment using the caller-supplied environment
/// variable names.
pub fn offload_config_from_env(
    vram_env: &'static str,
    store_env: &'static str,
) -> Result<Option<OffloadEnvConfig>, ModelError> {
    offload_config_from_env_entries(
        std::env::var_os(vram_env).map(|value| (vram_env, value)),
        std::env::var_os(store_env).map(|value| (store_env, value)),
    )
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::{offload_config_from_env_entries, parse_vram_mb_named};

    #[test]
    fn vram_mb_parses_and_rejects_malformed_values() {
        assert_eq!(
            parse_vram_mb_named(" 8 ", "E").expect("8 MiB"),
            8 * 1024 * 1024
        );
        for bad in ["-1", "1.5", "abc", "", "18446744073709551615"] {
            let error = parse_vram_mb_named(bad, "E").expect_err("invalid MiB");
            assert!(
                matches!(error, kestrel_models::ModelError::Config(_)),
                "{bad}"
            );
        }
    }

    #[test]
    fn unset_vram_entry_disables_offload() {
        assert_eq!(
            offload_config_from_env_entries(None, None).expect("unset"),
            None
        );
    }

    #[test]
    fn store_dir_requires_vram_entry_and_non_empty_path() {
        let store = Some(("STORE", OsString::from("")));
        let error = offload_config_from_env_entries(Some(("VRAM", OsString::from("4"))), store)
            .expect_err("empty store dir");
        assert!(matches!(error, kestrel_models::ModelError::Config(_)));
    }
}
