// SPDX-License-Identifier: Apache-2.0

//! Load-time storage options for DFlash2 draft weight matrices.

use super::DraftRuntimeError;

/// Environment override selecting storage for DFlash2 draft matrices that use
/// backend `gemm`: `none`, `w8` (default), or `w4`.
pub const DENSE_QUANT_ENV: &str = "KESTREL_DFLASH2_DENSE_QUANT";

/// Generic dense storage policy for DFlash2 draft rank-2 matrices that feed
/// backend `gemm`.
///
/// Norms and convolution kernels remain dense. Packed NVFP4 sidecars
/// apply this policy to selector codebooks too. Legacy codebooks remain dense.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftDenseQuant {
    /// Compute-dtype dense storage (`none`).
    Native,
    /// Canonical INT8 per-channel symmetric storage (`w8`, default).
    #[default]
    W8,
    /// Canonical INT4 group-32 symmetric block-scaled storage (`w4`).
    W4,
}

impl DraftDenseQuant {
    /// Parses `none`/`w8`/`w4` (with common aliases), case-insensitive.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "dense" | "off" | "native" => Ok(Self::Native),
            "w8" | "int8" | "per_channel" => Ok(Self::W8),
            "w4" | "int4" | "group32" => Ok(Self::W4),
            other => Err(format!(
                "unknown DFlash2 dense quantization '{other}' (expected none, w8, or w4)"
            )),
        }
    }
}

/// Load-time storage policy for a DFlash2 draft model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftLoadOptions {
    pub dense: DraftDenseQuant,
}

impl Default for DraftLoadOptions {
    fn default() -> Self {
        Self {
            dense: DraftDenseQuant::W8,
        }
    }
}

impl DraftLoadOptions {
    pub(super) fn codebook_mode(self, packed: bool) -> DraftDenseQuant {
        if packed {
            self.dense
        } else {
            DraftDenseQuant::Native
        }
    }

    pub const fn new(dense: DraftDenseQuant) -> Self {
        Self { dense }
    }

    /// Parses a `KESTREL_DFLASH2_DENSE_QUANT` value (`none`, `w8`, `w4`).
    pub fn parse_dense(value: &str) -> Result<DraftDenseQuant, String> {
        DraftDenseQuant::parse(value)
    }

    /// Reads the draft dense quantization override from the environment.
    /// Intended to be called once during load/planning, never on a forward hot
    /// path.
    pub fn from_env() -> Result<Self, DraftRuntimeError> {
        let Some(raw) = std::env::var_os(DENSE_QUANT_ENV) else {
            return Ok(Self::default());
        };
        let text = raw.to_str().ok_or_else(|| {
            DraftRuntimeError::Config(format!("{DENSE_QUANT_ENV} is not valid UTF-8"))
        })?;
        let dense = Self::parse_dense(text).map_err(|message| {
            DraftRuntimeError::Config(format!("{DENSE_QUANT_ENV}: {message}"))
        })?;
        Ok(Self { dense })
    }

    /// Resolves load options from an explicit override and an environment
    /// value string (testable, avoids global environment mutation).
    pub fn resolve(
        explicit: Option<DraftDenseQuant>,
        env_value: Option<&str>,
    ) -> Result<Self, DraftRuntimeError> {
        match (explicit, env_value) {
            (Some(dense), _) => Ok(Self::new(dense)),
            (None, None) => Ok(Self::default()),
            (None, Some(text)) => {
                let dense = Self::parse_dense(text).map_err(|message| {
                    DraftRuntimeError::Config(format!("{DENSE_QUANT_ENV}: {message}"))
                })?;
                Ok(Self::new(dense))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_w8_and_parser_accepts_documented_values() {
        assert_eq!(DraftLoadOptions::default().dense, DraftDenseQuant::W8);
        assert_eq!(
            DraftLoadOptions::parse_dense("none").expect("none"),
            DraftDenseQuant::Native
        );
        assert_eq!(
            DraftLoadOptions::parse_dense("w8").expect("w8"),
            DraftDenseQuant::W8
        );
        assert_eq!(
            DraftLoadOptions::parse_dense("W4").expect("w4"),
            DraftDenseQuant::W4
        );
        assert!(DraftLoadOptions::parse_dense("fp8").is_err());
    }

    #[test]
    fn resolve_prefers_explicit_and_applies_env_fallback() {
        assert_eq!(
            DraftLoadOptions::resolve(Some(DraftDenseQuant::Native), Some("fp8"))
                .expect("explicit wins")
                .dense,
            DraftDenseQuant::Native
        );
        assert_eq!(
            DraftLoadOptions::resolve(None, Some("w4"))
                .expect("env fallback")
                .dense,
            DraftDenseQuant::W4
        );
        assert_eq!(
            DraftLoadOptions::resolve(None, None)
                .expect("default")
                .dense,
            DraftDenseQuant::W8
        );
        assert!(DraftLoadOptions::resolve(None, Some("bad")).is_err());
    }
}

#[cfg(test)]
mod selector_tests {
    use super::{DraftDenseQuant, DraftLoadOptions};
    #[test]
    fn packed_selector_uses_the_planned_precision() {
        for mode in [
            DraftDenseQuant::W8,
            DraftDenseQuant::W4,
            DraftDenseQuant::Native,
        ] {
            let options = DraftLoadOptions::new(mode);
            assert_eq!(options.codebook_mode(true), mode);
            assert_eq!(options.codebook_mode(false), DraftDenseQuant::Native);
        }
    }
}
