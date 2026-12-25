// SPDX-License-Identifier: Apache-2.0

//! Load-time storage options for DFlash2 draft weight matrices.

use super::DraftRuntimeError;

/// Environment override selecting storage for DFlash2 draft matrices that use
/// backend `gemm`: `none`, `w8` (default), or `w4`.
pub const DENSE_QUANT_ENV: &str = "KESTREL_DFLASH2_DENSE_QUANT";

/// Generic dense storage policy for DFlash2 draft rank-2 matrices that feed
/// backend `gemm`.
///
/// Norms and convolution kernels remain dense. Packed NVFP4 sidecars apply
/// this policy to selector codebooks too. Legacy BF16 checkpoints store the
/// two large selector codebooks as compact W8 whenever dense quantization is
/// enabled (`W8` or `W4` projections); an explicit `Native` policy keeps the
/// historical dense F32 codebooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftDenseQuant {
    /// Compute-dtype dense storage (`none`).
    Native,
    /// Canonical INT8 per-channel symmetric storage (`w8`, default).
    #[default]
    W8,
    /// Canonical INT4 group-32 symmetric block-scaled storage (`w4`).
    W4,
    /// Canonical NVFP4 (E2M1 group-16 with E4M3 scales) storage (`nvfp4`).
    Nvfp4,
}

impl DraftDenseQuant {
    /// Parses `none`/`w8`/`w4` (with common aliases), case-insensitive.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "dense" | "off" | "native" => Ok(Self::Native),
            "w8" | "int8" | "per_channel" => Ok(Self::W8),
            "w4" | "int4" | "group32" => Ok(Self::W4),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => Err(format!(
                "unknown DFlash2 dense quantization '{other}' (expected none, w8, w4, or nvfp4)"
            )),
        }
    }
}

/// Load-time storage policy for a DFlash2 draft model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftLoadOptions {
    pub dense: DraftDenseQuant,
    /// Storage policy for the inner feed-forward matrices
    /// (`mlp.gate_up` and `mlp.down_proj`). The default keeps the wider W8
    /// precision for attention and selector matrices while halving the
    /// dominant MLP weight bytes.
    pub mlp: DraftDenseQuant,
    /// Optional selector codebook storage override. `None` follows `dense`
    /// (legacy checkpoints map non-Native dense modes to W8 codebooks).
    pub codebook: Option<DraftDenseQuant>,
}

impl Default for DraftLoadOptions {
    fn default() -> Self {
        Self {
            dense: DraftDenseQuant::W8,
            mlp: DraftDenseQuant::W4,
            codebook: None,
        }
    }
}

impl DraftLoadOptions {
    pub(super) fn codebook_mode(self, packed: bool, columns: u64) -> DraftDenseQuant {
        if let Some(codebook) = self.codebook {
            return codebook;
        }
        if packed {
            self.dense
        } else if matches!(self.dense, DraftDenseQuant::Native | DraftDenseQuant::Nvfp4) {
            DraftDenseQuant::Native
        } else if self.dense == DraftDenseQuant::W8
            && self.mlp == DraftDenseQuant::W4
            && columns.is_multiple_of(32)
        {
            DraftDenseQuant::W4
        } else {
            DraftDenseQuant::W8
        }
    }

    pub const fn new(dense: DraftDenseQuant) -> Self {
        Self {
            dense,
            mlp: dense,
            codebook: None,
        }
    }

    /// Overrides selector codebook storage independently of projection storage.
    pub const fn with_codebook(self, codebook: DraftDenseQuant) -> Self {
        Self {
            dense: self.dense,
            mlp: self.mlp,
            codebook: Some(codebook),
        }
    }

    /// Overrides the feed-forward MLP storage independently of dense
    /// attention/codebook storage.
    pub const fn with_mlp(self, mlp: DraftDenseQuant) -> Self {
        Self { mlp, ..self }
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
        Ok(Self::new(dense))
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
    fn default_is_w8_attention_w4_mlp_and_parser_accepts_documented_values() {
        let defaults = DraftLoadOptions::default();
        assert_eq!(defaults.dense, DraftDenseQuant::W8);
        assert_eq!(defaults.mlp, DraftDenseQuant::W4);
        assert_eq!(
            DraftLoadOptions::new(DraftDenseQuant::W8).mlp,
            DraftDenseQuant::W8
        );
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
            assert_eq!(options.codebook_mode(true, 256), mode);
        }
    }

    #[test]
    fn legacy_selector_codebooks_default_to_w8_but_keep_explicit_native() {
        assert_eq!(
            DraftLoadOptions::new(DraftDenseQuant::W8).codebook_mode(false, 256),
            DraftDenseQuant::W8
        );
        assert_eq!(
            DraftLoadOptions::new(DraftDenseQuant::W4).codebook_mode(false, 256),
            DraftDenseQuant::W8,
            "W4 projection policy keeps the large selector codebooks at W8"
        );
        assert_eq!(
            DraftLoadOptions::new(DraftDenseQuant::Native).codebook_mode(false, 256),
            DraftDenseQuant::Native
        );
        assert_eq!(
            DraftLoadOptions::default().codebook_mode(false, 256),
            DraftDenseQuant::W4
        );
        assert_eq!(
            DraftLoadOptions::default().codebook_mode(false, 4),
            DraftDenseQuant::W8
        );
    }

    #[test]
    fn explicit_codebook_override_is_independent_of_projection_mode() {
        let native_codebooks =
            DraftLoadOptions::new(DraftDenseQuant::W8).with_codebook(DraftDenseQuant::Native);
        assert_eq!(native_codebooks.dense, DraftDenseQuant::W8);
        assert_eq!(
            native_codebooks.codebook_mode(false, 256),
            DraftDenseQuant::Native
        );
        assert_eq!(
            native_codebooks.codebook_mode(true, 256),
            DraftDenseQuant::Native
        );

        let w8_codebooks =
            DraftLoadOptions::new(DraftDenseQuant::Native).with_codebook(DraftDenseQuant::W8);
        assert_eq!(w8_codebooks.codebook_mode(false, 256), DraftDenseQuant::W8);
        assert_eq!(w8_codebooks.codebook_mode(true, 256), DraftDenseQuant::W8);
    }
}
