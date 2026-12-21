// SPDX-License-Identifier: Apache-2.0

use anyhow::{Result, bail};
use serde_json::Value;

const DEFAULT_PATCH_SIZE: usize = 16;
const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 1;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_MIN_PIXELS: usize = 64 * 32 * 32;
const DEFAULT_MAX_PIXELS: usize = 1280 * 32 * 32;
const DEFAULT_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const DEFAULT_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];
const DEFAULT_USE_MROPE_3D: bool = false;
const DEFAULT_MERGE_GROUPED_PATCHES: bool = false;

/// Config-driven preprocessing and rotary adapter parameters for vision encoders.
///
/// All fields are read from explicit values in the HuggingFace `config.json` root and
/// its `vision_config`; missing fields fall back to the documented generic defaults in
/// [`VisionAdapterConfig::default`]. No model-family names are inspected or matched.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionAdapterConfig {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub use_mrope_3d: bool,
    pub interleaved_mrope: bool,
    pub mrope_section: [i32; 3],
    pub merge_grouped_patches: bool,
}

impl Default for VisionAdapterConfig {
    /// Generic vision encoder defaults used whenever a field is absent from config:
    /// `patch_size = 16`, `temporal_patch_size = 1`, `merge_size = 2`, pixel bounds
    /// `[64 * 32 * 32, 1280 * 32 * 32]`, mean/std `[0.5, 0.5, 0.5]`, 3D M-RoPE and
    /// grouped patch merging disabled, and non-interleaved M-RoPE. `mrope_section`
    /// starts at `[0, 0, 0]` and is resolved from `rotary_dim` by
    /// [`VisionAdapterConfig::from_config_json`].
    fn default() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            min_pixels: DEFAULT_MIN_PIXELS,
            max_pixels: DEFAULT_MAX_PIXELS,
            image_mean: DEFAULT_IMAGE_MEAN,
            image_std: DEFAULT_IMAGE_STD,
            use_mrope_3d: DEFAULT_USE_MROPE_3D,
            interleaved_mrope: crate::mrope::DEFAULT_MROPE_INTERLEAVED,
            mrope_section: [0, 0, 0],
            merge_grouped_patches: DEFAULT_MERGE_GROUPED_PATCHES,
        }
    }
}

impl VisionAdapterConfig {
    /// Resolves adapter config from a HuggingFace `config.json` root and text `rotary_dim`.
    ///
    /// Explicit fields are read from `vision_config` first and then from the root object:
    /// `patch_size`, `temporal_patch_size`, `merge_size` (or its `spatial_merge_size`
    /// alias), `min_pixels`, `max_pixels`, `image_mean`, `image_std`, `use_mrope_3d`, and
    /// `merge_grouped_patches`. M-RoPE parameters are read from
    /// `text_config.rope_parameters`, `text_config.rope_scaling`, root `rope_parameters`,
    /// or root `rope_scaling` (`mrope_section`, `mrope_interleaved` /
    /// `interleaved_mrope`).
    pub fn from_config_json(root: &Value, rotary_dim: usize) -> Self {
        let vision = root.get("vision_config");
        let mut cfg = Self::default();
        if let Some(value) = positive_usize(root, vision, "patch_size") {
            cfg.patch_size = value;
        }
        if let Some(value) = positive_usize(root, vision, "temporal_patch_size") {
            cfg.temporal_patch_size = value;
        }
        if let Some(value) = positive_usize(root, vision, "merge_size")
            .or_else(|| positive_usize(root, vision, "spatial_merge_size"))
        {
            cfg.merge_size = value;
        }
        if let Some(value) = positive_usize(root, vision, "min_pixels") {
            cfg.min_pixels = value;
        }
        if let Some(value) = positive_usize(root, vision, "max_pixels") {
            cfg.max_pixels = value;
        }
        if let Some(value) = rgb_triplet(root, vision, "image_mean") {
            cfg.image_mean = value;
        }
        if let Some(value) = rgb_triplet(root, vision, "image_std") {
            cfg.image_std = value;
        }
        if let Some(value) = boolean(root, vision, "use_mrope_3d") {
            cfg.use_mrope_3d = value;
        }
        if let Some(value) = boolean(root, vision, "merge_grouped_patches") {
            cfg.merge_grouped_patches = value;
        }

        let text = root.get("text_config");
        let rope_candidates = [
            text.and_then(|value| value.get("rope_parameters")),
            text.and_then(|value| value.get("rope_scaling")),
            root.get("rope_parameters"),
            root.get("rope_scaling"),
        ];
        let explicit_section = rope_candidates
            .iter()
            .flatten()
            .find_map(|params| parse_mrope_section(params));
        let explicit_interleaved = rope_candidates
            .iter()
            .flatten()
            .find_map(|params| parse_mrope_interleaved(params));
        let (mrope_section, interleaved_mrope) =
            crate::mrope::resolve_mrope_config(rotary_dim, explicit_section, explicit_interleaved);
        cfg.mrope_section = mrope_section;
        cfg.interleaved_mrope = interleaved_mrope;
        cfg
    }

    /// Applies optional per-request `min_pixels` / `max_pixels` overrides cleanly.
    pub fn with_pixel_bounds(
        mut self,
        min_pixels: Option<usize>,
        max_pixels: Option<usize>,
    ) -> Result<Self> {
        let factor = self.patch_size.saturating_mul(self.merge_size).max(1);
        let floor_px = factor * factor;
        if let Some(lo) = min_pixels {
            if lo < floor_px {
                bail!("min_pixels ({lo}) must be >= {floor_px} (patch_size * merge_size)^2");
            }
            self.min_pixels = lo;
        }
        if let Some(hi) = max_pixels {
            if hi < self.min_pixels {
                bail!(
                    "max_pixels ({hi}) must be >= min_pixels ({})",
                    self.min_pixels
                );
            }
            self.max_pixels = hi;
        }
        Ok(self)
    }
}

fn lookup<'a>(root: &'a Value, vision: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    vision
        .and_then(|value| value.get(key))
        .or_else(|| root.get(key))
}

fn positive_usize(root: &Value, vision: Option<&Value>, key: &str) -> Option<usize> {
    let value = lookup(root, vision, key)?;
    if let Some(value) = value.as_u64() {
        return usize::try_from(value).ok().filter(|&value| value > 0);
    }
    crate::preprocess::grid_cells(value.as_f64()?).filter(|&v| v > 0)
}

fn boolean(root: &Value, vision: Option<&Value>, key: &str) -> Option<bool> {
    lookup(root, vision, key).and_then(Value::as_bool)
}

fn rgb_triplet(root: &Value, vision: Option<&Value>, key: &str) -> Option<[f32; 3]> {
    let array = lookup(root, vision, key)?.as_array()?;
    if array.len() != 3 {
        return None;
    }
    let mut values = [0.0_f32; 3];
    for (index, item) in array.iter().enumerate() {
        let value = item.as_f64()? as f32;
        if !value.is_finite() {
            return None;
        }
        values[index] = value;
    }
    Some(values)
}

fn parse_mrope_section(params: &Value) -> Option<[i32; 3]> {
    let array = params.get("mrope_section")?.as_array()?;
    if array.len() != 3 {
        return None;
    }
    let mut section = [0_i32; 3];
    for (index, item) in array.iter().enumerate() {
        section[index] = i32::try_from(item.as_i64()?).ok()?;
    }
    Some(section)
}

fn parse_mrope_interleaved(params: &Value) -> Option<bool> {
    params
        .get("mrope_interleaved")
        .or_else(|| params.get("interleaved_mrope"))
        .and_then(Value::as_bool)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::mrope::default_mrope_section;

    #[test]
    fn explicit_config_drives_adapter_for_arbitrary_model_names() {
        let root = json!({
            "architectures": ["TotallyCustomVisionModel"],
            "model_type": "arbitrary_vlm",
            "vision_config": {
                "patch_size": 8,
                "temporal_patch_size": 3,
                "merge_size": 4,
                "min_pixels": 1000,
                "max_pixels": 9000,
                "image_mean": [0.1, 0.2, 0.3],
                "image_std": [0.4, 0.5, 0.6],
                "use_mrope_3d": true,
                "merge_grouped_patches": true,
            },
            "text_config": {
                "rope_parameters": {
                    "mrope_section": [8, 6, 2],
                    "mrope_interleaved": true,
                },
            },
        });
        let cfg = VisionAdapterConfig::from_config_json(&root, 32);
        assert_eq!(cfg.patch_size, 8);
        assert_eq!(cfg.temporal_patch_size, 3);
        assert_eq!(cfg.merge_size, 4);
        assert_eq!(cfg.min_pixels, 1000);
        assert_eq!(cfg.max_pixels, 9000);
        assert_eq!(cfg.image_mean, [0.1, 0.2, 0.3]);
        assert_eq!(cfg.image_std, [0.4, 0.5, 0.6]);
        assert!(cfg.use_mrope_3d);
        assert!(cfg.merge_grouped_patches);
        assert_eq!(cfg.mrope_section, [8, 6, 2]);
        assert!(cfg.interleaved_mrope);

        // Renaming the model must not change any derived behavior.
        let mut renamed = root.clone();
        renamed["architectures"] = json!(["AnotherCustomModel"]);
        renamed["model_type"] = json!("another_vlm");
        assert_eq!(VisionAdapterConfig::from_config_json(&renamed, 32), cfg);
    }

    #[test]
    fn root_fields_and_rope_scaling_aliases_are_read() {
        let root = json!({
            "model_type": "generic_vlm",
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "min_pixels": 4096,
            "max_pixels": 16384,
            "image_mean": [0.11, 0.22, 0.33],
            "image_std": [0.44, 0.55, 0.66],
            "use_mrope_3d": true,
            "text_config": {
                "rope_scaling": {
                    "mrope_section": [10, 12, 10],
                    "interleaved_mrope": false,
                },
            },
        });
        let cfg = VisionAdapterConfig::from_config_json(&root, 64);
        assert_eq!(cfg.patch_size, 14);
        assert_eq!(cfg.temporal_patch_size, 2);
        assert_eq!(cfg.merge_size, 2);
        assert_eq!(cfg.min_pixels, 4096);
        assert_eq!(cfg.max_pixels, 16384);
        assert_eq!(cfg.image_mean, [0.11, 0.22, 0.33]);
        assert_eq!(cfg.image_std, [0.44, 0.55, 0.66]);
        assert!(cfg.use_mrope_3d);
        assert_eq!(cfg.mrope_section, [10, 12, 10]);
        assert!(!cfg.interleaved_mrope);
    }

    #[test]
    fn absent_fields_use_documented_generic_defaults() {
        let cfg = VisionAdapterConfig::from_config_json(&json!({}), 128);
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.temporal_patch_size, 1);
        assert_eq!(cfg.merge_size, 2);
        assert_eq!(cfg.min_pixels, 64 * 32 * 32);
        assert_eq!(cfg.max_pixels, 1280 * 32 * 32);
        assert_eq!(cfg.image_mean, [0.5, 0.5, 0.5]);
        assert_eq!(cfg.image_std, [0.5, 0.5, 0.5]);
        assert!(!cfg.use_mrope_3d);
        assert_eq!(cfg.mrope_section, default_mrope_section(128));
        assert_eq!(cfg.mrope_section, [22, 21, 21]);
        assert!(!cfg.interleaved_mrope);
        assert!(!cfg.merge_grouped_patches);
    }

    #[test]
    fn pixel_bounds_override_validates_against_patch_merge_factor() {
        let base = VisionAdapterConfig::from_config_json(
            &json!({"vision_config": {"use_mrope_3d": true}}),
            64,
        );
        assert!(base.use_mrope_3d);
        assert_eq!(base.mrope_section, [11, 11, 10]);
        assert!(!base.interleaved_mrope);

        let overridden = base
            .with_pixel_bounds(Some(4 * 32 * 32), Some(512 * 32 * 32))
            .unwrap();
        assert_eq!(overridden.min_pixels, 4 * 32 * 32);
        assert_eq!(overridden.max_pixels, 512 * 32 * 32);
        assert!(base.with_pixel_bounds(Some(100), None).is_err());
        assert!(
            base.with_pixel_bounds(Some(10 * 32 * 32), Some(4 * 32 * 32))
                .is_err()
        );
    }

    #[test]
    fn invalid_explicit_values_fall_back_to_generic_defaults() {
        let root = json!({
            "vision_config": {
                "patch_size": 0,
                "image_mean": [0.1, 0.2],
                "use_mrope_3d": "yes",
            },
            "rope_scaling": {
                "mrope_section": [1, 2, 3],
                "mrope_interleaved": true,
            },
        });
        let cfg = VisionAdapterConfig::from_config_json(&root, 64);
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.image_mean, [0.5, 0.5, 0.5]);
        assert!(!cfg.use_mrope_3d);
        // [1, 2, 3] sums to 6 != rotary_dim / 2 = 32, so the generic split is used.
        assert_eq!(cfg.mrope_section, [11, 11, 10]);
        assert!(cfg.interleaved_mrope);
    }
}

#[cfg(test)]
mod dimension_tests {
    #[test]
    fn reject_float_at_exclusive_dimension_limit() {
        let root = serde_json::json!({"width":18446744073709551616.0});
        assert_eq!(super::positive_usize(&root, None, "width"), None);
    }
}
