// SPDX-License-Identifier: Apache-2.0

use super::MAX_IMAGE_PIXELS;
use anyhow::{Context, Result, bail};
/// Preprocessing hyperparameters for a vision adapter.
#[derive(Debug, Clone, Copy)]
pub struct PreprocessConfig {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub merge_grouped: bool,
}

impl PreprocessConfig {
    /// Returns a copy with optional request-level `min_pixels` / `max_pixels` bounds applied.
    pub fn with_pixel_bounds(
        mut self,
        min_pixels: Option<usize>,
        max_pixels: Option<usize>,
    ) -> Result<Self> {
        let factor = self
            .patch_size
            .checked_mul(self.merge_size)
            .context("factor overflow")?;
        let floor_px = factor.checked_mul(factor).context("floor_px overflow")?;
        let ceil_px = self
            .max_pixels
            .max(16_777_216)
            .min(usize::try_from(MAX_IMAGE_PIXELS).context("image limit exceeds usize")?);
        if let (Some(lo), Some(hi)) = (min_pixels, max_pixels)
            && lo > hi
        {
            bail!("min_pixels ({lo}) must be <= max_pixels ({hi})");
        }
        if let Some(lo) = min_pixels {
            if lo < floor_px {
                bail!("min_pixels ({lo}) must be >= {floor_px} (patch_size * merge_size)^2");
            }
            self.min_pixels = lo.min(ceil_px);
        }
        if let Some(hi) = max_pixels {
            self.max_pixels = hi.min(ceil_px);
        }
        if self.min_pixels > self.max_pixels {
            bail!(
                "min_pixels ({}) must be <= max_pixels ({})",
                self.min_pixels,
                self.max_pixels
            );
        }
        Ok(self)
    }
}

pub(super) struct PatchGeometry {
    pub factor: usize,
    pub patch_dim: usize,
    pub merge_area: usize,
}

impl PreprocessConfig {
    pub(super) fn geometry(&self) -> Result<PatchGeometry> {
        if self.patch_size == 0 || self.temporal_patch_size == 0 || self.merge_size == 0 {
            bail!("patch and merge dimensions must be positive");
        }
        let patch_dim = self
            .patch_size
            .checked_mul(self.patch_size)
            .and_then(|area| area.checked_mul(self.temporal_patch_size))
            .and_then(|count| count.checked_mul(3))
            .context("patch byte count overflow")?;
        Ok(PatchGeometry {
            factor: self
                .patch_size
                .checked_mul(self.merge_size)
                .context("factor overflow")?,
            merge_area: self
                .merge_size
                .checked_mul(self.merge_size)
                .context("merge area overflow")?,
            patch_dim,
        })
    }
}
