// SPDX-License-Identifier: Apache-2.0

use super::{RgbImage, decode::validate_image_dims};
use anyhow::{Context, Result, bail};
/// Target resized dimensions and ViT patch grid geometry for one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizedGrid {
    pub height: usize,
    pub width: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl ResizedGrid {
    #[inline]
    pub fn num_patches(self) -> usize {
        self.grid_h * self.grid_w
    }

    #[inline]
    pub fn num_merged_tokens(self) -> usize {
        self.merged_h * self.merged_w
    }
}

// Rounding is selected by the resize policy before converting to whole grid cells.
fn aligned_axis(cells: f64, factor: usize) -> Result<usize> {
    super::grid_cells(cells)
        .context("resize grid axis overflow")?
        .max(1)
        .checked_mul(factor)
        .context("resize grid axis overflow")
}

/// Dynamic-resolution smart resize for patch-based vision encoders.
pub fn smart_resize_grid(
    h: usize,
    w: usize,
    patch_size: usize,
    merge_size: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<ResizedGrid> {
    if h == 0 || w == 0 || patch_size == 0 || merge_size == 0 {
        bail!("smart_resize_grid: dims, patch_size, merge_size must be > 0");
    }
    if min_pixels == 0 || max_pixels < min_pixels {
        bail!("smart_resize_grid: invalid pixel bounds [{min_pixels}, {max_pixels}]");
    }
    let aspect = (h.max(w) as f64) / (h.min(w) as f64);
    if aspect > 200.0 {
        bail!("smart_resize_grid: aspect ratio {aspect:.1} exceeds 200:1 limit");
    }

    let factor = patch_size
        .checked_mul(merge_size)
        .context("factor overflow")?;
    let (f, hf, wf) = (factor as f64, h as f64, w as f64);
    let mut h_bar = aligned_axis((hf / f).round(), factor)?;
    let mut w_bar = aligned_axis((wf / f).round(), factor)?;

    let area = (h_bar as u128) * (w_bar as u128);
    if area > max_pixels as u128 {
        let beta = ((hf * wf) / (max_pixels as f64)).sqrt();
        h_bar = aligned_axis(((hf / beta) / f).floor(), factor)?;
        w_bar = aligned_axis(((wf / beta) / f).floor(), factor)?;
    } else if area < min_pixels as u128 {
        let beta = ((min_pixels as f64) / (hf * wf)).sqrt();
        h_bar = aligned_axis(((hf * beta) / f).ceil(), factor)?;
        w_bar = aligned_axis(((wf * beta) / f).ceil(), factor)?;
    }

    validate_image_dims(w_bar, h_bar)?;

    Ok(ResizedGrid {
        height: h_bar,
        width: w_bar,
        grid_h: h_bar / patch_size,
        grid_w: w_bar / patch_size,
        merged_h: h_bar / factor,
        merged_w: w_bar / factor,
    })
}

#[derive(Clone, Copy)]
struct AxisSample {
    low: usize,
    high: usize,
    weight_low: u64,
    weight_high: u64,
}

impl AxisSample {
    fn blend(self, low: u64, high: u64) -> u64 {
        low * self.weight_low + high * self.weight_high
    }
}

// Keep (index + 1/2) * src / dst - 1/2 exact until the final channel rounding.
// Validated axes are at most 2^14, so the numerator fits even on 32-bit hosts.
fn sample_axis(index: usize, src: usize, dst: usize) -> AxisSample {
    let denominator = 2 * dst;
    let numerator = ((2 * index + 1) * src)
        .saturating_sub(dst)
        .min((src - 1) * denominator);
    let low = numerator / denominator;
    let remainder = numerator % denominator;
    AxisSample {
        low,
        high: (low + 1).min(src - 1),
        weight_low: (denominator - remainder) as u64,
        weight_high: remainder as u64,
    }
}

/// Bilinear resize on raw interleaved RGB buffers `[H, W, 3]` with pixel-center alignment.
pub fn resize_rgb_bilinear(src: &RgbImage, dst_h: usize, dst_w: usize) -> Result<RgbImage> {
    validate_image_dims(dst_w, dst_h)?;
    src.validate()?;
    if src.height == dst_h && src.width == dst_w {
        return Ok(src.clone());
    }

    let (src_h, src_w) = (src.height, src.width);
    let x_map: Vec<_> = (0..dst_w).map(|dx| sample_axis(dx, src_w, dst_w)).collect();

    let denominator = 4 * dst_w as u64 * dst_h as u64;
    let mut dst = vec![0u8; dst_h * dst_w * 3];
    for dy in 0..dst_h {
        let y = sample_axis(dy, src_h, dst_h);
        let (row0, row1) = (y.low * src_w * 3, y.high * src_w * 3);
        for (dx, &x) in x_map.iter().enumerate() {
            let out = (dy * dst_w + dx) * 3;
            for c in 0..3 {
                let horizontal = |row: usize| {
                    x.blend(
                        u64::from(src.data[row + x.low * 3 + c]),
                        u64::from(src.data[row + x.high * 3 + c]),
                    )
                };
                let sum = y.blend(horizontal(row0), horizontal(row1));
                let rounded = (sum + denominator / 2) / denominator;
                dst[out + c] = u8::try_from(rounded).context("bilinear channel exceeds u8")?;
            }
        }
    }
    Ok(RgbImage {
        width: dst_w,
        height: dst_h,
        data: dst,
    })
}
