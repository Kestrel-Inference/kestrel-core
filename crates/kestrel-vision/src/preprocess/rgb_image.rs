// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result, bail};
/// Raw interleaved 8-bit RGB image (`[height, width, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        let image = Self {
            width,
            height,
            data,
        };
        image.validate()?;
        Ok(image)
    }

    pub(super) fn validate(&self) -> Result<()> {
        let Self {
            width,
            height,
            data,
        } = self;
        let (width, height) = (*width, *height);
        if width == 0 || height == 0 {
            bail!("RgbImage dimensions must be non-zero (got {width}x{height})");
        }
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .context("RgbImage byte size overflow")?;
        if data.len() != expected {
            bail!(
                "RgbImage len {} != {}x{}x3 ({expected})",
                data.len(),
                width,
                height
            );
        }
        Ok(())
    }

    pub fn solid(width: usize, height: usize, rgb: [u8; 3]) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("RgbImage dimensions must be non-zero (got {width}x{height})");
        }
        let pixels = width.checked_mul(height).context("pixel count overflow")?;
        let mut data = Vec::new();
        let bytes = pixels
            .checked_mul(3)
            .context("RgbImage byte size overflow")?;
        data.try_reserve_exact(bytes)
            .context("allocating RGB image")?;
        for _ in 0..pixels {
            data.extend_from_slice(&rgb);
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    #[inline]
    pub fn pixel_count(&self) -> usize {
        self.width * self.height
    }
}
