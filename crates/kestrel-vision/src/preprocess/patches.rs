// SPDX-License-Identifier: Apache-2.0

use super::RgbImage;
use anyhow::{Context, Result, bail};

fn reserve_frames(out: &mut Vec<u8>, image: &RgbImage, frames: usize) -> Result<()> {
    let bytes = image
        .data
        .len()
        .checked_mul(frames)
        .context("packed RGB size overflow")?;
    out.try_reserve(bytes)
        .context("allocating packed RGB buffer")
}
/// Extracts uint8 RGB patches from one resized image and appends them to `out`.
pub fn pack_rgb_patches(
    img: &RgbImage,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    merge_grouped: bool,
    out: &mut Vec<u8>,
) -> Result<(usize, usize)> {
    if patch_size == 0 || temporal_patch_size == 0 || merge_size == 0 {
        bail!("pack_rgb_patches: patch_size, temporal_patch_size, merge_size must be > 0");
    }
    if !img.height.is_multiple_of(patch_size) || !img.width.is_multiple_of(patch_size) {
        bail!(
            "pack_rgb_patches: image {}x{} not divisible by patch_size {patch_size}",
            img.height,
            img.width
        );
    }
    let (gh, gw) = (img.height / patch_size, img.width / patch_size);
    if gh % merge_size != 0 || gw % merge_size != 0 {
        bail!("pack_rgb_patches: grid {gh}x{gw} not divisible by merge_size {merge_size}");
    }

    img.validate()?;
    reserve_frames(out, img, temporal_patch_size)?;
    let emit_patch = |py: usize, px: usize, out: &mut Vec<u8>| {
        let (y0, x0) = (py * patch_size, px * patch_size);
        for _ in 0..temporal_patch_size {
            for dy in 0..patch_size {
                let row_off = ((y0 + dy) * img.width + x0) * 3;
                out.extend_from_slice(&img.data[row_off..row_off + patch_size * 3]);
            }
        }
    };

    if merge_grouped {
        for bh in 0..(gh / merge_size) {
            for bw in 0..(gw / merge_size) {
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        emit_patch(bh * merge_size + mh, bw * merge_size + mw, out);
                    }
                }
            }
        }
    } else {
        for py in 0..gh {
            for px in 0..gw {
                emit_patch(py, px, out);
            }
        }
    }
    Ok((gh, gw))
}

/// Packs one temporal slice of `temporal_patch_size` equally-sized RGB frames into Conv3d-aligned
/// uint8 patch vectors (`[gh * gw, temporal_patch_size * patch_size * patch_size * 3]`).
pub fn pack_rgb_video_slice(
    slice_frames: &[&RgbImage],
    patch_size: usize,
    merge_size: usize,
    merge_grouped: bool,
    out: &mut Vec<u8>,
) -> Result<(usize, usize)> {
    let Some(&first) = slice_frames.first() else {
        bail!("pack_rgb_video_slice: slice_frames must be non-empty");
    };
    if patch_size == 0 || merge_size == 0 {
        bail!("pack_rgb_video_slice: patch_size and merge_size must be > 0");
    }
    if !first.height.is_multiple_of(patch_size) || !first.width.is_multiple_of(patch_size) {
        bail!(
            "pack_rgb_video_slice: frame {}x{} not divisible by patch_size {patch_size}",
            first.height,
            first.width
        );
    }
    for (idx, frame) in slice_frames.iter().enumerate().skip(1) {
        if frame.height != first.height || frame.width != first.width {
            bail!(
                "pack_rgb_video_slice: frame {idx} ({}x{}) != frame 0 ({}x{})",
                frame.width,
                frame.height,
                first.width,
                first.height
            );
        }
    }
    let (gh, gw) = (first.height / patch_size, first.width / patch_size);
    if !gh.is_multiple_of(merge_size) || !gw.is_multiple_of(merge_size) {
        bail!("pack_rgb_video_slice: grid {gh}x{gw} not divisible by merge_size {merge_size}");
    }

    for frame in slice_frames {
        frame.validate()?;
    }
    reserve_frames(out, first, slice_frames.len())?;
    let emit_patch = |py: usize, px: usize, out: &mut Vec<u8>| {
        let (y0, x0) = (py * patch_size, px * patch_size);
        for frame in slice_frames {
            for dy in 0..patch_size {
                let row_off = ((y0 + dy) * frame.width + x0) * 3;
                out.extend_from_slice(&frame.data[row_off..row_off + patch_size * 3]);
            }
        }
    };

    if merge_grouped {
        for bh in 0..(gh / merge_size) {
            for bw in 0..(gw / merge_size) {
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        emit_patch(bh * merge_size + mh, bw * merge_size + mw, out);
                    }
                }
            }
        }
    } else {
        for py in 0..gh {
            for px in 0..gw {
                emit_patch(py, px, out);
            }
        }
    }
    Ok((gh, gw))
}
