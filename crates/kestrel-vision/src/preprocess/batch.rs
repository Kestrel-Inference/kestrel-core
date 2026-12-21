// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;

use anyhow::{Context, Result, bail};

use crate::preprocess::{
    PreprocessConfig, RgbImage, build_rope_2d_tables, pack_rgb_patches, pack_rgb_video_slice,
    resize_rgb_bilinear, smart_resize_grid,
};

/// Host-packed multi-image batch ready for vision backend execution.
#[derive(Debug, Clone)]
pub struct PreparedVisionBatch {
    pub packed_rgb_u8: Vec<u8>,
    pub cu_seqlens: Vec<i32>,
    pub grid_hw: Vec<i32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub num_images: usize,
    pub total_patches: usize,
    pub total_merged_tokens: usize,
    pub patch_dim: usize,
    pub merge_grouped: bool,
}

/// One static image or multi-frame video clip in a mixed prefill step batch.
#[derive(Clone, Copy)]
pub enum MediaStepItem<'a> {
    Image {
        image: &'a RgbImage,
        expected_merged: usize,
    },
    Video {
        frames: &'a [&'a RgbImage],
        expected_merged: usize,
    },
}

fn append_video_frames(
    frames: &[&RgbImage],
    expected_merged: usize,
    cfg: &PreprocessConfig,
    packed_rgb_u8: &mut Vec<u8>,
    grids: &mut Vec<(usize, usize)>,
    grid_hw: &mut Vec<i32>,
) -> Result<()> {
    let Some(&first) = frames.first() else {
        bail!("prepare_video_batch: frames must be non-empty");
    };
    let tp = cfg.temporal_patch_size;
    let factor = cfg
        .patch_size
        .checked_mul(cfg.merge_size)
        .context("factor overflow")?;
    if tp == 0 || factor == 0 {
        bail!("prepare_video_batch: invalid PreprocessConfig");
    }
    let grid_t = frames.len().div_ceil(tp);
    let already_exact = expected_merged > 0
        && first.height.is_multiple_of(factor)
        && first.width.is_multiple_of(factor)
        && frames
            .iter()
            .all(|f| f.height == first.height && f.width == first.width)
        && grid_t
            .checked_mul(first.height / factor)
            .and_then(|n| n.checked_mul(first.width / factor))
            == Some(expected_merged);

    let (target_h, target_w) = if already_exact {
        (first.height, first.width)
    } else {
        let g = smart_resize_grid(
            first.height,
            first.width,
            cfg.patch_size,
            cfg.merge_size,
            cfg.min_pixels,
            cfg.max_pixels,
        )?;
        let tokens = grid_t
            .checked_mul(g.num_merged_tokens())
            .context("video token count overflow")?;
        if expected_merged > 0 && tokens != expected_merged {
            bail!(
                "video {} frames {}x{} resized to {} merged tokens, expected {expected_merged}",
                frames.len(),
                first.width,
                first.height,
                tokens
            );
        }
        (g.height, g.width)
    };

    let mut resized: Vec<Cow<'_, RgbImage>> = Vec::with_capacity(frames.len());
    for &f in frames {
        if f.height == target_h && f.width == target_w {
            resized.push(Cow::Borrowed(f));
        } else {
            resized.push(Cow::Owned(resize_rgb_bilinear(f, target_h, target_w)?));
        }
    }

    let mut slice_refs: Vec<&RgbImage> = Vec::new();
    slice_refs
        .try_reserve_exact(tp)
        .context("allocating temporal slice")?;
    for t in 0..grid_t {
        slice_refs.clear();
        for dt in 0..tp {
            let idx = (t * tp + dt).min(resized.len() - 1);
            slice_refs.push(resized[idx].as_ref());
        }
        let (gh, gw) = pack_rgb_video_slice(
            &slice_refs,
            cfg.patch_size,
            cfg.merge_size,
            cfg.merge_grouped,
            packed_rgb_u8,
        )?;
        grids.push((gh, gw));
        grid_hw.push(i32::try_from(gh).context("grid_h exceeds i32")?);
        grid_hw.push(i32::try_from(gw).context("grid_w exceeds i32")?);
    }
    Ok(())
}

/// Packs an ordered multi-frame video clip using real adjacent-frame temporal pairing
/// (`grid_t = frames.len().div_ceil(temporal_patch_size)`, duplicating the last frame if odd).
pub fn prepare_video_batch(
    frames: &[&RgbImage],
    cfg: &PreprocessConfig,
) -> Result<PreparedVisionBatch> {
    prepare_media_step_batch(
        &[MediaStepItem::Video {
            frames,
            expected_merged: 0,
        }],
        cfg,
    )
}

/// Packs a mixed list of static images and multi-frame video clips into one contiguous batch.
pub fn prepare_media_step_batch(
    items: &[MediaStepItem<'_>],
    cfg: &PreprocessConfig,
) -> Result<PreparedVisionBatch> {
    prepare_batch(items.iter().copied(), cfg)
}

fn prepare_batch<'a>(
    items: impl Iterator<Item = MediaStepItem<'a>>,
    cfg: &PreprocessConfig,
) -> Result<PreparedVisionBatch> {
    let geometry = cfg.geometry()?;
    let factor = geometry.factor;
    let mut packed_rgb_u8 = Vec::new();
    let mut grids = Vec::new();
    let mut grid_hw = Vec::new();
    for item in items {
        match item {
            MediaStepItem::Image {
                image,
                expected_merged,
            } => {
                let exact = image.height.is_multiple_of(factor)
                    && image.width.is_multiple_of(factor)
                    && (image.height / factor).checked_mul(image.width / factor)
                        == Some(expected_merged);
                let (gh, gw) = if exact {
                    pack_rgb_patches(
                        image,
                        cfg.patch_size,
                        cfg.temporal_patch_size,
                        cfg.merge_size,
                        cfg.merge_grouped,
                        &mut packed_rgb_u8,
                    )?
                } else {
                    let g = smart_resize_grid(
                        image.height,
                        image.width,
                        cfg.patch_size,
                        cfg.merge_size,
                        cfg.min_pixels,
                        cfg.max_pixels,
                    )?;
                    if expected_merged > 0 && g.num_merged_tokens() != expected_merged {
                        bail!(
                            "vision image {}x{} resized to {} merged tokens, expected {expected_merged}",
                            image.width,
                            image.height,
                            g.num_merged_tokens()
                        );
                    }
                    let r = resize_rgb_bilinear(image, g.height, g.width)?;
                    pack_rgb_patches(
                        &r,
                        cfg.patch_size,
                        cfg.temporal_patch_size,
                        cfg.merge_size,
                        cfg.merge_grouped,
                        &mut packed_rgb_u8,
                    )?
                };
                grids.push((gh, gw));
                grid_hw.push(i32::try_from(gh).context("grid_h exceeds i32")?);
                grid_hw.push(i32::try_from(gw).context("grid_w exceeds i32")?);
            }
            MediaStepItem::Video {
                frames,
                expected_merged,
            } => append_video_frames(
                frames,
                expected_merged,
                cfg,
                &mut packed_rgb_u8,
                &mut grids,
                &mut grid_hw,
            )?,
        }
    }

    let rope = build_rope_2d_tables(
        &grids,
        cfg.head_dim,
        cfg.merge_size,
        cfg.rope_theta,
        cfg.merge_grouped,
    )?;
    Ok(PreparedVisionBatch {
        packed_rgb_u8,
        cu_seqlens: rope.cu_seqlens,
        grid_hw,
        rope_cos: rope.cos,
        rope_sin: rope.sin,
        num_images: grids.len(),
        total_patches: rope.total_tokens,
        total_merged_tokens: rope.total_tokens / geometry.merge_area,
        patch_dim: geometry.patch_dim,
        merge_grouped: cfg.merge_grouped,
    })
}

pub fn prepare_vision_batch(
    images: &[RgbImage],
    cfg: &PreprocessConfig,
) -> Result<PreparedVisionBatch> {
    prepare_batch(
        images.iter().map(|image| MediaStepItem::Image {
            image,
            expected_merged: 0,
        }),
        cfg,
    )
}

pub fn prepare_step_vision_batch(
    images: &[(&RgbImage, usize)],
    cfg: &PreprocessConfig,
) -> Result<PreparedVisionBatch> {
    prepare_batch(
        images
            .iter()
            .map(|&(image, expected_merged)| MediaStepItem::Image {
                image,
                expected_merged,
            }),
        cfg,
    )
}
