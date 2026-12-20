// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result, bail};

use crate::preprocess::ResizedGrid;

pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";
pub const VISION_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
pub const VIDEO_PLACEHOLDER: &str = "<|vision_start|><|video_pad|><|vision_end|>";
pub const AUDIO_PLACEHOLDER: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

const PLACEHOLDERS: [(MediaKind, &str); 3] = [
    (MediaKind::Image, VISION_PLACEHOLDER),
    (MediaKind::Video, VIDEO_PLACEHOLDER),
    (MediaKind::Audio, AUDIO_PLACEHOLDER),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
    Audio,
}

impl MediaKind {
    pub fn placeholder(self) -> &'static str {
        match self {
            Self::Image => VISION_PLACEHOLDER,
            Self::Video => VIDEO_PLACEHOLDER,
            Self::Audio => AUDIO_PLACEHOLDER,
        }
    }

    pub fn pad_token(self) -> &'static str {
        match self {
            Self::Image => IMAGE_PAD,
            Self::Video => VIDEO_PAD,
            Self::Audio => AUDIO_PAD,
        }
    }

    pub fn start_token(self) -> &'static str {
        match self {
            Self::Image | Self::Video => VISION_START,
            Self::Audio => AUDIO_START,
        }
    }

    pub fn end_token(self) -> &'static str {
        match self {
            Self::Image | Self::Video => VISION_END,
            Self::Audio => AUDIO_END,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaExpansion {
    pub kind: MediaKind,
    pub token_count: usize,
    pub grid_thw: Option<[i32; 3]>,
}

impl MediaExpansion {
    pub fn image(grid: ResizedGrid) -> Result<Self> {
        let merged = grid_axis(grid.merged_h, "merged_h")?;
        let grid_w = grid_axis(grid.merged_w, "merged_w")?;
        let token_count = grid
            .merged_h
            .checked_mul(grid.merged_w)
            .context("image merged token count overflow")?;
        Self::with_grid(MediaKind::Image, token_count, Some([1, merged, grid_w]))
    }

    pub fn video(grid: ResizedGrid, grid_t: usize) -> Result<Self> {
        if grid_t == 0 {
            bail!("video grid_t must be positive");
        }
        let merged_h = grid_axis(grid.merged_h, "merged_h")?;
        let merged_w = grid_axis(grid.merged_w, "merged_w")?;
        let grid_t_i32 = i32::try_from(grid_t).context("grid_t exceeds i32")?;
        let spatial = grid
            .merged_h
            .checked_mul(grid.merged_w)
            .context("video frame merged token count overflow")?;
        let token_count = grid_t
            .checked_mul(spatial)
            .context("video merged token count overflow")?;
        Self::with_grid(
            MediaKind::Video,
            token_count,
            Some([grid_t_i32, merged_h, merged_w]),
        )
    }

    pub fn audio(token_count: usize) -> Result<Self> {
        Self::with_grid(MediaKind::Audio, token_count, None)
    }

    fn with_grid(kind: MediaKind, token_count: usize, grid_thw: Option<[i32; 3]>) -> Result<Self> {
        if token_count == 0 {
            bail!("{kind:?} media token count must be positive");
        }
        Ok(Self {
            kind,
            token_count,
            grid_thw,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaTextSpan {
    pub kind: MediaKind,
    pub token_count: usize,
    pub grid_thw: Option<[i32; 3]>,
    pub byte_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedMediaPrompt {
    pub text: String,
    pub spans: Vec<MediaTextSpan>,
}

/// Splits a prompt into alternating text and media-placeholder segments; concatenating all
/// segments reproduces the original text exactly.
pub fn split_media_placeholders(text: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut rest = text;
    loop {
        let next = PLACEHOLDERS
            .iter()
            .filter_map(|&(kind, placeholder)| {
                rest.find(placeholder)
                    .map(|position| (position, placeholder, kind))
            })
            .min_by_key(|&(position, _, _)| position);
        match next {
            Some((position, placeholder, _)) => {
                segments.push(&rest[..position]);
                segments.push(placeholder);
                rest = &rest[position + placeholder.len()..];
            }
            None => {
                segments.push(rest);
                return segments;
            }
        }
    }
}

/// Replaces each media placeholder in order with its start token, `token_count` pad tokens,
/// and end token. Every placeholder must be matched by exactly one media expansion of the same kind.
pub fn expand_media_placeholders(
    prompt: &str,
    media: &[MediaExpansion],
) -> Result<ExpandedMediaPrompt> {
    let mut text = String::with_capacity(prompt.len());
    let mut spans = Vec::with_capacity(media.len());
    let mut rest = prompt;
    let mut next_media = 0usize;
    loop {
        let next = PLACEHOLDERS
            .iter()
            .filter_map(|&(kind, placeholder)| {
                rest.find(placeholder)
                    .map(|position| (position, placeholder, kind))
            })
            .min_by_key(|&(position, _, _)| position);
        let Some((position, placeholder, expected_kind)) = next else {
            text.push_str(rest);
            break;
        };
        text.push_str(&rest[..position]);
        let Some(expansion) = media.get(next_media) else {
            bail!(
                "prompt contains more media placeholders than supplied media items ({})",
                media.len()
            );
        };
        if expansion.kind != expected_kind {
            bail!(
                "media item {} is {:?} but prompt placeholder {} is {:?}",
                next_media,
                expansion.kind,
                next_media,
                expected_kind
            );
        }
        let start = expansion.kind.start_token();
        let pad = expansion.kind.pad_token();
        let end = expansion.kind.end_token();
        text.push_str(start);
        let byte_offset = text.len();
        let byte_len = pad
            .len()
            .checked_mul(expansion.token_count)
            .context("expanded media pad byte length overflow")?;
        text.reserve(byte_len);
        for _ in 0..expansion.token_count {
            text.push_str(pad);
        }
        if text.len() - byte_offset != byte_len {
            bail!("expanded media pad byte length mismatch");
        }
        text.push_str(end);
        spans.push(MediaTextSpan {
            kind: expansion.kind,
            token_count: expansion.token_count,
            grid_thw: expansion.grid_thw,
            byte_offset,
            byte_len,
        });
        next_media += 1;
        rest = &rest[position + placeholder.len()..];
    }
    if next_media != media.len() {
        bail!(
            "prompt contains {} media placeholders but {} media items were supplied",
            next_media,
            media.len()
        );
    }
    Ok(ExpandedMediaPrompt { text, spans })
}

/// Computes the post-merge temporal grid for `frame_count` frames and a temporal patch size.
pub fn video_grid_t(frame_count: usize, temporal_patch_size: usize) -> Result<usize> {
    if frame_count == 0 {
        bail!("video frame_count must be positive");
    }
    if temporal_patch_size == 0 {
        bail!("temporal_patch_size must be positive");
    }
    Ok(frame_count.div_ceil(temporal_patch_size))
}

fn grid_axis(value: usize, name: &str) -> Result<i32> {
    if value == 0 {
        bail!("{name} must be positive");
    }
    i32::try_from(value).with_context(|| format!("{name} exceeds i32"))
}

#[cfg(test)]
mod tests {
    use super::{
        AUDIO_PAD, AUDIO_PLACEHOLDER, AUDIO_START, IMAGE_PAD, MediaExpansion, MediaKind, VIDEO_PAD,
        VIDEO_PLACEHOLDER, VISION_END, VISION_PLACEHOLDER, VISION_START, expand_media_placeholders,
        split_media_placeholders, video_grid_t,
    };
    use crate::preprocess::ResizedGrid;

    fn grid(height: usize, width: usize, patch: usize, merge: usize) -> ResizedGrid {
        ResizedGrid {
            height,
            width,
            grid_h: height / patch,
            grid_w: width / patch,
            merged_h: height / (patch * merge),
            merged_w: width / (patch * merge),
        }
    }

    #[test]
    fn split_preserves_order_and_reconstructs_input() {
        let prompt =
            format!("before{VISION_PLACEHOLDER}mid{VIDEO_PLACEHOLDER}tail{AUDIO_PLACEHOLDER}end");
        let segments = split_media_placeholders(&prompt);
        assert_eq!(
            segments,
            vec![
                "before",
                VISION_PLACEHOLDER,
                "mid",
                VIDEO_PLACEHOLDER,
                "tail",
                AUDIO_PLACEHOLDER,
                "end"
            ]
        );
        assert_eq!(segments.concat(), prompt);
        assert_eq!(split_media_placeholders("plain"), vec!["plain"]);
    }

    #[test]
    fn expands_image_placeholder_and_records_span() {
        let grid = grid(64, 64, 16, 2);
        let media = MediaExpansion::image(grid).expect("image expansion");
        assert_eq!(media.kind, MediaKind::Image);
        assert_eq!(media.token_count, 4);
        assert_eq!(media.grid_thw, Some([1, 2, 2]));

        let prompt = format!("A{VISION_PLACEHOLDER}B");
        let expanded = expand_media_placeholders(&prompt, &[media]).expect("expand");
        let pad_run: String = std::iter::repeat_n(IMAGE_PAD, 4).collect();
        let expected = format!("A{VISION_START}{pad_run}{VISION_END}B");
        assert_eq!(expanded.text, expected);
        let span = expanded.spans.first().expect("one span");
        assert_eq!(span.kind, MediaKind::Image);
        assert_eq!(span.token_count, 4);
        assert_eq!(span.grid_thw, Some([1, 2, 2]));
        assert_eq!(span.byte_len, IMAGE_PAD.len() * 4);
        assert_eq!(
            &expanded.text[span.byte_offset..span.byte_offset + span.byte_len],
            pad_run
        );
    }

    #[test]
    fn expands_video_and_audio_in_order() {
        let video_grid = grid(64, 96, 16, 2);
        let grid_t = video_grid_t(5, 2).expect("temporal grid");
        assert_eq!(grid_t, 3);
        let video = MediaExpansion::video(video_grid, grid_t).expect("video expansion");
        assert_eq!(video.token_count, 3 * 2 * 3);
        assert_eq!(video.grid_thw, Some([3, 2, 3]));
        let audio = MediaExpansion::audio(7).expect("audio expansion");
        assert_eq!(audio.kind, MediaKind::Audio);
        assert_eq!(audio.grid_thw, None);

        let prompt = format!("x{VIDEO_PLACEHOLDER}y{AUDIO_PLACEHOLDER}z");
        let expanded = expand_media_placeholders(&prompt, &[video, audio]).expect("expand");
        assert_eq!(expanded.spans.len(), 2);
        assert_eq!(expanded.spans[0].byte_offset, 1 + VISION_START.len());
        assert_eq!(expanded.spans[0].byte_len, VIDEO_PAD.len() * 18);
        assert_eq!(
            expanded.spans[1].byte_offset,
            1 + VISION_START.len()
                + VIDEO_PAD.len() * 18
                + VISION_END.len()
                + 1
                + AUDIO_START.len()
        );
        assert_eq!(expanded.spans[1].byte_len, AUDIO_PAD.len() * 7);
        assert!(expanded.text.starts_with("x<|vision_start|><|video_pad|>"));
        assert!(expanded.text.ends_with("<|audio_pad|><|audio_end|>z"));
    }

    #[test]
    fn rejects_placeholder_and_media_mismatches() {
        let image = MediaExpansion::image(grid(64, 64, 16, 2)).expect("image expansion");
        let audio = MediaExpansion::audio(3).expect("audio expansion");
        assert!(
            expand_media_placeholders(VISION_PLACEHOLDER, &[image, image]).is_err(),
            "extra media must fail"
        );
        assert!(
            expand_media_placeholders(
                &format!("{VISION_PLACEHOLDER}{VISION_PLACEHOLDER}"),
                &[image]
            )
            .is_err(),
            "missing media must fail"
        );
        assert!(
            expand_media_placeholders(AUDIO_PLACEHOLDER, &[image]).is_err(),
            "kind mismatch must fail"
        );
        assert!(
            expand_media_placeholders(VISION_PLACEHOLDER, &[audio]).is_err(),
            "kind mismatch must fail"
        );
        assert!(
            expand_media_placeholders("no media", &[image]).is_err(),
            "unused media must fail"
        );
        assert!(expand_media_placeholders("plain text", &[]).is_ok());
        assert!(expand_media_placeholders("", &[]).is_ok());
    }

    #[test]
    fn rejects_zero_and_overflowing_media_dimensions() {
        assert!(MediaExpansion::audio(0).is_err());
        assert!(video_grid_t(0, 2).is_err());
        assert!(video_grid_t(4, 0).is_err());
        let zero_grid = ResizedGrid {
            height: 0,
            width: 0,
            grid_h: 0,
            grid_w: 0,
            merged_h: 0,
            merged_w: 0,
        };
        assert!(MediaExpansion::image(zero_grid).is_err());
        assert!(MediaExpansion::video(zero_grid, 1).is_err());
        let wide = grid(64, 64, 16, 2);
        assert!(MediaExpansion::video(wide, 0).is_err());
        assert!(MediaExpansion::video(wide, usize::MAX).is_err());
        let huge = ResizedGrid {
            merged_h: usize::MAX,
            ..wide
        };
        assert!(MediaExpansion::image(huge).is_err());
    }
}
