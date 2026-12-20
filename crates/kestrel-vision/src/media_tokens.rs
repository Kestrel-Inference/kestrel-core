// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::media::{MediaExpansion, MediaKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MediaTokenIds {
    pub vision_start: Option<u32>,
    pub vision_end: Option<u32>,
    pub image_pad: Option<u32>,
    pub video_pad: Option<u32>,
    pub audio_start: Option<u32>,
    pub audio_end: Option<u32>,
    pub audio_pad: Option<u32>,
}

impl MediaTokenIds {
    pub fn from_config_json(root: &Value) -> Self {
        Self {
            vision_start: token_id(root, "vision_start_token_id"),
            vision_end: token_id(root, "vision_end_token_id"),
            image_pad: token_id(root, "image_token_id"),
            video_pad: token_id(root, "video_token_id"),
            audio_start: token_id(root, "audio_start_token_id"),
            audio_end: token_id(root, "audio_end_token_id"),
            audio_pad: token_id(root, "audio_token_id"),
        }
    }

    fn pattern(self, kind: MediaKind) -> Result<MediaPattern> {
        let (start, end, pad) = match kind {
            MediaKind::Image => (self.vision_start, self.vision_end, self.image_pad),
            MediaKind::Video => (self.vision_start, self.vision_end, self.video_pad),
            MediaKind::Audio => (self.audio_start, self.audio_end, self.audio_pad),
        };
        let Some(pad) = pad else {
            bail!("missing {kind:?} pad token id");
        };
        match (start, end) {
            (Some(start), Some(end)) => Ok(MediaPattern {
                tokens: vec![start, pad, end],
                pad_index: 1,
            }),
            (None, None) => Ok(MediaPattern {
                tokens: vec![pad],
                pad_index: 0,
            }),
            _ => bail!("{kind:?} start and end token ids must be configured together"),
        }
    }
}

struct MediaPattern {
    tokens: Vec<u32>,
    pad_index: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedMediaTokenSpan {
    pub kind: MediaKind,
    pub token_count: usize,
    pub grid_thw: Option<[i32; 3]>,
    pub token_offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedMediaTokens {
    pub tokens: Vec<u32>,
    pub spans: Vec<ExpandedMediaTokenSpan>,
}

/// Replaces each tokenized media placeholder in order with the same start/end wrapper and
/// `token_count` copies of the pad token id. Returns the expanded token stream and one span per
/// media item whose `token_offset` points at the first expanded pad token.
pub fn expand_media_token_ids(
    tokens: &[u32],
    ids: &MediaTokenIds,
    media: &[MediaExpansion],
) -> Result<ExpandedMediaTokens> {
    let patterns = [
        (MediaKind::Image, ids.pattern(MediaKind::Image)),
        (MediaKind::Video, ids.pattern(MediaKind::Video)),
        (MediaKind::Audio, ids.pattern(MediaKind::Audio)),
    ];
    let mut out = Vec::with_capacity(tokens.len());
    let mut spans = Vec::with_capacity(media.len());
    let mut next_media = 0usize;
    let mut index = 0usize;
    while index < tokens.len() {
        let matched = match_placeholder(tokens, index, &patterns);
        let Some((kind, pattern)) = matched else {
            out.push(tokens[index]);
            index += 1;
            continue;
        };
        let Some(expansion) = media.get(next_media) else {
            bail!(
                "token stream contains more media placeholders than supplied media items ({})",
                media.len()
            );
        };
        if expansion.kind != kind {
            bail!(
                "media item {} is {:?} but token placeholder {} is {:?}",
                next_media,
                expansion.kind,
                next_media,
                kind
            );
        }
        let pad = pattern.tokens[pattern.pad_index];
        out.extend_from_slice(&pattern.tokens[..pattern.pad_index]);
        let token_offset = out.len();
        let byte_end = token_offset
            .checked_add(expansion.token_count)
            .context("expanded media token count overflow")?;
        out.resize(byte_end, pad);
        out.extend_from_slice(&pattern.tokens[pattern.pad_index + 1..]);
        spans.push(ExpandedMediaTokenSpan {
            kind,
            token_count: expansion.token_count,
            grid_thw: expansion.grid_thw,
            token_offset,
        });
        next_media += 1;
        index += pattern.tokens.len();
    }
    if next_media != media.len() {
        bail!(
            "token stream contains {} media placeholders but {} media items were supplied",
            next_media,
            media.len()
        );
    }
    Ok(ExpandedMediaTokens { tokens: out, spans })
}

fn match_placeholder<'a>(
    tokens: &[u32],
    index: usize,
    patterns: &'a [(MediaKind, Result<MediaPattern>)],
) -> Option<(MediaKind, &'a MediaPattern)> {
    patterns.iter().find_map(|(kind, pattern)| {
        let pattern = pattern.as_ref().ok()?;
        let end = index.checked_add(pattern.tokens.len())?;
        (tokens.get(index..end) == Some(pattern.tokens.as_slice())).then_some((*kind, pattern))
    })
}

fn token_id(root: &Value, key: &str) -> Option<u32> {
    let value = root.get(key)?.as_u64()?;
    u32::try_from(value).ok()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{MediaTokenIds, expand_media_token_ids};
    use crate::media::{MediaExpansion, MediaKind};
    use crate::preprocess::ResizedGrid;

    fn ids() -> MediaTokenIds {
        MediaTokenIds {
            vision_start: Some(100),
            vision_end: Some(101),
            image_pad: Some(102),
            video_pad: Some(103),
            audio_start: Some(200),
            audio_end: Some(201),
            audio_pad: Some(202),
        }
    }

    fn grid(merged_h: usize, merged_w: usize) -> ResizedGrid {
        ResizedGrid {
            height: merged_h * 32,
            width: merged_w * 32,
            grid_h: merged_h * 2,
            grid_w: merged_w * 2,
            merged_h,
            merged_w,
        }
    }

    #[test]
    fn expands_image_triple_and_preserves_text_tokens() {
        let image = MediaExpansion::image(grid(2, 2)).expect("image expansion");
        let tokens = [7, 100, 102, 101, 8];
        let expanded = expand_media_token_ids(&tokens, &ids(), &[image]).expect("expand");
        assert_eq!(expanded.tokens, vec![7, 100, 102, 102, 102, 102, 101, 8]);
        assert_eq!(expanded.spans.len(), 1);
        assert_eq!(expanded.spans[0].kind, MediaKind::Image);
        assert_eq!(expanded.spans[0].token_count, 4);
        assert_eq!(expanded.spans[0].grid_thw, Some([1, 2, 2]));
        assert_eq!(expanded.spans[0].token_offset, 2);
    }

    #[test]
    fn expands_video_and_audio_in_order() {
        let video = MediaExpansion::video(grid(2, 3), 2).expect("video expansion");
        let audio = MediaExpansion::audio(3).expect("audio expansion");
        let tokens = [100, 103, 101, 200, 202, 201];
        let expanded = expand_media_token_ids(&tokens, &ids(), &[video, audio]).expect("expand");
        let mut expected = vec![100];
        expected.extend(std::iter::repeat_n(103, 12));
        expected.extend([101, 200]);
        expected.extend(std::iter::repeat_n(202, 3));
        expected.push(201);
        assert_eq!(expanded.tokens, expected);
        assert_eq!(expanded.spans.len(), 2);
        assert_eq!(expanded.spans[0].token_offset, 1);
        assert_eq!(expanded.spans[0].token_count, 12);
        assert_eq!(expanded.spans[0].grid_thw, Some([2, 2, 3]));
        assert_eq!(expanded.spans[1].token_offset, 15);
        assert_eq!(expanded.spans[1].token_count, 3);
        assert_eq!(expanded.spans[1].grid_thw, None);
    }

    #[test]
    fn expands_bare_pad_tokens_without_wrapper_ids() {
        let image = MediaExpansion::image(grid(1, 2)).expect("image expansion");
        let ids = MediaTokenIds {
            image_pad: Some(102),
            ..MediaTokenIds::default()
        };
        let expanded =
            expand_media_token_ids(&[5, 102, 6], &ids, &[image]).expect("expand bare pad");
        assert_eq!(expanded.tokens, vec![5, 102, 102, 6]);
        assert_eq!(expanded.spans[0].token_offset, 1);
        assert_eq!(expanded.spans[0].token_count, 2);
    }

    #[test]
    fn rejects_missing_ids_mismatches_and_partial_wrappers() {
        let image = MediaExpansion::image(grid(2, 2)).expect("image expansion");
        let tokens = [100, 102, 101];
        assert!(expand_media_token_ids(&tokens, &MediaTokenIds::default(), &[image]).is_err());
        assert!(
            expand_media_token_ids(&tokens, &ids(), &[image, image]).is_err(),
            "extra media must fail"
        );
        assert!(
            expand_media_token_ids(&[100, 102, 101, 100, 102, 101], &ids(), &[image]).is_err(),
            "missing media must fail"
        );
        let wrong_kind = MediaExpansion::audio(2).expect("audio expansion");
        assert!(expand_media_token_ids(&tokens, &ids(), &[wrong_kind]).is_err());
        let partial = MediaTokenIds {
            vision_start: Some(100),
            image_pad: Some(102),
            ..MediaTokenIds::default()
        };
        assert!(expand_media_token_ids(&tokens, &partial, &[image]).is_err());
    }

    #[test]
    fn parses_token_ids_from_config_json() {
        let root = json!({
            "vision_start_token_id": 100,
            "vision_end_token_id": 101,
            "image_token_id": 102,
            "video_token_id": 103,
            "audio_token_id": 202
        });
        let ids = MediaTokenIds::from_config_json(&root);
        assert_eq!(ids.vision_start, Some(100));
        assert_eq!(ids.vision_end, Some(101));
        assert_eq!(ids.image_pad, Some(102));
        assert_eq!(ids.video_pad, Some(103));
        assert_eq!(ids.audio_pad, Some(202));
        assert_eq!(ids.audio_start, None);
        assert_eq!(ids.audio_end, None);
        let negative = MediaTokenIds::from_config_json(&json!({"image_token_id": -1}));
        assert_eq!(negative.image_pad, None);
    }
}
