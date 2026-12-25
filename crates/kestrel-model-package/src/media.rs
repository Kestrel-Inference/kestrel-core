// SPDX-License-Identifier: Apache-2.0

//! ABI media descriptors are borrowed only until validation and the final copy.

use std::collections::{HashMap, HashSet};
use std::mem::size_of;

use kestrel_engine::RequestMedia;
use kestrel_model_abi::{KestrelModelMediaInfo, KestrelModelMediaItem};
use kestrel_model_protocol::{ChatMediaInfo, fnv1a_64_rgb_image, validate_chat_media_info};
use kestrel_models::ModelError;

pub(crate) fn collect_chat_media(
    ptr: *const KestrelModelMediaInfo,
    count: u32,
) -> Result<Vec<ChatMediaInfo>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err("media pointer is null".to_string());
    }
    let count = usize::try_from(count).map_err(|_| "media count is invalid".to_string())?;
    // SAFETY: caller guarantees ptr points to count entries for this call.
    let raw = unsafe { std::slice::from_raw_parts(ptr, count) };
    let mut media = Vec::with_capacity(count);
    for (index, item) in raw.iter().enumerate() {
        if (item.struct_size as usize) < size_of::<KestrelModelMediaInfo>() {
            return Err(format!("media[{index}] struct_size is too small"));
        }
        if item.flags != 0 || item.reserved0 != 0 || item.reserved1 != 0 {
            return Err(format!("media[{index}] reserved fields must be zero"));
        }
        media.push(ChatMediaInfo {
            media_index: item.media_index,
            kind: item.kind,
            width: item.width,
            height: item.height,
            frame_count: item.frame_count,
            content_hash: item.content_hash,
        });
    }
    validate_chat_media_info(&media).map_err(|error| error.message)?;
    Ok(media)
}

pub(crate) fn copy_media_items(
    ptr: *const KestrelModelMediaItem,
    count: u32,
    prompt_len: usize,
) -> Result<Vec<RequestMedia>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err("media pointer is null".to_string());
    }
    let count = usize::try_from(count).map_err(|_| "media count is invalid".to_string())?;
    // SAFETY: caller guarantees ptr points to count entries for this call.
    let raw = unsafe { std::slice::from_raw_parts(ptr, count) };
    let mut media: Vec<RequestMedia> = Vec::with_capacity(count);
    let mut seen_indices = std::collections::HashSet::with_capacity(count);
    for (index, item) in raw.iter().enumerate() {
        if (item.struct_size as usize) < size_of::<KestrelModelMediaItem>() {
            return Err(format!("media[{index}] struct_size is too small"));
        }
        if item.flags != 0 || item.reserved0 != 0 {
            return Err(format!("media[{index}] reserved fields must be zero"));
        }
        if item.kind > 2 {
            return Err(format!("media[{index}] invalid kind {}", item.kind));
        }
        if item.width == 0 || item.height == 0 || item.frame_count == 0 {
            return Err(format!(
                "media[{index}] dimensions and frame_count must be positive"
            ));
        }
        if !seen_indices.insert(item.media_index) {
            return Err(format!(
                "media[{index}] duplicate media_index {}",
                item.media_index
            ));
        }
        let pixels = validated_pixels(index, item)?;
        let positions = visual_positions(index, item, prompt_len)?;
        media.push(RequestMedia {
            media_index: item.media_index,
            kind: item.kind,
            width: item.width,
            height: item.height,
            frame_count: item.frame_count,
            content_hash: item.content_hash,
            grid_t: item.grid_t,
            grid_h: item.grid_h,
            grid_w: item.grid_w,
            token_offset: item.token_offset,
            token_count: item.token_count,
            pixels: pixels.to_vec(),
            visual_token_positions: positions,
        });
    }
    Ok(media)
}

/// Validates one single-frame RGB image media payload for vision models that
/// accept image media only.
pub fn validate_single_frame_rgb(
    item: &RequestMedia,
    model_label: &str,
    kind_suffix: &str,
) -> Result<(), ModelError> {
    if item.kind != 0 {
        return Err(ModelError::Unsupported(format!(
            "media {} has kind {}; {model_label} vision supports image media only (kind 0){kind_suffix}",
            item.media_index, item.kind
        )));
    }
    if item.frame_count != 1 {
        return Err(ModelError::Unsupported(format!(
            "media {} has frame_count {}; {model_label} vision supports single-frame images only",
            item.media_index, item.frame_count
        )));
    }
    if item.width == 0 || item.height == 0 {
        return Err(ModelError::InvalidInput(format!(
            "media {} width and height must be positive",
            item.media_index
        )));
    }
    let expected_pixels = u64::from(item.width)
        .checked_mul(u64::from(item.height))
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| {
            ModelError::InvalidInput(format!("media {} pixel size overflows", item.media_index))
        })?;
    if item.pixels.len() as u64 != expected_pixels {
        return Err(ModelError::InvalidInput(format!(
            "media {} pixels length {} does not match width*height*3={expected_pixels}",
            item.media_index,
            item.pixels.len()
        )));
    }
    let actual_hash = fnv1a_64_rgb_image(item.width, item.height, &item.pixels);
    if item.content_hash != actual_hash {
        return Err(ModelError::InvalidInput(format!(
            "media {} content_hash {} does not match payload hash {actual_hash}",
            item.media_index, item.content_hash
        )));
    }
    Ok(())
}

/// Tracks `media_index` values seen so far while validating media in request
/// order, reporting the first duplicate by request position.
#[derive(Default)]
pub struct MediaIndexTracker {
    seen: HashSet<u32>,
}

impl MediaIndexTracker {
    pub fn new(capacity: usize) -> Self {
        Self {
            seen: HashSet::with_capacity(capacity),
        }
    }

    /// Records the media at `position`, failing on a duplicate `media_index`.
    pub fn check(&mut self, position: usize, item: &RequestMedia) -> Result<(), ModelError> {
        if !self.seen.insert(item.media_index) {
            return Err(ModelError::InvalidInput(format!(
                "media[{position}] duplicate media_index {}",
                item.media_index
            )));
        }
        Ok(())
    }
}

/// Rejects duplicate `media_index` values, reporting the first duplicate by
/// request position.
pub fn validate_unique_media_indices(media: &[RequestMedia]) -> Result<(), ModelError> {
    let mut tracker = MediaIndexTracker::new(media.len());
    for (position, item) in media.iter().enumerate() {
        tracker.check(position, item)?;
    }
    Ok(())
}

/// Sorts media token spans in place and rejects any overlap.
pub fn validate_non_overlapping_spans(spans: &mut [(usize, usize)]) -> Result<(), ModelError> {
    spans.sort_unstable();
    for pair in spans.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(ModelError::InvalidInput(
                "media token spans overlap; media plans must be non-overlapping in prompt order"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

/// Rejects prompt tokens listed in `tokens_to_reject` outside allowed indices.
pub fn validate_no_stray_media_tokens(
    prompt: &[u32],
    allowed: &[bool],
    tokens_to_reject: &[u32],
    kind: &str,
) -> Result<(), ModelError> {
    for (index, &token) in prompt.iter().enumerate() {
        if tokens_to_reject.contains(&token) && !allowed.get(index).copied().unwrap_or(false) {
            return Err(ModelError::InvalidInput(format!(
                "prompt token {token} at index {index} is a {kind} token outside any media span"
            )));
        }
    }
    Ok(())
}

/// Media-order visual positions with the starting row offset of each media item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaRowLayout {
    pub positions: Vec<u32>,
    pub row_offsets: Vec<usize>,
    pub total_rows: usize,
}

/// Concatenates visual token positions in media order and records per-media
/// starting row offsets.
pub fn media_row_layout(media: &[RequestMedia]) -> Result<MediaRowLayout, ModelError> {
    let mut positions = Vec::new();
    let mut row_offsets = Vec::with_capacity(media.len());
    let mut total_rows = 0usize;
    for item in media {
        row_offsets.push(total_rows);
        total_rows = total_rows
            .checked_add(item.visual_token_positions.len())
            .ok_or_else(|| {
                ModelError::InvalidInput("media projected row total overflows".to_string())
            })?;
        positions.extend_from_slice(&item.visual_token_positions);
    }
    Ok(MediaRowLayout {
        positions,
        row_offsets,
        total_rows,
    })
}

/// Computes prefix row offsets for unique encoded images.
pub fn unique_row_offsets(unique_rows: &[usize]) -> Result<Vec<usize>, ModelError> {
    let mut offsets = Vec::with_capacity(unique_rows.len());
    let mut total_rows = 0usize;
    for &rows in unique_rows {
        offsets.push(total_rows);
        total_rows = total_rows.checked_add(rows).ok_or_else(|| {
            ModelError::InvalidInput("vision projected row total overflows".to_string())
        })?;
    }
    Ok(offsets)
}

/// Unique media payloads built once per deduplicated key, in first-seen order.
#[derive(Debug)]
pub struct UniqueMediaRows<T> {
    pub unique: Vec<T>,
    pub unique_rows: Vec<usize>,
    pub media_unique: Vec<usize>,
}

/// Deduplicates media rows by key while preserving media order.
///
/// `key(position, item)` returns the deduplication key and row count for
/// `item`; `build(position, item)` is only called for the first occurrence of
/// each key. `unique_rows` keeps the row count of that first occurrence and
/// `media_unique` maps each media position to its index in `unique`.
pub fn deduplicate_media_rows<T, K, FKey, FBuild>(
    media: &[RequestMedia],
    mut key: FKey,
    mut build: FBuild,
) -> Result<UniqueMediaRows<T>, ModelError>
where
    K: Eq + std::hash::Hash,
    FKey: FnMut(usize, &RequestMedia) -> Result<(K, usize), ModelError>,
    FBuild: FnMut(usize, &RequestMedia) -> Result<T, ModelError>,
{
    let mut unique = Vec::new();
    let mut unique_rows = Vec::new();
    let mut index_by_key: HashMap<K, usize> = HashMap::new();
    let mut media_unique = Vec::with_capacity(media.len());
    for (position, item) in media.iter().enumerate() {
        let (key, rows) = key(position, item)?;
        if let Some(&existing) = index_by_key.get(&key) {
            media_unique.push(existing);
            continue;
        }
        let built = build(position, item)?;
        let unique_index = unique.len();
        unique.push(built);
        unique_rows.push(rows);
        index_by_key.insert(key, unique_index);
        media_unique.push(unique_index);
    }
    Ok(UniqueMediaRows {
        unique,
        unique_rows,
        media_unique,
    })
}

/// Maps prompt positions inside `[chunk_start, chunk_end)` to chunk-local
/// offsets and positions outside the chunk to `-1`.
pub fn chunk_local_positions(
    positions: &[u32],
    chunk_start: usize,
    chunk_end: usize,
    overflow_message: &str,
) -> Result<Option<Vec<i32>>, ModelError> {
    let mut any = false;
    let mut relative = Vec::with_capacity(positions.len());
    for &position in positions {
        let position = position as usize;
        if position >= chunk_start && position < chunk_end {
            any = true;
            relative.push(
                i32::try_from(position - chunk_start)
                    .map_err(|_| ModelError::InvalidInput(overflow_message.to_string()))?,
            );
        } else {
            relative.push(-1);
        }
    }
    Ok(any.then_some(relative))
}

fn validated_pixels(index: usize, item: &KestrelModelMediaItem) -> Result<&[u8], String> {
    let expected = u64::from(item.frame_count)
        .checked_mul(u64::from(item.width))
        .and_then(|value| value.checked_mul(u64::from(item.height)))
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| format!("media[{index}] pixel size overflow"))?;
    if item.pixels.length != expected {
        return Err(format!(
            "media[{index}] pixels length {} does not match {expected}",
            item.pixels.length
        ));
    }
    if item.pixels.data.is_null() {
        return Err(format!("media[{index}] pixels data is null"));
    }
    let pixel_len = usize::try_from(expected)
        .map_err(|_| format!("media[{index}] pixels length is invalid"))?;
    if pixel_len > isize::MAX as usize {
        return Err(format!("media[{index}] pixels length is too large"));
    }
    // SAFETY: caller guarantees pixels.data points to expected bytes for this call.
    let pixels = unsafe { std::slice::from_raw_parts(item.pixels.data, pixel_len) };
    let content_hash = fnv1a_64_rgb_image(item.width, item.height, pixels);
    if content_hash != item.content_hash {
        return Err(format!(
            "media[{index}] content_hash {} does not match payload hash {content_hash}",
            item.content_hash
        ));
    }
    Ok(pixels)
}

fn visual_positions(
    index: usize,
    item: &KestrelModelMediaItem,
    prompt_len: usize,
) -> Result<Vec<u32>, String> {
    let positions = if item.visual_token_positions.length == 0 {
        &[][..]
    } else {
        if item.visual_token_positions.data.is_null() {
            return Err(format!(
                "media[{index}] visual_token_positions data is null"
            ));
        }
        let pos_len = usize::try_from(item.visual_token_positions.length)
            .map_err(|_| format!("media[{index}] visual_token_positions length is invalid"))?;
        if pos_len > isize::MAX as usize / size_of::<u32>() {
            return Err(format!(
                "media[{index}] visual_token_positions length is too large"
            ));
        }
        // SAFETY: caller guarantees data points to pos_len u32 values for this call.
        unsafe { std::slice::from_raw_parts(item.visual_token_positions.data, pos_len) }
    };
    if item.visual_token_count as usize != positions.len() {
        return Err(format!(
            "media[{index}] visual_token_count {} does not match positions length {}",
            item.visual_token_count,
            positions.len()
        ));
    }
    if item.token_count == 0 {
        return Err(format!("media[{index}] token_count must be positive"));
    }
    let end = u64::from(item.token_offset)
        .checked_add(u64::from(item.token_count))
        .ok_or_else(|| format!("media[{index}] token span overflow"))?;
    if end > prompt_len as u64 {
        return Err(format!(
            "media[{index}] token span {end} exceeds prompt length {prompt_len}"
        ));
    }
    if let Some(&position) = positions
        .iter()
        .find(|&&position| position as usize >= prompt_len)
    {
        return Err(format!(
            "media[{index}] visual token position {position} exceeds prompt length {prompt_len}"
        ));
    }
    if (item.grid_h == 0) != (item.grid_w == 0) {
        return Err(format!(
            "media[{index}] grid_h and grid_w must both be zero or positive"
        ));
    }
    if item.grid_t != 0 && (item.grid_h == 0 || item.grid_w == 0) {
        return Err(format!(
            "media[{index}] grid_t requires positive grid_h and grid_w"
        ));
    }
    Ok(positions.to_vec())
}

#[cfg(test)]
mod tests {
    use kestrel_engine::RequestMedia;
    use kestrel_model_protocol::fnv1a_64_rgb_image;
    use kestrel_models::ModelError;

    use super::{
        MediaRowLayout, chunk_local_positions, deduplicate_media_rows, media_row_layout,
        unique_row_offsets, validate_no_stray_media_tokens, validate_non_overlapping_spans,
        validate_single_frame_rgb, validate_unique_media_indices,
    };

    fn valid_media() -> RequestMedia {
        let pixels = vec![1, 2, 3];
        let content_hash = fnv1a_64_rgb_image(1, 1, &pixels);
        RequestMedia {
            media_index: 0,
            kind: 0,
            width: 1,
            height: 1,
            frame_count: 1,
            content_hash,
            pixels,
            ..RequestMedia::default()
        }
    }

    fn invalid_input_message(error: ModelError) -> String {
        match error {
            ModelError::InvalidInput(message) => message,
            other => panic!("expected invalid input error, got {other:?}"),
        }
    }

    fn media_with_index(media_index: u32) -> RequestMedia {
        RequestMedia {
            media_index,
            ..RequestMedia::default()
        }
    }

    #[test]
    fn unique_media_indices_accept_unique_and_reject_duplicates() {
        let unique = [media_with_index(0), media_with_index(1)];
        assert!(validate_unique_media_indices(&unique).is_ok());
        let duplicate = [media_with_index(4), media_with_index(4)];
        assert_eq!(
            invalid_input_message(
                validate_unique_media_indices(&duplicate).expect_err("duplicate media index")
            ),
            "media[1] duplicate media_index 4"
        );
    }

    #[test]
    fn non_overlapping_spans_sorts_and_rejects_overlaps() {
        let mut disjoint = [(4usize, 6usize), (0, 2), (2, 4)];
        assert!(validate_non_overlapping_spans(&mut disjoint).is_ok());
        assert_eq!(disjoint, [(0, 2), (2, 4), (4, 6)]);
        let mut overlapping = [(4usize, 8usize), (0, 5)];
        assert_eq!(
            invalid_input_message(
                validate_non_overlapping_spans(&mut overlapping).expect_err("overlapping spans")
            ),
            "media token spans overlap; media plans must be non-overlapping in prompt order"
        );
    }

    #[test]
    fn stray_media_tokens_require_allowed_indices() {
        let prompt = [1u32, 9, 2, 9, 3];
        let allowed = [false, true, false, true, false];
        assert!(validate_no_stray_media_tokens(&prompt, &allowed, &[9], "image").is_ok());
        let stray = [1u32, 9, 2];
        let none_allowed = [false; 3];
        assert_eq!(
            invalid_input_message(
                validate_no_stray_media_tokens(&stray, &none_allowed, &[9], "vision")
                    .expect_err("stray token")
            ),
            "prompt token 9 at index 1 is a vision token outside any media span"
        );
        // A short allow-list must not silently accept tokens past its end.
        assert!(validate_no_stray_media_tokens(&stray, &[false], &[9], "image").is_err());
    }

    #[test]
    fn media_row_layout_concatenates_media_order_positions() {
        let media = [
            RequestMedia {
                visual_token_positions: vec![2, 3],
                ..RequestMedia::default()
            },
            RequestMedia {
                visual_token_positions: Vec::new(),
                ..RequestMedia::default()
            },
            RequestMedia {
                visual_token_positions: vec![7, 8, 9],
                ..RequestMedia::default()
            },
        ];
        let layout = media_row_layout(&media).expect("layout");
        assert_eq!(
            layout,
            MediaRowLayout {
                positions: vec![2, 3, 7, 8, 9],
                row_offsets: vec![0, 2, 2],
                total_rows: 5,
            }
        );
    }

    #[test]
    fn unique_row_offsets_accumulate_and_reject_overflow() {
        assert_eq!(
            unique_row_offsets(&[2, 3, 4]).expect("offsets"),
            vec![0, 2, 5]
        );
        assert_eq!(
            invalid_input_message(
                unique_row_offsets(&[usize::MAX, 1]).expect_err("overflowing offsets")
            ),
            "vision projected row total overflows"
        );
    }

    #[test]
    fn chunk_local_positions_map_range_and_reject_overflow() {
        assert_eq!(
            chunk_local_positions(&[1, 2, 3, 4], 2, 4, "chunk offset overflows").expect("range"),
            Some(vec![-1, 0, 1, -1])
        );
        assert_eq!(
            chunk_local_positions(&[1, 4], 2, 4, "chunk offset overflows").expect("outside"),
            None
        );
        assert_eq!(
            invalid_input_message(
                chunk_local_positions(
                    &[u32::MAX - 1],
                    0,
                    u32::MAX as usize,
                    "vision chunk-local position exceeds i32",
                )
                .expect_err("overflowing local offset")
            ),
            "vision chunk-local position exceeds i32"
        );
    }

    #[test]
    fn deduplicate_media_rows_builds_once_per_unique_key() {
        let media = [
            RequestMedia {
                media_index: 0,
                ..RequestMedia::default()
            },
            RequestMedia {
                media_index: 1,
                ..RequestMedia::default()
            },
            RequestMedia {
                media_index: 2,
                ..RequestMedia::default()
            },
        ];
        let mut key_calls = Vec::new();
        let mut build_calls = Vec::new();
        let result = deduplicate_media_rows(
            &media,
            |position, item| {
                key_calls.push((position, item.media_index));
                let key = if item.media_index == 2 {
                    0
                } else {
                    item.media_index
                };
                let rows = if item.media_index == 0 { 4 } else { 9 };
                Ok((key, rows))
            },
            |position, item| {
                build_calls.push((position, item.media_index));
                Ok(format!("image-{}", item.media_index))
            },
        )
        .expect("deduplicate media");
        assert_eq!(key_calls, vec![(0, 0), (1, 1), (2, 2)]);
        assert_eq!(build_calls, vec![(0, 0), (1, 1)]);
        assert_eq!(result.unique, vec!["image-0", "image-1"]);
        assert_eq!(result.unique_rows, vec![4, 9]);
        assert_eq!(result.media_unique, vec![0, 1, 0]);
    }

    #[test]
    fn deduplicate_media_rows_propagates_key_and_build_errors() {
        let media = [
            RequestMedia {
                media_index: 0,
                ..RequestMedia::default()
            },
            RequestMedia {
                media_index: 1,
                ..RequestMedia::default()
            },
        ];
        let key_error = deduplicate_media_rows::<(), u32, _, _>(
            &media,
            |position, item| {
                if position == 1 {
                    Err(ModelError::InvalidInput("key failed".to_string()))
                } else {
                    Ok((item.media_index, 1))
                }
            },
            |_, _| Ok(()),
        )
        .expect_err("key error");
        assert_eq!(invalid_input_message(key_error), "key failed");

        let duplicate_key_error = deduplicate_media_rows::<(), u32, _, _>(
            &media,
            |position, _| {
                if position == 1 {
                    Err(ModelError::InvalidInput("duplicate key failed".to_string()))
                } else {
                    Ok((0, 1))
                }
            },
            |_, _| Ok(()),
        )
        .expect_err("duplicate key error");
        assert_eq!(
            invalid_input_message(duplicate_key_error),
            "duplicate key failed"
        );

        let build_error = deduplicate_media_rows::<(), u32, _, _>(
            &media,
            |_, item| Ok((item.media_index, 1)),
            |position, _| {
                if position == 1 {
                    Err(ModelError::InvalidInput("build failed".to_string()))
                } else {
                    Ok(())
                }
            },
        )
        .expect_err("build error");
        assert_eq!(invalid_input_message(build_error), "build failed");
    }

    #[test]
    fn deduplicate_media_rows_returns_empty_for_no_media() {
        let result = deduplicate_media_rows::<(), u32, _, _>(
            &[],
            |_, _| -> Result<(u32, usize), ModelError> { panic!("key must not be called") },
            |_, _| -> Result<(), ModelError> { panic!("build must not be called") },
        )
        .expect("empty media");
        assert!(result.unique.is_empty());
        assert!(result.unique_rows.is_empty());
        assert!(result.media_unique.is_empty());
    }

    #[test]
    fn single_frame_rgb_accepts_valid_image() {
        let media = valid_media();
        assert!(
            validate_single_frame_rgb(&media, "Muse-Glimmer", "; video/audio are unsupported")
                .is_ok()
        );
        assert!(validate_single_frame_rgb(&media, "Mistral 5", "").is_ok());
    }

    #[test]
    fn single_frame_rgb_rejects_kind_and_frame_count() {
        let bad_kind = RequestMedia {
            kind: 1,
            ..valid_media()
        };
        match validate_single_frame_rgb(&bad_kind, "Muse-Glimmer", "; video/audio are unsupported")
        {
            Err(ModelError::Unsupported(message)) => assert_eq!(
                message,
                "media 0 has kind 1; Muse-Glimmer vision supports image media only (kind 0); video/audio are unsupported"
            ),
            other => panic!("expected unsupported kind error, got {other:?}"),
        }
        match validate_single_frame_rgb(&bad_kind, "Mistral 5", "") {
            Err(ModelError::Unsupported(message)) => assert_eq!(
                message,
                "media 0 has kind 1; Mistral 5 vision supports image media only (kind 0)"
            ),
            other => panic!("expected unsupported kind error, got {other:?}"),
        }
        let bad_frames = RequestMedia {
            frame_count: 2,
            ..valid_media()
        };
        match validate_single_frame_rgb(&bad_frames, "Mistral 5", "") {
            Err(ModelError::Unsupported(message)) => assert_eq!(
                message,
                "media 0 has frame_count 2; Mistral 5 vision supports single-frame images only"
            ),
            other => panic!("expected unsupported frame_count error, got {other:?}"),
        }
    }

    #[test]
    fn single_frame_rgb_rejects_invalid_payloads() {
        let zero_width = RequestMedia {
            width: 0,
            ..valid_media()
        };
        assert_eq!(
            invalid_input_message(
                validate_single_frame_rgb(&zero_width, "Mistral 5", "").expect_err("zero width")
            ),
            "media 0 width and height must be positive"
        );
        let overflow = RequestMedia {
            width: u32::MAX,
            height: u32::MAX,
            pixels: Vec::new(),
            ..valid_media()
        };
        assert_eq!(
            invalid_input_message(
                validate_single_frame_rgb(&overflow, "Mistral 5", "").expect_err("overflow")
            ),
            "media 0 pixel size overflows"
        );
        let bad_pixels = RequestMedia {
            pixels: vec![1, 2],
            ..valid_media()
        };
        assert_eq!(
            invalid_input_message(
                validate_single_frame_rgb(&bad_pixels, "Mistral 5", "").expect_err("pixels")
            ),
            "media 0 pixels length 2 does not match width*height*3=3"
        );
        let media = valid_media();
        let bad_hash = RequestMedia {
            content_hash: media.content_hash.wrapping_add(1),
            ..valid_media()
        };
        assert_eq!(
            invalid_input_message(
                validate_single_frame_rgb(&bad_hash, "Mistral 5", "").expect_err("hash")
            ),
            format!(
                "media 0 content_hash {} does not match payload hash {}",
                bad_hash.content_hash, media.content_hash
            )
        );
    }
}
