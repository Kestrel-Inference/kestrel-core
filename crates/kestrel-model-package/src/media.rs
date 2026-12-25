// SPDX-License-Identifier: Apache-2.0

//! ABI media descriptors are borrowed only until validation and the final copy.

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

    use super::validate_single_frame_rgb;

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
