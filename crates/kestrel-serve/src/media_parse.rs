// SPDX-License-Identifier: Apache-2.0

//! Strict OpenAI chat content parsing and media placeholder extraction.
//!
//! The parser walks `messages` in order, extracts supported image parts, and
//! replaces each image part in the sanitized request with a plain text part
//! containing [`MEDIA_PLACEHOLDER`]. Text-only requests are returned unchanged
//! so existing protocol rendering behavior is preserved.

use serde_json::{Map, Value, json};

/// Neutral media placeholder marker; model packages split around this exact
/// text when they implement vision rendering.
pub const MEDIA_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Optional pixel bounds preserved for future model-package preprocessing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionPixelBounds {
    pub min_pixels: Option<u64>,
    pub max_pixels: Option<u64>,
}

/// One image part extracted from a chat request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedImage {
    pub url: String,
    pub bounds: VisionPixelBounds,
}

/// Sanitized chat request plus extracted images in message/part order.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedChatMedia {
    pub request: Map<String, Value>,
    pub images: Vec<ParsedImage>,
}

/// Extracts image parts from an OpenAI chat request map.
pub fn parse_chat_media(request: &Map<String, Value>) -> Result<ParsedChatMedia, String> {
    let mut sanitized = request.clone();
    let mut images = Vec::new();
    let Some(original_messages) = request.get("messages").and_then(Value::as_array) else {
        return Ok(ParsedChatMedia {
            request: sanitized,
            images,
        });
    };
    let Some(sanitized_messages) = sanitized.get_mut("messages").and_then(Value::as_array_mut)
    else {
        return Ok(ParsedChatMedia {
            request: sanitized,
            images,
        });
    };
    for (message_index, (original, sanitized_message)) in original_messages
        .iter()
        .zip(sanitized_messages.iter_mut())
        .enumerate()
    {
        let Some(original_object) = original.as_object() else {
            return Err(format!("messages[{message_index}] must be an object"));
        };
        let Some(sanitized_object) = sanitized_message.as_object_mut() else {
            return Err(format!("messages[{message_index}] must be an object"));
        };
        let Some(content) = original_object.get("content") else {
            continue;
        };
        if content.is_string() || content.is_null() {
            continue;
        }
        let Some(parts) = content.as_array() else {
            return Err(format!(
                "messages[{message_index}].content must be a string, null, or an array"
            ));
        };
        let mut sanitized_parts = Vec::with_capacity(parts.len());
        let mut has_image = false;
        for (part_index, part) in parts.iter().enumerate() {
            let Some(part_object) = part.as_object() else {
                return Err(format!(
                    "messages[{message_index}].content[{part_index}] must be an object"
                ));
            };
            let Some(part_type) = part_object.get("type").and_then(Value::as_str) else {
                return Err(format!(
                    "messages[{message_index}].content[{part_index}].type must be a string"
                ));
            };
            match part_type {
                "text" | "input_text" => {
                    sanitized_parts.push(part.clone());
                }
                "image_url" => {
                    let (url, bounds) =
                        parse_image_url_part(part_object, message_index, part_index)?;
                    images.push(ParsedImage { url, bounds });
                    sanitized_parts.push(placeholder_part());
                    has_image = true;
                }
                "input_image" => {
                    let (url, bounds) =
                        parse_input_image_part(part_object, message_index, part_index)?;
                    images.push(ParsedImage { url, bounds });
                    sanitized_parts.push(placeholder_part());
                    has_image = true;
                }
                "video" | "video_url" | "input_video" | "audio" | "audio_url" | "input_audio" => {
                    return Err(format!(
                        "messages[{message_index}].content[{part_index}]: media type `{part_type}` is not supported (only image inputs are supported)"
                    ));
                }
                other => {
                    return Err(format!(
                        "messages[{message_index}].content[{part_index}]: unsupported content part type `{other}`"
                    ));
                }
            }
        }
        if has_image {
            sanitized_object.insert("content".to_string(), Value::Array(sanitized_parts));
        }
    }
    Ok(ParsedChatMedia {
        request: sanitized,
        images,
    })
}

fn placeholder_part() -> Value {
    json!({"type": "text", "text": MEDIA_PLACEHOLDER})
}

fn parse_image_url_part(
    part: &Map<String, Value>,
    message_index: usize,
    part_index: usize,
) -> Result<(String, VisionPixelBounds), String> {
    let path = format!("messages[{message_index}].content[{part_index}]");
    let Some(source) = part.get("image_url") else {
        return Err(format!("{path}: image_url is required"));
    };
    let (url, source_object) = match source {
        Value::String(url) => (url.as_str(), None),
        Value::Object(object) => {
            let Some(url) = object.get("url").and_then(Value::as_str) else {
                return Err(format!("{path}: image_url.url must be a string"));
            };
            if let Some(detail) = object.get("detail")
                && !detail.is_string()
            {
                return Err(format!("{path}: image_url.detail must be a string"));
            }
            (url, Some(object))
        }
        _ => {
            return Err(format!(
                "{path}: image_url must be a string or an object with a url"
            ));
        }
    };
    let bounds = parse_part_bounds(part, source_object, &path)?;
    validate_image_url(url, &path)?;
    Ok((url.to_string(), bounds))
}

fn parse_input_image_part(
    part: &Map<String, Value>,
    message_index: usize,
    part_index: usize,
) -> Result<(String, VisionPixelBounds), String> {
    let path = format!("messages[{message_index}].content[{part_index}]");
    let source = part
        .get("image_url")
        .or_else(|| part.get("url"))
        .ok_or_else(|| format!("{path}: input_image requires image_url or url"))?;
    let (url, source_object) = match source {
        Value::String(url) => (url.as_str(), None),
        Value::Object(object) => {
            let Some(url) = object.get("url").and_then(Value::as_str) else {
                return Err(format!("{path}: input_image url must be a string"));
            };
            if let Some(detail) = object.get("detail")
                && !detail.is_string()
            {
                return Err(format!("{path}: input_image detail must be a string"));
            }
            (url, Some(object))
        }
        _ => {
            return Err(format!(
                "{path}: input_image image_url/url must be a string or object with a url"
            ));
        }
    };
    let bounds = parse_part_bounds(part, source_object, &path)?;
    validate_image_url(url, &path)?;
    Ok((url.to_string(), bounds))
}

fn parse_part_bounds(
    part: &Map<String, Value>,
    source_object: Option<&Map<String, Value>>,
    path: &str,
) -> Result<VisionPixelBounds, String> {
    let source_bounds = match source_object {
        Some(object) => parse_bounds(object, path)?,
        None => VisionPixelBounds::default(),
    };
    let part_bounds = parse_bounds(part, path)?;
    let bounds = VisionPixelBounds {
        min_pixels: part_bounds.min_pixels.or(source_bounds.min_pixels),
        max_pixels: part_bounds.max_pixels.or(source_bounds.max_pixels),
    };
    if let (Some(min), Some(max)) = (bounds.min_pixels, bounds.max_pixels)
        && min > max
    {
        return Err(format!(
            "{path}: min_pixels {min} must not exceed max_pixels {max}"
        ));
    }
    Ok(bounds)
}

fn parse_bounds(object: &Map<String, Value>, path: &str) -> Result<VisionPixelBounds, String> {
    Ok(VisionPixelBounds {
        min_pixels: parse_pixel_bound(object, "min_pixels", path)?,
        max_pixels: parse_pixel_bound(object, "max_pixels", path)?,
    })
}

fn parse_pixel_bound(
    object: &Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<Option<u64>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let value = number
                .as_u64()
                .filter(|&value| value > 0)
                .ok_or_else(|| format!("{path}: {key} must be a positive integer"))?;
            Ok(Some(value))
        }
        Some(_) => Err(format!("{path}: {key} must be a positive integer")),
    }
}

fn validate_image_url(url: &str, path: &str) -> Result<(), String> {
    if url.trim().is_empty() {
        return Err(format!("{path}: image url must not be empty"));
    }
    let lower = url.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Ok(());
    }
    if lower.starts_with("data:") {
        if !lower.starts_with("data:image/") {
            return Err(format!("{path}: data URL must carry an image media type"));
        }
        if !lower.contains(";base64,") {
            return Err(format!("{path}: data URL must use base64 encoding"));
        }
        return Ok(());
    }
    if lower.starts_with("file:") || url.starts_with('/') || url.starts_with('\\') {
        return Err(format!(
            "{path}: local image paths and file URLs are not supported"
        ));
    }
    Err(format!(
        "{path}: unsupported image url scheme; use http(s) or data:image/...;base64"
    ))
}

#[cfg(test)]
mod tests {
    use super::{MEDIA_PLACEHOLDER, VisionPixelBounds, parse_chat_media};
    use serde_json::{Map, Value, json};

    fn map(value: Value) -> Map<String, Value> {
        value.as_object().expect("object").clone()
    }

    #[test]
    fn text_only_request_is_unchanged() {
        let value = json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "user", "content": null}
            ],
            "tools": [{"type": "function", "function": {"name": "f"}}]
        });
        let request = map(value.clone());
        let parsed = parse_chat_media(&request).expect("text parse");
        assert!(parsed.images.is_empty());
        assert_eq!(Value::Object(parsed.request), value);
    }

    #[test]
    fn extracts_images_in_order_and_replaces_parts_with_placeholder() {
        let request = map(json!({
            "messages": [
                {"role": "user", "content": "hello"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "before"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/a.png", "detail": "high"},
                            "min_pixels": 100,
                            "max_pixels": 2000
                        },
                        {"type": "image_url", "image_url": "data:image/png;base64,AAAA"},
                        {"type": "input_image", "url": "http://example.com/b.jpg"}
                    ]
                }
            ]
        }));
        let parsed = parse_chat_media(&request).expect("media parse");
        assert_eq!(parsed.images.len(), 3);
        assert_eq!(parsed.images[0].url, "https://example.com/a.png");
        assert_eq!(
            parsed.images[0].bounds,
            VisionPixelBounds {
                min_pixels: Some(100),
                max_pixels: Some(2000)
            }
        );
        assert_eq!(parsed.images[1].url, "data:image/png;base64,AAAA");
        assert_eq!(parsed.images[2].url, "http://example.com/b.jpg");
        let content = parsed.request["messages"][1]["content"]
            .as_array()
            .expect("content array");
        assert_eq!(content.len(), 4);
        assert_eq!(content[0], json!({"type": "text", "text": "before"}));
        for part in &content[1..] {
            assert_eq!(part, &json!({"type": "text", "text": MEDIA_PLACEHOLDER}));
        }
        // Original request was not mutated.
        assert_eq!(
            request["messages"][1]["content"][1]["type"],
            json!("image_url")
        );
    }

    #[test]
    fn rejects_malformed_media_parts_and_urls() {
        let cases = [
            (
                json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
                "image_url",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": ""}}]}]}),
                "must not be empty",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "file:///etc/passwd"}]}]}),
                "not supported",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "video", "video_url": "https://x/y"}]}]}),
                "not supported",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "input_image", "image_url": {"url": 7}}]}]}),
                "input_image",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "https://x/y", "min_pixels": 0}]}]}),
                "min_pixels",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "https://x/y", "min_pixels": 10, "max_pixels": 5}]}]}),
                "max_pixels",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "unknown"}]}]}),
                "unsupported",
            ),
        ];
        for (payload, expected_fragment) in cases {
            let request = map(payload);
            let error = parse_chat_media(&request).expect_err("malformed media must fail");
            assert!(
                error.contains(expected_fragment),
                "error {error:?} missing {expected_fragment:?}"
            );
        }
    }
}
