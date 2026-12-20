// SPDX-License-Identifier: Apache-2.0

//! Generic tokenizer encoding segments.
//!
//! A rendered prompt is an ordered list of segments. Each segment carries its
//! own `allow_special` flag so protocol scaffolding may recognize special
//! tokens while user/assistant data is tokenized as ordinary BPE.

/// One piece of a rendered prompt with tokenization controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: String,
}

impl EncodeSegment {
    pub fn new(text: String, allow_special: bool, trainable: bool, tag: &str) -> Self {
        Self {
            text,
            allow_special,
            trainable,
            tag: tag.to_string(),
        }
    }
}

/// Concatenates segment text in order.
pub fn segments_to_string(segments: &[EncodeSegment]) -> String {
    let mut text = String::new();
    for segment in segments {
        text.push_str(&segment.text);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::{EncodeSegment, segments_to_string};

    #[test]
    fn segments_concatenate_text_and_preserve_flags() {
        let segments = [
            EncodeSegment::new("<|im_start|>user\n".to_string(), true, false, "role"),
            EncodeSegment::new("hi".to_string(), false, true, "content"),
        ];
        assert!(segments[0].allow_special);
        assert!(!segments[1].allow_special);
        assert!(!segments[0].trainable);
        assert!(segments[1].trainable);
        assert_eq!(segments[1].tag, "content");
        assert_eq!(segments_to_string(&segments), "<|im_start|>user\nhi");
    }
}
