// SPDX-License-Identifier: Apache-2.0

//! Static DFlash2 draft-vocabulary list and column/token mapping.
//!
//! The list is sorted ascending and deduplicated. Selector column `i`
//! corresponds to token `ids[i]`; the codebook tables keep one extra sentinel
//! row at index `ids.len()` for anchors outside the list.

use std::fs;
use std::path::Path;

use super::DraftRuntimeError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftVocab {
    ids: Vec<u32>,
}

impl DraftVocab {
    /// Loads a text list (whitespace-separated decimal token ids, `#` comments)
    /// or a little-endian int32 id list, validating uniqueness and range.
    pub fn from_path(
        path: &Path,
        vocab_size: usize,
        min_ids: usize,
    ) -> Result<Self, DraftRuntimeError> {
        let bytes = fs::read(path).map_err(|error| {
            DraftRuntimeError::Config(format!("draft vocab '{}': {error}", path.display()))
        })?;
        let ids = parse_ids(&bytes).map_err(|message| {
            DraftRuntimeError::Config(format!("draft vocab '{}': {message}", path.display()))
        })?;
        Self::from_ids(ids, vocab_size, min_ids)
    }

    pub fn from_ids(
        mut ids: Vec<u32>,
        vocab_size: usize,
        min_ids: usize,
    ) -> Result<Self, DraftRuntimeError> {
        if ids.is_empty() {
            return Err(DraftRuntimeError::Config(
                "draft vocab list is empty".to_string(),
            ));
        }
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= vocab_size) {
            return Err(DraftRuntimeError::Config(format!(
                "draft vocab id {id} is outside vocab_size {vocab_size}"
            )));
        }
        ids.sort_unstable();
        if let Some(pair) = ids.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(DraftRuntimeError::Config(format!(
                "draft vocab repeats token id {}",
                pair[0]
            )));
        }
        if ids.len() < min_ids {
            return Err(DraftRuntimeError::Config(format!(
                "draft vocab has {} ids, fewer than the required {min_ids}",
                ids.len()
            )));
        }
        Ok(Self { ids })
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Padded head column count: a multiple of 16 so the backend W4/W8
    /// matmul selects its fast small-m kernel path.
    pub fn aligned_len(&self) -> usize {
        let len = self.ids.len();
        let remainder = len % 16;
        if remainder == 0 {
            len
        } else {
            len + (16 - remainder)
        }
    }

    /// Selector column for a real token id, or `None` when not listed.
    pub fn map_token(&self, token: u32) -> Option<usize> {
        self.ids.binary_search(&token).ok()
    }

    /// Real token id for a selector column.
    pub fn token(&self, index: usize) -> Option<u32> {
        self.ids.get(index).copied()
    }

    /// Selector column reserved for unlisted anchor tokens (zero codebook row).
    pub fn sentinel_index(&self) -> u32 {
        u32::try_from(self.ids.len()).unwrap_or(u32::MAX)
    }

    /// Codebook/selector vocab size including the unlisted-anchor sentinel.
    pub fn selector_vocab_size(&self) -> usize {
        self.ids.len().saturating_add(1)
    }

    /// Maps selector output ids (listed column indices) back to real token ids.
    pub fn map_selector_ids(&self, values: &mut [u32]) -> Result<(), DraftRuntimeError> {
        for value in values {
            let index = usize::try_from(*value).map_err(|_| {
                DraftRuntimeError::Backend(format!("draft selector id {value} exceeds usize"))
            })?;
            *value = self.token(index).ok_or_else(|| {
                DraftRuntimeError::Backend(format!(
                    "draft selector id {index} is outside the draft vocab list of {}",
                    self.ids.len()
                ))
            })?;
        }
        Ok(())
    }
}

fn parse_ids(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if let Ok(text) = std::str::from_utf8(bytes)
        && text
            .bytes()
            .all(|byte| byte.is_ascii_graphic() || byte.is_ascii_whitespace())
    {
        let mut ids = Vec::new();
        for line in text.lines() {
            let content = line.split('#').next().unwrap_or("");
            for word in content.split_whitespace() {
                let id = word
                    .parse::<u32>()
                    .map_err(|_| format!("invalid token id '{word}'"))?;
                ids.push(id);
            }
        }
        return Ok(ids);
    }
    if !bytes.is_empty() && bytes.len().is_multiple_of(4) {
        let mut ids = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.as_chunks::<4>().0 {
            let value = i32::from_le_bytes(*chunk);
            if value < 0 {
                return Err(format!("negative token id {value}"));
            }
            ids.push(value as u32);
        }
        return Ok(ids);
    }
    Err("not a text or little-endian int32 token id list".to_string())
}

#[cfg(test)]
mod tests {
    use super::{DraftVocab, parse_ids};

    #[test]
    fn parses_text_with_comments_and_binary_ids() {
        let text = b"# header n_vocab=8\n3 1 2 # inline\n0\n";
        assert_eq!(parse_ids(text).expect("text"), vec![3, 1, 2, 0]);
        let mut binary = Vec::new();
        for id in [4_i32, 1, 7] {
            binary.extend_from_slice(&id.to_le_bytes());
        }
        assert_eq!(parse_ids(&binary).expect("binary"), vec![4, 1, 7]);
        assert!(parse_ids(b"12x").is_err());
        assert!(parse_ids(&[1, 2, 3]).is_err());
    }

    #[test]
    fn vocab_sorts_validates_and_maps_columns() {
        let vocab = DraftVocab::from_ids(vec![5, 1, 9], 16, 2).expect("vocab");
        assert_eq!(vocab.ids(), &[1, 5, 9]);
        assert_eq!(vocab.map_token(5), Some(1));
        assert_eq!(vocab.map_token(7), None);
        assert_eq!(vocab.token(2), Some(9));
        assert_eq!(vocab.sentinel_index(), 3);
        assert_eq!(vocab.selector_vocab_size(), 4);
        assert_eq!(vocab.aligned_len(), 16);
        let mut values = [0_u32, 2, 1];
        vocab.map_selector_ids(&mut values).expect("map");
        assert_eq!(values, [1, 9, 5]);
        assert!(vocab.map_selector_ids(&mut [3]).is_err());

        assert!(DraftVocab::from_ids(vec![1, 1], 16, 1).is_err());
        assert!(DraftVocab::from_ids(vec![16], 16, 1).is_err());
        assert!(DraftVocab::from_ids(vec![1], 16, 2).is_err());
    }
}
