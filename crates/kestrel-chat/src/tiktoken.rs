// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust generic tiktoken-style BPE tokenizer loader.
//!
//! A model directory opts in through `tokenizer_config.json`: a
//! `pretokenize_regex` pattern, a base64-encoded BPE rank file (`vocab_file`,
//! default `tiktoken.model`), special tokens in `added_tokens_decoder`, and
//! the vocabulary size from `tokenizer_config.json` or `config.json`
//! (`vocab_size` / `text_config.vocab_size`). No model family is assumed; the
//! vocabulary, pattern, special tokens and size all come from the model
//! directory.

use std::collections::HashMap;
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use fancy_regex::Regex as FancyRegex;
use serde_json::{Map, Value};

use crate::error::ChatError;

pub const TIKTOKEN_MODEL_FILE: &str = "tiktoken.model";

/// Detects a model directory that carries a tiktoken-style tokenizer: a
/// non-empty `pretokenize_regex` and an existing vocabulary file
/// (`vocab_file` or `tiktoken.model`).
pub fn is_tiktoken_model_dir(model_dir: &Path) -> bool {
    let Some(config) = read_json(&model_dir.join("tokenizer_config.json")) else {
        return false;
    };
    let Some(pattern) = config.get("pretokenize_regex").and_then(Value::as_str) else {
        return false;
    };
    if pattern.trim().is_empty() {
        return false;
    }
    let vocab_file = config
        .get("vocab_file")
        .and_then(Value::as_str)
        .unwrap_or(TIKTOKEN_MODEL_FILE);
    !vocab_file.is_empty() && model_dir.join(vocab_file).is_file()
}

fn read_json(path: &Path) -> Option<Value> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn config_vocab_size(model_dir: &Path, tokenizer_config: &Value) -> Option<usize> {
    let tokenizer_vocab = tokenizer_config.get("vocab_size").cloned();
    let model_vocab = read_json(&model_dir.join("config.json")).and_then(|config| {
        config.get("vocab_size").cloned().or_else(|| {
            config
                .get("text_config")
                .and_then(|text| text.get("vocab_size"))
                .cloned()
        })
    });
    for value in [tokenizer_vocab, model_vocab].into_iter().flatten() {
        if let Some(size) = value.as_u64().and_then(|raw| usize::try_from(raw).ok()) {
            return Some(size);
        }
    }
    None
}

pub struct TiktokenTokenizer {
    mergeable_ranks: HashMap<Vec<u8>, u32>,
    token_bytes: Vec<Vec<u8>>,
    special_tokens: HashMap<String, u32>,
    special_candidates: Vec<(String, u32)>,
    base_token_count: usize,
    pattern: FancyRegex,
}

impl TiktokenTokenizer {
    pub fn load(model_dir: &Path) -> Result<Self, ChatError> {
        let config_path = model_dir.join("tokenizer_config.json");
        let config = read_json(&config_path).ok_or_else(|| {
            ChatError::Tokenizer(format!(
                "missing or invalid tokenizer config '{}'",
                config_path.display()
            ))
        })?;
        let pattern = config
            .get("pretokenize_regex")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .ok_or_else(|| {
                ChatError::Tokenizer(
                    "tiktoken tokenizer requires a non-empty pretokenize_regex".to_string(),
                )
            })?;
        let vocab_file = config
            .get("vocab_file")
            .and_then(Value::as_str)
            .unwrap_or(TIKTOKEN_MODEL_FILE);
        let vocab_path = model_dir.join(vocab_file);
        let vocab_text = std::fs::read_to_string(&vocab_path).map_err(|error| {
            ChatError::Tokenizer(format!("failed to read {}: {error}", vocab_path.display()))
        })?;
        let added_tokens = config
            .get("added_tokens_decoder")
            .and_then(Value::as_object);
        let expected_vocab_size = config_vocab_size(model_dir, &config);
        Self::from_assets(&vocab_text, added_tokens, 0, expected_vocab_size, pattern)
    }

    pub fn from_assets(
        vocab_text: &str,
        added_tokens: Option<&Map<String, Value>>,
        reserved_special_tokens: usize,
        expected_vocab_size: Option<usize>,
        pattern_text: &str,
    ) -> Result<Self, ChatError> {
        let (mergeable_ranks, mut token_bytes) = parse_rank_file(vocab_text)?;
        let base_token_count = mergeable_ranks.len();
        let mut final_vocab_size = base_token_count
            .checked_add(reserved_special_tokens)
            .ok_or_else(|| ChatError::Tokenizer("vocabulary size overflow".to_string()))?;
        if let Some(expected) = expected_vocab_size {
            final_vocab_size = expected;
        } else if let Some(entries) = added_tokens {
            for id_text in entries.keys() {
                let Ok(id) = id_text.parse::<usize>() else {
                    continue;
                };
                if id >= base_token_count && id < usize::MAX {
                    final_vocab_size = final_vocab_size.max(id + 1);
                }
            }
        }
        if final_vocab_size < base_token_count {
            return Err(ChatError::Tokenizer(format!(
                "configured vocabulary size {final_vocab_size} is smaller than {} rank-file tokens",
                base_token_count
            )));
        }
        if let Some(expected) = expected_vocab_size
            && final_vocab_size != expected
        {
            return Err(ChatError::Tokenizer(format!(
                "unexpected vocabulary size: {final_vocab_size} (expected {expected})"
            )));
        }
        token_bytes.resize(final_vocab_size, Vec::new());

        let mut special_tokens: HashMap<String, u32> = HashMap::new();
        let mut known: Vec<(usize, String)> = Vec::new();
        if let Some(entries) = added_tokens {
            for (id_text, value) in entries {
                let Some(id) = id_text.parse::<usize>().ok() else {
                    continue;
                };
                let content = match value {
                    Value::String(text) => Some(text.clone()),
                    Value::Object(object) => object
                        .get("content")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    _ => None,
                };
                if let Some(content) = content
                    && id >= base_token_count
                    && id < final_vocab_size
                {
                    known.push((id, content));
                }
            }
        }
        known.sort_by_key(|(id, _)| *id);
        for (id, slot) in token_bytes.iter_mut().enumerate().skip(base_token_count) {
            let content = known
                .iter()
                .rev()
                .find_map(|(known_id, text)| (*known_id == id).then(|| text.clone()))
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            *slot = content.as_bytes().to_vec();
            special_tokens.insert(
                content,
                u32::try_from(id).map_err(|_| {
                    ChatError::Tokenizer(format!("token id {id} does not fit in u32"))
                })?,
            );
        }

        let mut special_candidates: Vec<(String, u32)> = special_tokens
            .iter()
            .map(|(token, id)| (token.clone(), *id))
            .collect();
        special_candidates
            .sort_by(|left, right| right.0.len().cmp(&left.0.len()).then(left.1.cmp(&right.1)));

        let pattern = FancyRegex::new(pattern_text).map_err(|error| {
            ChatError::Tokenizer(format!("failed to compile pre-tokenizer regex: {error}"))
        })?;

        Ok(Self {
            mergeable_ranks,
            token_bytes,
            special_tokens,
            special_candidates,
            base_token_count,
            pattern,
        })
    }

    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, ChatError> {
        let mut tokens = Vec::new();
        self.encode_segment_into(text, allow_special, &mut tokens)?;
        Ok(tokens)
    }

    pub fn encode_segment_into(
        &self,
        text: &str,
        allow_special: bool,
        tokens: &mut Vec<u32>,
    ) -> Result<(), ChatError> {
        if allow_special {
            self.encode_with_special_into(text, tokens)
        } else {
            self.encode_ordinary_into(text, tokens)
        }
    }

    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        self.encode_segment(text, false)
    }

    pub fn decode(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String, ChatError> {
        let mut bytes = Vec::new();
        for &token in tokens {
            let index = token as usize;
            let Some(raw) = self.token_bytes.get(index) else {
                return Err(ChatError::Tokenizer(format!(
                    "invalid token id {token} for tiktoken vocabulary"
                )));
            };
            if skip_special_tokens && index >= self.base_token_count {
                continue;
            }
            bytes.extend_from_slice(raw);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.special_tokens.get(token).copied()
    }

    pub fn has_token_id(&self, token: u32) -> bool {
        (token as usize) < self.token_bytes.len()
    }

    /// Raw bytes one token stands for (empty for a special or unknown id).
    /// The suffix-lookup drafter reads token text from these tables.
    pub fn token_bytes(&self, token: u32) -> &[u8] {
        let index = token as usize;
        if index >= self.base_token_count {
            return &[];
        }
        self.token_bytes
            .get(index)
            .map_or(&[], |bytes| bytes.as_slice())
    }

    /// The id of a token that is exactly `bytes` (no merges run), or `None`.
    pub fn whole_token_id(&self, bytes: &[u8]) -> Option<u32> {
        if bytes.is_empty() {
            return None;
        }
        self.mergeable_ranks.get(bytes).copied()
    }

    pub fn base_token_count(&self) -> usize {
        self.base_token_count
    }

    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    fn encode_with_special_into(&self, text: &str, tokens: &mut Vec<u32>) -> Result<(), ChatError> {
        let mut cursor = 0usize;
        let mut ordinary_start = 0usize;
        while cursor < text.len() {
            if let Some((special, id)) = self.match_special(&text[cursor..]) {
                if cursor > ordinary_start {
                    self.encode_ordinary_into(&text[ordinary_start..cursor], tokens)?;
                }
                tokens.push(id);
                cursor += special.len();
                ordinary_start = cursor;
                continue;
            }
            let character = text[cursor..]
                .chars()
                .next()
                .ok_or_else(|| ChatError::Tokenizer("invalid UTF-8 cursor".to_string()))?;
            cursor += character.len_utf8();
        }
        if ordinary_start < text.len() {
            self.encode_ordinary_into(&text[ordinary_start..], tokens)?;
        }
        Ok(())
    }

    fn match_special<'a>(&self, text: &'a str) -> Option<(&'a str, u32)> {
        for (special, id) in &self.special_candidates {
            if text.starts_with(special.as_str()) {
                return Some((&text[..special.len()], *id));
            }
        }
        None
    }

    fn encode_ordinary_into(&self, text: &str, tokens: &mut Vec<u32>) -> Result<(), ChatError> {
        let mut cursor = 0usize;
        for matched in self.pattern.find_iter(text) {
            let matched = matched.map_err(|error| {
                ChatError::Tokenizer(format!("tiktoken pre-tokenization failed: {error}"))
            })?;
            if matched.start() > cursor {
                self.encode_piece_into(&text[cursor..matched.start()], tokens);
            }
            self.encode_piece_into(matched.as_str(), tokens);
            cursor = matched.end();
        }
        if cursor < text.len() {
            self.encode_piece_into(&text[cursor..], tokens);
        }
        Ok(())
    }

    fn encode_piece_into(&self, piece: &str, tokens: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        if let Some(&rank) = self.mergeable_ranks.get(bytes) {
            tokens.push(rank);
            return;
        }
        let parts = byte_pair_merge(bytes, &self.mergeable_ranks);
        for (start, end) in parts {
            if let Some(&rank) = self.mergeable_ranks.get(&bytes[start..end]) {
                tokens.push(rank);
            }
        }
    }

    pub fn pretokenize(&self, text: &str) -> Result<Vec<String>, ChatError> {
        let mut pieces = Vec::new();
        for matched in self.pattern.find_iter(text) {
            let matched = matched.map_err(|error| {
                ChatError::Tokenizer(format!("tiktoken pre-tokenization failed: {error}"))
            })?;
            pieces.push(matched.as_str().to_string());
        }
        Ok(pieces)
    }
}

type ParsedRanks = (HashMap<Vec<u8>, u32>, Vec<Vec<u8>>);

fn parse_rank_file(vocab_text: &str) -> Result<ParsedRanks, ChatError> {
    let mut mergeable_ranks: HashMap<Vec<u8>, u32> = HashMap::new();
    let mut entries: Vec<(Vec<u8>, u32)> = Vec::new();
    for (line_number, line) in vocab_text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.split_whitespace();
        let encoded = fields.next().ok_or_else(|| {
            ChatError::Tokenizer(format!("malformed tiktoken.model line {}", line_number + 1))
        })?;
        let rank_text = fields.next().ok_or_else(|| {
            ChatError::Tokenizer(format!("malformed tiktoken.model line {}", line_number + 1))
        })?;
        if fields.next().is_some() {
            return Err(ChatError::Tokenizer(format!(
                "malformed tiktoken.model line {}",
                line_number + 1
            )));
        }
        let bytes = STANDARD.decode(encoded).map_err(|error| {
            ChatError::Tokenizer(format!(
                "invalid base64 on tiktoken.model line {}: {error}",
                line_number + 1
            ))
        })?;
        let rank = rank_text.parse::<u32>().map_err(|error| {
            ChatError::Tokenizer(format!(
                "invalid rank on tiktoken.model line {}: {error}",
                line_number + 1
            ))
        })?;
        if mergeable_ranks.insert(bytes.clone(), rank).is_some() {
            return Err(ChatError::Tokenizer(format!(
                "duplicate token bytes on tiktoken.model line {}",
                line_number + 1
            )));
        }
        entries.push((bytes, rank));
    }
    let base_count = entries.len();
    let mut token_bytes = vec![Vec::new(); base_count];
    let mut seen = vec![false; base_count];
    for (bytes, rank) in entries {
        let index = rank as usize;
        if index >= base_count || seen[index] {
            return Err(ChatError::Tokenizer(format!(
                "tiktoken.model ranks must be contiguous 0..{base_count}, found {rank}"
            )));
        }
        seen[index] = true;
        token_bytes[index] = bytes;
    }
    for byte in 0..=u8::MAX {
        let single = [byte];
        if !mergeable_ranks.contains_key(single.as_slice()) {
            return Err(ChatError::Tokenizer(format!(
                "tiktoken.model is missing the single-byte token 0x{byte:02x}"
            )));
        }
    }
    Ok((mergeable_ranks, token_bytes))
}

fn byte_pair_merge(bytes: &[u8], ranks: &HashMap<Vec<u8>, u32>) -> Vec<(usize, usize)> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let mut parts: Vec<(usize, usize)> = (0..bytes.len()).map(|i| (i, i + 1)).collect();
    while parts.len() > 1 {
        let mut best_rank: Option<u32> = None;
        let mut best_index: Option<usize> = None;
        for index in 0..parts.len() - 1 {
            let start = parts[index].0;
            let end = parts[index + 1].1;
            if let Some(&rank) = ranks.get(&bytes[start..end])
                && best_rank.is_none_or(|current| rank < current)
            {
                best_rank = Some(rank);
                best_index = Some(index);
            }
        }
        let Some(index) = best_index else {
            break;
        };
        parts[index] = (parts[index].0, parts[index + 1].1);
        parts.remove(index + 1);
    }
    parts
}

#[cfg(test)]
mod tests;
