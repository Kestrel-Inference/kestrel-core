// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use serde_json::Value;
use tokenizers::Tokenizer;

use crate::encode::{EncodeSegment, segments_to_string};
use crate::error::ChatError;
use crate::tiktoken::{TiktokenTokenizer, is_tiktoken_model_dir};

const TOKENIZER_FILE: &str = "tokenizer.json";
const MODEL_CONFIG_FILE: &str = "config.json";
const GENERATION_CONFIG_FILE: &str = "generation_config.json";
const TOKENIZER_CONFIG_FILE: &str = "tokenizer_config.json";
const EOS_TOKEN_ID_KEY: &str = "eos_token_id";
const EOS_TOKEN_KEY: &str = "eos_token";
const TOKEN_CONTENT_KEY: &str = "content";
const TEXT_CONFIG_KEY: &str = "text_config";

enum TokenizerBackend {
    HuggingFace(Box<Tokenizer>),
    Tiktoken(Box<TiktokenTokenizer>),
}

impl TokenizerBackend {
    fn encode(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        self.encode_with_special(text, false)
    }

    fn encode_with_special(&self, text: &str, add_special: bool) -> Result<Vec<u32>, ChatError> {
        match self {
            Self::HuggingFace(tokenizer) => {
                let encoding = tokenizer.encode(text, add_special).map_err(|error| {
                    ChatError::Tokenizer(format!("failed to encode prompt: {error}"))
                })?;
                Ok(encoding.get_ids().to_vec())
            }
            Self::Tiktoken(tokenizer) => tokenizer.encode_segment(text, true),
        }
    }

    fn encode_segments(&self, segments: &[EncodeSegment]) -> Result<Vec<u32>, ChatError> {
        match self {
            Self::HuggingFace(_) => self.encode(&segments_to_string(segments)),
            Self::Tiktoken(tokenizer) => {
                let mut tokens = Vec::new();
                for segment in segments {
                    if segment.text.is_empty() {
                        continue;
                    }
                    tokenizer.encode_segment_into(
                        &segment.text,
                        segment.allow_special,
                        &mut tokens,
                    )?;
                }
                Ok(tokens)
            }
        }
    }

    fn decode(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String, ChatError> {
        match self {
            Self::HuggingFace(tokenizer) => {
                tokenizer
                    .decode(tokens, skip_special_tokens)
                    .map_err(|error| {
                        ChatError::Tokenizer(format!("failed to decode generated tokens: {error}"))
                    })
            }
            Self::Tiktoken(tokenizer) => tokenizer.decode(tokens, skip_special_tokens),
        }
    }

    fn token_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.token_to_id(token),
            Self::Tiktoken(tokenizer) => tokenizer.token_id(token),
        }
    }

    fn has_token_id(&self, id: u32) -> bool {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.id_to_token(id).is_some(),
            Self::Tiktoken(tokenizer) => tokenizer.has_token_id(id),
        }
    }

    fn token_bytes(&self, id: u32) -> Vec<u8> {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer
                .id_to_token(id)
                .map_or_else(Vec::new, |token| token.into_bytes()),
            Self::Tiktoken(tokenizer) => tokenizer.token_bytes(id).to_vec(),
        }
    }

    fn whole_token_id(&self, bytes: &[u8]) -> Option<u32> {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.token_to_id(std::str::from_utf8(bytes).ok()?),
            Self::Tiktoken(tokenizer) => tokenizer.whole_token_id(bytes),
        }
    }
}

pub struct TokenizerWrapper {
    backend: TokenizerBackend,
    eos_token_ids: Vec<u32>,
}

impl TokenizerWrapper {
    pub fn load(model_dir: &Path) -> Result<Self, ChatError> {
        let backend = if is_tiktoken_model_dir(model_dir) {
            TokenizerBackend::Tiktoken(Box::new(TiktokenTokenizer::load(model_dir)?))
        } else {
            let path = model_dir.join(TOKENIZER_FILE);
            let tokenizer = Tokenizer::from_file(&path).map_err(|error| {
                ChatError::Tokenizer(format!(
                    "failed to load tokenizer from {}: {error}",
                    path.display()
                ))
            })?;
            TokenizerBackend::HuggingFace(Box::new(tokenizer))
        };
        let eos_token_ids = load_eos_token_ids(model_dir, &backend);
        Ok(Self {
            backend,
            eos_token_ids,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        self.backend.encode(text)
    }

    /// Encodes text with an explicit `add_special` flag for HF tokenizers;
    /// config-driven tiktoken tokenizers retain their special-token parsing.
    pub fn encode_with_special(
        &self,
        text: &str,
        add_special: bool,
    ) -> Result<Vec<u32>, ChatError> {
        self.backend.encode_with_special(text, add_special)
    }

    pub fn encode_segments(&self, segments: &[EncodeSegment]) -> Result<Vec<u32>, ChatError> {
        self.backend.encode_segments(segments)
    }

    pub fn decode(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String, ChatError> {
        self.backend.decode(tokens, skip_special_tokens)
    }

    pub fn eos_token_ids(&self) -> Vec<u32> {
        self.eos_token_ids.clone()
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.backend.token_id(token)
    }

    /// Raw bytes one token stands for (empty for a special or unknown id).
    pub fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.backend.token_bytes(token)
    }

    /// The id of a token whose text is exactly `bytes`, or `None`.
    pub fn whole_token_id(&self, bytes: &[u8]) -> Option<u32> {
        self.backend.whole_token_id(bytes)
    }
}

fn load_eos_token_ids(model_dir: &Path, tokenizer: &TokenizerBackend) -> Vec<u32> {
    let mut ids = Vec::new();
    if let Some(config) = read_json(&model_dir.join(MODEL_CONFIG_FILE)) {
        collect_model_config_eos_ids(&config, &mut ids);
        if let Some(text_config) = config.get(TEXT_CONFIG_KEY) {
            collect_model_config_eos_ids(text_config, &mut ids);
        }
    }
    if let Some(config) = read_json(&model_dir.join(GENERATION_CONFIG_FILE)) {
        collect_model_config_eos_ids(&config, &mut ids);
    }
    if let Some(config) = read_json(&model_dir.join(TOKENIZER_CONFIG_FILE)) {
        collect_model_config_eos_ids(&config, &mut ids);
        collect_tokenizer_config_eos_ids(&config, tokenizer, &mut ids);
    }
    ids.retain(|id| tokenizer.has_token_id(*id));
    ids
}

fn read_json(path: &Path) -> Option<Value> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn collect_model_config_eos_ids(config: &Value, ids: &mut Vec<u32>) {
    let Some(value) = config.get(EOS_TOKEN_ID_KEY) else {
        return;
    };
    match value {
        Value::Number(_) => {
            if let Some(id) = token_id_from_value(value) {
                push_unique(ids, id);
            }
        }
        Value::Array(values) => {
            for item in values {
                if let Some(id) = token_id_from_value(item) {
                    push_unique(ids, id);
                }
            }
        }
        _ => {}
    }
}

fn collect_tokenizer_config_eos_ids(
    config: &Value,
    tokenizer: &TokenizerBackend,
    ids: &mut Vec<u32>,
) {
    let Some(value) = config.get(EOS_TOKEN_KEY) else {
        return;
    };
    match value {
        Value::Array(values) => {
            for item in values {
                collect_token_id_from_token_value(item, tokenizer, ids);
            }
        }
        other => collect_token_id_from_token_value(other, tokenizer, ids),
    }
}

fn collect_token_id_from_token_value(
    value: &Value,
    tokenizer: &TokenizerBackend,
    ids: &mut Vec<u32>,
) {
    let token = match value {
        Value::String(token) => Some(token.as_str()),
        Value::Object(map) => map.get(TOKEN_CONTENT_KEY).and_then(Value::as_str),
        _ => None,
    };
    if let Some(token) = token
        && let Some(id) = tokenizer.token_id(token)
    {
        push_unique(ids, id);
    }
}

fn token_id_from_value(value: &Value) -> Option<u32> {
    let raw = value.as_u64()?;
    u32::try_from(raw).ok()
}

fn push_unique(ids: &mut Vec<u32>, id: u32) {
    if !ids.contains(&id) {
        ids.push(id);
    }
}

#[allow(
    clippy::expect_used,
    reason = "Shared test fixtures abort the test on setup failure"
)]
pub mod test_fixture {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    pub const EOS_TOKEN_ID: u32 = 2;
    pub const HELLO_ID: u32 = 4;
    pub const WORLD_ID: u32 = 5;
    pub const IM_START_ID: u32 = 1;
    pub const ENDOFTEXT_ID: u32 = 3;
    pub const THINK_OPEN_ID: u32 = 4;
    pub const THINK_CLOSE_ID: u32 = 5;
    pub const DOUBLE_NEWLINE_ID: u32 = 6;
    pub const PLAN_ID: u32 = 7;
    pub const ANSWER_ID: u32 = 8;

    const THINKING_TOKENIZER_JSON: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": {"type": "Fuse"},
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<unk>": 0,
      "<|im_start|>": 1,
      "<|im_end|>": 2,
      "<|endoftext|>": 3,
      "<think>": 4,
      "</think>": 5,
      "\n\n": 6,
      "plan": 7,
      "answer": 8,
      "hello": 9,
      "world": 10,
      "user": 11,
      "system": 12,
      "assistant": 13
    },
    "unk_token": "<unk>"
  }
}"#;

    const TOKENIZER_JSON: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<unk>": 0,
      "<|im_start|>": 1,
      "<|im_end|>": 2,
      "<|endoftext|>": 3,
      "hello": 4,
      "world": 5,
      "system": 6,
      "user": 7,
      "assistant": 8
    },
    "unk_token": "<unk>"
  }
}"#;

    static NEXT_DIRECTORY_ID: AtomicU64 = AtomicU64::new(0);

    pub struct TestModelDir {
        path: PathBuf,
    }

    impl TestModelDir {
        pub fn empty() -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let sequence = NEXT_DIRECTORY_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "kestrel-serve-test-{}-{nanos}-{sequence}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create test model directory");
            Self { path }
        }

        pub fn with_tokenizer() -> Self {
            let directory = Self::empty();
            fs::write(directory.path.join("tokenizer.json"), TOKENIZER_JSON)
                .expect("write tokenizer.json");
            directory
        }

        pub fn with_thinking_tokenizer() -> Self {
            let directory = Self::empty();
            fs::write(
                directory.path.join("tokenizer.json"),
                THINKING_TOKENIZER_JSON,
            )
            .expect("write thinking tokenizer.json");
            directory
        }

        pub fn path(&self) -> &Path {
            &self.path
        }

        pub fn write_json(&self, file_name: &str, value: &serde_json::Value) {
            let encoded = serde_json::to_vec(value).expect("serialize test JSON");
            fs::write(self.path.join(file_name), encoded).expect("write test JSON");
        }

        pub fn write_raw(&self, file_name: &str, contents: &str) {
            fs::write(self.path.join(file_name), contents).expect("write test file");
        }
    }

    impl Drop for TestModelDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TokenizerWrapper;
    use super::test_fixture::{
        ENDOFTEXT_ID, EOS_TOKEN_ID, HELLO_ID, IM_START_ID, TestModelDir, WORLD_ID,
    };
    use crate::error::ChatError;

    fn load(directory: &TestModelDir) -> TokenizerWrapper {
        TokenizerWrapper::load(directory.path()).expect("load test tokenizer")
    }

    #[test]
    fn tokenizer_wrapper_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TokenizerWrapper>();
    }

    #[test]
    fn encode_and_decode_round_trip_with_special_tokens() {
        let directory = TestModelDir::with_tokenizer();
        let tokenizer = load(&directory);

        let ids = tokenizer.encode("hello world").expect("encode prompt");
        assert_eq!(ids, vec![HELLO_ID, WORLD_ID]);
        assert_eq!(
            tokenizer.decode(&ids, true).expect("decode tokens"),
            "hello world"
        );

        let with_special = vec![IM_START_ID, HELLO_ID, EOS_TOKEN_ID];
        assert_eq!(
            tokenizer
                .decode(&with_special, true)
                .expect("decode skipping special tokens"),
            "hello"
        );
        let kept = tokenizer
            .decode(&with_special, false)
            .expect("decode keeping special tokens");
        assert!(kept.contains("<|im_start|>"));
        assert!(kept.contains("hello"));
        assert!(kept.contains("<|im_end|>"));
    }

    #[test]
    fn load_missing_tokenizer_returns_tokenizer_error() {
        let directory = TestModelDir::empty();
        let error = TokenizerWrapper::load(directory.path())
            .err()
            .expect("missing tokenizer");
        assert!(matches!(error, ChatError::Tokenizer(_)));
    }

    #[test]
    fn eos_ids_read_number_array_and_tokenizer_config_without_duplicates() {
        let directory = TestModelDir::with_tokenizer();
        directory.write_json(
            "config.json",
            &serde_json::json!({"eos_token_id": [EOS_TOKEN_ID, ENDOFTEXT_ID, EOS_TOKEN_ID]}),
        );
        directory.write_json(
            "tokenizer_config.json",
            &serde_json::json!({"eos_token": {"content": "<|im_end|>"}}),
        );
        let tokenizer = load(&directory);
        assert_eq!(tokenizer.eos_token_ids(), vec![EOS_TOKEN_ID, ENDOFTEXT_ID]);
    }

    #[test]
    fn eos_ids_support_number_and_string_eos_token_in_order() {
        let directory = TestModelDir::with_tokenizer();
        directory.write_json(
            "config.json",
            &serde_json::json!({"eos_token_id": ENDOFTEXT_ID}),
        );
        directory.write_json(
            "tokenizer_config.json",
            &serde_json::json!({"eos_token": "<|im_end|>"}),
        );
        let tokenizer = load(&directory);
        assert_eq!(tokenizer.eos_token_ids(), vec![ENDOFTEXT_ID, EOS_TOKEN_ID]);
    }

    #[test]
    fn eos_ids_tolerate_missing_malformed_and_out_of_range_configs() {
        let directory = TestModelDir::with_tokenizer();
        assert!(load(&directory).eos_token_ids().is_empty());

        directory.write_raw("config.json", "{not json");
        directory.write_json(
            "tokenizer_config.json",
            &serde_json::json!({"eos_token": {"missing": "content"}}),
        );
        assert!(load(&directory).eos_token_ids().is_empty());

        let oversized = u64::from(u32::MAX) + 1;
        directory.write_json(
            "config.json",
            &serde_json::json!({"eos_token_id": [oversized, -1, "2", EOS_TOKEN_ID]}),
        );
        directory.write_json(
            "tokenizer_config.json",
            &serde_json::json!({"eos_token": "unknown-token"}),
        );
        assert_eq!(load(&directory).eos_token_ids(), vec![EOS_TOKEN_ID]);
    }

    #[test]
    fn thinking_tokenizer_decodes_tagged_reply_pieces_without_spaces() {
        let directory = TestModelDir::with_thinking_tokenizer();
        let tokenizer = load(&directory);
        assert_eq!(
            tokenizer
                .decode(
                    &[
                        super::test_fixture::PLAN_ID,
                        super::test_fixture::THINK_CLOSE_ID,
                        super::test_fixture::DOUBLE_NEWLINE_ID,
                        super::test_fixture::ANSWER_ID,
                    ],
                    true
                )
                .expect("decode thinking tokens"),
            "plan</think>\n\nanswer"
        );
        assert_eq!(
            tokenizer.token_id("<think>"),
            Some(super::test_fixture::THINK_OPEN_ID)
        );
    }

    #[test]
    fn eos_ids_include_nested_text_config_and_generation_config() {
        let directory = TestModelDir::with_tokenizer();
        directory.write_json(
            "config.json",
            &serde_json::json!({
                "text_config": {"eos_token_id": ENDOFTEXT_ID}
            }),
        );
        directory.write_json(
            "generation_config.json",
            &serde_json::json!({"eos_token_id": [EOS_TOKEN_ID, 999]}),
        );
        directory.write_json(
            "tokenizer_config.json",
            &serde_json::json!({"eos_token": ["<|im_end|>", {"content": "<|endoftext|>"}]}),
        );
        let tokenizer = load(&directory);
        assert_eq!(tokenizer.eos_token_ids(), vec![ENDOFTEXT_ID, EOS_TOKEN_ID]);
        assert_eq!(tokenizer.token_id("<|im_end|>"), Some(EOS_TOKEN_ID));
    }

    #[test]
    fn wrapper_tiktoken_backend_encodes_segments_and_decodes_specials() {
        use base64::Engine as _;
        use serde_json::{Map, json};

        use super::TokenizerBackend;
        use crate::encode::EncodeSegment;
        use crate::tiktoken::TiktokenTokenizer;

        let mut vocab = String::new();
        for byte in 0u16..=255 {
            let encoded = base64::engine::general_purpose::STANDARD.encode([byte as u8]);
            vocab.push_str(&format!("{encoded} {byte}\n"));
        }
        let mut config = Map::new();
        for (id, token) in [
            (256, "<|im_start|>"),
            (257, "<|im_end|>"),
            (258, "<think>"),
            (259, "</think>"),
        ] {
            config.insert(id.to_string(), json!({"content": token, "special": true}));
        }
        let tiktoken = TiktokenTokenizer::from_assets(&vocab, Some(&config), 5, None, ".")
            .expect("synthetic tiktoken");
        let tokenizer = TokenizerWrapper {
            backend: TokenizerBackend::Tiktoken(Box::new(tiktoken)),
            eos_token_ids: vec![257],
        };
        assert_eq!(
            tokenizer.encode("<|im_end|>hi").expect("encode special"),
            vec![257, 104, 105]
        );
        assert_eq!(
            tokenizer
                .decode(&[257, 104, 105], true)
                .expect("decode skip"),
            "hi"
        );
        assert_eq!(
            tokenizer
                .decode(&[257, 104, 105], false)
                .expect("decode keep"),
            "<|im_end|>hi"
        );
        assert_eq!(tokenizer.token_id("<think>"), Some(258));
        assert_eq!(tokenizer.eos_token_ids(), vec![257]);
        let segments = [
            EncodeSegment {
                text: "<think>".to_string(),
                allow_special: true,
                trainable: false,
                tag: "test".to_string(),
            },
            EncodeSegment {
                text: "</think>".to_string(),
                allow_special: false,
                trainable: false,
                tag: "test".to_string(),
            },
            EncodeSegment {
                text: "<|reserved_token_260|>".to_string(),
                allow_special: true,
                trainable: false,
                tag: "test".to_string(),
            },
        ];
        assert_eq!(
            tokenizer
                .encode_segments(&segments)
                .expect("encode segments"),
            vec![258, 60, 47, 116, 104, 105, 110, 107, 62, 260]
        );
    }
}
