// SPDX-License-Identifier: Apache-2.0

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Map, Value, json};

use super::TiktokenTokenizer;

const TEST_PRETOKENIZE_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+"
);

const HE_ID: u32 = 256;
const HELLO_ID: u32 = 259;
const AB_ID: u32 = 260;
const BC_ID: u32 = 261;
const AA_ID: u32 = 262;
const IM_START_ID: u32 = 263;
const THINK_OPEN_ID: u32 = 265;
const THINK_CLOSE_ID: u32 = 266;
const RESERVED_ID: u32 = 269;

fn base64(bytes: &[u8]) -> String {
    STANDARD.encode(bytes)
}

fn synthetic_vocab() -> (String, Map<String, Value>) {
    let mut entries: Vec<(Vec<u8>, u32)> = (0u16..=255)
        .map(|byte| (vec![byte as u8], u32::from(byte)))
        .collect();
    entries.extend([
        (b"he".to_vec(), HE_ID),
        (b"ll".to_vec(), 257),
        (b"lo".to_vec(), 258),
        (b"hello".to_vec(), HELLO_ID),
        (b"ab".to_vec(), AB_ID),
        (b"bc".to_vec(), BC_ID),
        (b"aa".to_vec(), AA_ID),
    ]);
    entries.sort_by_key(|(_, rank)| *rank);
    let mut vocab = String::new();
    for (bytes, rank) in entries {
        vocab.push_str(&format!("{} {rank}\n", base64(&bytes)));
    }
    let mut config = Map::new();
    config.insert(
        "263".to_string(),
        json!({"content": "<|im_start|>", "special": true}),
    );
    config.insert(
        "264".to_string(),
        json!({"content": "<|im_end|>", "special": true}),
    );
    config.insert(
        "265".to_string(),
        json!({"content": "<think>", "special": true}),
    );
    config.insert(
        "266".to_string(),
        json!({"content": "</think>", "special": true}),
    );
    config.insert(
        "267".to_string(),
        json!({"content": "<tool_call>", "special": true}),
    );
    config.insert(
        "268".to_string(),
        json!({"content": "</tool_call>", "special": true}),
    );
    (vocab, config)
}

fn synthetic_tokenizer() -> TiktokenTokenizer {
    let (vocab, config) = synthetic_vocab();
    TiktokenTokenizer::from_assets(&vocab, Some(&config), 7, None, TEST_PRETOKENIZE_PATTERN)
        .expect("load synthetic tokenizer")
}

#[test]
fn pretokenization_matches_regex_boundaries() {
    let tokenizer = synthetic_tokenizer();
    let cases: [(&str, &[&str]); 9] = [
        ("hello world", &["hello", " world"]),
        ("Hello, world!", &["Hello", ",", " world", "!"]),
        ("a   b", &["a", "  ", " b"]),
        ("a  b", &["a", " ", " b"]),
        ("a  ", &["a", "  "]),
        ("x\n\ny", &["x", "\n\n", "y"]),
        ("it's", &["it", "'s"]),
        ("it'S", &["it", "'S"]),
        ("123", &["1", "2", "3"]),
    ];
    for (text, expected) in cases {
        assert_eq!(
            tokenizer.pretokenize(text).expect("pre-tokenize"),
            expected,
            "text: {text:?}"
        );
    }
    assert_eq!(
        tokenizer.pretokenize("e\u{0301}").expect("combining mark"),
        vec!["e\u{0301}"]
    );
    assert_eq!(
        tokenizer.pretokenize("😀!").expect("emoji punctuation"),
        vec!["😀!"]
    );
}

#[test]
fn bpe_merges_apply_ranks_leftmost_on_ties() {
    let tokenizer = synthetic_tokenizer();
    assert_eq!(
        tokenizer.encode_ordinary("hello").expect("whole token"),
        vec![HELLO_ID]
    );
    assert_eq!(
        tokenizer.encode_ordinary("abc").expect("merge ab then c"),
        vec![AB_ID, u32::from(b'c')]
    );
    assert_eq!(
        tokenizer.encode_ordinary("ab").expect("whole ab"),
        vec![AB_ID]
    );
    assert_eq!(
        tokenizer
            .encode_ordinary("aaa")
            .expect("tie keeps leftmost"),
        vec![AA_ID, u32::from(b'a')]
    );
    assert_eq!(
        tokenizer.encode_ordinary("bc").expect("whole bc"),
        vec![BC_ID]
    );
}

#[test]
fn special_tokens_are_recognized_only_when_allowed() {
    let tokenizer = synthetic_tokenizer();
    assert_eq!(
        tokenizer
            .encode_segment("<think>x</think>", true)
            .expect("special"),
        vec![THINK_OPEN_ID, u32::from(b'x'), THINK_CLOSE_ID]
    );
    let ordinary = tokenizer
        .encode_segment("<think>x</think>", false)
        .expect("ordinary");
    assert!(!ordinary.contains(&THINK_OPEN_ID));
    assert!(!ordinary.contains(&THINK_CLOSE_ID));
    assert_eq!(
        tokenizer.decode(&ordinary, false).expect("decode ordinary"),
        "<think>x</think>"
    );
    assert_eq!(
        tokenizer
            .encode_segment("a<|im_start|>b", true)
            .expect("embedded special"),
        vec![u32::from(b'a'), IM_START_ID, u32::from(b'b')]
    );
    assert_eq!(
        tokenizer
            .encode_segment("a<|reserved_token_269|>b", true)
            .expect("reserved placeholder"),
        vec![u32::from(b'a'), RESERVED_ID, u32::from(b'b')]
    );
    assert_eq!(
        tokenizer.token_id("<|reserved_token_269|>"),
        Some(RESERVED_ID)
    );
}

#[test]
fn decode_handles_special_utf8_skip_and_invalid_ids() {
    let tokenizer = synthetic_tokenizer();
    let utf8 = tokenizer.encode_ordinary("hé😀").expect("encode utf8");
    assert!(utf8.contains(&u32::from(0xc3u8)));
    assert_eq!(tokenizer.decode(&utf8, false).expect("decode utf8"), "hé😀");
    assert_eq!(
        tokenizer
            .decode(&[IM_START_ID, u32::from(b'o'), u32::from(b'k')], true)
            .expect("skip special"),
        "ok"
    );
    assert_eq!(
        tokenizer
            .decode(&[IM_START_ID, u32::from(b'o'), u32::from(b'k')], false)
            .expect("keep special"),
        "<|im_start|>ok"
    );
    assert_eq!(
        tokenizer
            .decode(&[RESERVED_ID], false)
            .expect("decode placeholder"),
        "<|reserved_token_269|>"
    );
    assert_eq!(
        tokenizer
            .decode(&[0xff], false)
            .expect("invalid single byte"),
        "\u{fffd}"
    );
    assert!(tokenizer.decode(&[u32::MAX], false).is_err());
}

#[test]
fn repeated_encode_matches_per_segment_accumulation() {
    let tokenizer = synthetic_tokenizer();
    let mut combined = Vec::new();
    tokenizer
        .encode_segment_into("<|im_start|>hello", true, &mut combined)
        .expect("encode scaffold");
    tokenizer
        .encode_segment_into("<think>", false, &mut combined)
        .expect("encode data");
    assert_eq!(
        combined,
        vec![
            IM_START_ID,
            HELLO_ID,
            u32::from(b'<'),
            u32::from(b't'),
            u32::from(b'h'),
            u32::from(b'i'),
            u32::from(b'n'),
            u32::from(b'k'),
            u32::from(b'>'),
        ]
    );
    assert_eq!(
        tokenizer.encode_ordinary("hello").expect("ordinary"),
        vec![HELLO_ID]
    );
    assert_eq!(tokenizer.base_token_count(), 263);
}

#[test]
fn malformed_vocab_assets_return_tokenizer_errors() {
    let (vocab, config) = synthetic_vocab();
    let error = TiktokenTokenizer::from_assets(
        &vocab,
        Some(&config),
        7,
        Some(100),
        TEST_PRETOKENIZE_PATTERN,
    )
    .err()
    .expect("size mismatch must fail");
    assert!(error.to_string().contains("vocabulary size"));

    let mut missing_byte = String::new();
    for byte in 0u16..255 {
        missing_byte.push_str(&format!("{} {}\n", base64(&[byte as u8]), byte));
    }
    let error =
        TiktokenTokenizer::from_assets(&missing_byte, None, 0, None, TEST_PRETOKENIZE_PATTERN)
            .err()
            .expect("missing byte must fail");
    assert!(
        error.to_string().contains("single-byte token"),
        "unexpected error: {error}"
    );

    let duplicate_rank = vocab.replacen(" 1\n", " 0\n", 1);
    let error = TiktokenTokenizer::from_assets(
        &duplicate_rank,
        Some(&config),
        7,
        None,
        TEST_PRETOKENIZE_PATTERN,
    )
    .err()
    .expect("duplicate rank must fail");
    assert!(error.to_string().contains("tiktoken.model ranks"));

    let error =
        TiktokenTokenizer::from_assets("!!! 0\n", Some(&config), 7, None, TEST_PRETOKENIZE_PATTERN)
            .err()
            .expect("invalid base64 must fail");
    assert!(error.to_string().contains("invalid base64"));
}
