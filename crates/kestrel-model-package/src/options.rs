// SPDX-License-Identifier: Apache-2.0

//! Shared JSON engine-option parsing helpers for model packages.
//!
//! Model packages parse their model-specific `options_json` keys but reuse
//! these value validators so unknown/malformed options fail closed with the
//! same diagnostics across every package.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

/// One MiB in bytes.
pub const MIB: u64 = 1024 * 1024;

/// Validated `engine_create` base fields shared by model package option parsers.
pub struct BaseCreateConfig<'a> {
    pub max_context: usize,
    pub max_sequences: usize,
    pub block_size: usize,
    pub compute_dtype: Option<u32>,
    pub kv_blocks_override: Option<usize>,
    pub model_dir: &'a Path,
}

/// Parses an empty or JSON-object `options_json` payload into a key/value map.
pub fn parse_options_object(options_json: &[u8]) -> Result<Map<String, Value>, String> {
    if options_json.is_empty() {
        return Ok(Map::new());
    }
    let text = std::str::from_utf8(options_json)
        .map_err(|error| format!("options_json is not valid UTF-8: {error}"))?;
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("options_json is not valid JSON: {error}"))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err("options_json must be a JSON object".to_string()),
    }
}

/// Reads a non-negative integer from a JSON number or numeric string.
pub fn u64_option(key: &str, value: &Value) -> Result<u64, String> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .ok_or_else(|| format!("{key} must be a non-negative integer")),
        Value::String(text) => text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("{key} must be a non-negative integer, got '{text}'")),
        _ => Err(format!("{key} must be a non-negative integer")),
    }
}

/// Reads a non-negative integer that fits in `usize`.
pub fn usize_option(key: &str, value: &Value) -> Result<usize, String> {
    let raw = u64_option(key, value)?;
    let max = u64::try_from(usize::MAX).unwrap_or(u64::MAX);
    if raw > max {
        return Err(format!("{key} value {raw} does not fit in usize"));
    }
    usize::try_from(raw).map_err(|_| format!("{key} value {raw} does not fit in usize"))
}

/// Reads a JSON string value.
pub fn string_option(key: &str, value: &Value) -> Result<String, String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        _ => Err(format!("{key} must be a string")),
    }
}

/// Reads a non-empty path string.
pub fn path_option(key: &str, value: &Value) -> Result<PathBuf, String> {
    let text = string_option(key, value)?;
    if text.trim().is_empty() {
        return Err(format!("{key} must not be empty"));
    }
    Ok(PathBuf::from(text))
}

/// Reads a boolean from a JSON boolean, `"true"/"false"/"1"/"0"`, or `0/1`.
pub fn bool_option(key: &str, value: &Value) -> Result<bool, String> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::String(text) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(true),
            "false" | "0" => Ok(false),
            _ => Err(format!("{key} must be a boolean, got '{text}'")),
        },
        Value::Number(number) => match number.as_u64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => Err(format!("{key} must be a boolean")),
        },
        _ => Err(format!("{key} must be a boolean")),
    }
}

/// Reads a percentage in `50..=100` as `u8`.
pub fn vram_usable_percent_option(key: &str, value: &Value) -> Result<u8, String> {
    let percent = u64_option(key, value)?;
    if !(50..=100).contains(&percent) {
        return Err(format!("{key} must be between 50 and 100, got {percent}"));
    }
    u8::try_from(percent).map_err(|_| format!("{key} must be between 50 and 100, got {percent}"))
}

/// Converts a MiB value to bytes with overflow checking.
pub fn mib_to_bytes(key: &str, mb: u64) -> Result<u64, String> {
    mb.checked_mul(MIB)
        .ok_or_else(|| format!("{key} value {mb} MiB overflows u64 bytes"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        bool_option, mib_to_bytes, parse_options_object, path_option, u64_option, usize_option,
        vram_usable_percent_option,
    };

    #[test]
    fn options_object_requires_json_object() {
        assert!(parse_options_object(b"").expect("empty").is_empty());
        assert!(parse_options_object(b"{}").expect("object").is_empty());
        assert!(parse_options_object(b"[]").is_err());
        assert!(parse_options_object(b"not-json").is_err());
    }

    #[test]
    fn numeric_options_accept_numbers_and_strings() {
        assert_eq!(u64_option("k", &json!(7)).expect("number"), 7);
        assert_eq!(u64_option("k", &json!(" 9 ")).expect("string"), 9);
        assert!(u64_option("k", &json!(-1)).is_err());
        assert_eq!(usize_option("k", &json!(3)).expect("usize"), 3);
        assert_eq!(
            vram_usable_percent_option("k", &json!(95)).expect("pct"),
            95
        );
        assert!(vram_usable_percent_option("k", &json!(49)).is_err());
    }

    #[test]
    fn boolean_and_path_and_mib_validation() {
        assert!(bool_option("k", &json!(true)).expect("bool"));
        assert!(bool_option("k", &json!("TRUE")).expect("string bool"));
        assert!(!bool_option("k", &json!(0)).expect("number bool"));
        assert!(bool_option("k", &json!("maybe")).is_err());
        assert_eq!(
            path_option("k", &json!("/tmp/x")).expect("path"),
            std::path::PathBuf::from("/tmp/x")
        );
        assert!(path_option("k", &json!("  ")).is_err());
        assert_eq!(mib_to_bytes("k", 2).expect("mib"), 2 * 1024 * 1024);
        assert!(mib_to_bytes("k", u64::MAX).is_err());
    }
}
