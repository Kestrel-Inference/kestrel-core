// SPDX-License-Identifier: Apache-2.0

//! Reference JSON rendering used by the chat protocol.
//!
//! The reference serializer renders schemas, tool arguments and parameter
//! values with the default separators (`", "` and `": "`) and non-ASCII
//! characters unescaped. Reproducing that formatting keeps rendered prompts
//! and generated tool-call argument strings byte-for-byte aligned with the
//! reference implementation.

use serde_json::Value;

pub fn dumps(value: &Value) -> String {
    let mut output = String::new();
    write_value(value, &mut output);
    output
}

pub fn dumps_pairs(pairs: &[(String, Value)]) -> String {
    let mut output = String::from("{");
    for (index, (key, value)) in pairs.iter().enumerate() {
        if index > 0 {
            output.push_str(", ");
        }
        write_string(key, &mut output);
        output.push_str(": ");
        write_value(value, &mut output);
    }
    output.push('}');
    output
}

fn write_value(value: &Value, output: &mut String) {
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(true) => output.push_str("true"),
        Value::Bool(false) => output.push_str("false"),
        Value::Number(number) => output.push_str(&number.to_string()),
        Value::String(text) => write_string(text, output),
        Value::Array(items) => {
            output.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                write_value(item, output);
            }
            output.push(']');
        }
        Value::Object(map) => {
            output.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                write_string(key, output);
                output.push_str(": ");
                write_value(item, output);
            }
            output.push('}');
        }
    }
}

fn write_string(text: &str, output: &mut String) {
    match serde_json::to_string(text) {
        Ok(encoded) => output.push_str(&encoded),
        Err(_) => {
            output.push('"');
            for character in text.chars() {
                match character {
                    '"' => output.push_str("\\\""),
                    '\\' => output.push_str("\\\\"),
                    '\n' => output.push_str("\\n"),
                    '\r' => output.push_str("\\r"),
                    '\t' => output.push_str("\\t"),
                    other => output.push(other),
                }
            }
            output.push('"');
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{dumps, dumps_pairs};

    #[test]
    fn dumps_uses_reference_separators_and_utf8() {
        let value = json!({
            "type": "function",
            "function": {"name": "lookup", "description": "查找", "parameters": {"x": [1, true, null]}}
        });
        assert_eq!(
            dumps(&value),
            r#"{"type": "function", "function": {"name": "lookup", "description": "查找", "parameters": {"x": [1, true, null]}}}"#
        );
        assert_eq!(
            dumps_pairs(&[("q".to_string(), json!("x")), ("n".to_string(), json!(2))]),
            r#"{"q": "x", "n": 2}"#
        );
        assert_eq!(dumps(&json!("line\n\"quote\"")), r#""line\n\"quote\"""#);
    }
}
