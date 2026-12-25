// SPDX-License-Identifier: Apache-2.0

//! Request helpers shared by model output parsers.

use serde_json::{Map, Value};

use crate::ProtocolError;

/// Returns the raw `tools` array from an OpenAI-style request map.
///
/// A missing request or `tools` entry (including JSON `null`) yields an empty
/// list; any other non-array value is rejected.
pub fn parser_tools(request: Option<&Map<String, Value>>) -> Result<Vec<Value>, ProtocolError> {
    match request.and_then(|map| map.get("tools")) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(_) => Err(ProtocolError::invalid_argument("tools must be an array")),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, Value, json};

    use super::parser_tools;
    use crate::ProtocolErrorKind;

    #[test]
    fn parser_tools_accepts_missing_null_and_array_and_rejects_other_values() {
        assert!(parser_tools(None).expect("missing request").is_empty());

        let mut request = Map::new();
        assert!(
            parser_tools(Some(&request))
                .expect("missing tools")
                .is_empty()
        );
        request.insert("tools".to_owned(), Value::Null);
        assert!(parser_tools(Some(&request)).expect("null tools").is_empty());

        let tools = vec![json!({
            "type": "function",
            "function": {"name": "lookup"}
        })];
        request.insert("tools".to_owned(), Value::Array(tools.clone()));
        assert_eq!(parser_tools(Some(&request)).expect("array tools"), tools);

        request.insert("tools".to_owned(), json!({"name": "lookup"}));
        let error = parser_tools(Some(&request)).expect_err("non-array tools must fail");
        assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
        assert_eq!(error.message, "tools must be an array");
    }
}
