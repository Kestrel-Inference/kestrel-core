// SPDX-License-Identifier: Apache-2.0

//! Generic chat request option normalization.
//!
//! Parses raw OpenAI-style request map fields (`messages`, `tools`,
//! `chat_template_kwargs`, thinking-budget aliases, `thinking`,
//! `enable_thinking`, `reasoning_effort`) into template kwargs plus a positive
//! thinking budget. Only generic protocol field names and validation rules
//! live here; no model-family behavior is assumed.

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::chat_template::ChatRequestMessage;
use crate::error::ChatError;

const KEY_ENABLE_THINKING: &str = "enable_thinking";
const KEY_OPEN_THINKING: &str = "open_thinking";
const KEY_REASONING_EFFORT: &str = "reasoning_effort";
const KEY_PRESERVE_THINKING: &str = "preserve_thinking";
const KEY_MESSAGES: &str = "messages";
const KEY_TOOLS: &str = "tools";
const KEY_CHAT_TEMPLATE_KWARGS: &str = "chat_template_kwargs";
const KEY_THINKING_TOKEN_BUDGET: &str = "thinking_token_budget";
const KEY_THINKING_BUDGET: &str = "thinking_budget";
const KEY_MAX_THINKING_TOKENS: &str = "max_thinking_tokens";
const KEY_THINKING: &str = "thinking";
const KEY_TYPE: &str = "type";
const KEY_BUDGET_TOKENS: &str = "budget_tokens";

/// OpenAI-style `thinking` request object.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ThinkingConfig {
    #[serde(rename = "type")]
    pub thinking_type: String,
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

/// Normalized chat-template options plus an optional positive thinking budget.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PreparedChatTemplateOptions {
    pub kwargs: Option<Map<String, Value>>,
    pub positive_budget: Option<usize>,
}

/// Parsed generic chat request fields ready for template rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatProtocolRequest {
    pub messages: Vec<ChatRequestMessage>,
    pub tools: Vec<Value>,
    pub kwargs: Option<Map<String, Value>>,
    pub positive_thinking_budget: Option<usize>,
}

/// Alias matching the parsed-request naming used by callers.
pub type PreparedChatRequest = ChatProtocolRequest;

/// Parses a raw OpenAI-style chat request map into template-ready fields.
///
/// Accepted keys:
/// - `messages`: required array of message objects
/// - `tools`: optional array
/// - `chat_template_kwargs`: optional object
/// - `thinking_token_budget` / `thinking_budget` / `max_thinking_tokens`:
///   optional non-negative integers (aliases of one field)
/// - `thinking`: optional object `{type, budget_tokens}`
/// - `enable_thinking`: optional boolean
/// - `reasoning_effort`: optional string
pub fn parse_chat_request_fields(
    request: &Map<String, Value>,
) -> Result<ChatProtocolRequest, ChatError> {
    let messages = parse_messages(request)?;
    let tools = parse_tools(request.get(KEY_TOOLS))?;
    let chat_template_kwargs = parse_chat_template_kwargs(request.get(KEY_CHAT_TEMPLATE_KWARGS))?;
    let thinking_token_budget = parse_thinking_budget(request)?;
    let thinking = parse_thinking(request.get(KEY_THINKING))?;
    let enable_thinking =
        parse_optional_bool(request.get(KEY_ENABLE_THINKING), KEY_ENABLE_THINKING)?;
    let reasoning_effort =
        parse_optional_string(request.get(KEY_REASONING_EFFORT), KEY_REASONING_EFFORT)?;
    let prepared = prepare_chat_template_options(
        chat_template_kwargs,
        thinking_token_budget,
        thinking.as_ref(),
        enable_thinking,
        reasoning_effort.as_deref(),
    )?;
    Ok(ChatProtocolRequest {
        messages,
        tools,
        kwargs: prepared.kwargs,
        positive_thinking_budget: prepared.positive_budget,
    })
}

fn parse_messages(request: &Map<String, Value>) -> Result<Vec<ChatRequestMessage>, ChatError> {
    let Some(value) = request.get(KEY_MESSAGES) else {
        return Err(ChatError::Config("messages must be an array".to_string()));
    };
    let Some(array) = value.as_array() else {
        return Err(ChatError::Config("messages must be an array".to_string()));
    };
    let mut messages = Vec::with_capacity(array.len());
    for (index, entry) in array.iter().enumerate() {
        let message = serde_json::from_value::<ChatRequestMessage>(entry.clone())
            .map_err(|error| ChatError::Config(format!("invalid messages[{index}]: {error}")))?;
        messages.push(message);
    }
    Ok(messages)
}

fn parse_tools(value: Option<&Value>) -> Result<Vec<Value>, ChatError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(_) => Err(ChatError::Config("tools must be an array".to_string())),
    }
}

fn parse_chat_template_kwargs(
    value: Option<&Value>,
) -> Result<Option<Map<String, Value>>, ChatError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => Ok(Some(map.clone())),
        Some(_) => Err(ChatError::Config(
            "chat_template_kwargs must be an object".to_string(),
        )),
    }
}

fn parse_thinking_budget(request: &Map<String, Value>) -> Result<Option<usize>, ChatError> {
    let mut found: Option<&Value> = None;
    for key in [
        KEY_THINKING_TOKEN_BUDGET,
        KEY_THINKING_BUDGET,
        KEY_MAX_THINKING_TOKENS,
    ] {
        if let Some(value) = request.get(key) {
            if found.is_some() {
                return Err(ChatError::Config(
                    "duplicate field `thinking_token_budget`".to_string(),
                ));
            }
            found = Some(value);
        }
    }
    match found {
        None => Ok(None),
        Some(value) => parse_optional_usize(value, KEY_THINKING_TOKEN_BUDGET),
    }
}

fn parse_thinking(value: Option<&Value>) -> Result<Option<ThinkingConfig>, ChatError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => parse_thinking_config(map).map(Some),
        Some(_) => Err(ChatError::Config("thinking must be an object".to_string())),
    }
}

fn parse_thinking_config(map: &Map<String, Value>) -> Result<ThinkingConfig, ChatError> {
    let thinking_type = match map.get(KEY_TYPE) {
        Some(Value::String(value)) => value.clone(),
        _ => {
            return Err(ChatError::Config(
                "thinking.type must be a string".to_string(),
            ));
        }
    };
    let budget_tokens = match map.get(KEY_BUDGET_TOKENS) {
        None => None,
        Some(Value::Null) => None,
        Some(value) => parse_optional_usize(value, "thinking.budget_tokens")?,
    };
    Ok(ThinkingConfig {
        thinking_type,
        budget_tokens,
    })
}

fn parse_optional_bool(value: Option<&Value>, name: &str) -> Result<Option<bool>, ChatError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(ChatError::Config(format!(
            "{name} must be a boolean or null"
        ))),
    }
}

fn parse_optional_string(value: Option<&Value>, name: &str) -> Result<Option<String>, ChatError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(ChatError::Config(format!(
            "{name} must be a string or null"
        ))),
    }
}

fn parse_optional_usize(value: &Value, name: &str) -> Result<Option<usize>, ChatError> {
    match value {
        Value::Null => Ok(None),
        _ => {
            let Some(raw) = value.as_u64() else {
                return Err(ChatError::Config(format!(
                    "{name} must be a non-negative integer"
                )));
            };
            let parsed = usize::try_from(raw)
                .map_err(|_| ChatError::Config(format!("{name} must be a non-negative integer")))?;
            Ok(Some(parsed))
        }
    }
}

/// Merges top-level thinking controls into `chat_template_kwargs` and derives
/// the positive thinking budget.
///
/// Rules:
/// - top-level `enable_thinking` merges with an existing boolean kwarg when
///   equal, errors when conflicting, and fills null/absent kwargs otherwise
/// - top-level `reasoning_effort` merges similarly with a string kwarg
/// - `thinking.type=disabled` or a zero budget disables thinking unless an
///   explicit `enable_thinking=true` kwarg is already present; disabling forces
///   `enable_thinking=false` into kwargs when that key is absent or null
/// - a positive budget comes from `thinking_token_budget` first, then
///   `thinking.budget_tokens`
pub fn prepare_chat_template_options(
    chat_template_kwargs: Option<Map<String, Value>>,
    thinking_token_budget: Option<usize>,
    thinking: Option<&ThinkingConfig>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<PreparedChatTemplateOptions, ChatError> {
    let mut kwargs = chat_template_kwargs;
    if let Some(flag) = enable_thinking {
        merge_enable_thinking(&mut kwargs, flag)?;
    }
    if let Some(effort) = reasoning_effort {
        merge_reasoning_effort(&mut kwargs, effort)?;
    }
    let explicit_enable_thinking = kwargs
        .as_ref()
        .and_then(|map| map.get(KEY_ENABLE_THINKING))
        .and_then(Value::as_bool);
    let raw_budget =
        thinking_token_budget.or_else(|| thinking.and_then(|config| config.budget_tokens));
    let disabled_type =
        thinking.is_some_and(|config| config.thinking_type.eq_ignore_ascii_case("disabled"));
    let disabled =
        disabled_type || (raw_budget == Some(0) && explicit_enable_thinking != Some(true));
    let positive_budget = if disabled {
        let force_disable = matches!(
            kwargs.as_ref().and_then(|map| map.get(KEY_ENABLE_THINKING)),
            None | Some(Value::Null)
        );
        if force_disable {
            kwargs
                .get_or_insert_with(Map::new)
                .insert(KEY_ENABLE_THINKING.to_string(), Value::Bool(false));
        }
        None
    } else {
        raw_budget.filter(|&budget| budget > 0)
    };
    Ok(PreparedChatTemplateOptions {
        kwargs,
        positive_budget,
    })
}

fn merge_enable_thinking(
    kwargs: &mut Option<Map<String, Value>>,
    enable_thinking: bool,
) -> Result<(), ChatError> {
    let desired = Value::Bool(enable_thinking);
    let existing = kwargs
        .as_ref()
        .and_then(|map| map.get(KEY_ENABLE_THINKING))
        .cloned();
    match existing {
        Some(value) if value == desired => {}
        Some(Value::Bool(_)) => {
            return Err(conflicting_thinking_error(KEY_ENABLE_THINKING));
        }
        Some(Value::Null) | None => {
            kwargs
                .get_or_insert_with(Map::new)
                .insert(KEY_ENABLE_THINKING.to_string(), desired);
        }
        Some(_) => {}
    }
    Ok(())
}

fn merge_reasoning_effort(
    kwargs: &mut Option<Map<String, Value>>,
    reasoning_effort: &str,
) -> Result<(), ChatError> {
    let existing = kwargs
        .as_ref()
        .and_then(|map| map.get(KEY_REASONING_EFFORT))
        .cloned();
    match existing {
        Some(Value::String(effort)) if effort == reasoning_effort => {}
        Some(Value::String(_)) => {
            return Err(conflicting_thinking_error(KEY_REASONING_EFFORT));
        }
        Some(Value::Null) | None => {
            kwargs.get_or_insert_with(Map::new).insert(
                KEY_REASONING_EFFORT.to_string(),
                Value::String(reasoning_effort.to_string()),
            );
        }
        Some(_) => {}
    }
    Ok(())
}

fn conflicting_thinking_error(key: &str) -> ChatError {
    ChatError::Config(format!(
        "conflicting thinking settings: {key} conflicts with chat_template_kwargs.{key}"
    ))
}

/// Validates shared thinking kwargs names, types and conflicts.
///
/// `enable_thinking` / `preserve_thinking` must be boolean or null,
/// `reasoning_effort` must be a non-empty string or null (model templates
/// validate their supported effort names), and `open_thinking` must be a
/// boolean when present.
pub fn validate_thinking_kwargs(kwargs: &Map<String, Value>) -> Result<(), ChatError> {
    let enable_thinking = match kwargs.get(KEY_ENABLE_THINKING) {
        None | Some(Value::Null) => None,
        Some(Value::Bool(flag)) => Some(*flag),
        Some(_) => {
            return Err(ChatError::Config(
                "chat_template_kwargs.enable_thinking must be a boolean or null".to_string(),
            ));
        }
    };
    let reasoning_effort = match kwargs.get(KEY_REASONING_EFFORT) {
        None | Some(Value::Null) => None,
        Some(Value::String(effort)) if !effort.is_empty() => Some(effort.as_str()),
        Some(_) => {
            return Err(ChatError::Config(
                "chat_template_kwargs.reasoning_effort must be a non-empty string or null"
                    .to_string(),
            ));
        }
    };
    match kwargs.get(KEY_PRESERVE_THINKING) {
        None | Some(Value::Null) | Some(Value::Bool(_)) => {}
        Some(_) => {
            return Err(ChatError::Config(
                "chat_template_kwargs.preserve_thinking must be a boolean or null".to_string(),
            ));
        }
    }
    if let Some(open) = kwargs.get(KEY_OPEN_THINKING)
        && open.as_bool().is_none()
    {
        return Err(ChatError::Config(
            "chat_template_kwargs.open_thinking must be a boolean".to_string(),
        ));
    }
    if enable_thinking == Some(true) && reasoning_effort == Some("off") {
        return Err(ChatError::Config(
            "conflicting thinking settings: enable_thinking=true with reasoning_effort=off"
                .to_string(),
        ));
    }
    if enable_thinking == Some(false)
        && let Some(effort) = reasoning_effort
        && effort != "off"
    {
        return Err(ChatError::Config(format!(
            "conflicting thinking settings: enable_thinking=false with reasoning_effort={effort}"
        )));
    }
    Ok(())
}

/// Returns the thinking budget maximum only when the rendered prompt opened a
/// thinking block and the requested budget is positive.
pub fn resolve_thinking_budget(
    open_thinking: bool,
    positive_budget: Option<usize>,
) -> Option<usize> {
    let max_tokens = positive_budget.filter(|&budget| budget > 0)?;
    open_thinking.then_some(max_tokens)
}

#[cfg(test)]
mod tests;
