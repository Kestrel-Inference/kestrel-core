// SPDX-License-Identifier: Apache-2.0

//! Generic chat-template loading and rendering.
//!
//! Templates come from `tokenizer_config.json` (`chat_template`, string or
//! named array) or a `chat_template.jinja` sidecar file and are rendered with
//! `minijinja`. Generic templates render via `render_chatml` or the Jinja
//! environment and return prompt text plus `open_thinking`; no model family
//! detection or embedded model-specific templates live here.

use std::path::Path;
use std::sync::Arc;

use minijinja::{Environment, Value as JinjaValue};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::chat::{ChatMessage, render_chat_prompt};
use crate::chat_options::validate_thinking_kwargs;
use crate::encode::EncodeSegment;
use crate::error::ChatError;

const TOKENIZER_CONFIG_FILE: &str = "tokenizer_config.json";
const TEMPLATE_SIDECAR_FILE: &str = "chat_template.jinja";
const TEMPLATE_NAME: &str = "chat";
const ROLE_SYSTEM: &str = "system";
const ROLE_DEVELOPER: &str = "developer";
const ROLE_USER: &str = "user";
const ROLE_ASSISTANT: &str = "assistant";
const ROLE_TOOL: &str = "tool";
const KEY_CHAT_TEMPLATE: &str = "chat_template";
const KEY_TEMPLATE: &str = "template";
const KEY_CONTENT: &str = "content";
const KEY_ROLE: &str = "role";
const KEY_MESSAGES: &str = "messages";
const KEY_TOOLS: &str = "tools";
const KEY_ADD_GENERATION_PROMPT: &str = "add_generation_prompt";
const KEY_ENABLE_THINKING: &str = "enable_thinking";
const KEY_OPEN_THINKING: &str = "open_thinking";
const KEY_REASONING_CONTENT: &str = "reasoning_content";
const KEY_TOOL_CALLS: &str = "tool_calls";
const KEY_NAME: &str = "name";
const KEY_TOOL_CALL_ID: &str = "tool_call_id";
const IM_END_TOKEN: &str = "<|im_end|>";
const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";
/// The assistant generation prompt marker plus trailing newline.
const ASSISTANT_PROMPT_MARKER: &str = "<|im_start|>assistant
";

/// One OpenAI-style chat message in request form. Fields allow `content` to be a
/// JSON value so malformed/non-text content can be rejected explicitly.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ChatRequestMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
}

/// Rendered prompt plus generation hints. Generic Jinja/ChatML rendering leaves
/// `segments` unset; segment-aware encoders may populate it.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderedChatPrompt {
    pub prompt: String,
    pub open_thinking: bool,
    pub segments: Option<Vec<EncodeSegment>>,
}

enum TemplateKind {
    Jinja(Box<Environment<'static>>),
    ChatMl,
}

struct TemplateInner {
    kind: TemplateKind,
    wants_im_end_stop: bool,
}

/// Loaded external Jinja template or the generic ChatML fallback.
#[derive(Clone)]
pub struct ChatTemplate {
    inner: Arc<TemplateInner>,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ChatTemplate")
            .field("jinja", &self.is_jinja())
            .finish_non_exhaustive()
    }
}

impl ChatTemplate {
    /// Loads `chat_template` from `tokenizer_config.json` or the
    /// `chat_template.jinja` sidecar; otherwise builds the ChatML fallback.
    pub fn load(model_dir: &Path) -> Result<Self, ChatError> {
        if let Some(source) = load_external_template(model_dir)? {
            return Self::from_jinja_source(source);
        }
        Ok(Self::from_chatml())
    }

    /// Builds a Jinja template from source, stripping generation blocks and
    /// installing generic str-compatible helpers.
    pub fn from_jinja_source(source: String) -> Result<Self, ChatError> {
        let source = strip_generation_tags(&source);
        let mut env = Environment::new();
        pycompat::install(&mut env);
        let wants_im_end_stop = source.contains(IM_END_TOKEN);
        env.add_template_owned(TEMPLATE_NAME.to_string(), source)
            .map_err(|error| ChatError::Config(format!("invalid model chat template: {error}")))?;
        Ok(Self {
            inner: Arc::new(TemplateInner {
                kind: TemplateKind::Jinja(Box::new(env)),
                wants_im_end_stop,
            }),
        })
    }

    /// Builds the generic ChatML fallback formatter.
    pub fn from_chatml() -> Self {
        Self {
            inner: Arc::new(TemplateInner {
                kind: TemplateKind::ChatMl,
                wants_im_end_stop: false,
            }),
        }
    }

    pub fn is_jinja(&self) -> bool {
        matches!(self.inner.kind, TemplateKind::Jinja(_))
    }

    /// Additional literal stop tokens implied by the template.
    pub fn derived_stop_tokens(&self) -> Vec<&'static str> {
        if self.inner.wants_im_end_stop {
            vec![IM_END_TOKEN]
        } else {
            Vec::new()
        }
    }

    pub fn render(
        &self,
        messages: &[ChatRequestMessage],
        tools: &[Value],
        chat_template_kwargs: Option<&Map<String, Value>>,
    ) -> Result<RenderedChatPrompt, ChatError> {
        if messages.is_empty() {
            return Err(ChatError::Config("messages must not be empty".to_string()));
        }
        match &self.inner.kind {
            TemplateKind::ChatMl => render_chatml(messages, tools),
            TemplateKind::Jinja(env) => render_jinja(env, messages, tools, chat_template_kwargs),
        }
    }
}

/// Renders the generic ChatML prompt, rejecting tools and non-chat roles.
pub fn render_chatml(
    messages: &[ChatRequestMessage],
    tools: &[Value],
) -> Result<RenderedChatPrompt, ChatError> {
    for message in messages {
        if !matches!(
            message.role.as_str(),
            ROLE_SYSTEM | ROLE_USER | ROLE_ASSISTANT
        ) {
            return Err(ChatError::Config(format!(
                "unsupported message role: {}",
                message.role
            )));
        }
    }
    if !tools.is_empty() {
        return Err(ChatError::Config(
            "tools are not supported by the active chat template".to_string(),
        ));
    }
    let converted: Vec<ChatMessage> = messages
        .iter()
        .map(|message| {
            Ok(ChatMessage {
                role: message.role.clone(),
                content: content_as_string(message)?,
                reasoning_content: message.reasoning_content.clone(),
                tool_calls: None,
            })
        })
        .collect::<Result<_, ChatError>>()?;
    let prompt = render_chat_prompt(&converted)?;
    Ok(RenderedChatPrompt {
        prompt,
        open_thinking: false,
        segments: None,
    })
}

/// Flattens message content: string/null pass through, text content parts are
/// concatenated, and anything else is rejected explicitly.
pub fn content_as_string(message: &ChatRequestMessage) -> Result<String, ChatError> {
    match &message.content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut content = String::new();
            for part in parts {
                let Some(object) = part.as_object() else {
                    return Err(ChatError::Config(format!(
                        "message content parts for role '{}' must be objects",
                        message.role
                    )));
                };
                let part_type = object
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                if part_type != "text" {
                    return Err(ChatError::Config(format!(
                        "unsupported message content part type '{part_type}' for role '{}'",
                        message.role
                    )));
                }
                let Some(text) = object.get("text").and_then(Value::as_str) else {
                    return Err(ChatError::Config(format!(
                        "message content text part for role '{}' must have a string 'text' field",
                        message.role
                    )));
                };
                content.push_str(text);
            }
            Ok(content)
        }
        Some(_) => Err(ChatError::Config(format!(
            "message content for role '{}' must be a string, null, or an array of content parts",
            message.role
        ))),
    }
}

/// Renders a Jinja template with generic messages/tools/kwargs context.
pub fn render_jinja(
    env: &Environment<'static>,
    messages: &[ChatRequestMessage],
    tools: &[Value],
    chat_template_kwargs: Option<&Map<String, Value>>,
) -> Result<RenderedChatPrompt, ChatError> {
    let mut context = Map::new();
    apply_template_kwargs(&mut context, chat_template_kwargs)?;
    for tool in tools {
        if !tool.is_object() {
            return Err(ChatError::Config(
                "tools entries must be objects".to_string(),
            ));
        }
    }
    let mut message_values = Vec::with_capacity(messages.len());
    for message in messages {
        message_values.push(message_to_value(message)?);
    }
    context.insert(KEY_MESSAGES.to_string(), Value::Array(message_values));
    context.insert(KEY_TOOLS.to_string(), Value::Array(tools.to_vec()));
    context.insert(KEY_ADD_GENERATION_PROMPT.to_string(), Value::Bool(true));
    let template = env.get_template(TEMPLATE_NAME).map_err(|error| {
        ChatError::Config(format!("model chat template is unavailable: {error}"))
    })?;
    let prompt = template
        .render(JinjaValue::from_serialize(Value::Object(context)))
        .map_err(|error| ChatError::Config(format!("failed to render chat template: {error}")))?;
    let open_thinking = detect_open_thinking(&prompt);
    Ok(RenderedChatPrompt {
        prompt,
        open_thinking,
        segments: None,
    })
}

/// Validates shared thinking kwargs and copies template kwargs into the Jinja
/// context, deriving `open_thinking` from `open_thinking` or `enable_thinking`.
pub fn apply_template_kwargs(
    context: &mut Map<String, Value>,
    kwargs: Option<&Map<String, Value>>,
) -> Result<(), ChatError> {
    let Some(kwargs) = kwargs else {
        return Ok(());
    };
    validate_thinking_kwargs(kwargs)?;
    for (key, value) in kwargs {
        context.insert(key.clone(), value.clone());
    }
    if let Some(open) = kwargs.get(KEY_OPEN_THINKING).and_then(Value::as_bool) {
        context.insert(KEY_OPEN_THINKING.to_string(), Value::Bool(open));
    } else if let Some(enable) = kwargs.get(KEY_ENABLE_THINKING).and_then(Value::as_bool) {
        context.insert(KEY_OPEN_THINKING.to_string(), Value::Bool(enable));
    }
    Ok(())
}

/// Returns true when the final assistant generation prompt opens a thinking
/// block that has not been closed yet.
pub fn detect_open_thinking(prompt: &str) -> bool {
    let Some(marker) = prompt.rfind(ASSISTANT_PROMPT_MARKER) else {
        return false;
    };
    let tail = &prompt[marker + ASSISTANT_PROMPT_MARKER.len()..];
    let Some(open) = tail.rfind(THINK_OPEN_TAG) else {
        return false;
    };
    !tail[open + THINK_OPEN_TAG.len()..].contains(THINK_CLOSE_TAG)
}

/// Removes `{% generation %}` / `{% endgeneration %}` blocks while preserving
/// surrounding whitespace-control markers.
pub fn strip_generation_tags(source: &str) -> String {
    let mut output = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        output.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find("%}") else {
            output.push_str(&rest[start..]);
            return output;
        };
        let inner = &after[..end];
        let trimmed = inner.trim_matches(|c: char| c == '-' || c.is_whitespace());
        let mut next = &after[end + 2..];
        if trimmed == "generation" || trimmed == "endgeneration" {
            if inner.trim_start().starts_with('-') {
                let trimmed_len = output.trim_end_matches(char::is_whitespace).len();
                output.truncate(trimmed_len);
            }
            if inner.trim_end().ends_with('-') {
                next = next.trim_start_matches(char::is_whitespace);
            }
        } else {
            output.push_str(&rest[start..start + 2 + end + 2]);
        }
        rest = next;
    }
    output.push_str(rest);
    output
}

/// Converts a request message into the generic Jinja context value form.
pub fn message_to_value(message: &ChatRequestMessage) -> Result<Value, ChatError> {
    if !matches!(
        message.role.as_str(),
        ROLE_SYSTEM | ROLE_DEVELOPER | ROLE_USER | ROLE_ASSISTANT | ROLE_TOOL
    ) {
        return Err(ChatError::Config(format!(
            "unsupported message role: {}",
            message.role
        )));
    }
    let mut object = Map::new();
    object.insert(KEY_ROLE.to_string(), Value::String(message.role.clone()));
    object.insert(
        KEY_CONTENT.to_string(),
        Value::String(content_as_string(message)?),
    );
    if let Some(reasoning) = &message.reasoning_content {
        object.insert(
            KEY_REASONING_CONTENT.to_string(),
            Value::String(reasoning.clone()),
        );
    }
    if let Some(tool_calls) = &message.tool_calls {
        object.insert(
            KEY_TOOL_CALLS.to_string(),
            Value::Array(normalize_tool_calls(tool_calls)?),
        );
    }
    if let Some(name) = &message.name {
        object.insert(KEY_NAME.to_string(), Value::String(name.clone()));
    }
    if let Some(tool_call_id) = &message.tool_call_id {
        object.insert(
            KEY_TOOL_CALL_ID.to_string(),
            Value::String(tool_call_id.clone()),
        );
    }
    Ok(Value::Object(object))
}

/// Normalizes OpenAI string tool-call arguments into JSON objects.
pub fn normalize_tool_calls(tool_calls: &[Value]) -> Result<Vec<Value>, ChatError> {
    let mut normalized = Vec::with_capacity(tool_calls.len());
    for tool_call in tool_calls {
        let Some(object) = tool_call.as_object() else {
            return Err(ChatError::Config(
                "message tool_calls entries must be objects".to_string(),
            ));
        };
        let mut object = object.clone();
        if let Some(arguments) = object
            .get_mut("function")
            .and_then(Value::as_object_mut)
            .and_then(|function| function.get_mut("arguments"))
            && let Value::String(raw) = arguments
        {
            let parsed: Value = serde_json::from_str(raw).map_err(|error| {
                ChatError::Config(format!(
                    "message tool_calls function.arguments must be a valid JSON object string: {error}"
                ))
            })?;
            if !parsed.is_object() {
                return Err(ChatError::Config(
                    "message tool_calls function.arguments must be a JSON object".to_string(),
                ));
            }
            *arguments = parsed;
        }
        normalized.push(Value::Object(object));
    }
    Ok(normalized)
}

/// Loads `chat_template` from `tokenizer_config.json` or the
/// `chat_template.jinja` sidecar; returns `None` when neither exists.
pub fn load_external_template(model_dir: &Path) -> Result<Option<String>, ChatError> {
    if let Some(config) = read_json(&model_dir.join(TOKENIZER_CONFIG_FILE))
        && let Some(value) = config.get(KEY_CHAT_TEMPLATE)
        && !value.is_null()
    {
        return extract_template(value).map(Some);
    }
    let sidecar = model_dir.join(TEMPLATE_SIDECAR_FILE);
    match std::fs::read_to_string(&sidecar) {
        Ok(source) if !source.trim().is_empty() => Ok(Some(source)),
        Ok(_) => Err(ChatError::Config(format!(
            "chat template file {} is empty",
            sidecar.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(ChatError::Config(format!(
            "failed to read chat template {}: {error}",
            sidecar.display()
        ))),
    }
}

/// Extracts a template string from `chat_template` config value; named arrays
/// prefer the `default` entry.
pub fn extract_template(value: &Value) -> Result<String, ChatError> {
    match value {
        Value::String(template) if !template.trim().is_empty() => Ok(template.clone()),
        Value::String(_) => Err(ChatError::Config(
            "tokenizer_config.json chat_template must not be empty".to_string(),
        )),
        Value::Array(entries) => {
            let mut chosen = None;
            for entry in entries {
                let Some(object) = entry.as_object() else {
                    return Err(ChatError::Config(
                        "chat_template array entries must be objects".to_string(),
                    ));
                };
                let name = object.get("name").and_then(Value::as_str).unwrap_or("");
                let Some(template) = object.get(KEY_TEMPLATE).and_then(Value::as_str) else {
                    continue;
                };
                if name == "default" {
                    chosen = Some(template.to_string());
                    break;
                }
                if chosen.is_none() {
                    chosen = Some(template.to_string());
                }
            }
            chosen.ok_or_else(|| {
                ChatError::Config(
                    "tokenizer_config.json chat_template array contains no template".to_string(),
                )
            })
        }
        _ => Err(ChatError::Config(
            "tokenizer_config.json chat_template must be a string or an array of named templates"
                .to_string(),
        )),
    }
}

/// Best-effort JSON file reader used for model configuration assets.
pub fn read_json(path: &Path) -> Option<Value> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

mod pycompat;

#[cfg(test)]
mod tests;
