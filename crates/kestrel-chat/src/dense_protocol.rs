// SPDX-License-Identifier: Apache-2.0

//! Generic dense model protocol implementation.
//!
//! Loads the model directory's tokenizer, external Jinja or ChatML template,
//! generation defaults and best-effort model config to implement the shared
//! `ModelProtocol` contract for generic dense serving.

use std::path::Path;
use std::sync::Arc;

use kestrel_model_protocol::{
    ChatRenderResult, GenerationDefaultsDto, ModelInfo, ModelProtocol, OutputParser,
    OutputParserOptions, ProtocolError,
};
use serde_json::{Map, Value};

use crate::chat_options::{parse_chat_request_fields, resolve_thinking_budget};
use crate::chat_template::{ChatTemplate, read_json};
use crate::defaults::GenerationDefaults;
use crate::error::ChatError;
use crate::output_decoder::ChatOutputParser;
use crate::tokenizer::TokenizerWrapper;

const MODEL_CONFIG_FILE: &str = "config.json";
const KEY_MODEL_TYPE: &str = "model_type";
const KEY_ARCHITECTURES: &str = "architectures";
const KEY_VOCAB_SIZE: &str = "vocab_size";
const KEY_MAX_POSITION_EMBEDDINGS: &str = "max_position_embeddings";
const KEY_TEXT_CONFIG: &str = "text_config";
const FALLBACK_MODEL_FAMILY: &str = "dense";
const THINK_CLOSE_TOKEN: &str = "</think>";
const CAPABILITY_TOKENIZER: &str = "tokenizer";
const CAPABILITY_CHAT: &str = "chat";
const CAPABILITY_STREAMING: &str = "streaming";
const CAPABILITY_TOOLS: &str = "tools";

/// Built-in generic dense model protocol: tokenizer, generic Jinja/ChatML
/// template rendering, generation defaults and text/reasoning output parsing.
pub struct DenseProtocol {
    tokenizer: Arc<TokenizerWrapper>,
    template: ChatTemplate,
    defaults: GenerationDefaults,
    info: ModelInfo,
}

impl DenseProtocol {
    /// Loads a generic dense protocol from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self, ChatError> {
        let tokenizer = Arc::new(TokenizerWrapper::load(model_dir)?);
        let template = ChatTemplate::load(model_dir)?;
        let defaults = GenerationDefaults::load(model_dir);
        let config = read_json(&model_dir.join(MODEL_CONFIG_FILE)).unwrap_or(Value::Null);
        let model_type = config_string(&config, KEY_MODEL_TYPE);
        let architecture = first_architecture(&config)
            .or_else(|| model_type.clone())
            .unwrap_or_else(|| FALLBACK_MODEL_FAMILY.to_string());
        let model_family = model_type.unwrap_or_else(|| architecture.clone());
        let vocab_size = config_u64(&config, KEY_VOCAB_SIZE).unwrap_or(0);
        let context_length = config_u64(&config, KEY_MAX_POSITION_EMBEDDINGS).unwrap_or(0);
        let stop_token_ids = collect_stop_token_ids(&tokenizer, &template);
        let mut capabilities = vec![
            CAPABILITY_TOKENIZER.to_string(),
            CAPABILITY_CHAT.to_string(),
            CAPABILITY_STREAMING.to_string(),
        ];
        if template.is_jinja() {
            capabilities.push(CAPABILITY_TOOLS.to_string());
        }
        let info = ModelInfo {
            model_family,
            architecture,
            vocab_size,
            context_length,
            defaults: defaults_to_dto(&defaults),
            stop_token_ids,
            stop_strings: Vec::new(),
            capabilities,
        };
        Ok(Self {
            tokenizer,
            template,
            defaults,
            info,
        })
    }

    /// Shared tokenizer wrapper used by the protocol.
    pub fn tokenizer(&self) -> &Arc<TokenizerWrapper> {
        &self.tokenizer
    }

    /// Loaded model generation defaults.
    pub fn generation_defaults(&self) -> &GenerationDefaults {
        &self.defaults
    }
}

impl ModelProtocol for DenseProtocol {
    fn info(&self) -> Result<ModelInfo, ProtocolError> {
        Ok(self.info.clone())
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, ProtocolError> {
        self.tokenizer
            .encode_with_special(text, add_special)
            .map_err(ProtocolError::from)
    }

    fn detokenize(&self, tokens: &[u32], skip_special: bool) -> Result<String, ProtocolError> {
        self.tokenizer
            .decode(tokens, skip_special)
            .map_err(ProtocolError::from)
    }

    fn chat_render(&self, request: &Map<String, Value>) -> Result<ChatRenderResult, ProtocolError> {
        let parsed = parse_chat_request_fields(request)?;
        let rendered =
            self.template
                .render(&parsed.messages, &parsed.tools, parsed.kwargs.as_ref())?;
        let tokens = self.tokenizer.encode(&rendered.prompt).map_err(|error| {
            ProtocolError::invalid_argument(format!("failed to tokenize prompt: {error}"))
        })?;
        let mut stop_token_ids = Vec::new();
        for token in self.template.derived_stop_tokens() {
            if let Some(id) = self.tokenizer.token_id(token)
                && !stop_token_ids.contains(&id)
            {
                stop_token_ids.push(id);
            }
        }
        let budget =
            resolve_thinking_budget(rendered.open_thinking, parsed.positive_thinking_budget);
        let (thinking_budget_max, thinking_close_token_id) = match budget {
            Some(max_tokens) => {
                let max = u32::try_from(max_tokens).map_err(|_| {
                    ProtocolError::invalid_argument(format!(
                        "thinking_token_budget {max_tokens} exceeds u32 range"
                    ))
                })?;
                let close_token = self.tokenizer.token_id(THINK_CLOSE_TOKEN).ok_or_else(|| {
                    ProtocolError::invalid_argument(
                        "tokenizer lacks a closing think token required for thinking_token_budget",
                    )
                })?;
                (Some(max), Some(close_token))
            }
            None => (None, None),
        };
        Ok(ChatRenderResult {
            tokens,
            open_thinking: rendered.open_thinking,
            thinking_budget_max,
            thinking_close_token_id,
            stop_token_ids,
            stop_strings: Vec::new(),
            media: Vec::new(),
        })
    }

    fn create_output_parser(
        &self,
        options: &OutputParserOptions,
    ) -> Result<Box<dyn OutputParser>, ProtocolError> {
        let parser = ChatOutputParser::new(
            Arc::clone(&self.tokenizer),
            options.mode,
            options.open_thinking,
            options.stop_token_ids.clone(),
            options.stop_strings.clone(),
        );
        Ok(Box::new(parser))
    }
}

fn config_string(config: &Value, key: &str) -> Option<String> {
    config
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            config
                .get(KEY_TEXT_CONFIG)
                .and_then(|nested| nested.get(key))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
}

fn config_u64(config: &Value, key: &str) -> Option<u64> {
    config.get(key).and_then(Value::as_u64).or_else(|| {
        config
            .get(KEY_TEXT_CONFIG)
            .and_then(|nested| nested.get(key))
            .and_then(Value::as_u64)
    })
}

fn first_architecture(config: &Value) -> Option<String> {
    let nested = config.get(KEY_TEXT_CONFIG).unwrap_or(&Value::Null);
    for candidate in [config, nested] {
        let Some(items) = candidate.get(KEY_ARCHITECTURES).and_then(Value::as_array) else {
            continue;
        };
        if let Some(name) = items.iter().find_map(Value::as_str) {
            return Some(name.to_string());
        }
    }
    None
}

fn collect_stop_token_ids(tokenizer: &TokenizerWrapper, template: &ChatTemplate) -> Vec<u32> {
    let mut ids = tokenizer.eos_token_ids();
    for token in template.derived_stop_tokens() {
        if let Some(id) = tokenizer.token_id(token)
            && !ids.contains(&id)
        {
            ids.push(id);
        }
    }
    ids
}

fn defaults_to_dto(defaults: &GenerationDefaults) -> GenerationDefaultsDto {
    GenerationDefaultsDto {
        temperature: defaults.temperature,
        top_p: defaults.top_p,
        top_k: defaults.top_k,
        min_p: defaults.min_p,
    }
}

#[cfg(test)]
mod tests;
