// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};

use crate::error::ChatError;

pub const ROLE_SYSTEM: &str = "system";
pub const ROLE_USER: &str = "user";
pub const ROLE_ASSISTANT: &str = "assistant";

const CHATML_START: &str = "<|im_start|>";
const CHATML_END: &str = "<|im_end|>";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

impl ChatMessage {
    pub fn assistant_content(content: String) -> Self {
        Self {
            role: ROLE_ASSISTANT.to_string(),
            content,
            reasoning_content: None,
            tool_calls: None,
        }
    }
}

pub fn render_chat_prompt(messages: &[ChatMessage]) -> Result<String, ChatError> {
    if messages.is_empty() {
        return Err(ChatError::Config("messages must not be empty".to_string()));
    }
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

    let system_messages: Vec<&str> = messages
        .iter()
        .filter(|message| message.role == ROLE_SYSTEM)
        .map(|message| message.content.as_str())
        .collect();
    let mut prompt = String::new();
    if !system_messages.is_empty() {
        push_message_block(&mut prompt, ROLE_SYSTEM, &system_messages.join("\n"));
    }
    for message in messages
        .iter()
        .filter(|message| message.role != ROLE_SYSTEM)
    {
        push_message_block(&mut prompt, &message.role, &message.content);
    }
    prompt.push_str(CHATML_START);
    prompt.push_str(ROLE_ASSISTANT);
    prompt.push('\n');
    Ok(prompt)
}

fn push_message_block(prompt: &mut String, role: &str, content: &str) {
    prompt.push_str(CHATML_START);
    prompt.push_str(role);
    prompt.push('\n');
    prompt.push_str(content);
    prompt.push_str(CHATML_END);
    prompt.push('\n');
}

#[cfg(test)]
mod tests {
    use super::{ChatMessage, render_chat_prompt};
    use crate::error::ChatError;

    fn message(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    #[test]
    fn render_chat_prompt_matches_chatml_for_system_user_assistant() {
        let messages = vec![
            message("system", "You are helpful."),
            message("user", "Hi"),
            message("assistant", "Hello!"),
            message("user", "Bye"),
        ];
        let prompt = render_chat_prompt(&messages).expect("render prompt");
        assert_eq!(
            prompt,
            concat!(
                "<|im_start|>system\nYou are helpful.<|im_end|>\n",
                "<|im_start|>user\nHi<|im_end|>\n",
                "<|im_start|>assistant\nHello!<|im_end|>\n",
                "<|im_start|>user\nBye<|im_end|>\n",
                "<|im_start|>assistant\n"
            )
        );
    }

    #[test]
    fn render_chat_prompt_without_system_starts_with_user_block() {
        let messages = vec![message("user", "hello")];
        let prompt = render_chat_prompt(&messages).expect("render prompt");
        assert_eq!(
            prompt,
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn render_chat_prompt_concatenates_system_messages_with_newline() {
        let messages = vec![
            message("system", "first"),
            message("system", "second"),
            message("user", "question"),
        ];
        let prompt = render_chat_prompt(&messages).expect("render prompt");
        assert_eq!(
            prompt,
            concat!(
                "<|im_start|>system\nfirst\nsecond<|im_end|>\n",
                "<|im_start|>user\nquestion<|im_end|>\n",
                "<|im_start|>assistant\n"
            )
        );
    }

    #[test]
    fn render_chat_prompt_rejects_empty_messages() {
        let error = render_chat_prompt(&[]).expect_err("empty messages must fail");
        assert!(matches!(error, ChatError::Config(_)));
    }

    #[test]
    fn render_chat_prompt_rejects_unsupported_roles() {
        let messages = vec![message("tool", "output")];
        let error = render_chat_prompt(&messages).expect_err("unknown role must fail");
        match error {
            ChatError::Config(message) => assert!(message.contains("unsupported message role")),
            other => panic!("unexpected error: {other}"),
        }
    }
}
