// SPDX-License-Identifier: Apache-2.0

//! Error type for model-neutral chat/tokenizer helpers.

/// Errors raised while loading model assets or rendering prompts.
///
/// Display text matches the legacy serve error rendering so callers that
/// surface `{error}` verbatim keep identical API messages.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ChatError {
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("invalid configuration: {0}")]
    Config(String),
}

impl ChatError {
    pub fn tokenizer(message: impl Into<String>) -> Self {
        Self::Tokenizer(message.into())
    }

    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(message.into())
    }

    /// Converts a chat asset/config error into the shared protocol error type.
    pub fn into_protocol_error(self) -> kestrel_model_protocol::ProtocolError {
        self.into()
    }
}

impl From<ChatError> for kestrel_model_protocol::ProtocolError {
    fn from(error: ChatError) -> Self {
        match error {
            ChatError::Config(message) => Self::invalid_argument(message),
            ChatError::Tokenizer(message) => Self::internal(format!("tokenizer error: {message}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use kestrel_model_protocol::{ProtocolError, ProtocolErrorKind};

    use super::ChatError;

    #[test]
    fn display_matches_legacy_serve_messages() {
        assert_eq!(
            ChatError::Tokenizer("missing tokenizer".to_string()).to_string(),
            "tokenizer error: missing tokenizer"
        );
        assert_eq!(
            ChatError::Config("messages must not be empty".to_string()).to_string(),
            "invalid configuration: messages must not be empty"
        );
    }

    #[test]
    fn constructors_build_expected_variants() {
        assert_eq!(
            ChatError::tokenizer("boom"),
            ChatError::Tokenizer("boom".to_string())
        );
        assert_eq!(
            ChatError::config("bad"),
            ChatError::Config("bad".to_string())
        );
    }

    #[test]
    fn chat_error_converts_to_protocol_error() {
        let config: ProtocolError = ChatError::Config("bad request".to_string()).into();
        assert_eq!(config.kind, ProtocolErrorKind::InvalidArgument);
        assert_eq!(config.message, "bad request");

        let tokenizer: ProtocolError = ChatError::Tokenizer("decode failed".to_string()).into();
        assert_eq!(tokenizer.kind, ProtocolErrorKind::Internal);
        assert!(tokenizer.message.contains("decode failed"));

        let helper = ChatError::Config("via helper".to_string()).into_protocol_error();
        assert_eq!(helper.kind, ProtocolErrorKind::InvalidArgument);
        assert_eq!(helper.message, "via helper");
    }
}
