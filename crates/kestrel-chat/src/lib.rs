// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Generic, model-neutral tokenizer, chat template and dense protocol support.

pub mod chat;
pub mod chat_options;
pub mod chat_template;
pub mod defaults;
pub mod dense_protocol;
pub mod encode;
pub mod error;
pub mod output_decoder;
pub mod py_json;
pub mod reasoning;
pub mod tiktoken;
pub mod tokenizer;

pub use chat_template::{ChatRequestMessage, ChatTemplate, RenderedChatPrompt};
pub use dense_protocol::DenseProtocol;
pub use error::ChatError;
pub use output_decoder::{ChatOutputParser, OutputDecoder};
