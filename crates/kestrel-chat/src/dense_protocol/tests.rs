// SPDX-License-Identifier: Apache-2.0

use kestrel_model_protocol::{
    ChatRenderResult, GenerationDefaultsDto, ModelProtocol, OutputEvent, OutputParserOptions,
    ParserMode, ProtocolError, ProtocolErrorKind,
};
use serde_json::{Map, Value, json};

use super::DenseProtocol;
use crate::error::ChatError;
use crate::tokenizer::test_fixture::{
    ANSWER_ID, DOUBLE_NEWLINE_ID, EOS_TOKEN_ID, HELLO_ID, PLAN_ID, THINK_CLOSE_ID, TestModelDir,
    WORLD_ID,
};

const OPEN_THINKING_TEMPLATE: &str = r"<|im_start|>{{ messages[0]['role'] }}
{{ messages[0]['content'] }}<|im_end|>
<|im_start|>assistant
{% if open_thinking %}<think>{% else %}<|im_end|>{% endif %}";

fn dense_dir() -> TestModelDir {
    let dir = TestModelDir::with_thinking_tokenizer();
    dir.write_json(
        "config.json",
        &json!({
            "model_type": "mini_dense",
            "architectures": ["MiniDenseForCausalLM"],
            "vocab_size": 128,
            "max_position_embeddings": 4096,
            "eos_token_id": EOS_TOKEN_ID
        }),
    );
    dir.write_json(
        "generation_config.json",
        &json!({
            "temperature": 0.5,
            "top_p": 0.9,
            "top_k": 10,
            "min_p": 0.25
        }),
    );
    dir
}

fn jinja_dir() -> TestModelDir {
    let dir = dense_dir();
    dir.write_json(
        "tokenizer_config.json",
        &json!({"chat_template": OPEN_THINKING_TEMPLATE}),
    );
    dir
}

fn render(protocol: &DenseProtocol, payload: Value) -> Result<ChatRenderResult, ProtocolError> {
    protocol.chat_render(payload.as_object().expect("object"))
}

#[test]
fn info_reports_config_defaults_and_stop_tokens_for_chatml() {
    let dir = dense_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let info = protocol.info().expect("info");
    assert_eq!(info.model_family, "mini_dense");
    assert_eq!(info.architecture, "MiniDenseForCausalLM");
    assert_eq!(info.vocab_size, 128);
    assert_eq!(info.context_length, 4096);
    assert_eq!(
        info.defaults,
        GenerationDefaultsDto {
            temperature: Some(0.5),
            top_p: Some(0.9),
            top_k: Some(10),
            min_p: Some(0.25),
        }
    );
    assert_eq!(info.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert!(info.stop_strings.is_empty());
    assert!(info.capabilities.contains(&"tokenizer".to_string()));
    assert!(info.capabilities.contains(&"chat".to_string()));
    assert!(info.capabilities.contains(&"streaming".to_string()));
    assert!(!info.capabilities.contains(&"tools".to_string()));
    assert_eq!(protocol.generation_defaults().temperature, Some(0.5));
    assert_eq!(protocol.generation_defaults().min_p, Some(0.25));
    assert_eq!(protocol.info().expect("info again"), info);
}

#[test]
fn info_reads_nested_text_config_and_handles_missing_config() {
    let dir = TestModelDir::with_tokenizer();
    dir.write_json(
        "config.json",
        &json!({
            "text_config": {
                "model_type": "nested_dense",
                "architectures": ["NestedForCausalLM"],
                "vocab_size": 64,
                "max_position_embeddings": 1024
            }
        }),
    );
    let protocol = DenseProtocol::load(dir.path()).expect("load nested");
    let info = protocol.info().expect("nested info");
    assert_eq!(info.model_family, "nested_dense");
    assert_eq!(info.architecture, "NestedForCausalLM");
    assert_eq!(info.vocab_size, 64);
    assert_eq!(info.context_length, 1024);
    assert!(info.stop_token_ids.is_empty());

    let dir = TestModelDir::with_tokenizer();
    let protocol = DenseProtocol::load(dir.path()).expect("load minimal");
    let info = protocol.info().expect("minimal info");
    assert_eq!(info.model_family, "dense");
    assert_eq!(info.architecture, "dense");
    assert_eq!(info.vocab_size, 0);
    assert_eq!(info.context_length, 0);
    assert_eq!(info.defaults, GenerationDefaultsDto::default());
    assert!(info.stop_token_ids.is_empty());
    assert!(info.capabilities.contains(&"chat".to_string()));
}

#[test]
fn jinja_template_info_advertises_tools_and_derived_stops() {
    let dir = jinja_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load jinja protocol");
    let info = protocol.info().expect("info");
    assert_eq!(info.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert!(info.capabilities.contains(&"tools".to_string()));
}

#[test]
fn tokenize_and_detokenize_delegate_to_tokenizer() {
    let dir = TestModelDir::with_tokenizer();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    assert_eq!(
        protocol.tokenize("hello world", false).expect("tokenize"),
        vec![HELLO_ID, WORLD_ID]
    );
    assert_eq!(
        protocol
            .tokenize("hello world", true)
            .expect("tokenize special"),
        vec![HELLO_ID, WORLD_ID]
    );
    assert_eq!(
        protocol
            .detokenize(&[HELLO_ID, WORLD_ID], true)
            .expect("detokenize"),
        "hello world"
    );
    assert_eq!(
        protocol
            .detokenize(&[EOS_TOKEN_ID, HELLO_ID], true)
            .expect("detokenize skip special"),
        "hello"
    );
    let kept = protocol
        .detokenize(&[EOS_TOKEN_ID, HELLO_ID], false)
        .expect("detokenize keep special");
    assert!(kept.contains("<|im_end|>"));
    assert!(kept.contains("hello"));
}

#[test]
fn chatml_chat_render_returns_expected_prompt_tokens_and_no_thinking() {
    let dir = dense_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let payload = json!({
        "messages": [{"role": "user", "content": "hello"}]
    });
    let rendered = render(&protocol, payload).expect("render chatml");
    let expected_prompt = r"<|im_start|>user
hello<|im_end|>
<|im_start|>assistant
";
    let expected_tokens = protocol
        .tokenizer()
        .encode(expected_prompt)
        .expect("encode expected prompt");
    assert_eq!(rendered.tokens, expected_tokens);
    assert!(!rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, None);
    assert_eq!(rendered.thinking_close_token_id, None);
    assert!(rendered.stop_token_ids.is_empty());
    assert!(rendered.stop_strings.is_empty());
}

#[test]
fn jinja_chat_render_resolves_thinking_budget_and_close_token() {
    let dir = jinja_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "chat_template_kwargs": {"enable_thinking": true},
        "thinking_token_budget": 32
    });
    let rendered = render(&protocol, payload).expect("render thinking");
    let expected_prompt = r"<|im_start|>user
Hi<|im_end|>
<|im_start|>assistant
<think>";
    assert_eq!(
        rendered.tokens,
        protocol
            .tokenizer()
            .encode(expected_prompt)
            .expect("encode expected prompt")
    );
    assert!(rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, Some(32));
    assert_eq!(rendered.thinking_close_token_id, Some(5));
    assert_eq!(rendered.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert!(rendered.stop_strings.is_empty());
}

#[test]
fn jinja_chat_render_closed_thinking_and_budget_zero_disable() {
    let dir = jinja_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let expected_closed = r"<|im_start|>user
Hi<|im_end|>
<|im_start|>assistant
<|im_end|>";

    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let rendered = render(&protocol, payload).expect("render default closed");
    assert!(!rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, None);
    assert_eq!(rendered.thinking_close_token_id, None);
    assert_eq!(
        rendered.tokens,
        protocol
            .tokenizer()
            .encode(expected_closed)
            .expect("encode closed")
    );

    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "thinking_token_budget": 0
    });
    let rendered = render(&protocol, payload).expect("render zero budget");
    assert!(!rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, None);
    assert_eq!(rendered.thinking_close_token_id, None);
    assert_eq!(
        rendered.tokens,
        protocol
            .tokenizer()
            .encode(expected_closed)
            .expect("encode closed zero")
    );

    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "thinking": {"type": "DiSaBlEd", "budget_tokens": 32}
    });
    let rendered = render(&protocol, payload).expect("render disabled object");
    assert!(!rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, None);
    assert_eq!(rendered.thinking_close_token_id, None);

    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "thinking_token_budget": 0,
        "enable_thinking": true
    });
    let rendered = render(&protocol, payload).expect("explicit enable wins");
    assert!(rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, None);
    assert_eq!(rendered.thinking_close_token_id, None);
}

#[test]
fn jinja_chat_render_supports_budget_aliases_and_object_budget() {
    let dir = jinja_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    for alias in [
        "thinking_token_budget",
        "thinking_budget",
        "max_thinking_tokens",
    ] {
        let mut payload = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "enable_thinking": true
        });
        payload[alias] = json!(16);
        let rendered = render(&protocol, payload).unwrap_or_else(|error| {
            panic!("alias {alias} failed: {error}");
        });
        assert_eq!(rendered.thinking_budget_max, Some(16), "alias {alias}");
        assert_eq!(rendered.thinking_close_token_id, Some(5));
    }
    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "enable_thinking": true,
        "thinking": {"type": "enabled", "budget_tokens": 48}
    });
    let rendered = render(&protocol, payload).expect("thinking object budget");
    assert_eq!(rendered.thinking_budget_max, Some(48));
    assert_eq!(rendered.thinking_close_token_id, Some(5));
}

#[test]
fn jinja_chat_render_reports_missing_close_token() {
    let dir = TestModelDir::with_tokenizer();
    dir.write_json(
        "tokenizer_config.json",
        &json!({"chat_template": OPEN_THINKING_TEMPLATE}),
    );
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "enable_thinking": true,
        "thinking_token_budget": 8
    });
    let error = render(&protocol, payload).expect_err("missing close token must fail");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert_eq!(
        error.message,
        "tokenizer lacks a closing think token required for thinking_token_budget"
    );
}

#[test]
fn chat_render_rejects_conflicts_and_malformed_requests() {
    let dir = jinja_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");

    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "enable_thinking": true,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let error = render(&protocol, payload).expect_err("conflict");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert_eq!(
        error.message,
        "conflicting thinking settings: enable_thinking conflicts with chat_template_kwargs.enable_thinking"
    );

    let payload = json!({"messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"enable_thinking": "yes"}});
    let error = render(&protocol, payload).expect_err("bad kwargs");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(
        error
            .message
            .contains("chat_template_kwargs.enable_thinking"),
        "message: {}",
        error.message
    );

    let error = render(&protocol, json!({})).expect_err("missing messages");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(error.message.contains("messages"));

    let error = render(&protocol, json!({"messages": "hi"})).expect_err("non-array messages");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);

    let error = render(
        &protocol,
        json!({"messages": [{"role": "user", "content": "Hi"}], "tools": "bad"}),
    )
    .expect_err("non-array tools");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);

    let error = render(
        &protocol,
        json!({"messages": [{"role": "user", "content": "Hi"}], "tools": [1]}),
    )
    .expect_err("non-object tool entry");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(error.message.contains("tools entries must be objects"));
}

#[test]
fn chatml_chat_render_rejects_tools_and_unsupported_roles() {
    let dir = dense_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let error = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "function", "function": {"name": "f"}}]
        }),
    )
    .expect_err("chatml rejects tools");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(error.message.contains("tools are not supported"));

    let error = render(
        &protocol,
        json!({"messages": [{"role": "tool", "content": "x"}]}),
    )
    .expect_err("chatml rejects tool role");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(error.message.contains("unsupported message role"));
}

#[test]
fn chat_render_reports_budget_overflow() {
    if usize::try_from(u32::MAX).is_err() {
        return;
    }
    let dir = jinja_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let oversized = u64::from(u32::MAX) + 1;
    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "enable_thinking": true,
        "thinking_token_budget": oversized
    });
    let error = render(&protocol, payload).expect_err("oversized budget must fail");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(
        error.message.contains("exceeds u32 range"),
        "message: {}",
        error.message
    );
}

#[test]
fn load_reports_missing_tokenizer_as_tokenizer_error() {
    let dir = TestModelDir::empty();
    let error = DenseProtocol::load(dir.path())
        .err()
        .expect("missing tokenizer");
    assert!(matches!(error, ChatError::Tokenizer(_)));
}

#[test]
fn output_parser_splits_reasoning_for_chat_mode() {
    let dir = dense_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: None,
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create parser");
    let pushed = parser
        .push(
            &[PLAN_ID, THINK_CLOSE_ID, DOUBLE_NEWLINE_ID, ANSWER_ID],
            false,
        )
        .expect("push tokens");
    assert_eq!(
        pushed.events,
        vec![
            OutputEvent::Reasoning {
                text: "plan".to_string()
            },
            OutputEvent::Content {
                text: "answer".to_string()
            },
        ]
    );
    assert!(!pushed.stopped);
    assert!(!pushed.has_tool_calls);
    let flushed = parser.push(&[], true).expect("final flush");
    assert!(!flushed.stopped);
    assert!(!flushed.has_tool_calls);
}

#[test]
fn output_parser_completion_mode_truncates_stop_strings() {
    let dir = TestModelDir::with_tokenizer();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let options = OutputParserOptions {
        mode: ParserMode::Completion,
        open_thinking: false,
        request: None,
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: vec!["lo w".to_string()],
    };
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create parser");
    let pushed = parser
        .push(&[HELLO_ID, WORLD_ID], false)
        .expect("push tokens");
    assert_eq!(
        pushed.events,
        vec![
            OutputEvent::Content {
                text: "he".to_string()
            },
            OutputEvent::Content {
                text: "l".to_string()
            },
        ]
    );
    assert!(pushed.stopped);
    assert!(!pushed.has_tool_calls);
}

#[test]
fn rendered_request_map_is_not_mutated() {
    let dir = jinja_dir();
    let protocol = DenseProtocol::load(dir.path()).expect("load protocol");
    let payload = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "enable_thinking": true,
        "thinking_token_budget": 12
    });
    let before = payload.clone();
    let map: &Map<String, Value> = payload.as_object().expect("object");
    protocol.chat_render(map).expect("render");
    assert_eq!(payload, before);
}
