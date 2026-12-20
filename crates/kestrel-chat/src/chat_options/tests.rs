// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Value, json};

use super::{
    PreparedChatTemplateOptions, ThinkingConfig, parse_chat_request_fields,
    prepare_chat_template_options, resolve_thinking_budget, validate_thinking_kwargs,
};
use crate::error::ChatError;

fn config_message(error: ChatError) -> String {
    match error {
        ChatError::Config(message) => message,
        other => panic!("expected config error, got {other}"),
    }
}

fn kwargs_map(pairs: &[(&str, Value)]) -> Map<String, Value> {
    let mut map = Map::new();
    for (key, value) in pairs {
        map.insert((*key).to_string(), value.clone());
    }
    map
}

fn prepared(options: PreparedChatTemplateOptions) -> (Map<String, Value>, Option<usize>) {
    (options.kwargs.unwrap_or_default(), options.positive_budget)
}

#[test]
fn thinking_config_deserializes_type_and_optional_budget() {
    let config: ThinkingConfig = serde_json::from_value(json!({
        "type": "enabled",
        "budget_tokens": 32,
        "unknown": true
    }))
    .expect("deserialize thinking config");
    assert_eq!(config.thinking_type, "enabled");
    assert_eq!(config.budget_tokens, Some(32));

    let config: ThinkingConfig =
        serde_json::from_value(json!({"type": "disabled"})).expect("type only");
    assert_eq!(config.thinking_type, "disabled");
    assert_eq!(config.budget_tokens, None);

    assert!(serde_json::from_value::<ThinkingConfig>(json!({"budget_tokens": 4})).is_err());
    assert!(serde_json::from_value::<ThinkingConfig>(json!({"type": 4})).is_err());
}

#[test]
fn prepare_merges_top_level_fields_and_rejects_conflicts() {
    let kwargs = kwargs_map(&[("enable_thinking", json!(true))]);
    let (merged, budget) = prepared(
        prepare_chat_template_options(Some(kwargs), None, None, Some(true), Some("high"))
            .expect("merge matching settings"),
    );
    assert_eq!(merged.get("enable_thinking"), Some(&json!(true)));
    assert_eq!(merged.get("reasoning_effort"), Some(&json!("high")));
    assert_eq!(budget, None);

    let kwargs = kwargs_map(&[("enable_thinking", json!(false))]);
    let message = config_message(
        prepare_chat_template_options(Some(kwargs), None, None, Some(true), None)
            .expect_err("conflicting enable_thinking must fail"),
    );
    assert!(message.contains("conflicting"), "message: {message}");

    let kwargs = kwargs_map(&[("reasoning_effort", json!("low"))]);
    let message = config_message(
        prepare_chat_template_options(Some(kwargs), None, None, None, Some("high"))
            .expect_err("conflicting reasoning_effort must fail"),
    );
    assert!(message.contains("conflicting"), "message: {message}");

    let (kwargs, budget) = prepared(
        prepare_chat_template_options(None, None, None, Some(false), None)
            .expect("top-level enable_thinking alone"),
    );
    assert_eq!(kwargs.get("enable_thinking"), Some(&json!(false)));
    assert_eq!(budget, None);

    let kwargs = kwargs_map(&[("reasoning_effort", Value::Null)]);
    let (merged, _) = prepared(
        prepare_chat_template_options(Some(kwargs), None, None, None, Some("off"))
            .expect("null kwarg fills effort"),
    );
    assert_eq!(merged.get("reasoning_effort"), Some(&json!("off")));

    let kwargs = kwargs_map(&[("enable_thinking", json!("yes"))]);
    let (merged, _) = prepared(
        prepare_chat_template_options(Some(kwargs), None, None, Some(true), None)
            .expect("non-bool kwarg left for validation"),
    );
    assert_eq!(merged.get("enable_thinking"), Some(&json!("yes")));
}

#[test]
fn prepare_handles_disabled_and_positive_budgets() {
    let disabled = ThinkingConfig {
        thinking_type: "DiSaBlEd".to_string(),
        budget_tokens: Some(32),
    };
    let (kwargs, budget) = prepared(
        prepare_chat_template_options(None, Some(16), Some(&disabled), None, None)
            .expect("disabled thinking"),
    );
    assert_eq!(budget, None);
    assert_eq!(kwargs.get("enable_thinking"), Some(&json!(false)));

    let (kwargs, budget) = prepared(
        prepare_chat_template_options(None, Some(0), None, None, None).expect("zero disables"),
    );
    assert_eq!(budget, None);
    assert_eq!(kwargs.get("enable_thinking"), Some(&json!(false)));

    let kwargs = kwargs_map(&[("enable_thinking", Value::Null)]);
    let (kwargs, _) = prepared(
        prepare_chat_template_options(Some(kwargs), Some(0), None, None, None)
            .expect("null kwarg treated as unset"),
    );
    assert_eq!(kwargs.get("enable_thinking"), Some(&json!(false)));

    let (kwargs, budget) = prepared(
        prepare_chat_template_options(None, Some(0), None, Some(true), None)
            .expect("explicit enable wins over zero budget"),
    );
    assert_eq!(budget, None);
    assert_eq!(kwargs.get("enable_thinking"), Some(&json!(true)));

    let thinking = ThinkingConfig {
        thinking_type: "enabled".to_string(),
        budget_tokens: Some(48),
    };
    let (_, budget) = prepared(
        prepare_chat_template_options(None, None, Some(&thinking), Some(true), None)
            .expect("thinking object budget"),
    );
    assert_eq!(budget, Some(48));

    let (_, budget) = prepared(
        prepare_chat_template_options(None, Some(24), Some(&thinking), Some(true), None)
            .expect("top-level budget precedence"),
    );
    assert_eq!(budget, Some(24));

    let kwargs = kwargs_map(&[("enable_thinking", json!(true))]);
    let (kwargs, budget) = prepared(
        prepare_chat_template_options(Some(kwargs), Some(0), None, None, None)
            .expect("explicit kwargs thinking"),
    );
    assert_eq!(budget, None);
    assert_eq!(kwargs.get("enable_thinking"), Some(&json!(true)));

    let kwargs = kwargs_map(&[("enable_thinking", json!(false))]);
    let (kwargs, _) = prepared(
        prepare_chat_template_options(Some(kwargs), None, Some(&disabled), None, None)
            .expect("disabled keeps explicit false"),
    );
    assert_eq!(kwargs.get("enable_thinking"), Some(&json!(false)));
}

#[test]
fn validate_thinking_kwargs_checks_types_and_conflicts() {
    for kwargs in [
        kwargs_map(&[]),
        kwargs_map(&[
            ("enable_thinking", json!(true)),
            ("reasoning_effort", json!("high")),
            ("preserve_thinking", json!(false)),
            ("open_thinking", json!(true)),
        ]),
        kwargs_map(&[("reasoning_effort", json!("medium"))]),
        kwargs_map(&[
            ("enable_thinking", Value::Null),
            ("reasoning_effort", Value::Null),
            ("preserve_thinking", Value::Null),
        ]),
        kwargs_map(&[
            ("enable_thinking", json!(false)),
            ("reasoning_effort", json!("off")),
        ]),
    ] {
        validate_thinking_kwargs(&kwargs).expect("valid kwargs");
    }

    let cases = [
        (
            kwargs_map(&[("enable_thinking", json!("yes"))]),
            "chat_template_kwargs.enable_thinking must be a boolean or null",
        ),
        (
            kwargs_map(&[("reasoning_effort", json!(1))]),
            "chat_template_kwargs.reasoning_effort must be a non-empty string or null",
        ),
        (
            kwargs_map(&[("preserve_thinking", json!("yes"))]),
            "chat_template_kwargs.preserve_thinking must be a boolean or null",
        ),
        (
            kwargs_map(&[("open_thinking", json!("yes"))]),
            "chat_template_kwargs.open_thinking must be a boolean",
        ),
        (
            kwargs_map(&[
                ("enable_thinking", json!(true)),
                ("reasoning_effort", json!("off")),
            ]),
            "conflicting thinking settings: enable_thinking=true with reasoning_effort=off",
        ),
        (
            kwargs_map(&[
                ("enable_thinking", json!(false)),
                ("reasoning_effort", json!("high")),
            ]),
            "conflicting thinking settings: enable_thinking=false with reasoning_effort=high",
        ),
    ];
    for (kwargs, expected) in cases {
        let message = config_message(validate_thinking_kwargs(&kwargs).expect_err("invalid"));
        assert_eq!(message, expected);
    }
}

#[test]
fn resolve_thinking_budget_requires_open_thinking_and_positive_budget() {
    assert_eq!(resolve_thinking_budget(true, Some(32)), Some(32));
    assert_eq!(resolve_thinking_budget(false, Some(32)), None);
    assert_eq!(resolve_thinking_budget(true, None), None);
    assert_eq!(resolve_thinking_budget(true, Some(0)), None);
    assert_eq!(resolve_thinking_budget(false, None), None);
}

#[test]
fn parse_chat_request_fields_parses_messages_tools_kwargs_and_controls() {
    let request = json!({
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "reasoning_content": "plan"}
        ],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "chat_template_kwargs": {"preserve_thinking": false},
        "thinking_token_budget": 64,
        "thinking": {"type": "enabled", "budget_tokens": 32},
        "enable_thinking": true,
        "reasoning_effort": "high",
        "unknown": "ignored"
    });
    let parsed =
        parse_chat_request_fields(request.as_object().expect("object")).expect("parse request");
    assert_eq!(parsed.messages.len(), 2);
    assert_eq!(parsed.messages[0].role, "user");
    assert_eq!(parsed.messages[0].content, Some(json!("hi")));
    assert_eq!(parsed.messages[1].content, None);
    assert_eq!(
        parsed.messages[1].reasoning_content.as_deref(),
        Some("plan")
    );
    assert_eq!(
        parsed.tools,
        vec![json!({
            "type": "function",
            "function": {"name": "lookup"}
        })]
    );
    let kwargs = parsed.kwargs.expect("kwargs");
    assert_eq!(kwargs.get("preserve_thinking"), Some(&json!(false)));
    assert_eq!(kwargs.get("enable_thinking"), Some(&json!(true)));
    assert_eq!(kwargs.get("reasoning_effort"), Some(&json!("high")));
    assert_eq!(parsed.positive_thinking_budget, Some(64));

    let minimal = json!({"messages": [{"role": "user", "content": "hi"}]});
    let parsed =
        parse_chat_request_fields(minimal.as_object().expect("object")).expect("minimal request");
    assert!(parsed.tools.is_empty());
    assert!(parsed.kwargs.is_none());
    assert_eq!(parsed.positive_thinking_budget, None);

    let nulls = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": null,
        "chat_template_kwargs": null,
        "thinking_token_budget": null,
        "thinking": null,
        "enable_thinking": null,
        "reasoning_effort": null
    });
    let parsed =
        parse_chat_request_fields(nulls.as_object().expect("object")).expect("null fields");
    assert!(parsed.tools.is_empty());
    assert!(parsed.kwargs.is_none());
    assert_eq!(parsed.positive_thinking_budget, None);
}

#[test]
fn parse_chat_request_fields_handles_budget_aliases_and_precedence() {
    for alias in [
        "thinking_token_budget",
        "thinking_budget",
        "max_thinking_tokens",
    ] {
        let mut request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": true
        });
        request[alias] = json!(12);
        let parsed = parse_chat_request_fields(request.as_object().expect("object"))
            .unwrap_or_else(|error| panic!("alias {alias}: {error}"));
        assert_eq!(parsed.positive_thinking_budget, Some(12), "alias {alias}");
    }

    let duplicate = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking_token_budget": 4,
        "thinking_budget": 5
    });
    let message = config_message(
        parse_chat_request_fields(duplicate.as_object().expect("object"))
            .expect_err("duplicate budget alias must fail"),
    );
    assert!(message.contains("duplicate"), "message: {message}");

    let request = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "enabled", "budget_tokens": 48},
        "enable_thinking": true
    });
    let parsed = parse_chat_request_fields(request.as_object().expect("object"))
        .expect("thinking object budget");
    assert_eq!(parsed.positive_thinking_budget, Some(48));

    let request = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "DiSaBlEd", "budget_tokens": 48}
    });
    let parsed =
        parse_chat_request_fields(request.as_object().expect("object")).expect("disabled thinking");
    assert_eq!(parsed.positive_thinking_budget, None);
    assert_eq!(
        parsed.kwargs.expect("kwargs").get("enable_thinking"),
        Some(&json!(false))
    );

    let request = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking_token_budget": 0
    });
    let parsed =
        parse_chat_request_fields(request.as_object().expect("object")).expect("zero budget");
    assert_eq!(parsed.positive_thinking_budget, None);
    assert_eq!(
        parsed.kwargs.expect("kwargs").get("enable_thinking"),
        Some(&json!(false))
    );

    let request = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking_token_budget": 0,
        "enable_thinking": true
    });
    let parsed = parse_chat_request_fields(request.as_object().expect("object"))
        .expect("explicit enable overrides zero budget");
    assert_eq!(parsed.positive_thinking_budget, None);
    assert_eq!(
        parsed.kwargs.expect("kwargs").get("enable_thinking"),
        Some(&json!(true))
    );
}

#[test]
fn parse_chat_request_fields_rejects_malformed_fields() {
    let cases = [
        json!({}),
        json!({"messages": "hi"}),
        json!({"messages": null}),
        json!({"messages": [{"content": "no role"}]}),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": {"x": 1}}),
        json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": ["x"]}),
        json!({"messages": [{"role": "user", "content": "hi"}], "thinking": "enabled"}),
        json!({"messages": [{"role": "user", "content": "hi"}], "thinking": {"budget_tokens": 4}}),
        json!({"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": 4}}),
        json!({"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled", "budget_tokens": -1}}),
        json!({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": "yes"}),
        json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": 1}),
        json!({"messages": [{"role": "user", "content": "hi"}], "thinking_token_budget": -1}),
        json!({"messages": [{"role": "user", "content": "hi"}], "thinking_budget": "12"}),
        json!({"messages": [{"role": "user", "content": "hi"}], "max_thinking_tokens": 1.5}),
    ];
    for request in cases {
        let error = parse_chat_request_fields(request.as_object().expect("object"))
            .expect_err("malformed request must fail");
        assert!(matches!(error, ChatError::Config(_)));
    }
}

#[test]
fn parse_chat_request_fields_reports_conflicting_thinking_settings() {
    let request = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": true,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let message = config_message(
        parse_chat_request_fields(request.as_object().expect("object"))
            .expect_err("conflicting enable_thinking"),
    );
    assert_eq!(
        message,
        "conflicting thinking settings: enable_thinking conflicts with chat_template_kwargs.enable_thinking"
    );

    let request = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high",
        "chat_template_kwargs": {"reasoning_effort": "low"}
    });
    let message = config_message(
        parse_chat_request_fields(request.as_object().expect("object"))
            .expect_err("conflicting reasoning_effort"),
    );
    assert_eq!(
        message,
        "conflicting thinking settings: reasoning_effort conflicts with chat_template_kwargs.reasoning_effort"
    );
}
