// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Value, json};

use super::{
    ChatRequestMessage, ChatTemplate, RenderedChatPrompt, apply_template_kwargs, content_as_string,
    detect_open_thinking, message_to_value, normalize_tool_calls, render_chatml,
    strip_generation_tags,
};
use crate::error::ChatError;
use crate::tokenizer::test_fixture::TestModelDir;

fn message(role: &str, content: Option<Value>) -> ChatRequestMessage {
    ChatRequestMessage {
        role: role.to_string(),
        content,
        reasoning_content: None,
        reasoning: None,
        tool_calls: None,
        name: None,
        tool_call_id: None,
        id: None,
    }
}

fn user(content: &str) -> ChatRequestMessage {
    message("user", Some(json!(content)))
}

fn load_template(dir: &TestModelDir) -> ChatTemplate {
    ChatTemplate::load(dir.path()).expect("load template")
}

#[test]
fn chatml_fallback_renders_and_has_no_derived_stops() {
    let dir = TestModelDir::empty();
    let template = load_template(&dir);
    assert!(!template.is_jinja());
    assert!(template.derived_stop_tokens().is_empty());
    let rendered = template
        .render(&[user("hello")], &[], None)
        .expect("render chatml");
    let expected = r"<|im_start|>user
hello<|im_end|>
<|im_start|>assistant
";
    assert_eq!(rendered.prompt, expected);
    assert!(!rendered.open_thinking);
    assert!(rendered.segments.is_none());
}

#[test]
fn from_chatml_matches_default_fallback() {
    let template = ChatTemplate::from_chatml();
    assert!(!template.is_jinja());
    let rendered = template
        .render(
            &[message("system", Some(json!("Be brief."))), user("Hi")],
            &[],
            None,
        )
        .expect("render chatml");
    let expected = r"<|im_start|>system
Be brief.<|im_end|>
<|im_start|>user
Hi<|im_end|>
<|im_start|>assistant
";
    assert_eq!(rendered.prompt, expected);
}

#[test]
fn chatml_rejects_tools_and_non_chat_roles() {
    let template = ChatTemplate::from_chatml();
    let tools = vec![json!({"type": "function", "function": {"name": "f"}})];
    let error = template
        .render(&[user("hi")], &tools, None)
        .expect_err("tools must fail");
    assert!(matches!(&error, ChatError::Config(_)));
    assert!(error.to_string().contains("tools are not supported"));

    let error = template
        .render(&[message("tool", Some(json!("x")))], &[], None)
        .expect_err("tool role must fail");
    assert!(error.to_string().contains("unsupported message role"));
}

#[test]
fn template_loads_named_template_array_preferring_default() {
    let dir = TestModelDir::empty();
    dir.write_json(
        "tokenizer_config.json",
        &json!({
            "chat_template": [
                {"name": "other", "template": "other:{{ messages[0].content }}"},
                {"name": "default", "template": "default:{{ messages[0].content }}"}
            ]
        }),
    );
    let template = load_template(&dir);
    assert!(template.is_jinja());
    let rendered = template
        .render(&[user("Hi")], &[], None)
        .expect("render named template");
    assert_eq!(rendered.prompt, "default:Hi");
    assert!(!rendered.open_thinking);
}

#[test]
fn tokenizer_config_template_takes_priority_over_sidecar() {
    let dir = TestModelDir::empty();
    dir.write_raw("chat_template.jinja", "sidecar:{{ messages[0].content }}");
    dir.write_json(
        "tokenizer_config.json",
        &json!({"chat_template": "config:{{ messages[0].content }}"}),
    );
    let template = load_template(&dir);
    let rendered = template
        .render(&[user("Hi")], &[], None)
        .expect("render config template");
    assert_eq!(rendered.prompt, "config:Hi");
}

#[test]
fn null_chat_template_falls_back_to_sidecar_then_chatml() {
    let dir = TestModelDir::empty();
    dir.write_json("tokenizer_config.json", &json!({"chat_template": null}));
    let template = load_template(&dir);
    assert!(!template.is_jinja());

    dir.write_raw("chat_template.jinja", "{{ messages[0].content }}");
    let template = load_template(&dir);
    assert!(template.is_jinja());
    let rendered = template
        .render(&[user("Hi")], &[], None)
        .expect("render sidecar");
    assert_eq!(rendered.prompt, "Hi");
    assert!(template.derived_stop_tokens().is_empty());
}

#[test]
fn empty_and_malformed_sidecar_or_config_returns_config_error() {
    let dir = TestModelDir::empty();
    dir.write_raw("chat_template.jinja", "   ");
    let error = ChatTemplate::load(dir.path()).expect_err("empty sidecar must fail");
    let message = error.to_string();
    assert!(matches!(&error, ChatError::Config(_)));
    assert!(message.contains("is empty"), "message: {message}");

    let dir = TestModelDir::empty();
    dir.write_json("tokenizer_config.json", &json!({"chat_template": ""}));
    let error = ChatTemplate::load(dir.path()).expect_err("empty config template");
    assert!(error.to_string().contains("must not be empty"));

    let dir = TestModelDir::empty();
    dir.write_json(
        "tokenizer_config.json",
        &json!({"chat_template": [{"name": "x"}]}),
    );
    let error = ChatTemplate::load(dir.path()).expect_err("array without template");
    assert!(error.to_string().contains("contains no template"));

    let dir = TestModelDir::empty();
    dir.write_json(
        "tokenizer_config.json",
        &json!({"chat_template": ["not-an-object"]}),
    );
    let error = ChatTemplate::load(dir.path()).expect_err("array non-object");
    assert!(error.to_string().contains("entries must be objects"));

    let dir = TestModelDir::empty();
    dir.write_json("tokenizer_config.json", &json!({"chat_template": 42}));
    let error = ChatTemplate::load(dir.path()).expect_err("bad config type");
    assert!(error.to_string().contains("must be a string or an array"));
}

#[test]
fn invalid_template_syntax_returns_config_error_on_load() {
    let dir = TestModelDir::empty();
    dir.write_raw("chat_template.jinja", "{% if %}");
    let error = ChatTemplate::load(dir.path()).expect_err("invalid syntax must fail");
    assert!(matches!(&error, ChatError::Config(_)));
    assert!(error.to_string().contains("invalid model chat template"));
}

#[test]
fn unsupported_template_method_returns_clear_config_error() {
    let dir = TestModelDir::empty();
    dir.write_raw(
        "chat_template.jinja",
        "{{ messages[0].content.bogus_method() }}",
    );
    let error = match ChatTemplate::load(dir.path()) {
        Ok(template) => template
            .render(&[user("Hi")], &[], None)
            .expect_err("unsupported method must fail"),
        Err(error) => error,
    };
    assert!(matches!(&error, ChatError::Config(_)));
    let message = error.to_string();
    assert!(
        message.contains("bogus_method"),
        "error should name the unsupported method: {message}"
    );
}

#[test]
fn generation_block_tags_are_stripped_with_whitespace_control() {
    let source = "a {%- generation -%} b {{ 'x' }} {%- endgeneration -%} c";
    assert_eq!(strip_generation_tags(source), "ab {{ 'x' }}c");
}

#[test]
fn jinja_template_renders_messages_tools_and_kwargs_with_open_thinking() {
    let dir = TestModelDir::empty();
    let source = r"<|im_start|>{{ messages[0]['role'] }}:{{ messages[0]['content'] }}
tools={{ tools|length }} open={{ open_thinking }} effort={{ reasoning_effort }}<|im_end|>
<|im_start|>assistant
{% if open_thinking %}<think>{% else %}<|im_end|>{% endif %}";
    dir.write_raw("chat_template.jinja", source);
    let template = load_template(&dir);
    assert!(template.is_jinja());
    assert_eq!(template.derived_stop_tokens(), vec!["<|im_end|>"]);
    let tools = vec![json!({"type": "function", "function": {"name": "lookup"}})];
    let kwargs = json!({"enable_thinking": true, "reasoning_effort": "high"});
    let rendered = template
        .render(&[user("Hi")], &tools, kwargs.as_object())
        .expect("render jinja");
    let expected = r"<|im_start|>user:Hi
tools=1 open=True effort=high<|im_end|>
<|im_start|>assistant
<think>";
    assert_eq!(rendered.prompt, expected);
    assert!(rendered.open_thinking);
    assert!(rendered.segments.is_none());

    let rendered = template
        .render(&[user("Hi")], &tools, None)
        .expect("render closed");
    assert!(!rendered.open_thinking);
    assert!(rendered.prompt.ends_with("<|im_end|>"));
}

#[test]
fn jinja_invalid_thinking_kwargs_are_rejected() {
    let dir = TestModelDir::empty();
    dir.write_raw("chat_template.jinja", "{{ messages[0].content }}");
    let template = load_template(&dir);
    for (kwargs, fragment) in [
        (json!({"enable_thinking": "yes"}), "must be a boolean"),
        (json!({"reasoning_effort": 1}), "reasoning_effort"),
        (json!({"preserve_thinking": "yes"}), "preserve_thinking"),
        (json!({"open_thinking": "yes"}), "open_thinking"),
        (
            json!({"enable_thinking": true, "reasoning_effort": "off"}),
            "conflicting",
        ),
        (
            json!({"enable_thinking": false, "reasoning_effort": "high"}),
            "conflicting",
        ),
    ] {
        let error = template
            .render(&[user("Hi")], &[], kwargs.as_object())
            .expect_err("invalid kwargs must fail");
        assert!(matches!(&error, ChatError::Config(_)));
        let text = error.to_string();
        assert!(
            text.contains(fragment),
            "error {text:?} missing {fragment:?} for {kwargs}"
        );
    }
}

#[test]
fn jinja_rejects_non_object_tools_entry() {
    let dir = TestModelDir::empty();
    dir.write_raw("chat_template.jinja", "{{ tools|length }}");
    let template = load_template(&dir);
    let error = template
        .render(&[user("Hi")], &[json!("not-an-object")], None)
        .expect_err("non-object tool must fail");
    assert!(error.to_string().contains("tools entries must be objects"));
}

#[test]
fn content_as_string_flattens_text_parts_and_rejects_other_parts() {
    let array_content = message(
        "user",
        Some(json!([
            {"type": "text", "text": "hi"},
            {"type": "text", "text": " there"}
        ])),
    );
    assert_eq!(
        content_as_string(&array_content).expect("text parts flatten"),
        "hi there"
    );
    let image_content = message(
        "user",
        Some(json!([{"type": "image_url", "image_url": {"url": "x"}}])),
    );
    let error = content_as_string(&image_content).expect_err("image part must fail");
    let text = error.to_string();
    assert!(text.contains("image_url"));
    assert!(text.contains("unsupported message content part type"));

    let scalar_content = message("user", Some(json!(42)));
    let error = content_as_string(&scalar_content).expect_err("scalar must fail");
    assert!(
        error
            .to_string()
            .contains("must be a string, null, or an array")
    );

    let null_content = message("assistant", None);
    assert_eq!(content_as_string(&null_content).expect("null content"), "");
}

#[test]
fn message_to_value_supports_generic_roles_and_tool_call_normalization() {
    let mut assistant = message("assistant", Some(json!("working")));
    assistant.reasoning_content = Some("plan".to_string());
    assistant.tool_calls = Some(vec![json!({
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup", "arguments": r#"{"q":"x","n":2}"#}
    })]);
    assistant.tool_call_id = Some("call-0".to_string());
    assistant.name = Some("assistant-name".to_string());
    let value = message_to_value(&assistant).expect("message value");
    assert_eq!(value["role"], "assistant");
    assert_eq!(value["content"], "working");
    assert_eq!(value["reasoning_content"], "plan");
    assert_eq!(value["name"], "assistant-name");
    assert_eq!(value["tool_call_id"], "call-0");
    assert_eq!(
        value["tool_calls"][0]["function"]["arguments"],
        json!({"q": "x", "n": 2})
    );

    for role in ["system", "developer", "user", "assistant", "tool"] {
        message_to_value(&message(role, Some(json!("x")))).expect("allowed role");
    }
    let error = message_to_value(&message("other", Some(json!("x"))))
        .expect_err("unsupported role must fail");
    assert!(error.to_string().contains("unsupported message role"));

    let error = normalize_tool_calls(&[json!("not-an-object")])
        .expect_err("non-object tool call must fail");
    assert!(error.to_string().contains("entries must be objects"));
    let error = normalize_tool_calls(&[json!({
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup", "arguments": r#"{not json"#}
    })])
    .expect_err("invalid arguments must fail");
    assert!(error.to_string().contains("arguments"));
    let error = normalize_tool_calls(&[json!({
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup", "arguments": r#"[1, 2]"#}
    })])
    .expect_err("non-object arguments must fail");
    assert!(error.to_string().contains("JSON object"));
}

#[test]
fn apply_template_kwargs_derives_open_thinking_with_priority() {
    let mut context = Map::new();
    let kwargs = json!({"enable_thinking": true, "open_thinking": false});
    apply_template_kwargs(&mut context, kwargs.as_object()).expect("apply kwargs");
    assert_eq!(context.get("open_thinking"), Some(&json!(false)));
    assert_eq!(context.get("enable_thinking"), Some(&json!(true)));

    let mut context = Map::new();
    let kwargs = json!({"enable_thinking": true});
    apply_template_kwargs(&mut context, kwargs.as_object()).expect("apply kwargs");
    assert_eq!(context.get("open_thinking"), Some(&json!(true)));

    let mut context = Map::new();
    apply_template_kwargs(&mut context, None).expect("no kwargs");
    assert!(context.is_empty());
}

#[test]
fn detect_open_thinking_handles_all_marker_shapes() {
    assert!(!detect_open_thinking("no marker"));
    assert!(!detect_open_thinking("<|im_start|>assistant"));
    assert!(!detect_open_thinking(
        "<|im_start|>assistant
answer"
    ));
    assert!(detect_open_thinking(
        "<|im_start|>assistant
<think>plan"
    ));
    assert!(!detect_open_thinking(
        "<|im_start|>assistant
<think>plan</think>"
    ));
    assert!(detect_open_thinking(
        "<|im_start|>assistant
<think></think><think>again"
    ));
    assert!(!detect_open_thinking(
        "<|im_start|>assistant
<think></think>answer"
    ));
}

#[test]
fn rendered_prompt_type_is_cloneable() {
    let rendered = RenderedChatPrompt {
        prompt: "x".to_string(),
        open_thinking: false,
        segments: None,
    };
    assert_eq!(rendered.clone(), rendered);
    let from_chatml = render_chatml(&[user("x")], &[]).expect("render direct");
    assert_eq!(from_chatml.clone(), from_chatml);
    assert!(from_chatml.segments.is_none());
}

#[test]
fn from_jinja_source_strips_generation_tags() {
    let template =
        ChatTemplate::from_jinja_source("a{% generation %}b{% endgeneration %}c".to_string())
            .expect("from jinja");
    let rendered = template.render(&[user("y")], &[], None).expect("render");
    assert_eq!(rendered.prompt, "abc");
}
