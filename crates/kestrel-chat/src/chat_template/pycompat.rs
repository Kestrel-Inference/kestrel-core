// SPDX-License-Identifier: Apache-2.0

//! Str-compatible string methods for chat templates rendered by `minijinja`.
//!
//! Hugging Face Jinja templates commonly call str methods such as
//! `.startswith()`, `.endswith()`, `.split()`, and `.strip()`. MiniJinja
//! exposes string filters but not those methods, so an unknown-method callback
//! dispatches them to small implementations with Jinja str semantics. Unsupported
//! methods still fail with a normal `UnknownMethod` render error.

use minijinja::value::{Value, ValueKind};
use minijinja::{Environment, Error, ErrorKind, State};

pub(super) fn install(env: &mut Environment<'static>) {
    env.set_unknown_method_callback(dispatch);
    env.add_function("raise_exception", raise_exception);
    env.add_test("iterable", is_iterable);
}

fn raise_exception(message: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

fn is_iterable(value: &Value) -> bool {
    matches!(
        value.kind(),
        ValueKind::String | ValueKind::Seq | ValueKind::Map | ValueKind::Iterable
    )
}

fn dispatch(state: &State, value: &Value, method: &str, args: &[Value]) -> Result<Value, Error> {
    match value.kind() {
        ValueKind::String => {
            let Some(text) = value.as_str() else {
                return Err(Error::from(ErrorKind::UnknownMethod));
            };
            match method {
                "startswith" => prefix_match(text, args, MatchSide::Start),
                "endswith" => prefix_match(text, args, MatchSide::End),
                "strip" => strip(text, args, StripSide::Both),
                "lstrip" => strip(text, args, StripSide::Start),
                "rstrip" => strip(text, args, StripSide::End),
                "split" => split(state, value, args),
                "replace" => replace(text, args),
                "lower" => {
                    require_no_args(method, args)?;
                    Ok(Value::from(text.to_lowercase()))
                }
                "upper" => {
                    require_no_args(method, args)?;
                    Ok(Value::from(text.to_uppercase()))
                }
                "removeprefix" => require_one_string_arg(method, args)
                    .map(|prefix| Value::from(text.strip_prefix(prefix).unwrap_or(text))),
                "removesuffix" => require_one_string_arg(method, args)
                    .map(|suffix| Value::from(text.strip_suffix(suffix).unwrap_or(text))),
                _ => Err(Error::from(ErrorKind::UnknownMethod)),
            }
        }
        ValueKind::Map => map_method(value, method, args),
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

fn map_method(value: &Value, method: &str, args: &[Value]) -> Result<Value, Error> {
    match method {
        "get" => {
            if args.is_empty() || args.len() > 2 {
                return Err(invalid_argument(
                    "mapping.get expects a key and optional default",
                ));
            }
            let found = value.get_item(&args[0])?;
            if !found.is_undefined() {
                return Ok(found);
            }
            Ok(args.get(1).cloned().unwrap_or_else(|| Value::from(())))
        }
        "items" => {
            require_no_args(method, args)?;
            let keys = value
                .try_iter()
                .map_err(|_| invalid_argument("mapping.items requires a mapping"))?;
            let mut pairs = Vec::new();
            for key in keys {
                let item = value.get_item(&key)?;
                pairs.push(Value::from_iter([key, item]));
            }
            Ok(Value::from_iter(pairs))
        }
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

#[derive(Clone, Copy)]
enum MatchSide {
    Start,
    End,
}

#[derive(Clone, Copy)]
enum StripSide {
    Both,
    Start,
    End,
}

fn prefix_match(text: &str, args: &[Value], side: MatchSide) -> Result<Value, Error> {
    if args.is_empty() || args.len() > 3 {
        return Err(invalid_argument(
            "startswith/endswith expects a prefix plus optional start and end",
        ));
    }
    let chars: Vec<char> = text.chars().collect();
    let (start, end) = slice_bounds(chars.len(), args.get(1), args.get(2))?;
    let matched = match_pattern(&args[0], &chars[start..end], side)?;
    Ok(Value::from(matched))
}

fn match_pattern(pattern: &Value, slice: &[char], side: MatchSide) -> Result<bool, Error> {
    if pattern.kind() == ValueKind::Seq {
        let items = pattern
            .try_iter()
            .map_err(|_| invalid_argument("startswith/endswith sequence must contain strings"))?;
        for item in items {
            if match_pattern(&item, slice, side)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    let Some(pattern) = pattern.as_str() else {
        return Err(invalid_argument(
            "startswith/endswith expects a string or a sequence of strings",
        ));
    };
    let pattern: Vec<char> = pattern.chars().collect();
    Ok(match side {
        MatchSide::Start => slice.starts_with(&pattern),
        MatchSide::End => slice.ends_with(&pattern),
    })
}

fn slice_bounds(
    len: usize,
    start: Option<&Value>,
    end: Option<&Value>,
) -> Result<(usize, usize), Error> {
    let start = slice_bound(len, start, 0)?;
    let end = slice_bound(len, end, len as i64)?;
    Ok(if end < start {
        (start, start)
    } else {
        (start, end)
    })
}

fn slice_bound(len: usize, arg: Option<&Value>, default: i64) -> Result<usize, Error> {
    let index = match arg {
        None => default,
        Some(value) if value.is_undefined() || value.is_none() => default,
        Some(value) => value
            .as_i64()
            .ok_or_else(|| invalid_argument("start and end must be integers"))?,
    };
    let len = len as i64;
    let adjusted = if index < 0 { index + len } else { index };
    usize::try_from(adjusted.clamp(0, len))
        .map_err(|_| invalid_argument("slice index exceeds platform size"))
}

fn strip(text: &str, args: &[Value], side: StripSide) -> Result<Value, Error> {
    if args.len() > 1 {
        return Err(invalid_argument("strip expects at most one argument"));
    }
    let chars = match args.first() {
        None => None,
        Some(value) if value.is_undefined() || value.is_none() => None,
        Some(value) => {
            let chars = value
                .as_str()
                .ok_or_else(|| invalid_argument("strip chars must be a string or none"))?;
            Some(chars.chars().collect::<Vec<char>>())
        }
    };
    let trimmed = match (chars.as_deref(), side) {
        (None, StripSide::Both) => text.trim(),
        (None, StripSide::Start) => text.trim_start(),
        (None, StripSide::End) => text.trim_end(),
        (Some(set), StripSide::Both) => text.trim_matches(|c| set.contains(&c)),
        (Some(set), StripSide::Start) => text.trim_start_matches(|c| set.contains(&c)),
        (Some(set), StripSide::End) => text.trim_end_matches(|c| set.contains(&c)),
    };
    Ok(Value::from(trimmed))
}

fn split(state: &State, value: &Value, args: &[Value]) -> Result<Value, Error> {
    if args.len() > 2 {
        return Err(invalid_argument("split expects at most two arguments"));
    }
    if let Some(sep) = args.first()
        && !sep.is_undefined()
        && !sep.is_none()
    {
        let Some(separator) = sep.as_str() else {
            return Err(invalid_argument("split separator must be a string or none"));
        };
        if separator.is_empty() {
            return Err(invalid_argument("split separator must not be empty"));
        }
    }
    let mut filter_args = Vec::with_capacity(args.len() + 1);
    filter_args.push(value.clone());
    filter_args.extend(args.iter().cloned());
    state.apply_filter("split", &filter_args)
}

fn replace(text: &str, args: &[Value]) -> Result<Value, Error> {
    if args.len() < 2 || args.len() > 3 {
        return Err(invalid_argument(
            "replace expects old, new, and optional count",
        ));
    }
    let old = args[0]
        .as_str()
        .ok_or_else(|| invalid_argument("replace old must be a string"))?;
    let new = args[1]
        .as_str()
        .ok_or_else(|| invalid_argument("replace new must be a string"))?;
    let replaced = match args.get(2) {
        None => text.replace(old, new),
        Some(value) if value.is_undefined() || value.is_none() => text.replace(old, new),
        Some(value) => {
            let count = value
                .as_i64()
                .ok_or_else(|| invalid_argument("replace count must be an integer"))?;
            if count < 0 {
                text.replace(old, new)
            } else {
                // A count above usize::MAX cannot limit a Rust string.
                text.replacen(old, new, usize::try_from(count).unwrap_or(usize::MAX))
            }
        }
    };
    Ok(Value::from(replaced))
}

fn require_no_args(method: &str, args: &[Value]) -> Result<(), Error> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("string.{method}() takes no arguments"),
        ))
    }
}

fn require_one_string_arg<'a>(method: &str, args: &'a [Value]) -> Result<&'a str, Error> {
    if args.len() != 1 {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("string.{method}() expects one string argument"),
        ));
    }
    args[0].as_str().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("string.{method}() argument must be a string"),
        )
    })
}

fn invalid_argument(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidOperation, message.into())
}

#[cfg(test)]
mod tests {
    use super::install;

    fn render(source: &str) -> String {
        let mut env = minijinja::Environment::new();
        install(&mut env);
        let template = env
            .template_from_str(source)
            .expect("parse str-compat template");
        template
            .render(minijinja::value::Value::UNDEFINED)
            .expect("render template")
    }

    #[test]
    fn string_methods_match_jinja_str_semantics() {
        let rendered = render(
            "{%- set s = ' a,b ,c ' -%}\
             {{ s.strip() }}|{{ s.lstrip() }}|{{ s.rstrip() }}|\
             {{ s.split(',')|join(';') }}|\
             {{ 'abc'.startswith(('x','ab')) }}|{{ 'abc'.endswith('bc') }}|\
             {{ 'abc'.startswith('b',1) }}|{{ 'a,b,c'.split(',',1)|join(';') }}|\
             {{ 'xxhixx'.strip('x') }}|{{ 'x\n'.rstrip('\n') }}|\
             {{ 'hello'.replace('l','L',1) }}|{{ 'hello'.removeprefix('he') }}",
        );
        assert_eq!(
            rendered,
            "a,b ,c|a,b ,c | a,b ,c| a;b ;c |True|True|True|a;b,c|hi|x|heLlo|llo"
        );
    }

    #[test]
    fn unsupported_method_still_reports_unknown_method() {
        let mut env = minijinja::Environment::new();
        install(&mut env);
        let template = env
            .template_from_str("{{ 'x'.no_such_method() }}")
            .expect("parse template");
        let error = template
            .render(minijinja::value::Value::UNDEFINED)
            .expect_err("unknown method must fail");
        assert!(error.to_string().contains("no_such_method"));
    }

    #[test]
    fn mapping_get_tests_and_raise_exception_work() {
        let rendered = render(
            "{%- set m = {'a': 1} -%}\
             {{ m.get('a') }}|{{ m.get('missing', 'd') }}|\
             {{ m.get('missing') is none }}|{{ 'x' is boolean }}|\
             {{ false is boolean }}|{{ [] is iterable }}|{{ none is iterable }}|\
             {{ {'k': 'v'} is mapping }}",
        );
        assert_eq!(rendered, "1|d|True|False|True|True|False|True");
        let items = render(
            "{%- set m = {'a': 1, 'b': 2} -%}\
             {%- for k, v in m.items() -%}{{ k }}={{ v }};{%- endfor -%}",
        );
        assert_eq!(items, "a=1;b=2;");

        let mut env = minijinja::Environment::new();
        install(&mut env);
        let template = env
            .template_from_str("{{ raise_exception('bad template state') }}")
            .expect("parse template");
        let error = template
            .render(minijinja::value::Value::UNDEFINED)
            .expect_err("raise_exception must fail rendering");
        assert!(error.to_string().contains("bad template state"));
    }
}
