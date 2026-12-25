// SPDX-License-Identifier: Apache-2.0

//! Model-provided generation defaults parsed from `generation_config.json`.

use std::path::Path;

use kestrel_model_protocol::GenerationDefaultsDto;
use serde_json::Value;

const GENERATION_CONFIG_FILE: &str = "generation_config.json";
const KEY_DO_SAMPLE: &str = "do_sample";
const KEY_TEMPERATURE: &str = "temperature";
const KEY_TOP_P: &str = "top_p";
const KEY_TOP_K: &str = "top_k";
const KEY_MIN_P: &str = "min_p";

/// Optional sampling defaults applied when an OpenAI request omits a field.
/// Repetition penalties and similar knobs are intentionally ignored
/// (documented boundary: temperature/top_p/top_k/min_p are mapped).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerationDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
}

fn sampling_value(raw: f64) -> Option<f32> {
    let rounded = raw as f32;
    (rounded.is_finite() && (raw == 0.0 || rounded != 0.0)).then_some(rounded)
}

impl GenerationDefaults {
    /// Loads defaults from `model_dir/generation_config.json`, returning
    /// `fallback` when the file is absent, unreadable, invalid JSON, or not a
    /// JSON object.
    pub fn load_or(model_dir: &Path, fallback: Self) -> Self {
        let path = model_dir.join(GENERATION_CONFIG_FILE);
        let Ok(bytes) = std::fs::read(&path) else {
            return fallback;
        };
        let Ok(config) = serde_json::from_slice::<Value>(&bytes) else {
            return fallback;
        };
        if config.is_object() {
            Self::from_json(&config)
        } else {
            fallback
        }
    }

    pub fn load(model_dir: &Path) -> Self {
        Self::load_or(model_dir, Self::default())
    }

    pub fn from_json(config: &Value) -> Self {
        let do_sample = config.get(KEY_DO_SAMPLE).and_then(Value::as_bool);
        if do_sample == Some(false) {
            return Self {
                temperature: Some(0.0),
                top_p: None,
                top_k: None,
                min_p: None,
            };
        }
        let temperature = config
            .get(KEY_TEMPERATURE)
            .and_then(Value::as_f64)
            .and_then(sampling_value)
            .filter(|v| *v >= 0.0);
        let probability = |key: &str| {
            let value = config.get(key)?;
            let raw = value.as_f64()?;
            if raw > 0.0 && raw <= 1.0 {
                sampling_value(raw)
            } else {
                None
            }
        };
        let top_p = probability(KEY_TOP_P);
        let top_k = config
            .get(KEY_TOP_K)
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok());
        let min_p = probability(KEY_MIN_P);
        Self {
            temperature,
            top_p,
            top_k,
            min_p,
        }
    }

    /// Fills omitted sampling fields from model defaults. Explicit request
    /// values always win, and the combined result is validated afterward.
    pub fn apply_to_sampling(
        &self,
        temperature: &mut Option<f32>,
        top_p: &mut Option<f32>,
        top_k: &mut Option<u32>,
        min_p: &mut Option<f32>,
    ) {
        if temperature.is_none() {
            *temperature = self.temperature;
        }
        if top_p.is_none() {
            *top_p = self.top_p;
        }
        if top_k.is_none() {
            *top_k = self.top_k;
        }
        if min_p.is_none() {
            *min_p = self.min_p;
        }
    }
}

impl From<&GenerationDefaults> for GenerationDefaultsDto {
    fn from(defaults: &GenerationDefaults) -> Self {
        Self {
            temperature: defaults.temperature,
            top_p: defaults.top_p,
            top_k: defaults.top_k,
            min_p: defaults.min_p,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use kestrel_model_protocol::GenerationDefaultsDto;
    use serde_json::json;

    use super::{GENERATION_CONFIG_FILE, GenerationDefaults};

    static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "kestrel-chat-defaults-test-{}-{nanos}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temporary directory");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn write_config(&self, contents: &str) {
            fs::write(self.path.join(GENERATION_CONFIG_FILE), contents)
                .expect("write generation config");
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn fallback_defaults() -> GenerationDefaults {
        GenerationDefaults {
            temperature: Some(0.9),
            top_p: Some(0.8),
            top_k: Some(7),
            min_p: Some(0.3),
        }
    }

    fn apply(
        defaults: &GenerationDefaults,
        temperature: &mut Option<f32>,
        top_p: &mut Option<f32>,
        top_k: &mut Option<u32>,
        min_p: &mut Option<f32>,
    ) {
        defaults.apply_to_sampling(temperature, top_p, top_k, min_p);
    }

    #[test]
    fn loads_sampling_defaults_from_generation_config() {
        let defaults = GenerationDefaults::from_json(&json!({
            "do_sample": true,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.05,
            "repetition_penalty": 1.1
        }));
        assert_eq!(defaults.temperature, Some(0.6));
        assert_eq!(defaults.top_p, Some(0.95));
        assert_eq!(defaults.top_k, Some(20));
        assert_eq!(defaults.min_p, Some(0.05));
    }

    #[test]
    fn do_sample_false_forces_greedy_defaults() {
        let defaults = GenerationDefaults::from_json(&json!({
            "do_sample": false,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 30,
            "min_p": 0.05
        }));
        assert_eq!(defaults.temperature, Some(0.0));
        assert_eq!(defaults.top_p, None);
        assert_eq!(defaults.top_k, None);
        assert_eq!(defaults.min_p, None);
    }

    #[test]
    fn rejects_defaults_outside_sampling_precision() {
        let defaults = GenerationDefaults::from_json(&json!({
            "temperature": 1e100, "min_p": 1e-100, "top_p": 1e-100,
        }));
        assert_eq!(defaults, GenerationDefaults::default());
        assert_eq!(
            GenerationDefaults::from_json(&json!({"temperature": 1e-100})).temperature,
            None
        );
    }

    #[test]
    fn invalid_values_are_ignored() {
        let defaults = GenerationDefaults::from_json(&json!({
            "temperature": -1.0,
            "top_p": 2.0,
            "top_k": -5,
            "min_p": 0.0
        }));
        assert_eq!(defaults, GenerationDefaults::default());
        let defaults = GenerationDefaults::from_json(&json!({"min_p": 1.5}));
        assert_eq!(defaults.min_p, None);
    }

    #[test]
    fn apply_to_fills_omitted_fields_and_keeps_explicit_request_values() {
        let defaults = GenerationDefaults::from_json(&json!({
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.05
        }));
        let (mut temperature, mut top_p, mut top_k, mut min_p) = (None, None, None, None);
        apply(
            &defaults,
            &mut temperature,
            &mut top_p,
            &mut top_k,
            &mut min_p,
        );
        assert_eq!(temperature, Some(0.6));
        assert_eq!(top_p, Some(0.95));
        assert_eq!(top_k, Some(20));
        assert_eq!(min_p, Some(0.05));

        let (mut temperature, mut top_p, mut top_k, mut min_p) =
            (Some(1.0), None, Some(5), Some(0.2));
        apply(
            &defaults,
            &mut temperature,
            &mut top_p,
            &mut top_k,
            &mut min_p,
        );
        assert_eq!(temperature, Some(1.0));
        assert_eq!(top_p, Some(0.95));
        assert_eq!(top_k, Some(5));
        assert_eq!(min_p, Some(0.2));
    }

    #[test]
    fn do_sample_false_defaults_are_greedy_unless_explicitly_overridden() {
        let defaults = GenerationDefaults::from_json(&json!({"do_sample": false}));
        let (mut temperature, mut top_p, mut top_k, mut min_p) = (None, None, None, None);
        apply(
            &defaults,
            &mut temperature,
            &mut top_p,
            &mut top_k,
            &mut min_p,
        );
        assert_eq!(temperature, Some(0.0));
        assert_eq!(top_p, None);
        assert_eq!(top_k, None);
        assert_eq!(min_p, None);

        let (mut temperature, mut top_p, mut top_k, mut min_p) = (Some(0.7), None, None, Some(0.1));
        apply(
            &defaults,
            &mut temperature,
            &mut top_p,
            &mut top_k,
            &mut min_p,
        );
        assert_eq!(temperature, Some(0.7));
        assert_eq!(min_p, Some(0.1));
    }

    #[test]
    fn load_or_returns_fallback_when_config_is_missing_or_invalid() {
        let directory = TempDir::new();
        assert_eq!(
            GenerationDefaults::load_or(directory.path(), fallback_defaults()),
            fallback_defaults()
        );

        directory.write_config("{ not valid json");
        assert_eq!(
            GenerationDefaults::load_or(directory.path(), fallback_defaults()),
            fallback_defaults()
        );

        for contents in ["[]", "null", "\"defaults\"", "42"] {
            directory.write_config(contents);
            assert_eq!(
                GenerationDefaults::load_or(directory.path(), fallback_defaults()),
                fallback_defaults()
            );
        }
    }

    #[test]
    fn load_or_prefers_valid_object_config_over_fallback() {
        let directory = TempDir::new();
        directory.write_config(
            r#"{
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.05
            }"#,
        );
        let loaded = GenerationDefaults::load_or(directory.path(), fallback_defaults());
        assert_eq!(loaded.temperature, Some(0.6));
        assert_eq!(loaded.top_p, Some(0.95));
        assert_eq!(loaded.top_k, Some(20));
        assert_eq!(loaded.min_p, Some(0.05));
        assert_ne!(loaded, fallback_defaults());
    }

    #[test]
    fn load_keeps_default_fallback_for_non_object_config() {
        let directory = TempDir::new();
        directory.write_config("[1, 2, 3]");
        assert_eq!(
            GenerationDefaults::load(directory.path()),
            GenerationDefaults::default()
        );
    }

    #[test]
    fn converts_generation_defaults_to_protocol_dto() {
        let defaults = GenerationDefaults {
            temperature: Some(0.6),
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: Some(0.05),
        };
        let dto = GenerationDefaultsDto::from(&defaults);
        assert_eq!(dto.temperature, Some(0.6));
        assert_eq!(dto.top_p, Some(0.95));
        assert_eq!(dto.top_k, Some(20));
        assert_eq!(dto.min_p, Some(0.05));
        assert_eq!(
            dto,
            GenerationDefaultsDto {
                temperature: Some(0.6),
                top_p: Some(0.95),
                top_k: Some(20),
                min_p: Some(0.05),
            }
        );

        let empty = GenerationDefaultsDto::from(&GenerationDefaults::default());
        assert_eq!(empty, GenerationDefaultsDto::default());
    }
}
