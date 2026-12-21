// SPDX-License-Identifier: Apache-2.0

//! Model-provided generation defaults parsed from `generation_config.json`.

use std::path::Path;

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
    pub fn load(model_dir: &Path) -> Self {
        let path = model_dir.join(GENERATION_CONFIG_FILE);
        let Ok(bytes) = std::fs::read(&path) else {
            return Self::default();
        };
        let Ok(config) = serde_json::from_slice::<Value>(&bytes) else {
            return Self::default();
        };
        Self::from_json(&config)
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

#[cfg(test)]
mod tests {
    use super::GenerationDefaults;
    use serde_json::json;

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
}
