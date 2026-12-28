// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageBackend {
    pub plugin_path: PathBuf,
    pub device_index: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    pub max_context: usize,
    pub max_sequences: usize,
    pub block_size: usize,
    pub compute_dtype: Option<u32>,
    pub kv_blocks_override: Option<usize>,
    /// Minimum free device VRAM required after loading (`0` disables the guard).
    pub post_load_vram_reserve_bytes: u64,
    /// Model-package-specific options forwarded verbatim to `engine_create`.
    pub model_options: serde_json::Map<String, serde_json::Value>,
}

/// Cumulative routed-expert offload counters reported by model packages that
/// support tiered host offload.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExpertOffloadStats {
    pub hits: u64,
    pub misses: u64,
    pub uploads: u64,
    pub evictions: u64,
    pub upload_bytes: u64,
    pub cpu_fallbacks: u64,
    pub resident_slots: usize,
    pub max_slots: usize,
}

/// Storage quantization mode of tiered KV cache pages reported by model
/// packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvTierQuantMode {
    #[default]
    None,
    Int8,
    Fp8,
    W4,
}

impl KvTierQuantMode {
    pub fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Int8 => 1,
            Self::Fp8 => 2,
            Self::W4 => 3,
        }
    }

    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::Int8),
            2 => Some(Self::Fp8),
            3 => Some(Self::W4),
            _ => None,
        }
    }
}

/// Cumulative tiered KV cache counters reported by model packages that
/// support host/SSD KV tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvTierStats {
    pub page_reads: u64,
    pub page_writes: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    pub staged_tokens: u64,
    pub attention_calls: u64,
    pub quant: KvTierQuantMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u64,
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
        }
    }

    pub fn validate_min_p(&self, index: usize) -> Result<(), EngineError> {
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(EngineError::InvalidArgument(format!(
                "request {index} min_p {} must be finite in [0, 1]",
                self.min_p
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkingBudget {
    pub max_tokens: usize,
    pub close_token: u32,
}

pub const MEDIA_KIND_IMAGE: u32 = 0;
pub const MEDIA_KIND_VIDEO: u32 = 1;
pub const MEDIA_KIND_AUDIO: u32 = 2;

/// One media payload attached to a generation request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestMedia {
    pub media_index: u32,
    pub kind: u32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub content_hash: u64,
    pub grid_t: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub token_offset: u32,
    pub token_count: u32,
    pub pixels: Vec<u8>,
    pub visual_token_positions: Vec<u32>,
}

impl RequestMedia {
    pub fn validate(&self, request_index: usize, prompt_len: usize) -> Result<(), EngineError> {
        if self.kind > MEDIA_KIND_AUDIO {
            return Err(EngineError::InvalidArgument(format!(
                "request {request_index} media {} has invalid kind {}",
                self.media_index, self.kind
            )));
        }
        if self.width == 0 || self.height == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "request {request_index} media {} width and height must be positive",
                self.media_index
            )));
        }
        if self.frame_count == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "request {request_index} media {} frame_count must be at least 1",
                self.media_index
            )));
        }
        let expected = u64::from(self.frame_count)
            .checked_mul(u64::from(self.width))
            .and_then(|value| value.checked_mul(u64::from(self.height)))
            .and_then(|value| value.checked_mul(3))
            .ok_or_else(|| {
                EngineError::InvalidArgument(format!(
                    "request {request_index} media {} pixel byte size overflow",
                    self.media_index
                ))
            })?;
        if self.pixels.len() as u64 != expected {
            return Err(EngineError::InvalidArgument(format!(
                "request {request_index} media {} pixels length {} does not match {}x{}x{}x3={expected}",
                self.media_index,
                self.pixels.len(),
                self.frame_count,
                self.width,
                self.height
            )));
        }
        if self.token_count == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "request {request_index} media {} token_count must be positive",
                self.media_index
            )));
        }
        let end = u64::from(self.token_offset)
            .checked_add(u64::from(self.token_count))
            .ok_or_else(|| {
                EngineError::InvalidArgument(format!(
                    "request {request_index} media {} token span overflow",
                    self.media_index
                ))
            })?;
        if end > prompt_len as u64 {
            return Err(EngineError::InvalidArgument(format!(
                "request {request_index} media {} token span {end} exceeds prompt length {prompt_len}",
                self.media_index
            )));
        }
        if let Some(&position) = self
            .visual_token_positions
            .iter()
            .find(|&&position| u64::from(position) >= prompt_len as u64)
        {
            return Err(EngineError::InvalidArgument(format!(
                "request {request_index} media {} visual token position {position} exceeds prompt length {prompt_len}",
                self.media_index
            )));
        }
        if (self.grid_h == 0) != (self.grid_w == 0) {
            return Err(EngineError::InvalidArgument(format!(
                "request {request_index} media {} grid_h and grid_w must both be zero or positive",
                self.media_index
            )));
        }
        if self.grid_t != 0 && (self.grid_h == 0 || self.grid_w == 0) {
            return Err(EngineError::InvalidArgument(format!(
                "request {request_index} media {} grid_t requires positive grid_h and grid_w",
                self.media_index
            )));
        }
        Ok(())
    }
}

/// Validates every media item on one request (including unique media indices).
pub fn validate_request_media(request: &GenerateRequest, index: usize) -> Result<(), EngineError> {
    let mut seen = std::collections::HashSet::with_capacity(request.media.len());
    for media in &request.media {
        if !seen.insert(media.media_index) {
            return Err(EngineError::InvalidArgument(format!(
                "request {index} has duplicate media_index {}",
                media.media_index
            )));
        }
        media.validate(index, request.prompt.len())?;
    }
    Ok(())
}

/// Validates the single-sequence logits metadata produced by a model package
/// forward pass.
pub fn validate_single_logits(
    model_name: &str,
    rows: usize,
    logits_dtype: u32,
    compute_dtype: u32,
) -> Result<(), EngineError> {
    if rows != 1 {
        return Err(EngineError::Backend(format!(
            "{model_name} forward returned {rows} logit rows for 1 sequence"
        )));
    }
    if logits_dtype != compute_dtype {
        return Err(EngineError::Backend(format!(
            "{model_name} logits dtype {logits_dtype} does not match compute dtype {compute_dtype}"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    pub prompt: Vec<u32>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_tokens: Vec<u32>,
    /// Stable per-session identifier (`0` = none) used for prefix-cache
    /// session protection.
    pub session_id: u64,
    /// Optional forced closing-reasoning budget for prompts rendered with an
    /// open thinking tag.
    pub thinking_budget: Option<ThinkingBudget>,
    /// Optional multimodal media payloads (empty for text-only requests).
    pub media: Vec<RequestMedia>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Length,
    StopToken,
}

#[derive(Debug, Clone)]
pub struct GenerateOutput {
    pub tokens: Vec<u32>,
    pub finish_reason: FinishReason,
    /// Prompt tokens served from the prefix cache for this request
    /// (0 when the request had no prefix hit or the engine has no prefix cache).
    pub cached_prompt_tokens: usize,
}

impl PartialEq for GenerateOutput {
    /// Output parity is about the generated tokens and finish reason. The
    /// cached-prompt telemetry differs between cold and prefix-cached runs, so
    /// it is intentionally excluded from equality.
    fn eq(&self, other: &Self) -> bool {
        self.tokens == other.tokens && self.finish_reason == other.finish_reason
    }
}

impl Eq for GenerateOutput {}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecDecodeStats {
    pub draft_rounds: u64,
    pub draft_proposed: u64,
    pub draft_accepted: u64,
    pub verified_tokens: u64,
    pub delivered_tokens: u64,
    pub trimmed_tokens: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("plan error: {0}")]
    Plan(#[from] kestrel_plan::PlanError),
    #[error("model error: {0}")]
    Model(#[from] kestrel_models::ModelError),
    #[error("weight error: {0}")]
    Weight(#[from] kestrel_weights::WeightError),
    #[error("backend error: {0}")]
    Backend(String),
    #[error("kv cache error: {0}")]
    Kv(String),
}

#[cfg(test)]
mod tests {
    use super::{EngineError, RequestMedia, SamplingParams, validate_single_logits};

    #[test]
    fn greedy_sampling_params_are_deterministic() {
        let greedy = SamplingParams::greedy();
        assert_eq!(greedy.temperature, 0.0);
        assert_eq!(greedy.top_p, 1.0);
        assert_eq!(greedy.top_k, 0);
        assert_eq!(greedy.min_p, 0.0);
        assert_eq!(greedy.seed, 0);
    }

    #[test]
    fn request_media_validation_checks_shape_and_spans() {
        let valid = RequestMedia {
            media_index: 0,
            kind: 0,
            width: 2,
            height: 1,
            frame_count: 1,
            content_hash: 9,
            grid_t: 1,
            grid_h: 1,
            grid_w: 1,
            token_offset: 1,
            token_count: 3,
            pixels: vec![1, 2, 3, 4, 5, 6],
            visual_token_positions: vec![2],
        };
        valid.validate(0, 8).expect("valid media");

        let invalid_cases = [
            RequestMedia {
                kind: 3,
                ..valid.clone()
            },
            RequestMedia {
                width: 0,
                ..valid.clone()
            },
            RequestMedia {
                height: 0,
                ..valid.clone()
            },
            RequestMedia {
                frame_count: 0,
                ..valid.clone()
            },
            RequestMedia {
                pixels: vec![1, 2, 3],
                ..valid.clone()
            },
            RequestMedia {
                token_count: 0,
                ..valid.clone()
            },
            RequestMedia {
                token_offset: 6,
                token_count: 3,
                ..valid.clone()
            },
            RequestMedia {
                visual_token_positions: vec![8],
                ..valid.clone()
            },
            RequestMedia {
                grid_w: 0,
                ..valid.clone()
            },
            RequestMedia {
                grid_t: 1,
                grid_h: 0,
                grid_w: 0,
                ..valid.clone()
            },
        ];
        for bad in invalid_cases {
            assert!(bad.validate(0, 8).is_err());
        }
    }

    #[test]
    fn single_logits_validation_reports_row_and_dtype_mismatch() {
        assert!(validate_single_logits("Muse-Glimmer", 1, 2, 2).is_ok());
        assert!(validate_single_logits("Mistral 5", 1, 7, 7).is_ok());
        match validate_single_logits("Muse-Glimmer", 2, 2, 2) {
            Err(EngineError::Backend(message)) => assert_eq!(
                message,
                "Muse-Glimmer forward returned 2 logit rows for 1 sequence"
            ),
            other => panic!("expected backend row error, got {other:?}"),
        }
        match validate_single_logits("Mistral 5", 1, 1, 2) {
            Err(EngineError::Backend(message)) => assert_eq!(
                message,
                "Mistral 5 logits dtype 1 does not match compute dtype 2"
            ),
            other => panic!("expected backend dtype error, got {other:?}"),
        }
    }

    #[test]
    fn engine_error_display_includes_context() {
        assert_eq!(
            EngineError::InvalidArgument("bad prompt".to_string()).to_string(),
            "invalid argument: bad prompt"
        );
        assert_eq!(
            EngineError::Unsupported("two stages".to_string()).to_string(),
            "unsupported: two stages"
        );
        assert_eq!(
            EngineError::Plan(kestrel_plan::PlanError::InvalidArgument(
                "zero layers".to_string()
            ))
            .to_string(),
            "plan error: invalid argument: zero layers"
        );
        assert_eq!(
            EngineError::Backend("device lost".to_string()).to_string(),
            "backend error: device lost"
        );
        assert_eq!(
            EngineError::Kv("exhausted".to_string()).to_string(),
            "kv cache error: exhausted"
        );
    }
}
