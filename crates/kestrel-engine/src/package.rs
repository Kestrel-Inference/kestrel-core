// SPDX-License-Identifier: Apache-2.0

//! Engine adapter for loadable model packages implementing the Model Package
//! ABI v1. It converts host engine request/output types to the neutral ABI
//! types and maps package errors without exposing package internals.

use std::path::Path;

use kestrel_backend::{
    ModelCreateConfig, ModelEngine, ModelFinishReason, ModelGenerateRequest, ModelMediaItem,
    ModelPackage, ModelPackageMetadata, ModelThinkingBudget,
};

use crate::types::{
    EngineConfig, EngineError, ExpertOffloadStats, FinishReason, GenerateOutput, GenerateRequest,
    KvTierQuantMode, KvTierStats, SpecDecodeStats, StageBackend, validate_request_media,
};

pub struct PackageEngine {
    pub(crate) engine: ModelEngine,
    metadata: ModelPackageMetadata,
    _tiers: crate::tier_budget::Lease<'static>,
}

fn create_config(
    backend: &StageBackend,
    model_dir: &Path,
    config: &EngineConfig,
) -> ModelCreateConfig {
    ModelCreateConfig {
        model_dir: model_dir.to_path_buf(),
        backend_plugin_path: backend.plugin_path.clone(),
        device_index: backend.device_index,
        compute_dtype: config.compute_dtype,
        max_context: config.max_context,
        max_sequences: config.max_sequences,
        block_size: config.block_size,
        kv_blocks: config.kv_blocks_override,
        options: config.model_options.clone(),
    }
}

impl PackageEngine {
    pub fn load(
        package_path: &Path,
        backend: &StageBackend,
        model_dir: &Path,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        let package = ModelPackage::load(package_path)
            .map_err(|error| EngineError::Backend(error.to_string()))?;
        let metadata = package.metadata().clone();
        let mut create = create_config(backend, model_dir, &config);
        let tiers = crate::tier_budget::admit(&mut create.options)?;
        let engine = package
            .create_engine(&create)
            .map_err(|error| EngineError::Backend(error.to_string()))?;
        Ok(Self {
            engine,
            metadata,
            _tiers: tiers,
        })
    }

    pub fn metadata(&self) -> &ModelPackageMetadata {
        &self.metadata
    }

    pub fn generate(
        &mut self,
        requests: &[GenerateRequest],
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        let converted = convert_requests(requests)?;
        let outputs = self
            .engine
            .generate(&converted)
            .map_err(|error| EngineError::Backend(error.to_string()))?;
        convert_outputs(outputs, requests.len())
    }

    pub fn generate_batch(
        &mut self,
        requests: &[GenerateRequest],
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        self.generate(requests)
    }

    pub fn generate_batch_streaming<F>(
        &mut self,
        requests: &[GenerateRequest],
        on_token: F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        let converted = convert_requests(requests)?;
        let outputs = self
            .engine
            .generate_streaming(&converted, on_token)
            .map_err(|error| EngineError::Backend(error.to_string()))?;
        convert_outputs(outputs, requests.len())
    }

    pub fn spec_stats(&self) -> SpecDecodeStats {
        match self.engine.stats() {
            Ok(stats) => SpecDecodeStats {
                draft_rounds: stats.draft_rounds,
                draft_proposed: stats.draft_proposed,
                draft_accepted: stats.draft_accepted,
                verified_tokens: stats.verified_tokens,
                delivered_tokens: stats.delivered_tokens,
                trimmed_tokens: stats.trimmed_tokens,
            },
            Err(_) => SpecDecodeStats::default(),
        }
    }

    pub fn prefix_cache_stats(&self) -> Option<kestrel_kv::PrefixCacheStats> {
        let stats = self.engine.stats().ok()?;
        if !stats.prefix_cache_available {
            return None;
        }
        Some(kestrel_kv::PrefixCacheStats {
            hits: stats.prefix_hits,
            misses: stats.prefix_misses,
            cached_blocks: usize::try_from(stats.prefix_cached_blocks).ok()?,
            matched_tokens: stats.prefix_matched_tokens,
        })
    }

    pub fn prefix_cache_tier_metrics(&self) -> Option<kestrel_kv::HybridCacheTierMetrics> {
        let stats = self.engine.stats().ok()?;
        if !stats.prefix_cache_available {
            return None;
        }
        Some(kestrel_kv::HybridCacheTierMetrics {
            capacity: usize::try_from(stats.prefix_slot_capacity).ok()?,
            free_slots: usize::try_from(stats.prefix_free_slots).ok()?,
            endpoint_count: usize::try_from(stats.prefix_endpoint_count).ok()?,
            fork_count: usize::try_from(stats.prefix_fork_count).ok()?,
            periodic_count: usize::try_from(stats.prefix_periodic_count).ok()?,
            superseded_count: usize::try_from(stats.prefix_superseded_count).ok()?,
            periodic_reserve: usize::try_from(stats.prefix_periodic_reserve).ok()?,
            evictions: stats.prefix_evictions,
            eviction_policy: Default::default(),
            checkpoint_level: Default::default(),
        })
    }

    /// Cumulative routed-expert offload counters reported by the package, or
    /// `None` when offload is disabled or unavailable.
    pub fn expert_offload_stats(&self) -> Option<ExpertOffloadStats> {
        let stats = self.engine.stats().ok()?;
        if !stats.expert_offload_available {
            return None;
        }
        Some(ExpertOffloadStats {
            hits: stats.expert_hits,
            misses: stats.expert_misses,
            uploads: stats.expert_uploads,
            evictions: stats.expert_evictions,
            upload_bytes: stats.expert_upload_bytes,
            cpu_fallbacks: stats.expert_cpu_fallbacks,
            resident_slots: usize_saturated(stats.expert_resident_slots),
            max_slots: usize_saturated(stats.expert_max_slots),
        })
    }

    /// Cumulative tiered KV cache counters reported by the package, or `None`
    /// when tiered KV is disabled or unavailable.
    pub fn kv_tier_stats(&self) -> Option<KvTierStats> {
        let stats = self.engine.stats().ok()?;
        if !stats.kv_tier_available {
            return None;
        }
        let quant = u32::try_from(stats.kv_quant_mode)
            .ok()
            .and_then(KvTierQuantMode::from_code)
            .unwrap_or_default();
        Some(KvTierStats {
            page_reads: stats.kv_page_reads,
            page_writes: stats.kv_page_writes,
            cache_hits: stats.kv_cache_hits,
            cache_misses: stats.kv_cache_misses,
            evictions: stats.kv_evictions,
            staged_tokens: stats.kv_staged_tokens,
            attention_calls: stats.kv_attention_calls,
            quant,
        })
    }

    /// True when tiered host/SSD KV cache is active for the package engine.
    pub fn kv_tier_enabled(&self) -> bool {
        self.engine
            .stats()
            .is_ok_and(|stats| stats.kv_tier_available)
    }
}

fn usize_saturated(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

pub(crate) fn convert_requests(
    requests: &[GenerateRequest],
) -> Result<Vec<ModelGenerateRequest>, EngineError> {
    requests
        .iter()
        .enumerate()
        .map(|(index, request)| {
            request.sampling.validate_min_p(index)?;
            validate_request_media(request, index)?;
            let thinking_budget = match request.thinking_budget {
                Some(budget) => Some(ModelThinkingBudget {
                    max_tokens: u32::try_from(budget.max_tokens).map_err(|_| {
                        EngineError::InvalidArgument(format!(
                            "thinking_budget max_tokens {} does not fit in u32",
                            budget.max_tokens
                        ))
                    })?,
                    close_token: budget.close_token,
                }),
                None => None,
            };
            Ok(ModelGenerateRequest {
                prompt: request.prompt.clone(),
                max_new_tokens: request.max_new_tokens,
                temperature: request.sampling.temperature,
                top_p: request.sampling.top_p,
                top_k: request.sampling.top_k,
                min_p: request.sampling.min_p,
                seed: request.sampling.seed,
                stop_tokens: request.stop_tokens.clone(),
                session_id: request.session_id,
                thinking_budget,
                media: request
                    .media
                    .iter()
                    .map(|media| ModelMediaItem {
                        media_index: media.media_index,
                        kind: media.kind,
                        width: media.width,
                        height: media.height,
                        frame_count: media.frame_count,
                        content_hash: media.content_hash,
                        grid_t: media.grid_t,
                        grid_h: media.grid_h,
                        grid_w: media.grid_w,
                        token_offset: media.token_offset,
                        token_count: media.token_count,
                        pixels: media.pixels.clone(),
                        visual_token_positions: media.visual_token_positions.clone(),
                    })
                    .collect(),
            })
        })
        .collect()
}

fn convert_outputs(
    outputs: Vec<kestrel_backend::ModelGenerateOutput>,
    expected: usize,
) -> Result<Vec<GenerateOutput>, EngineError> {
    if outputs.len() != expected {
        return Err(EngineError::Backend(format!(
            "model package returned {} outputs for {expected} requests",
            outputs.len()
        )));
    }
    Ok(outputs
        .into_iter()
        .map(|output| GenerateOutput {
            tokens: output.tokens,
            finish_reason: match output.finish_reason {
                ModelFinishReason::Length => FinishReason::Length,
                ModelFinishReason::StopToken => FinishReason::StopToken,
            },
            cached_prompt_tokens: output.cached_prompt_tokens,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use kestrel_backend::ModelThinkingBudget;

    use super::{convert_requests, create_config};
    use crate::types::{
        EngineConfig, EngineError, GenerateRequest, RequestMedia, SamplingParams, StageBackend,
        ThinkingBudget,
    };

    fn request(session_id: u64, thinking_budget: Option<ThinkingBudget>) -> GenerateRequest {
        GenerateRequest {
            prompt: vec![1, 2],
            max_new_tokens: 4,
            sampling: SamplingParams::greedy(),
            stop_tokens: vec![9],
            session_id,
            thinking_budget,
            media: Vec::new(),
        }
    }

    fn config() -> EngineConfig {
        EngineConfig {
            max_context: 256,
            max_sequences: 4,
            block_size: 16,
            compute_dtype: Some(kestrel_backend_abi::KESTREL_DTYPE_F32),
            kv_blocks_override: Some(32),
            post_load_vram_reserve_bytes: 0,
            model_options: {
                let mut options = serde_json::Map::new();
                options.insert(
                    "prefillChunkTokens".to_string(),
                    serde_json::Value::from(512),
                );
                options
            },
        }
    }

    #[test]
    fn create_config_carries_backend_device_index_and_engine_fields() {
        let backend = StageBackend {
            plugin_path: PathBuf::from("plugin.dll"),
            device_index: 3,
        };
        let create = create_config(&backend, Path::new("model-dir"), &config());
        assert_eq!(create.model_dir, PathBuf::from("model-dir"));
        assert_eq!(create.backend_plugin_path, PathBuf::from("plugin.dll"));
        assert_eq!(create.device_index, 3);
        assert_eq!(
            create.compute_dtype,
            Some(kestrel_backend_abi::KESTREL_DTYPE_F32)
        );
        assert_eq!(create.max_context, 256);
        assert_eq!(create.max_sequences, 4);
        assert_eq!(create.block_size, 16);
        assert_eq!(create.kv_blocks, Some(32));
        assert_eq!(
            create.options.get("prefillChunkTokens"),
            Some(&serde_json::Value::from(512))
        );
    }

    #[test]
    fn convert_requests_carries_session_and_thinking_budget() {
        let converted = convert_requests(&[
            request(
                42,
                Some(ThinkingBudget {
                    max_tokens: 32,
                    close_token: 7,
                }),
            ),
            request(0, None),
        ])
        .expect("valid conversion");
        assert_eq!(converted.len(), 2);
        assert_eq!(converted[0].session_id, 42);
        assert_eq!(
            converted[0].thinking_budget,
            Some(ModelThinkingBudget {
                max_tokens: 32,
                close_token: 7,
            })
        );
        assert_eq!(converted[1].session_id, 0);
        assert_eq!(converted[1].thinking_budget, None);
    }

    #[test]
    fn convert_requests_carries_media_payloads_and_validates_spans() {
        let media = RequestMedia {
            media_index: 0,
            kind: 0,
            width: 1,
            height: 1,
            frame_count: 1,
            content_hash: 77,
            grid_t: 0,
            grid_h: 1,
            grid_w: 1,
            token_offset: 0,
            token_count: 2,
            pixels: vec![1, 2, 3],
            visual_token_positions: vec![1],
        };
        let mut req = request(0, None);
        req.media = vec![media.clone()];
        let converted = convert_requests(&[req.clone()]).expect("valid media conversion");
        assert_eq!(converted[0].media.len(), 1);
        let converted_media = &converted[0].media[0];
        assert_eq!(converted_media.media_index, 0);
        assert_eq!(converted_media.width, 1);
        assert_eq!(converted_media.content_hash, 77);
        assert_eq!(converted_media.pixels, vec![1, 2, 3]);
        assert_eq!(converted_media.visual_token_positions, vec![1]);

        let mut bad = req;
        bad.media[0].token_offset = 2;
        let error = convert_requests(&[bad]).expect_err("span overflow must fail");
        assert!(matches!(error, EngineError::InvalidArgument(_)));
    }

    #[test]
    fn convert_requests_rejects_thinking_budget_over_u32() {
        let Some(overflow) = usize::try_from(u64::from(u32::MAX) + 1).ok() else {
            return;
        };
        let error = convert_requests(&[request(
            1,
            Some(ThinkingBudget {
                max_tokens: overflow,
                close_token: 7,
            }),
        )])
        .expect_err("overflowing budget must fail");
        assert!(matches!(error, EngineError::InvalidArgument(_)));
    }
}
