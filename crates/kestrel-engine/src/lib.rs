// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

use std::path::Path;

use kestrel_kv::PagedKvPool;

pub mod batch;
pub mod decode_graph;
pub mod delivery;
mod engine;
pub mod offload_env;
mod package;
mod package_round;
pub mod prefix_cache;
pub mod sampling;
pub mod spec_sampling;
pub mod taps;
pub mod thinking;
mod tier_budget;
mod transfer;
pub mod types;
pub mod vram;

pub use engine::{
    Engine, backend_error, validate_engine_config, validate_runtime_limits, validate_stage_plan,
};
pub use kestrel_kv::{
    HybridCacheTierMetrics, HybridCheckpointLevel, PrefixCacheStats, RadixEvictionPolicy,
};
pub use package::PackageEngine;
pub use package_round::RoundAdmitWindow;
pub use types::{
    EngineConfig, EngineError, ExpertOffloadStats, FinishReason, GenerateOutput, GenerateRequest,
    KvTierQuantMode, KvTierStats, MEDIA_KIND_AUDIO, MEDIA_KIND_IMAGE, MEDIA_KIND_VIDEO,
    RequestMedia, SamplingParams, SpecDecodeStats, StageBackend, ThinkingBudget,
    validate_request_media,
};

/// Neutral snapshot of the KV block capacity currently visible to the host.
///
/// Backend plugins and model packages expose this through their own engine
/// implementations; the host scheduler only reasons about block counts and
/// block size, never backend-specific layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCapacity {
    pub free_blocks: usize,
    pub total_blocks: usize,
    pub block_size: usize,
}

/// Minimum free/total block counts across stage pools (`(0, 0)` when empty).
pub(crate) fn conservative_kv_capacity(
    block_size: usize,
    mut pools: impl Iterator<Item = (usize, usize)>,
) -> KvCapacity {
    let (mut free_blocks, mut total_blocks) = pools.next().unwrap_or((0, 0));
    for (free, total) in pools {
        free_blocks = free_blocks.min(free);
        total_blocks = total_blocks.min(total);
    }
    KvCapacity {
        free_blocks,
        total_blocks,
        block_size,
    }
}

/// Minimum matched prefixes across stages (`0` when empty).
pub(crate) fn min_stage_prefix_tokens(mut tokens: impl Iterator<Item = usize>) -> usize {
    tokens
        .next()
        .map_or(0, |first| tokens.fold(first, usize::min))
}

/// Capacity view of a single `PagedKvPool`.
pub fn pool_kv_capacity(pool: &PagedKvPool) -> KvCapacity {
    KvCapacity {
        free_blocks: pool.free_blocks(),
        total_blocks: pool.total_blocks(),
        block_size: pool.block_size(),
    }
}

/// Resident RadixCache prefix estimate for a prompt on a `PagedKvPool`.
pub fn pool_resident_prefix_tokens(pool: &PagedKvPool, prompt: &[u32]) -> usize {
    let Ok(prompt_i32) = batch::prompt_to_i32(prompt) else {
        return 0;
    };
    pool.match_prompt_prefix_blocks(&prompt_i32)
        .saturating_mul(pool.block_size())
}

pub enum LoadedEngine {
    Dense(Box<Engine>),
    Package(Box<PackageEngine>),
}

impl LoadedEngine {
    pub fn load(
        plugin_path: &Path,
        model_dir: &Path,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        Self::load_with_device_index(plugin_path, 0, model_dir, config)
    }

    pub fn load_with_device_index(
        plugin_path: &Path,
        device_index: u32,
        model_dir: &Path,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        let backend = StageBackend {
            plugin_path: plugin_path.to_path_buf(),
            device_index,
        };
        Self::load_stages(&[backend], model_dir, config)
    }

    pub fn load_package(
        package_path: &Path,
        backend: &StageBackend,
        model_dir: &Path,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        PackageEngine::load(package_path, backend, model_dir, config)
            .map(|engine| Self::Package(Box::new(engine)))
    }

    pub fn load_stages(
        backends: &[StageBackend],
        model_dir: &Path,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        Engine::load_stages(backends, model_dir, config).map(|engine| Self::Dense(Box::new(engine)))
    }

    pub fn generate(
        &mut self,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        match self {
            Self::Dense(engine) => engine.generate(prompts, max_new_tokens, sampling),
            Self::Package(_) => Err(EngineError::Unsupported(
                "prompt-list generate is not supported by model packages; use generate_batch"
                    .to_string(),
            )),
        }
    }

    pub fn generate_batch(
        &mut self,
        requests: &[GenerateRequest],
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        match self {
            Self::Dense(engine) => engine.generate_batch(requests),
            Self::Package(engine) => engine.generate_batch(requests),
        }
    }

    pub fn generate_batch_streaming<F>(
        &mut self,
        requests: &[GenerateRequest],
        on_token: F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        match self {
            Self::Dense(engine) => engine.generate_batch_streaming(requests, on_token),
            Self::Package(engine) => engine.generate_batch_streaming(requests, on_token),
        }
    }

    /// True when the engine can admit requests at round boundaries while a
    /// batch is running (model packages implementing ABI minor 1).
    pub fn supports_round_admission(&self) -> bool {
        match self {
            Self::Dense(_) => false,
            Self::Package(engine) => engine.supports_round_admission(),
        }
    }

    /// Runs a round-admission batch over `capacity` entry slots; see
    /// [`PackageEngine::generate_batch_round`]. Dense engines fall back to one
    /// batch: `admit` is never called after the initial requests.
    pub fn generate_batch_round(
        &mut self,
        capacity: usize,
        requests: &[GenerateRequest],
        admit: package_round::RoundAdmitFn<'_>,
        on_token: package_round::RoundTokenFn<'_>,
        on_finish: package_round::RoundFinishFn<'_>,
    ) -> Result<(), EngineError> {
        match self {
            Self::Package(engine) => {
                engine.generate_batch_round(capacity, requests, admit, on_token, on_finish)
            }
            Self::Dense(_) => {
                let _ = (capacity, admit);
                let outputs = self.generate_batch_streaming(requests, |index, token| {
                    on_token(index, token);
                })?;
                for (entry, output) in outputs.into_iter().enumerate() {
                    on_finish(entry, output);
                }
                Ok(())
            }
        }
    }

    pub fn spec_stats(&self) -> SpecDecodeStats {
        match self {
            Self::Dense(_) => SpecDecodeStats::default(),
            Self::Package(engine) => engine.spec_stats(),
        }
    }

    /// Cumulative routed-expert offload counters for engines that support
    /// tiered host offload, or `None` when offload is disabled or unavailable.
    pub fn expert_offload_stats(&self) -> Option<ExpertOffloadStats> {
        match self {
            Self::Dense(_) => None,
            Self::Package(engine) => engine.expert_offload_stats(),
        }
    }

    /// Cumulative tiered KV cache counters for engines that support host/SSD
    /// KV tiers, or `None` when tiered KV is disabled or unavailable.
    pub fn kv_tier_stats(&self) -> Option<KvTierStats> {
        match self {
            Self::Dense(_) => None,
            Self::Package(engine) => engine.kv_tier_stats(),
        }
    }

    /// True when tiered host/SSD KV cache is active for the loaded engine.
    pub fn kv_tier_enabled(&self) -> bool {
        match self {
            Self::Dense(_) => false,
            Self::Package(engine) => engine.kv_tier_enabled(),
        }
    }

    pub fn prefix_cache_stats(&self) -> Option<PrefixCacheStats> {
        match self {
            Self::Dense(_) => None,
            Self::Package(engine) => engine.prefix_cache_stats(),
        }
    }

    pub fn prefix_cache_tier_metrics(&self) -> Option<HybridCacheTierMetrics> {
        match self {
            Self::Dense(_) => None,
            Self::Package(engine) => engine.prefix_cache_tier_metrics(),
        }
    }

    /// Returns the current KV pool capacity, or `None` when the engine does
    /// not expose its KV pool (model packages).
    pub fn kv_capacity(&self) -> Option<KvCapacity> {
        match self {
            Self::Dense(engine) => Some(engine.kv_capacity()),
            Self::Package(_) => None,
        }
    }

    /// Estimates how many prompt prefix tokens are already resident in the
    /// engine's prefix cache (`0` when unavailable or the prompt is invalid).
    pub fn resident_prefix_tokens(&self, prompt: &[u32]) -> usize {
        match self {
            Self::Dense(engine) => engine.resident_prefix_tokens(prompt),
            Self::Package(_) => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{
        KvCapacity, LoadedEngine, conservative_kv_capacity, min_stage_prefix_tokens,
        pool_kv_capacity, pool_resident_prefix_tokens,
    };
    use crate::types::{EngineConfig, EngineError, StageBackend};
    use kestrel_kv::PagedKvPool;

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
                "kestrel-engine-loaded-test-{}-{nanos}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temporary directory");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn engine_config() -> EngineConfig {
        EngineConfig {
            post_load_vram_reserve_bytes: 0,
            max_context: 128,
            max_sequences: 2,
            block_size: 16,
            compute_dtype: Some(kestrel_backend_abi::KESTREL_DTYPE_F32),
            kv_blocks_override: Some(64),
            model_options: Default::default(),
        }
    }

    #[test]
    fn conservative_kv_capacity_uses_minimum_across_stage_pools() {
        let capacity = conservative_kv_capacity(16, [(12, 64), (4, 32)].into_iter());
        assert_eq!(
            capacity,
            KvCapacity {
                free_blocks: 4,
                total_blocks: 32,
                block_size: 16,
            }
        );
        assert_eq!(
            conservative_kv_capacity(8, std::iter::empty()),
            KvCapacity {
                free_blocks: 0,
                total_blocks: 0,
                block_size: 8,
            }
        );
    }

    #[test]
    fn min_stage_prefix_tokens_takes_minimum_or_zero_without_stages() {
        assert_eq!(min_stage_prefix_tokens(std::iter::empty()), 0);
        assert_eq!(min_stage_prefix_tokens([24, 12, 48].into_iter()), 12);
    }

    #[test]
    fn pool_kv_capacity_and_resident_prefix_reads_come_from_pool() {
        let mut pool = PagedKvPool::new(16, 4, true);
        let expected = KvCapacity {
            free_blocks: 16,
            total_blocks: 16,
            block_size: 4,
        };
        assert_eq!(pool_kv_capacity(&pool), expected);
        let cached_tokens: Vec<i32> = (0..12).collect();
        pool.register_sequence_with_limit(1, &cached_tokens, 0)
            .expect("register warm sequence");
        pool.append_slots(1, cached_tokens.len())
            .expect("allocate warm sequence");
        pool.commit_prefix_blocks(1, &cached_tokens);
        pool.free_sequence(1);
        let prompt: Vec<u32> = (0..14).map(|token| token as u32).collect();
        assert_eq!(pool_resident_prefix_tokens(&pool, &prompt), 12);
        assert_eq!(pool_resident_prefix_tokens(&pool, &[0, u32::MAX]), 0);
        assert_eq!(pool_kv_capacity(&pool), expected);
    }

    #[test]
    fn loaded_engine_missing_config_keeps_dense_model_error() {
        let directory = TempDir::new();
        let error = match LoadedEngine::load(
            Path::new("missing-plugin"),
            directory.path(),
            engine_config(),
        ) {
            Ok(_) => panic!("missing config must fail"),
            Err(error) => error,
        };
        assert!(matches!(error, EngineError::Model(_)));
    }

    #[test]
    fn dense_load_stages_validates_limits_before_backends() {
        let backends = [StageBackend {
            plugin_path: PathBuf::from("unused-a"),
            device_index: 0,
        }];
        let mut config = engine_config();
        config.block_size = 0;
        let error =
            match LoadedEngine::load_stages(&backends, Path::new("unused-model-dir"), config) {
                Ok(_) => panic!("zero block size must fail"),
                Err(error) => error,
            };
        assert!(matches!(error, EngineError::InvalidArgument(_)));
        assert!(error.to_string().contains("block_size"));
    }
}
