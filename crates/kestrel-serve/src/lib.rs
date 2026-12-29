// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

pub mod chat;
mod http;
pub mod media_decode;
pub mod media_parse;
mod metrics;
mod openai;
mod round_batch;
pub mod scheduler;
mod sse;
pub mod tokenizer;
mod worker;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use axum::Router;
use kestrel_engine::{EngineConfig, StageBackend};
use kestrel_model_protocol::{ModelInfo, ModelProtocol, ProtocolErrorKind};

pub use kestrel_chat::chat::{ChatMessage, ToolCall, ToolCallFunction, render_chat_prompt};
pub use kestrel_chat::defaults::GenerationDefaults;
pub use kestrel_chat::tokenizer::TokenizerWrapper;
pub use scheduler::{AdmissionWatermark, SchedulePolicy, SchedulerPolicyConfig};

use crate::http::AppState;
use crate::metrics::MetricsState;

/// Context fallback when no model window is available.
pub const DEFAULT_MAX_CONTEXT: usize = 2048;
const DEFAULT_MAX_SEQUENCES: usize = 8;
const DEFAULT_BLOCK_SIZE: usize = 16;
const DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES: u64 = 512 * 1024 * 1024;
const DEFAULT_MAX_BATCH: usize = 8;
const COUNTER_INITIAL_VALUE: u64 = 0;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub stage_backends: Vec<StageBackend>,
    pub model_dir: PathBuf,
    pub model_name: String,
    pub engine: EngineConfig,
    pub max_batch: usize,
    /// Waiting-queue scheduling policy (LPM or FCFS).
    pub schedule_policy: SchedulePolicy,
    /// Admission KV watermark conservativeness (finite, in 0.0..=4.0).
    pub schedule_conservativeness: f32,
    /// Optional loadable model package (Model Package ABI v1). When set,
    /// `stage_backends` must contain exactly one backend plugin.
    pub model_package: Option<PathBuf>,
    /// Optional API key required as `Authorization: Bearer` or `x-api-key`.
    pub api_key: Option<String>,
}

impl ServeConfig {
    pub fn new(
        plugin_path: impl Into<PathBuf>,
        model_dir: impl Into<PathBuf>,
        model_name: impl Into<String>,
    ) -> Self {
        let backend = StageBackend {
            plugin_path: plugin_path.into(),
            device_index: 0,
        };
        Self::with_stage_backends(
            vec![backend],
            model_dir,
            model_name,
            default_engine_config(),
            DEFAULT_MAX_BATCH,
        )
    }

    pub fn with_stage_backends(
        stage_backends: Vec<StageBackend>,
        model_dir: impl Into<PathBuf>,
        model_name: impl Into<String>,
        engine: EngineConfig,
        max_batch: usize,
    ) -> Self {
        Self {
            stage_backends,
            model_dir: model_dir.into(),
            model_name: model_name.into(),
            engine,
            max_batch,
            schedule_policy: SchedulePolicy::Lpm,
            schedule_conservativeness: scheduler::DEFAULT_SCHEDULE_CONSERVATIVENESS,
            model_package: None,
            api_key: None,
        }
    }

    pub fn with_model_package(mut self, package: Option<PathBuf>) -> Self {
        self.model_package = package;
        self
    }
}

fn default_engine_config() -> EngineConfig {
    EngineConfig {
        max_context: DEFAULT_MAX_CONTEXT,
        max_sequences: DEFAULT_MAX_SEQUENCES,
        block_size: DEFAULT_BLOCK_SIZE,
        compute_dtype: None,
        kv_blocks_override: None,
        post_load_vram_reserve_bytes: DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES,
        model_options: Default::default(),
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("invalid configuration: {0}")]
    Config(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("engine error: {0}")]
    Engine(String),
    #[error("bind error: {0}")]
    Bind(String),
}

impl From<kestrel_chat::ChatError> for ServeError {
    fn from(error: kestrel_chat::ChatError) -> Self {
        match error {
            kestrel_chat::ChatError::Config(message) => ServeError::Config(message),
            kestrel_chat::ChatError::Tokenizer(message) => ServeError::Tokenizer(message),
        }
    }
}

fn load_protocol(config: &ServeConfig) -> Result<Arc<dyn ModelProtocol>, ServeError> {
    if let Some(package_path) = &config.model_package {
        let package = kestrel_backend::ModelPackage::load(package_path).map_err(|error| {
            ServeError::Engine(format!("failed to load model package: {error}"))
        })?;
        let options = serde_json::Value::Object(config.engine.model_options.clone());
        let protocol = package
            .create_protocol(&config.model_dir, Some(&options))
            .map_err(|error| {
                ServeError::Engine(format!("failed to create model protocol: {error}"))
            })?;
        Ok(Arc::new(protocol))
    } else {
        let protocol =
            kestrel_chat::DenseProtocol::load(&config.model_dir).map_err(ServeError::from)?;
        Ok(Arc::new(protocol))
    }
}

fn protocol_info(protocol: &Arc<dyn ModelProtocol>) -> Result<ModelInfo, ServeError> {
    protocol.info().map_err(|error| match error.kind {
        ProtocolErrorKind::InvalidArgument => ServeError::Config(error.message),
        _ => ServeError::Engine(error.message),
    })
}

enum ContextPolicy {
    Configured,
    Model,
}

impl ContextPolicy {
    fn effective_context(self, configured: usize, declared: u64) -> usize {
        match usize::try_from(declared) {
            Ok(0) | Err(_) => configured,
            Ok(tokens) => match self {
                Self::Configured => configured.min(tokens),
                Self::Model => tokens,
            },
        }
    }
}

/// Starts the engine worker thread and returns the OpenAI-compatible router.
///
/// Requests enter an unbounded queue drained in batches of at most `max_batch`;
/// queue depth is not bounded and client disconnects do not cancel queued work.
pub fn build_router(config: ServeConfig) -> Result<Router, ServeError> {
    build_router_with_context(config, ContextPolicy::Configured)
}

fn build_router_with_context(
    mut config: ServeConfig,
    policy: ContextPolicy,
) -> Result<Router, ServeError> {
    validate_config(&config)?;
    let protocol = load_protocol(&config)?;
    let model_info = protocol_info(&protocol)?;
    let max_context =
        policy.effective_context(config.engine.max_context, model_info.context_length);
    config.engine.max_context = max_context;
    let model_name: Arc<str> = Arc::from(config.model_name.as_str());
    let scheduler =
        SchedulerPolicyConfig::new(config.schedule_policy, config.schedule_conservativeness)
            .map_err(ServeError::Config)?;
    let ServeConfig {
        stage_backends,
        model_dir,
        model_name: _,
        engine,
        max_batch,
        schedule_policy: _,
        schedule_conservativeness: _,
        model_package,
        api_key,
    } = config;
    let api_key: Option<Arc<str>> = api_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .map(Arc::from);

    let (service, receiver) = tokio::sync::mpsc::unbounded_channel();
    let (ready_sender, ready_receiver) = std::sync::mpsc::sync_channel(1);
    let metrics = MetricsState::new();
    let worker_metrics = metrics.clone();
    std::thread::Builder::new()
        .name("kestrel-engine-worker".to_string())
        .spawn(move || {
            worker::run(
                worker::EngineSource {
                    stage_backends,
                    model_package,
                    model_dir,
                    engine_config: engine,
                },
                worker::BatchPolicy {
                    max_batch,
                    scheduler,
                },
                worker_metrics,
                receiver,
                ready_sender,
            );
        })
        .map_err(|error| ServeError::Engine(format!("failed to spawn engine worker: {error}")))?;

    match ready_receiver.recv() {
        Ok(Ok(())) => {}
        Ok(Err(message)) => return Err(ServeError::Engine(message)),
        Err(_) => {
            return Err(ServeError::Engine(
                "engine worker exited before startup completed".to_string(),
            ));
        }
    }

    let state = AppState {
        service,
        protocol,
        model_info,
        model_name,
        max_context,
        metrics,
        counter: Arc::new(AtomicU64::new(COUNTER_INITIAL_VALUE)),
        api_key,
    };
    Ok(http::build_router_with_state(state))
}

pub async fn serve(config: ServeConfig, host: &str, port: u16) -> Result<(), ServeError> {
    listen(build_router(config)?, host, port).await
}

/// Uses the model's declared context window for both engine planning and HTTP
/// admission. The configured context is only a fallback for missing metadata.
pub async fn serve_with_model_context(
    config: ServeConfig,
    host: &str,
    port: u16,
) -> Result<(), ServeError> {
    let router = build_router_with_context(config, ContextPolicy::Model)?;
    listen(router, host, port).await
}

async fn listen(router: Router, host: &str, port: u16) -> Result<(), ServeError> {
    let listener = tokio::net::TcpListener::bind((host, port))
        .await
        .map_err(|error| ServeError::Bind(format!("failed to bind {host}:{port}: {error}")))?;
    tracing::info!("kestrel serve listening on {host}:{port}");
    axum::serve(listener, router)
        .await
        .map_err(|error| ServeError::Bind(error.to_string()))
}

fn validate_config(config: &ServeConfig) -> Result<(), ServeError> {
    if config.stage_backends.is_empty() {
        return Err(ServeError::Config(
            "at least one stage backend is required".to_string(),
        ));
    }
    if config.model_name.trim().is_empty() {
        return Err(ServeError::Config(
            "model_name must not be empty".to_string(),
        ));
    }
    if config.max_batch == 0 {
        return Err(ServeError::Config(
            "max_batch must be at least 1".to_string(),
        ));
    }
    if config.model_package.is_some() && config.stage_backends.len() != 1 {
        return Err(ServeError::Config(
            "model packages support exactly one backend stage".to_string(),
        ));
    }
    if config
        .api_key
        .as_deref()
        .is_some_and(|key| key.trim().is_empty())
    {
        return Err(ServeError::Config(
            "api_key must not be blank when set".to_string(),
        ));
    }
    SchedulerPolicyConfig::validate_conservativeness(config.schedule_conservativeness)
        .map_err(ServeError::Config)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn effective_window_respects_both_limits() {
        assert_eq!(
            super::ContextPolicy::Configured.effective_context(524_288, 1_048_576),
            524_288
        );
        assert_eq!(
            super::ContextPolicy::Configured.effective_context(1_048_576, 524_288),
            524_288
        );
        assert_eq!(
            super::ContextPolicy::Configured.effective_context(524_288, 0),
            524_288
        );
    }

    #[test]
    fn automatic_window_uses_model_metadata_then_falls_back() {
        use super::{ContextPolicy::Model, DEFAULT_MAX_CONTEXT};
        assert_eq!(
            Model.effective_context(DEFAULT_MAX_CONTEXT, 1_048_576),
            1_048_576
        );
        assert_eq!(Model.effective_context(DEFAULT_MAX_CONTEXT, 0), 2048);
        assert_eq!(Model.effective_context(DEFAULT_MAX_CONTEXT, 1024), 1024);
    }

    use std::path::PathBuf;

    use kestrel_engine::{EngineConfig, StageBackend};

    use super::{SchedulePolicy, ServeConfig, ServeError, build_router};
    use crate::tokenizer::test_fixture::TestModelDir;

    #[test]
    fn serve_config_new_sets_kestrel_defaults_and_single_stage_backend() {
        let config = ServeConfig::new("plugin.dll", "model-dir", "qwen2.5-0.5b");
        assert_eq!(
            config.stage_backends,
            vec![StageBackend {
                plugin_path: PathBuf::from("plugin.dll"),
                device_index: 0,
            }]
        );
        assert_eq!(config.model_dir, PathBuf::from("model-dir"));
        assert_eq!(config.model_name, "qwen2.5-0.5b");
        assert_eq!(config.engine.max_context, 2048);
        assert_eq!(config.engine.max_sequences, 8);
        assert_eq!(config.engine.block_size, 16);
        assert!(config.engine.compute_dtype.is_none());
        assert!(config.engine.kv_blocks_override.is_none());
        assert_eq!(
            config.engine.post_load_vram_reserve_bytes,
            512 * 1024 * 1024
        );
        assert!(config.engine.model_options.is_empty());
        assert_eq!(config.max_batch, 8);
        assert_eq!(config.schedule_policy, SchedulePolicy::Lpm);
        assert_eq!(config.schedule_conservativeness, 1.0);
    }

    #[test]
    fn serve_config_with_stage_backends_keeps_explicit_fields() {
        let backends = vec![
            StageBackend {
                plugin_path: PathBuf::from("stage-a.dll"),
                device_index: 0,
            },
            StageBackend {
                plugin_path: PathBuf::from("stage-b.dll"),
                device_index: 1,
            },
        ];
        let mut model_options = serde_json::Map::new();
        model_options.insert(
            "quant".to_string(),
            serde_json::Value::String("w4".to_string()),
        );
        let engine = EngineConfig {
            max_context: 128,
            max_sequences: 4,
            block_size: 8,
            compute_dtype: Some(kestrel_backend_abi::KESTREL_DTYPE_F32),
            kv_blocks_override: Some(16),
            post_load_vram_reserve_bytes: 512 * 1024 * 1024,
            model_options,
        };
        let config = ServeConfig::with_stage_backends(
            backends.clone(),
            "model-dir",
            "model-name",
            engine.clone(),
            3,
        );
        assert_eq!(config.stage_backends, backends);
        assert_eq!(config.model_dir, PathBuf::from("model-dir"));
        assert_eq!(config.model_name, "model-name");
        assert_eq!(config.engine, engine);
        assert_eq!(config.max_batch, 3);
        assert_eq!(config.schedule_policy, SchedulePolicy::Lpm);
        assert_eq!(config.schedule_conservativeness, 1.0);
    }

    #[test]
    fn build_router_rejects_invalid_serve_config() {
        let config = ServeConfig {
            max_batch: 0,
            ..ServeConfig::new("plugin", "model", "model-name")
        };
        let error = build_router(config).expect_err("zero max_batch must fail");
        assert!(matches!(error, ServeError::Config(_)));

        let config = ServeConfig::new("plugin", "model", "   ");
        let error = build_router(config).expect_err("blank model_name must fail");
        assert!(matches!(error, ServeError::Config(_)));

        let config = ServeConfig {
            api_key: Some("   ".to_string()),
            ..ServeConfig::new("plugin", "model", "model-name")
        };
        let error = build_router(config).expect_err("blank api_key must fail");
        assert!(matches!(error, ServeError::Config(_)));

        for invalid in [f32::NAN, -0.5, 4.5] {
            let config = ServeConfig {
                schedule_conservativeness: invalid,
                ..ServeConfig::new("plugin", "model", "model-name")
            };
            let error = build_router(config).expect_err("invalid conservativeness must fail");
            assert!(matches!(error, ServeError::Config(_)));
        }
    }

    #[test]
    fn build_router_rejects_empty_stage_backends() {
        let directory = TestModelDir::with_tokenizer();
        let config = ServeConfig {
            stage_backends: Vec::new(),
            ..ServeConfig::new("plugin", directory.path(), "model-name")
        };
        let error = build_router(config).expect_err("empty stage_backends must fail");
        assert!(matches!(error, ServeError::Config(_)));
    }

    #[test]
    fn build_router_reports_missing_tokenizer() {
        let directory = TestModelDir::empty();
        let config = ServeConfig::new("plugin", directory.path(), "model-name");
        let error = build_router(config).expect_err("missing tokenizer must fail");
        assert!(matches!(error, ServeError::Tokenizer(_)));
    }

    #[test]
    fn build_router_reports_missing_model_package() {
        let directory = TestModelDir::with_tokenizer();
        let config = ServeConfig::new("plugin", directory.path(), "model-name")
            .with_model_package(Some(PathBuf::from("missing-model-package")));
        let error = build_router(config).expect_err("missing package must fail");
        assert!(matches!(error, ServeError::Engine(_)));
    }

    #[test]
    fn build_router_rejects_model_package_with_multiple_stages() {
        let directory = TestModelDir::with_tokenizer();
        let config = ServeConfig {
            stage_backends: vec![
                StageBackend {
                    plugin_path: PathBuf::from("plugin-a"),
                    device_index: 0,
                },
                StageBackend {
                    plugin_path: PathBuf::from("plugin-b"),
                    device_index: 1,
                },
            ],
            ..ServeConfig::new("plugin", directory.path(), "model-name")
        }
        .with_model_package(Some(PathBuf::from("package")));
        let error = build_router(config).expect_err("multiple stages with package must fail");
        assert!(matches!(error, ServeError::Config(_)));
    }

    #[test]
    fn build_router_returns_engine_load_error_from_worker() {
        let directory = TestModelDir::with_tokenizer();
        let config = ServeConfig::new("missing-plugin", directory.path(), "model-name");
        let error = build_router(config).expect_err("missing model config must fail engine load");
        assert!(matches!(error, ServeError::Engine(_)));
    }
}
