// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{ArgAction, Args, Parser, Subcommand};
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use serde_json::{Map, Value};

pub(crate) struct EngineCapacity {
    pub(crate) max_context: usize,
    pub(crate) max_sequences: usize,
    pub(crate) block_size: usize,
    pub(crate) kv_blocks: Option<usize>,
    pub(crate) vram_reserve_mb: Option<u64>,
}

#[derive(Debug, Parser)]
#[command(name = "kestrel", version, about = "Kestrel inference CLI")]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Commands,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Commands {
    /// Run backend plugin conformance checks.
    Conformance(ConformanceArgs),
    /// Inspect a backend plugin and its devices.
    Doctor(DoctorArgs),
    /// Generate tokens from a dense model.
    Generate(GenerateArgs),
    /// Compute an execution plan for a dense model.
    Plan(PlanArgs),
    /// Serve an OpenAI-compatible API for a dense model.
    Serve(ServeArgs),
}

#[derive(Debug, Clone, Args)]
pub(crate) struct DoctorArgs {
    /// Path to the backend plugin shared library, manifest, or plugin directory.
    #[arg(long, value_name = "PATH")]
    pub(crate) plugin: PathBuf,
    /// Print the doctor report as JSON.
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Clone, Args)]
pub(crate) struct PlanArgs {
    /// Path to the backend plugin shared library, manifest, or plugin directory.
    #[arg(long, value_name = "PATH")]
    pub(crate) plugin: PathBuf,
    /// Directory containing the model config and weights.
    #[arg(long, value_name = "DIR")]
    pub(crate) model: PathBuf,
    /// Number of pipeline stages; each stage targets the selected device.
    #[arg(long, default_value_t = 1)]
    pub(crate) stages: usize,
    /// Device index queried from the plugin.
    #[arg(long, default_value_t = 0)]
    pub(crate) device_index: u32,
    #[arg(long, default_value_t = 2048)]
    pub(crate) max_context: usize,
    #[arg(long, default_value_t = 8)]
    pub(crate) max_sequences: usize,
    #[arg(long, default_value_t = 16)]
    pub(crate) block_size: usize,
    /// Compute dtype: f32, f16, or bf16.
    #[arg(long, value_name = "DTYPE")]
    pub(crate) compute_dtype: Option<String>,
    /// Override the number of KV cache blocks per stage.
    #[arg(long)]
    pub(crate) kv_blocks: Option<usize>,
    /// Print the plan as JSON.
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Clone, Args)]
pub(crate) struct ConformanceArgs {
    /// Path to the backend plugin shared library.
    #[arg(long, value_name = "PATH")]
    pub(crate) plugin: PathBuf,
    /// Print the conformance report as JSON.
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Clone, Args)]
pub(crate) struct GenerateArgs {
    /// Path to the backend plugin shared library.
    #[arg(
        long,
        value_name = "PATH",
        conflicts_with = "stage_plugin",
        required_unless_present = "stage_plugin"
    )]
    pub(crate) plugin: Option<PathBuf>,
    /// Backend plugin for one pipeline stage as PATH or PATH@DEVICE_INDEX; repeatable.
    #[arg(long, value_name = "SPEC", conflicts_with = "plugin")]
    pub(crate) stage_plugin: Vec<String>,
    /// Device index queried from the plugin when using --plugin.
    #[arg(long, default_value_t = 0, conflicts_with = "stage_plugin")]
    pub(crate) device_index: u32,
    /// Directory containing the model config and weights.
    #[arg(long, value_name = "DIR")]
    pub(crate) model: PathBuf,
    /// Loadable model package manifest, directory, or library implementing the Model Package ABI.
    #[arg(long, value_name = "PATH")]
    pub(crate) model_package: Option<PathBuf>,
    /// Comma-separated prompt token IDs.
    #[arg(long, value_name = "IDS", required_unless_present = "prompt")]
    pub(crate) prompt_ids: Option<String>,
    /// Prompt text to encode with the model tokenizer.
    #[arg(long, value_name = "TEXT", conflicts_with = "prompt_ids")]
    pub(crate) prompt: Option<String>,
    /// Local image file to include with a text prompt; repeatable.
    #[arg(long = "image", value_name = "PATH", action = ArgAction::Append)]
    pub(crate) image: Vec<PathBuf>,
    /// Stop token ID; repeatable. Text prompts also stop at model stop token IDs.
    #[arg(long = "stop-token", value_name = "ID")]
    pub(crate) stop_tokens: Vec<u32>,
    /// Stream output as it is generated; token-ID prompts print one ID per line.
    #[arg(long)]
    pub(crate) stream: bool,
    /// Output limit. Defaults to the remaining context after tokenization.
    /// Raw IDs have no automatic stop tokens, so use --stop-token to stop early.
    #[arg(long)]
    pub(crate) max_new_tokens: Option<usize>,
    #[arg(long, default_value_t = 0.0)]
    pub(crate) temperature: f32,
    #[arg(long, default_value_t = 1.0)]
    pub(crate) top_p: f32,
    #[arg(long, default_value_t = 0)]
    pub(crate) top_k: u32,
    #[arg(long, default_value_t = 0.0)]
    pub(crate) min_p: f32,
    #[arg(long, default_value_t = 0)]
    pub(crate) seed: u64,
    /// Context budget, including the prompt. Defaults to the model window,
    /// or 256 tokens for raw IDs and models without context metadata.
    #[arg(long)]
    pub(crate) max_context: Option<usize>,
    #[arg(long, default_value_t = 1)]
    pub(crate) max_sequences: usize,
    #[arg(long, default_value_t = 16)]
    pub(crate) block_size: usize,
    /// Compute dtype: f32, f16, or bf16.
    #[arg(long, value_name = "DTYPE")]
    pub(crate) compute_dtype: Option<String>,
    /// Override the number of KV cache blocks.
    #[arg(long)]
    pub(crate) kv_blocks: Option<usize>,
    /// Minimum free VRAM after model load in MiB; 0 disables the post-load guard.
    /// Explicit values are forwarded as vramReserveBytes. Omit for package defaults.
    #[arg(long, value_name = "MB")]
    pub(crate) vram_reserve_mb: Option<u64>,
    /// Model package option as KEY=VALUE; repeatable. Values are forwarded as JSON strings.
    #[arg(long = "model-option", value_name = "KEY=VALUE", action = ArgAction::Append)]
    pub(crate) model_options: Vec<String>,
}

#[derive(Debug, Clone, Args)]
pub(crate) struct ServeArgs {
    /// Path to the backend plugin shared library.
    #[arg(
        long,
        value_name = "PATH",
        conflicts_with = "stage_plugin",
        required_unless_present = "stage_plugin"
    )]
    pub(crate) plugin: Option<PathBuf>,
    /// Backend plugin for one pipeline stage as PATH or PATH@DEVICE_INDEX; repeatable.
    #[arg(long, value_name = "SPEC", conflicts_with = "plugin")]
    pub(crate) stage_plugin: Vec<String>,
    /// Device index queried from the plugin when using --plugin.
    #[arg(long, default_value_t = 0, conflicts_with = "stage_plugin")]
    pub(crate) device_index: u32,
    /// Directory containing the model config and weights.
    #[arg(long, value_name = "DIR")]
    pub(crate) model: PathBuf,
    /// Loadable model package manifest, directory, or library implementing the Model Package ABI.
    #[arg(long, value_name = "PATH")]
    pub(crate) model_package: Option<PathBuf>,
    /// Model name reported by the API.
    #[arg(long, default_value = "kestrel")]
    pub(crate) name: String,
    #[arg(long, default_value = "127.0.0.1")]
    pub(crate) host: String,
    #[arg(long, default_value_t = 18000)]
    pub(crate) port: u16,
    /// Context budget per sequence. Defaults to the model window, or 2048
    /// tokens when the model does not declare a context length.
    #[arg(long)]
    pub(crate) max_context: Option<usize>,
    #[arg(long, default_value_t = 8)]
    pub(crate) max_sequences: usize,
    #[arg(long, default_value_t = 16)]
    pub(crate) block_size: usize,
    /// Compute dtype: f32, f16, or bf16.
    #[arg(long, value_name = "DTYPE")]
    pub(crate) compute_dtype: Option<String>,
    /// Override the number of KV cache blocks.
    #[arg(long)]
    pub(crate) kv_blocks: Option<usize>,
    /// Minimum free VRAM after model load in MiB; 0 disables the post-load guard.
    /// Explicit values are forwarded as vramReserveBytes. Omit for package defaults.
    #[arg(long, value_name = "MB")]
    pub(crate) vram_reserve_mb: Option<u64>,
    #[arg(long, default_value_t = 8)]
    pub(crate) max_batch: usize,
    /// Waiting-queue scheduling policy: lpm (longest prefix match) or fcfs.
    #[arg(long, value_name = "POLICY", default_value = "lpm")]
    pub(crate) schedule_policy: String,
    /// Admission KV watermark conservativeness in [0.0, 4.0]; 0 disables the reserve.
    #[arg(long, value_name = "FACTOR", default_value_t = 1.0)]
    pub(crate) schedule_conservativeness: f32,
    /// Optional API key required as `Authorization: Bearer` or `x-api-key`.
    #[arg(long, value_name = "KEY")]
    pub(crate) api_key: Option<String>,
    /// Model package option as KEY=VALUE; repeatable. Values are forwarded as JSON strings.
    #[arg(long = "model-option", value_name = "KEY=VALUE", action = ArgAction::Append)]
    pub(crate) model_options: Vec<String>,
}

pub(crate) fn parse_prompt_ids(value: &str) -> Result<Vec<u32>> {
    if value.trim().is_empty() {
        bail!("prompt ids must not be empty");
    }
    value
        .split(',')
        .map(|raw| {
            let token = raw.trim();
            if token.is_empty() {
                bail!("prompt ids must not contain empty entries");
            }
            token
                .parse::<u32>()
                .with_context(|| format!("invalid prompt id: {token}"))
        })
        .collect()
}

pub(crate) fn parse_dtype(value: &str) -> Result<u32> {
    match value {
        "f32" => Ok(KESTREL_DTYPE_F32),
        "f16" => Ok(KESTREL_DTYPE_F16),
        "bf16" => Ok(KESTREL_DTYPE_BF16),
        _ => bail!("unsupported compute dtype: {value} (expected f32, f16, or bf16)"),
    }
}

pub(crate) fn validate_positive(flag: &str, value: usize) -> Result<()> {
    if value == 0 {
        bail!("--{flag} must be greater than 0");
    }
    Ok(())
}

pub(crate) fn parse_schedule_policy(value: &str) -> Result<kestrel_serve::SchedulePolicy> {
    kestrel_serve::SchedulePolicy::parse_str(value)
}

pub(crate) fn vram_reserve_bytes(mb: u64) -> Result<u64> {
    let Some(bytes) = mb.checked_mul(1024 * 1024) else {
        bail!("--vram-reserve-mb value {mb} overflows bytes");
    };
    Ok(bytes)
}

/// Parses repeatable `--model-option KEY=VALUE` flags into a JSON object map.
///
/// Values are preserved verbatim as JSON strings; packages that accept
/// numbers or booleans parse them from the string form. Empty values are
/// allowed, empty keys and duplicate keys are rejected.
pub(crate) fn parse_model_options(values: &[String]) -> Result<Map<String, Value>> {
    let mut options = Map::new();
    for raw in values {
        let Some((key, value)) = raw.split_once('=') else {
            bail!("--model-option must be KEY=VALUE: {raw}");
        };
        if key.trim().is_empty() {
            bail!("--model-option key must not be empty: {raw}");
        }
        if options.contains_key(key) {
            bail!("duplicate --model-option key: {key}");
        }
        options.insert(key.to_string(), Value::String(value.to_string()));
    }
    Ok(options)
}

/// Builds the model-options map from `--model-option` flags plus the generic
/// post-load VRAM reserve budget forwarded as `vramReserveBytes` (in bytes).
pub(crate) fn build_model_options(
    model_options: &[String],
    vram_reserve_mb: Option<u64>,
) -> Result<Map<String, Value>> {
    let mut options = parse_model_options(model_options)?;
    if let Some(mb) = vram_reserve_mb {
        if options.contains_key("vramReserveBytes") {
            bail!("--vram-reserve-mb conflicts with --model-option vramReserveBytes");
        }
        options.insert(
            "vramReserveBytes".into(),
            Value::String(vram_reserve_bytes(mb)?.to_string()),
        );
    }
    Ok(options)
}

/// Builds the generic host engine configuration shared by generate and serve.
pub(crate) fn build_engine_config_from_parts(
    capacity: EngineCapacity,
    compute_dtype: Option<&str>,
    model_options: &[String],
) -> Result<kestrel_engine::EngineConfig> {
    let EngineCapacity {
        max_context,
        max_sequences,
        block_size,
        kv_blocks,
        vram_reserve_mb,
    } = capacity;

    let compute_dtype = compute_dtype.map(parse_dtype).transpose()?;
    let model_options = build_model_options(model_options, vram_reserve_mb)?;
    let post_load_vram_reserve_bytes = match model_options.get("vramReserveBytes") {
        Some(Value::String(raw)) => raw
            .parse::<u64>()
            .context("vramReserveBytes requires an unsigned byte count")?,
        Some(_) => bail!("invalid vramReserveBytes"),
        None => 512 << 20,
    };
    Ok(kestrel_engine::EngineConfig {
        max_context,
        max_sequences,
        block_size,
        compute_dtype,
        kv_blocks_override: kv_blocks,
        post_load_vram_reserve_bytes,
        model_options,
    })
}

#[cfg(test)]
mod tests;
