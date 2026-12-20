// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;

use anyhow::{Context, Result, bail};
use kestrel_backend::{DeviceCaps, Plugin};
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_models::DenseConfig;
use kestrel_plan::{
    DeviceCandidate, ExecutionPlan, PlanModel, PlanRequest, StagePlan, plan_execution,
};
use kestrel_weights::WeightReader;
use serde::Serialize;

use crate::cli_args::{PlanArgs, parse_dtype, validate_positive};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct StageView {
    pub stage_index: usize,
    pub plugin_id: String,
    pub device_index: u32,
    pub start_layer: usize,
    pub end_layer: usize,
    pub compute_dtype: String,
    pub kv_dtype: String,
    pub num_kv_blocks: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PlanView {
    pub pipeline_size: usize,
    pub block_size: usize,
    pub max_context: usize,
    pub max_sequences: usize,
    pub stages: Vec<StageView>,
}

impl From<&ExecutionPlan> for PlanView {
    fn from(plan: &ExecutionPlan) -> Self {
        Self {
            pipeline_size: plan.pipeline_size(),
            block_size: plan.block_size,
            max_context: plan.max_context,
            max_sequences: plan.max_sequences,
            stages: plan.stages.iter().map(StageView::from).collect(),
        }
    }
}

impl From<&StagePlan> for StageView {
    fn from(stage: &StagePlan) -> Self {
        Self {
            stage_index: stage.stage_index,
            plugin_id: stage.device.plugin_id.clone(),
            device_index: stage.device.device_index,
            start_layer: stage.start_layer,
            end_layer: stage.end_layer,
            compute_dtype: dtype_name(stage.compute_dtype),
            kv_dtype: dtype_name(stage.kv_dtype),
            num_kv_blocks: stage.num_kv_blocks,
        }
    }
}

pub(crate) fn run_plan_command(args: &PlanArgs) -> Result<()> {
    validate_plan_args(args)?;
    let plugin = Plugin::load(&args.plugin)?;
    let metadata = plugin.metadata();
    if args.device_index >= metadata.device_count {
        bail!(
            "--device-index {} is out of range for plugin device count {}",
            args.device_index,
            metadata.device_count
        );
    }
    let caps = plugin.device_caps(args.device_index)?;
    let config = DenseConfig::from_dir(&args.model).with_context(|| {
        format!(
            "failed to load dense model config from {}",
            args.model.display()
        )
    })?;
    let reader = WeightReader::open(&args.model)
        .with_context(|| format!("failed to open model weights from {}", args.model.display()))?;
    let preferred_dtype = args.compute_dtype.as_deref().map(parse_dtype).transpose()?;
    let model = PlanModel {
        num_layers: config.num_hidden_layers,
        num_kv_layers: config.num_hidden_layers,
        num_kv_heads: config.num_key_value_heads,
        head_dim: config.head_dim,
        weight_bytes: reader.total_bytes(),
    };
    let devices = build_device_candidates(&metadata.name, args.device_index, &caps, args.stages);
    let request = PlanRequest {
        model,
        pipeline_stages: args.stages,
        block_size: args.block_size,
        max_context: args.max_context,
        max_sequences: args.max_sequences,
        preferred_dtype,
        kv_blocks_per_stage: args.kv_blocks,
        kv_cache_resident: true,
    };
    let execution = plan_execution(&devices, &request)?;
    let view = PlanView::from(&execution);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&view)?);
    } else {
        print!("{}", render_plan(&view));
    }
    Ok(())
}

fn validate_plan_args(args: &PlanArgs) -> Result<()> {
    validate_positive("stages", args.stages)?;
    validate_positive("max-context", args.max_context)?;
    validate_positive("max-sequences", args.max_sequences)?;
    validate_positive("block-size", args.block_size)?;
    if let Some(kv_blocks) = args.kv_blocks {
        validate_positive("kv-blocks", kv_blocks)?;
    }
    Ok(())
}

fn build_device_candidates(
    plugin_id: &str,
    device_index: u32,
    caps: &DeviceCaps,
    stages: usize,
) -> Vec<DeviceCandidate> {
    (0..stages)
        .map(|_| DeviceCandidate {
            plugin_id: plugin_id.to_string(),
            device_index,
            caps: caps.clone(),
        })
        .collect()
}

fn dtype_name(dtype: u32) -> String {
    match dtype {
        KESTREL_DTYPE_F32 => "f32".to_string(),
        KESTREL_DTYPE_F16 => "f16".to_string(),
        KESTREL_DTYPE_BF16 => "bf16".to_string(),
        other => format!("unknown(0x{other:x})"),
    }
}

fn render_plan(plan: &PlanView) -> String {
    let mut output = String::new();
    let _ = writeln!(
        output,
        "pipeline_size={} block_size={} max_context={} max_sequences={}",
        plan.pipeline_size, plan.block_size, plan.max_context, plan.max_sequences
    );
    for stage in &plan.stages {
        let _ = writeln!(
            output,
            "stage_index={} plugin_id={} device_index={} layers={}..{} compute_dtype={} kv_dtype={} num_kv_blocks={}",
            stage.stage_index,
            stage.plugin_id,
            stage.device_index,
            stage.start_layer,
            stage.end_layer,
            stage.compute_dtype,
            stage.kv_dtype,
            stage.num_kv_blocks
        );
    }
    output
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
    use kestrel_plan::{ExecutionPlan, StageDevice, StagePlan};
    use serde_json::Value;

    use super::{PlanView, render_plan, validate_plan_args};
    use crate::cli_args::{Cli, Commands, PlanArgs};

    fn plan_args(extra: &[&str]) -> PlanArgs {
        let mut argv = vec![
            "kestrel",
            "plan",
            "--plugin",
            "plugin.dll",
            "--model",
            "model-dir",
        ];
        argv.extend_from_slice(extra);
        let cli = Cli::try_parse_from(argv).expect("parse CLI arguments");
        match cli.command {
            Commands::Plan(args) => args,
            Commands::Conformance(_)
            | Commands::Doctor(_)
            | Commands::Generate(_)
            | Commands::Serve(_) => panic!("expected plan command"),
        }
    }

    fn sample_execution_plan() -> ExecutionPlan {
        ExecutionPlan {
            stages: vec![
                StagePlan {
                    stage_index: 0,
                    device: StageDevice {
                        plugin_id: "ref".to_string(),
                        device_index: 0,
                    },
                    start_layer: 0,
                    end_layer: 12,
                    compute_dtype: KESTREL_DTYPE_BF16,
                    kv_dtype: KESTREL_DTYPE_BF16,
                    num_kv_blocks: 128,
                    max_sequences: 8,
                    max_context: 2048,
                    block_size: 16,
                },
                StagePlan {
                    stage_index: 1,
                    device: StageDevice {
                        plugin_id: "ref".to_string(),
                        device_index: 0,
                    },
                    start_layer: 12,
                    end_layer: 24,
                    compute_dtype: KESTREL_DTYPE_BF16,
                    kv_dtype: KESTREL_DTYPE_BF16,
                    num_kv_blocks: 64,
                    max_sequences: 8,
                    max_context: 2048,
                    block_size: 16,
                },
            ],
            block_size: 16,
            max_context: 2048,
            max_sequences: 8,
        }
    }

    #[test]
    fn plan_view_maps_execution_plan() {
        let view = PlanView::from(&sample_execution_plan());
        assert_eq!(view.pipeline_size, 2);
        assert_eq!(view.block_size, 16);
        assert_eq!(view.max_context, 2048);
        assert_eq!(view.max_sequences, 8);
        assert_eq!(view.stages.len(), 2);
        assert_eq!(view.stages[0].stage_index, 0);
        assert_eq!(view.stages[0].plugin_id, "ref");
        assert_eq!(view.stages[0].device_index, 0);
        assert_eq!(view.stages[0].start_layer, 0);
        assert_eq!(view.stages[0].end_layer, 12);
        assert_eq!(view.stages[0].compute_dtype, "bf16");
        assert_eq!(view.stages[0].kv_dtype, "bf16");
        assert_eq!(view.stages[0].num_kv_blocks, 128);
        assert_eq!(view.stages[1].start_layer, 12);
        assert_eq!(view.stages[1].end_layer, 24);
        assert_eq!(view.stages[1].num_kv_blocks, 64);
    }

    #[test]
    fn plan_view_json_uses_camel_case_fields() {
        let value: Value = serde_json::to_value(PlanView::from(&sample_execution_plan()))
            .expect("serialize plan view to JSON");
        assert_eq!(value["pipelineSize"], 2);
        assert_eq!(value["blockSize"], 16);
        assert_eq!(value["maxContext"], 2048);
        assert_eq!(value["maxSequences"], 8);
        assert!(value.get("pipeline_size").is_none());
        let stage = &value["stages"][0];
        assert_eq!(stage["stageIndex"], 0);
        assert_eq!(stage["pluginId"], "ref");
        assert_eq!(stage["deviceIndex"], 0);
        assert_eq!(stage["startLayer"], 0);
        assert_eq!(stage["endLayer"], 12);
        assert_eq!(stage["computeDtype"], "bf16");
        assert_eq!(stage["kvDtype"], "bf16");
        assert_eq!(stage["numKvBlocks"], 128);
        assert!(stage.get("stage_index").is_none());
        assert!(stage.get("num_kv_blocks").is_none());
    }

    #[test]
    fn render_plan_lists_stage_summary_and_layers() {
        let rendered = render_plan(&PlanView::from(&sample_execution_plan()));
        let expected = concat!(
            "pipeline_size=2 block_size=16 max_context=2048 max_sequences=8\n",
            "stage_index=0 plugin_id=ref device_index=0 layers=0..12 ",
            "compute_dtype=bf16 kv_dtype=bf16 num_kv_blocks=128\n",
            "stage_index=1 plugin_id=ref device_index=0 layers=12..24 ",
            "compute_dtype=bf16 kv_dtype=bf16 num_kv_blocks=64\n",
        );
        assert_eq!(rendered, expected);
    }

    #[test]
    fn validate_plan_args_accepts_valid_defaults() {
        let args = plan_args(&[]);
        validate_plan_args(&args).expect("default plan arguments must be valid");
    }

    #[test]
    fn validate_plan_args_rejects_zero_numeric_options() {
        for flag in [
            "--stages",
            "--max-context",
            "--max-sequences",
            "--block-size",
            "--kv-blocks",
        ] {
            let args = plan_args(&[flag, "0"]);
            let error = validate_plan_args(&args).expect_err("zero value must be rejected");
            assert!(
                error.to_string().contains(flag),
                "expected error for {flag} to mention the flag, got: {error:#}"
            );
        }
    }

    #[test]
    fn dtype_names_cover_plan_dtypes() {
        assert_eq!(super::dtype_name(KESTREL_DTYPE_F32), "f32");
        assert_eq!(super::dtype_name(KESTREL_DTYPE_F16), "f16");
        assert_eq!(super::dtype_name(KESTREL_DTYPE_BF16), "bf16");
    }
}
