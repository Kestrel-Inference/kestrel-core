// SPDX-License-Identifier: Apache-2.0

use anyhow::{Result, bail};
use kestrel_engine::StageBackend;
use kestrel_serve::{DEFAULT_MAX_CONTEXT, ServeConfig, serve, serve_with_model_context};

use crate::cli_args::{
    ServeArgs, build_engine_config_from_parts, parse_schedule_policy, validate_positive,
};
use crate::stage_args::{StageSelection, resolve_stage_selection};

pub(crate) async fn run_serve_command(args: &ServeArgs) -> Result<()> {
    let config = build_serve_config(args)?;
    if args.max_context.is_some() {
        serve(config, &args.host, args.port).await?;
    } else {
        serve_with_model_context(config, &args.host, args.port).await?;
    }
    Ok(())
}

pub(crate) fn build_serve_config(args: &ServeArgs) -> Result<ServeConfig> {
    let max_context = args.max_context.unwrap_or(DEFAULT_MAX_CONTEXT);
    validate_positive("max-context", max_context)?;
    validate_positive("max-sequences", args.max_sequences)?;
    validate_positive("block-size", args.block_size)?;
    validate_positive("max-batch", args.max_batch)?;
    if let Some(kv_blocks) = args.kv_blocks {
        validate_positive("kv-blocks", kv_blocks)?;
    }
    let schedule_policy = parse_schedule_policy(&args.schedule_policy)?;
    if let Some(key) = args.api_key.as_deref()
        && key.trim().is_empty()
    {
        bail!("--api-key must not be empty");
    }
    if let Err(message) = kestrel_serve::SchedulerPolicyConfig::validate_conservativeness(
        args.schedule_conservativeness,
    ) {
        bail!("{message}");
    }
    let engine = build_engine_config_from_parts(
        crate::cli_args::EngineCapacity {
            max_context,
            max_sequences: args.max_sequences,
            block_size: args.block_size,
            kv_blocks: args.kv_blocks,
            vram_reserve_mb: args.vram_reserve_mb,
        },
        args.compute_dtype.as_deref(),
        &args.model_options,
    )?;
    let stage_backends = resolve_serve_stage_backends(args)?;
    let mut config = ServeConfig::with_stage_backends(
        stage_backends,
        args.model.clone(),
        args.name.clone(),
        engine,
        args.max_batch,
    )
    .with_model_package(args.model_package.clone());
    config.schedule_policy = schedule_policy;
    config.schedule_conservativeness = args.schedule_conservativeness;
    config.api_key = args.api_key.clone();
    Ok(config)
}

fn resolve_serve_stage_backends(args: &ServeArgs) -> Result<Vec<StageBackend>> {
    match resolve_stage_selection(
        args.plugin.as_deref(),
        &args.stage_plugin,
        args.device_index,
    )? {
        StageSelection::Single(backend) => Ok(vec![backend]),
        StageSelection::Stages(stage_backends) => Ok(stage_backends),
    }
}

#[cfg(test)]
mod tests;
