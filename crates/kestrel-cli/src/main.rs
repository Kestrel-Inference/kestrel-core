// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod cli_args;
mod conformance_cmd;
mod doctor_cmd;
mod generate_cmd;
mod plan_cmd;
mod serve_cmd;
mod stage_args;
mod streaming;

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;

use crate::cli_args::{Cli, Commands};

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();
    let cli = Cli::parse();
    match cli.command {
        Commands::Conformance(args) => conformance_cmd::run_conformance_command(&args),
        Commands::Doctor(args) => doctor_cmd::run_doctor_command(&args),
        Commands::Generate(args) => generate_cmd::run_generate_command(&args),
        Commands::Plan(args) => plan_cmd::run_plan_command(&args),
        Commands::Serve(args) => serve_cmd::run_serve_command(&args).await,
    }
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}
