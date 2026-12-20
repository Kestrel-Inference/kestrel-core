// SPDX-License-Identifier: Apache-2.0

use anyhow::{Result, anyhow};
use kestrel_backend_conformance::{ConformanceReport, run_conformance};

use crate::cli_args::ConformanceArgs;

pub(crate) fn run_conformance_command(args: &ConformanceArgs) -> Result<()> {
    let report = run_conformance(&args.plugin)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_report(&report);
    }
    if !report.passed() {
        return Err(anyhow!(
            "plugin conformance failed ({} check(s))",
            report.failed_count()
        ));
    }
    Ok(())
}

fn print_report(report: &ConformanceReport) {
    println!(
        "plugin={} name={} vendor={} arch={} abi={}.{} devices={}",
        report.plugin,
        report.name,
        report.vendor,
        report.arch,
        report.abi_major,
        report.abi_minor,
        report.device_count
    );
    for check in &report.checks {
        let status = if check.passed { "PASS" } else { "FAIL" };
        println!("[{status}] {}: {}", check.name, check.detail);
    }
    println!(
        "{} passed, {} failed",
        report.checks.len() - report.failed_count(),
        report.failed_count()
    );
}
