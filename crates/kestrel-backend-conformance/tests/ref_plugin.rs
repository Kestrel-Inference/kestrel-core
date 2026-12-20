// SPDX-License-Identifier: Apache-2.0

mod common;

use kestrel_backend_conformance::{
    CONFORMANCE_CHECK_COUNT, CONFORMANCE_CHECK_NAMES, run_conformance,
};

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run tools/v3/check_p0.sh"]
fn reference_plugin_passes_conformance() {
    let plugin_path = common::resolve_plugin_path();
    if !plugin_path.is_file() {
        panic!(
            "built kestrel-backend-cpu cdylib not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu` or run tools/v3/check_p0.sh",
            plugin_path.display()
        );
    }
    let report = match run_conformance(&plugin_path) {
        Ok(report) => report,
        Err(error) => panic!(
            "run_conformance({}) failed to load/run: {error}",
            plugin_path.display()
        ),
    };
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
    assert_eq!(report.abi_major, 1, "expected v1 ABI metadata");
    assert_eq!(report.abi_minor, 0, "expected v1.0 ABI metadata");
    let strict_all_checks = report.name == "kestrel-backend-cpu";
    for check in &report.checks {
        let allow_optional_skip = !strict_all_checks && check.name == "native_quant";
        assert!(
            allow_optional_skip || !check.detail.starts_with("skipped:"),
            "reference plugin supports every check, unexpected skip on {}: {}",
            check.name,
            check.detail
        );
    }
    println!(
        "{} passed, {} failed",
        report.checks.len() - report.failed_count(),
        report.failed_count()
    );
    let failures: Vec<String> = report
        .checks
        .iter()
        .filter(|check| !check.passed)
        .map(|check| format!("{}: {}", check.name, check.detail))
        .collect();
    assert!(report.passed(), "conformance failed checks: {failures:?}");
    assert_eq!(
        report.checks.len(),
        CONFORMANCE_CHECK_COUNT,
        "expected {} checks, got {}",
        CONFORMANCE_CHECK_COUNT,
        report.checks.len()
    );
    let names: Vec<&str> = report
        .checks
        .iter()
        .map(|check| check.name.as_str())
        .collect();
    assert_eq!(
        names, CONFORMANCE_CHECK_NAMES,
        "conformance check names/order changed"
    );
    assert_eq!(report.failed_count(), 0);
}
