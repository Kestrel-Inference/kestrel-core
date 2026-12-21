// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

//! Reusable C ABI v1 backend-plugin conformance harness and CPU golden checks.

mod checks_attn;
mod checks_basic;
mod checks_dflash2;
mod checks_embedding;
mod checks_errors;
mod checks_errors_ops;
mod checks_expert_pool;
mod checks_expert_pool_aux;
mod checks_expert_pool_util;
mod checks_lifecycle;
mod checks_native_quant;
mod checks_nvfp4;
mod checks_ops;
mod checks_qsa;
mod checks_quant;
mod checks_quant_qwen4;
mod checks_quant_weights;
mod checks_qwen4;
mod checks_qwen4_ops;
mod checks_upload_batch;
mod checks_vision;
mod checks_vision_validate;
mod dtype;
mod golden;
mod golden_attn;
mod golden_dflash2;
mod golden_expert_pool;
mod golden_native_quant;
mod golden_qsa;
mod golden_quant;
mod golden_qwen4;
mod golden_vision;
mod handshake;
mod harness;
mod report;

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use kestrel_backend::{BackendError, DeviceCaps, Plugin};

pub use report::{ConformanceCheck, ConformanceReport};

pub const CONFORMANCE_CHECK_NAMES: &[&str] = &[
    "handshake",
    "lifecycle_memory",
    "lifecycle_fanout",
    "op.embedding_lookup",
    "op.rms_norm",
    "op.add",
    "op.silu_and_mul",
    "op.rope",
    "op.kv_cache_write",
    "op.paged_attention",
    "op.gemm",
    "op.argmax",
    "op.sample",
    "quant_metadata",
    "quant_weights",
    "error_paths",
    "qwen4_ops",
    "qsa_ops",
    "dflash2_ops",
    "vision_ops",
    "expert_pool_ops",
    "native_quant",
    "expert_upload_batch",
];

pub const CONFORMANCE_CHECK_COUNT: usize = CONFORMANCE_CHECK_NAMES.len();

pub fn run_conformance(plugin_path: &Path) -> Result<ConformanceReport, BackendError> {
    let plugin = Plugin::load(plugin_path)?;
    let metadata = plugin.metadata().clone();
    let mut report = ConformanceReport::new(plugin_path.display().to_string(), &metadata);

    let mut device_caps: Vec<DeviceCaps> = Vec::new();
    for device_index in 0..metadata.device_count {
        match plugin.device_caps(device_index) {
            Ok(caps) => device_caps.push(caps),
            Err(error) => {
                report.record(
                    "handshake",
                    Err(format!("device_caps({device_index}) failed: {error}")),
                );
                return Ok(report);
            }
        }
    }

    run_check("handshake", &mut report, || {
        handshake::validate(&metadata, &device_caps)
    });

    let test_dtypes = device_caps
        .first()
        .map(harness::supported_test_dtypes)
        .unwrap_or_default();
    let dtypes = test_dtypes.as_slice();

    run_check("lifecycle_memory", &mut report, || {
        checks_lifecycle::lifecycle_memory(&plugin)
    });
    run_check("lifecycle_fanout", &mut report, || {
        checks_lifecycle::lifecycle_fanout(&plugin)
    });
    run_check("op.embedding_lookup", &mut report, || {
        checks_basic::embedding_lookup(&plugin, dtypes)
    });
    run_check("op.rms_norm", &mut report, || {
        checks_basic::rms_norm(&plugin, dtypes)
    });
    run_check("op.add", &mut report, || checks_basic::add(&plugin, dtypes));
    run_check("op.silu_and_mul", &mut report, || {
        checks_basic::silu_and_mul(&plugin, dtypes)
    });
    run_check("op.rope", &mut report, || checks_ops::rope(&plugin, dtypes));
    run_check("op.kv_cache_write", &mut report, || {
        checks_ops::kv_cache_write(&plugin, dtypes)
    });
    run_check("op.paged_attention", &mut report, || {
        checks_attn::paged_attention(&plugin, dtypes)
    });
    run_check("op.gemm", &mut report, || checks_ops::gemm(&plugin, dtypes));
    run_check("op.argmax", &mut report, || {
        checks_ops::argmax(&plugin, dtypes)
    });
    run_check("op.sample", &mut report, || {
        checks_ops::sample(&plugin, dtypes)
    });
    run_check("quant_metadata", &mut report, || {
        checks_quant::quant_metadata(&plugin, dtypes)
    });
    run_check("quant_weights", &mut report, || {
        checks_quant_weights::quant_weights(&plugin, dtypes)
    });
    run_check("error_paths", &mut report, || {
        checks_errors::error_paths(&plugin, dtypes)
    });
    run_check("qwen4_ops", &mut report, || {
        checks_qwen4::qwen4_ops(&plugin, dtypes)
    });
    run_check("qsa_ops", &mut report, || {
        checks_qsa::qsa_ops(&plugin, dtypes)
    });
    run_check("dflash2_ops", &mut report, || {
        checks_dflash2::dflash2_ops(&plugin, dtypes)
    });
    run_check("vision_ops", &mut report, || {
        checks_vision::vision_ops(&plugin, dtypes)
    });
    run_check("expert_pool_ops", &mut report, || {
        checks_expert_pool::expert_pool_ops(&plugin, dtypes)
    });
    run_check("native_quant", &mut report, || {
        checks_native_quant::native_quant(&plugin, dtypes)
    });
    run_check("expert_upload_batch", &mut report, || {
        checks_upload_batch::upload_batch(&plugin, dtypes)
    });

    Ok(report)
}

fn run_check<F>(name: &str, report: &mut ConformanceReport, check: F)
where
    F: FnOnce() -> Result<String, String>,
{
    let outcome = match catch_unwind(AssertUnwindSafe(check)) {
        Ok(result) => result,
        Err(payload) => Err(format!("panicked: {}", panic_message(payload.as_ref()))),
    };
    report.record(name, outcome);
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        String::from("non-string panic payload")
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{CONFORMANCE_CHECK_COUNT, CONFORMANCE_CHECK_NAMES};

    #[test]
    fn check_names_are_unique_and_count_is_locked() {
        assert_eq!(CONFORMANCE_CHECK_COUNT, 23);
        let unique: HashSet<&str> = CONFORMANCE_CHECK_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), CONFORMANCE_CHECK_NAMES.len());
        assert_eq!(CONFORMANCE_CHECK_NAMES[0], "handshake");
        assert!(CONFORMANCE_CHECK_NAMES.contains(&"quant_weights"));
        assert_eq!(
            CONFORMANCE_CHECK_NAMES[CONFORMANCE_CHECK_COUNT - 1],
            "expert_upload_batch"
        );
        assert!(CONFORMANCE_CHECK_NAMES.contains(&"qwen4_ops"));
        assert!(CONFORMANCE_CHECK_NAMES.contains(&"qsa_ops"));
        assert!(CONFORMANCE_CHECK_NAMES.contains(&"dflash2_ops"));
        assert!(CONFORMANCE_CHECK_NAMES.contains(&"vision_ops"));
    }
}
