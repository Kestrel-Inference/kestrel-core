// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{DeviceCaps, PluginMetadata};
use kestrel_backend_abi::{
    KESTREL_BACKEND_ABI_MAJOR, KESTREL_BACKEND_ABI_MINOR, KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16,
    KESTREL_DTYPE_F32, KESTREL_FEATURE_PINNED_HOST, KESTREL_QUANT_NONE,
};

pub(crate) fn validate(metadata: &PluginMetadata, caps: &[DeviceCaps]) -> Result<String, String> {
    let mut failures = Vec::new();
    for (field, value) in [
        ("name", metadata.name.as_str()),
        ("plugin_version", metadata.plugin_version.as_str()),
        ("vendor", metadata.vendor.as_str()),
        ("arch", metadata.arch.as_str()),
    ] {
        if value.trim().is_empty() {
            failures.push(format!(
                "metadata {field} must be non-empty UTF-8, got {value:?}"
            ));
        }
    }
    if metadata.abi_major != KESTREL_BACKEND_ABI_MAJOR {
        failures.push(format!(
            "metadata abi_major {} != supported {KESTREL_BACKEND_ABI_MAJOR}",
            metadata.abi_major
        ));
    }
    if metadata.abi_minor != KESTREL_BACKEND_ABI_MINOR {
        failures.push(format!(
            "metadata abi_minor {} != supported {KESTREL_BACKEND_ABI_MINOR}",
            metadata.abi_minor
        ));
    }
    if metadata.device_count == 0 {
        failures.push(String::from("metadata device_count must be >= 1"));
    }
    if caps.len() != metadata.device_count as usize {
        failures.push(format!(
            "retrieved {} device caps for {} declared devices",
            caps.len(),
            metadata.device_count
        ));
    }
    for (index, device) in caps.iter().enumerate() {
        let label = format!("device {index} caps");
        for (field, value) in [
            ("vendor", device.vendor.as_str()),
            ("device_name", device.device_name.as_str()),
            ("arch", device.arch.as_str()),
        ] {
            if value.trim().is_empty() {
                failures.push(format!("{label} {field} must be non-empty UTF-8"));
            }
        }
        if device.warp_size == 0 {
            failures.push(format!("{label} warp_size must be > 0"));
        }
        let supports_float = [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16]
            .into_iter()
            .any(|dtype| device.supports_dtype(dtype));
        if !supports_float {
            failures.push(format!(
                "{label} dtype_mask must contain at least one of F32/F16/BF16"
            ));
        }
        if !device.supports_quant(KESTREL_QUANT_NONE) {
            failures.push(format!(
                "{label} quant_mask must contain quant_bit(KESTREL_QUANT_NONE)"
            ));
        }
        if !device.has_feature(KESTREL_FEATURE_PINNED_HOST) {
            failures.push(format!(
                "{label} feature_mask must contain KESTREL_FEATURE_PINNED_HOST"
            ));
        }
    }
    if failures.is_empty() {
        Ok(format!(
            "ABI {}.{} metadata valid; caps_version 1 and capabilities valid for {} device(s)",
            metadata.abi_major,
            metadata.abi_minor,
            caps.len()
        ))
    } else {
        Err(failures.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_backend_abi::{KESTREL_DEVICE_CAPS_VERSION, quant_bit};

    fn metadata() -> PluginMetadata {
        PluginMetadata {
            name: String::from("plugin"),
            plugin_version: String::from("1.0.0"),
            vendor: String::from("cpu"),
            arch: String::from("cpu"),
            abi_major: KESTREL_BACKEND_ABI_MAJOR,
            abi_minor: KESTREL_BACKEND_ABI_MINOR,
            device_count: 1,
            feature_mask: KESTREL_FEATURE_PINNED_HOST,
        }
    }

    fn caps() -> DeviceCaps {
        DeviceCaps {
            vendor: String::from("cpu"),
            device_name: String::from("CPU"),
            arch: String::from("cpu"),
            compute_major: 0,
            compute_minor: 0,
            vram_total_bytes: 0,
            vram_free_bytes: 0,
            memory_bandwidth_bytes_per_sec: 0,
            compute_units: 1,
            max_shared_mem_per_block: 0,
            warp_size: 1,
            concurrency_flags: 0,
            dtype_mask: kestrel_backend_abi::dtype_bit(KESTREL_DTYPE_F32),
            quant_mask: quant_bit(KESTREL_QUANT_NONE),
            feature_mask: KESTREL_FEATURE_PINNED_HOST,
            max_concurrency_hint: 1,
        }
    }

    #[test]
    fn accepts_complete_metadata_and_caps() {
        assert_eq!(KESTREL_DEVICE_CAPS_VERSION, 1);
        let detail = validate(&metadata(), &[caps()]).expect("valid handshake");
        assert!(detail.contains("ABI 1.0"), "{detail}");
    }

    #[test]
    fn reports_missing_capabilities_and_metadata() {
        let mut bad_metadata = metadata();
        bad_metadata.name = String::from("  ");
        bad_metadata.abi_major = 0;
        bad_metadata.abi_minor = 1;
        let mut bad_caps = caps();
        bad_caps.warp_size = 0;
        bad_caps.dtype_mask = 0;
        bad_caps.quant_mask = 0;
        bad_caps.feature_mask = 0;
        let error = validate(&bad_metadata, &[bad_caps]).expect_err("invalid handshake");
        for needle in [
            "name",
            "abi_major",
            "abi_minor",
            "warp_size",
            "dtype_mask",
            "quant_mask",
            "KESTREL_FEATURE_PINNED_HOST",
        ] {
            assert!(error.contains(needle), "missing {needle} in {error}");
        }
    }

    #[test]
    fn rejects_mismatched_abi_minor() {
        for minor in [1, 2, KESTREL_BACKEND_ABI_MINOR + 1] {
            let mut bad_minor = metadata();
            bad_minor.abi_minor = minor;
            let error = validate(&bad_minor, &[caps()]).expect_err("mismatched minor must fail");
            assert!(error.contains("abi_minor"), "{error}");
        }
    }
}
