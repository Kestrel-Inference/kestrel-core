// SPDX-License-Identifier: Apache-2.0

//! Post-load device memory checks shared by engine loaders.

use kestrel_backend::{DeviceCaps, Plugin};
use kestrel_plan::PlanError;

use crate::engine::backend_error;
use crate::types::EngineError;

/// Verifies `reserve_bytes` of device VRAM remain free after model/state
/// allocation. A zero reserve disables the guard; devices that do not report
/// VRAM (for example the CPU reference plugin) are skipped.
pub fn validate_post_load_vram(
    plugin: &Plugin,
    device_index: u32,
    reserve_bytes: u64,
    label: &str,
) -> Result<(), EngineError> {
    if reserve_bytes == 0 {
        return Ok(());
    }
    let caps = plugin.device_caps(device_index).map_err(backend_error)?;
    check_post_load_vram(&caps, reserve_bytes, label)
}

fn check_post_load_vram(
    caps: &DeviceCaps,
    reserve_bytes: u64,
    label: &str,
) -> Result<(), EngineError> {
    if reserve_bytes == 0 || caps.vram_total_bytes == 0 {
        return Ok(());
    }
    if caps.vram_free_bytes < reserve_bytes {
        return Err(EngineError::Plan(PlanError::InsufficientMemory(format!(
            "{label}: post-load free VRAM {} bytes is below reserve {} bytes",
            caps.vram_free_bytes, reserve_bytes
        ))));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use kestrel_backend::DeviceCaps;

    use super::check_post_load_vram;
    use crate::types::EngineError;

    fn caps(total: u64, free: u64) -> DeviceCaps {
        DeviceCaps {
            vendor: "test".to_string(),
            device_name: "test".to_string(),
            arch: "test".to_string(),
            compute_major: 0,
            compute_minor: 0,
            vram_total_bytes: total,
            vram_free_bytes: free,
            memory_bandwidth_bytes_per_sec: 0,
            compute_units: 0,
            max_shared_mem_per_block: 0,
            warp_size: 0,
            concurrency_flags: 0,
            dtype_mask: 0,
            quant_mask: 0,
            feature_mask: 0,
            max_concurrency_hint: 0,
        }
    }

    #[test]
    fn zero_reserve_and_unreported_vram_skip_the_guard() {
        assert!(check_post_load_vram(&caps(1024, 0), 0, "stage 0").is_ok());
        assert!(check_post_load_vram(&caps(0, 0), 512, "qwen4").is_ok());
    }

    #[test]
    fn free_vram_below_reserve_fails_with_memory_error() {
        let error = check_post_load_vram(&caps(1024, 128), 256, "qwen4")
            .expect_err("free VRAM below reserve must fail");
        assert!(matches!(error, EngineError::Plan(_)));
        let message = error.to_string();
        assert!(message.contains("qwen4"), "{message}");
        assert!(message.contains("free"), "{message}");
        assert!(message.contains("reserve"), "{message}");
        assert!(check_post_load_vram(&caps(1024, 256), 256, "qwen4").is_ok());
    }
}
