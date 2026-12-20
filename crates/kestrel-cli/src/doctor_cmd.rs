// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;

use anyhow::Result;
use kestrel_backend::{DeviceCaps, Plugin};
use kestrel_backend_abi::{
    KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE, KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16,
    KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_INT4,
    KESTREL_DTYPE_INT8, KESTREL_DTYPE_INT32, KESTREL_DTYPE_INT64, KESTREL_DTYPE_MXFP4,
    KESTREL_DTYPE_MXFP8, KESTREL_DTYPE_NVFP4, KESTREL_DTYPE_UINT4, KESTREL_DTYPE_UINT8,
    KESTREL_DTYPE_UINT32, KESTREL_DTYPE_UINT64, KESTREL_FEATURE_ASYNC_COPY,
    KESTREL_FEATURE_COLLECTIVE, KESTREL_FEATURE_FP4, KESTREL_FEATURE_FP8, KESTREL_FEATURE_GRAPH,
    KESTREL_FEATURE_P2P, KESTREL_FEATURE_PINNED_HOST, KESTREL_FEATURE_TENSOR_CORE,
    KESTREL_FEATURE_TMA, KESTREL_FEATURE_UNIFIED_MEMORY, KESTREL_QUANT_BLOCK_SCALED,
    KESTREL_QUANT_NONE, KESTREL_QUANT_PER_CHANNEL, KESTREL_QUANT_PER_GROUP,
    KESTREL_QUANT_PER_TENSOR, dtype_bit, quant_bit,
};
use serde::Serialize;

use crate::cli_args::DoctorArgs;

const DTYPE_LABELS: [(u64, &str); 16] = [
    (dtype_bit(KESTREL_DTYPE_F32), "f32"),
    (dtype_bit(KESTREL_DTYPE_F16), "f16"),
    (dtype_bit(KESTREL_DTYPE_BF16), "bf16"),
    (dtype_bit(KESTREL_DTYPE_FP8_E4M3), "fp8_e4m3"),
    (dtype_bit(KESTREL_DTYPE_FP8_E5M2), "fp8_e5m2"),
    (dtype_bit(KESTREL_DTYPE_INT8), "int8"),
    (dtype_bit(KESTREL_DTYPE_UINT8), "uint8"),
    (dtype_bit(KESTREL_DTYPE_INT32), "int32"),
    (dtype_bit(KESTREL_DTYPE_UINT32), "uint32"),
    (dtype_bit(KESTREL_DTYPE_INT64), "int64"),
    (dtype_bit(KESTREL_DTYPE_UINT64), "uint64"),
    (dtype_bit(KESTREL_DTYPE_INT4), "int4"),
    (dtype_bit(KESTREL_DTYPE_UINT4), "uint4"),
    (dtype_bit(KESTREL_DTYPE_NVFP4), "nvfp4"),
    (dtype_bit(KESTREL_DTYPE_MXFP4), "mxfp4"),
    (dtype_bit(KESTREL_DTYPE_MXFP8), "mxfp8"),
];

const QUANT_LABELS: [(u64, &str); 5] = [
    (quant_bit(KESTREL_QUANT_NONE), "none"),
    (quant_bit(KESTREL_QUANT_PER_TENSOR), "per_tensor"),
    (quant_bit(KESTREL_QUANT_PER_CHANNEL), "per_channel"),
    (quant_bit(KESTREL_QUANT_PER_GROUP), "per_group"),
    (quant_bit(KESTREL_QUANT_BLOCK_SCALED), "block_scaled"),
];

const FEATURE_LABELS: [(u64, &str); 10] = [
    (KESTREL_FEATURE_TENSOR_CORE, "tensor_core"),
    (KESTREL_FEATURE_ASYNC_COPY, "async_copy"),
    (KESTREL_FEATURE_TMA, "tma"),
    (KESTREL_FEATURE_GRAPH, "graph"),
    (KESTREL_FEATURE_P2P, "p2p"),
    (KESTREL_FEATURE_UNIFIED_MEMORY, "unified_memory"),
    (KESTREL_FEATURE_COLLECTIVE, "collective"),
    (KESTREL_FEATURE_FP8, "fp8"),
    (KESTREL_FEATURE_FP4, "fp4"),
    (KESTREL_FEATURE_PINNED_HOST, "pinned_host"),
];

const CONCURRENCY_LABELS: [(u64, &str); 1] = [(
    KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE as u64,
    "thread_safe",
)];

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DeviceCapsView {
    pub vendor: String,
    pub device_name: String,
    pub arch: String,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub memory_bandwidth_bytes_per_sec: u64,
    pub compute_units: u32,
    pub warp_size: u32,
    pub max_shared_mem_per_block: u32,
    pub concurrency_flags: u32,
    pub dtype_mask: u64,
    pub quant_mask: u64,
    pub feature_mask: u64,
    pub max_concurrency_hint: u32,
}

impl From<&DeviceCaps> for DeviceCapsView {
    fn from(caps: &DeviceCaps) -> Self {
        Self {
            vendor: caps.vendor.clone(),
            device_name: caps.device_name.clone(),
            arch: caps.arch.clone(),
            compute_major: caps.compute_major,
            compute_minor: caps.compute_minor,
            vram_total_bytes: caps.vram_total_bytes,
            vram_free_bytes: caps.vram_free_bytes,
            memory_bandwidth_bytes_per_sec: caps.memory_bandwidth_bytes_per_sec,
            compute_units: caps.compute_units,
            warp_size: caps.warp_size,
            max_shared_mem_per_block: caps.max_shared_mem_per_block,
            concurrency_flags: caps.concurrency_flags,
            dtype_mask: caps.dtype_mask,
            quant_mask: caps.quant_mask,
            feature_mask: caps.feature_mask,
            max_concurrency_hint: caps.max_concurrency_hint,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DoctorReport {
    pub name: String,
    pub plugin_version: String,
    pub vendor: String,
    pub arch: String,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub device_count: u32,
    pub feature_mask: u64,
    pub devices: Vec<DeviceCapsView>,
}

pub(crate) fn run_doctor_command(args: &DoctorArgs) -> Result<()> {
    let plugin = Plugin::load(&args.plugin)?;
    let report = build_doctor_report(&plugin)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", render_doctor_report(&report));
    }
    Ok(())
}

fn build_doctor_report(plugin: &Plugin) -> Result<DoctorReport> {
    let metadata = plugin.metadata();
    let mut devices = Vec::with_capacity(metadata.device_count as usize);
    for device_index in 0..metadata.device_count {
        let caps = plugin.device_caps(device_index)?;
        devices.push(DeviceCapsView::from(&caps));
    }
    Ok(DoctorReport {
        name: metadata.name.clone(),
        plugin_version: metadata.plugin_version.clone(),
        vendor: metadata.vendor.clone(),
        arch: metadata.arch.clone(),
        abi_major: metadata.abi_major,
        abi_minor: metadata.abi_minor,
        device_count: metadata.device_count,
        feature_mask: metadata.feature_mask,
        devices,
    })
}

fn render_doctor_report(report: &DoctorReport) -> String {
    let mut output = String::new();
    let _ = writeln!(
        output,
        "plugin={} version={} vendor={} arch={}",
        report.name, report.plugin_version, report.vendor, report.arch
    );
    let _ = writeln!(
        output,
        "abi={}.{} devices={} feature_mask=0x{:x} [{}]",
        report.abi_major,
        report.abi_minor,
        report.device_count,
        report.feature_mask,
        format_mask(report.feature_mask, &FEATURE_LABELS)
    );
    for (index, device) in report.devices.iter().enumerate() {
        render_device(&mut output, index, device);
    }
    output
}

fn render_device(output: &mut String, index: usize, device: &DeviceCapsView) {
    let _ = writeln!(
        output,
        "device[{index}] vendor={} name={} arch={} compute={}.{}",
        device.vendor, device.device_name, device.arch, device.compute_major, device.compute_minor
    );
    let _ = writeln!(
        output,
        "  vram_total_bytes={} vram_free_bytes={} memory_bandwidth_bytes_per_sec={}",
        device.vram_total_bytes, device.vram_free_bytes, device.memory_bandwidth_bytes_per_sec
    );
    let _ = writeln!(
        output,
        "  compute_units={} warp_size={} max_shared_mem_per_block={} max_concurrency_hint={}",
        device.compute_units,
        device.warp_size,
        device.max_shared_mem_per_block,
        device.max_concurrency_hint
    );
    let _ = writeln!(
        output,
        "  concurrency_flags=0x{:x} [{}]",
        device.concurrency_flags,
        format_mask(u64::from(device.concurrency_flags), &CONCURRENCY_LABELS)
    );
    let _ = writeln!(
        output,
        "  dtype_mask=0x{:x} [{}]",
        device.dtype_mask,
        format_mask(device.dtype_mask, &DTYPE_LABELS)
    );
    let _ = writeln!(
        output,
        "  quant_mask=0x{:x} [{}]",
        device.quant_mask,
        format_mask(device.quant_mask, &QUANT_LABELS)
    );
    let _ = writeln!(
        output,
        "  feature_mask=0x{:x} [{}]",
        device.feature_mask,
        format_mask(device.feature_mask, &FEATURE_LABELS)
    );
}

fn format_mask(mask: u64, labels: &[(u64, &str)]) -> String {
    let names: Vec<&str> = labels
        .iter()
        .filter(|(bit, _)| mask & *bit != 0)
        .map(|(_, name)| *name)
        .collect();
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(",")
    }
}

#[cfg(test)]
mod tests {
    use kestrel_backend_abi::{
        KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE, KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16,
        KESTREL_DTYPE_F32, KESTREL_FEATURE_FP8, KESTREL_FEATURE_TENSOR_CORE, KESTREL_QUANT_NONE,
        KESTREL_QUANT_PER_TENSOR, dtype_bit, quant_bit,
    };
    use serde_json::Value;

    use super::{
        CONCURRENCY_LABELS, DTYPE_LABELS, DeviceCapsView, DoctorReport, FEATURE_LABELS,
        QUANT_LABELS, format_mask, render_doctor_report,
    };

    fn sample_report() -> DoctorReport {
        DoctorReport {
            name: "ref".to_string(),
            plugin_version: "1.0.0".to_string(),
            vendor: "Kestrel".to_string(),
            arch: "x86_64".to_string(),
            abi_major: 1,
            abi_minor: 0,
            device_count: 1,
            feature_mask: KESTREL_FEATURE_TENSOR_CORE | KESTREL_FEATURE_FP8,
            devices: vec![DeviceCapsView {
                vendor: "Kestrel".to_string(),
                device_name: "ref-device".to_string(),
                arch: "x86_64".to_string(),
                compute_major: 7,
                compute_minor: 0,
                vram_total_bytes: 16 * 1024 * 1024 * 1024,
                vram_free_bytes: 8 * 1024 * 1024 * 1024,
                memory_bandwidth_bytes_per_sec: 900_000_000_000,
                compute_units: 80,
                warp_size: 32,
                max_shared_mem_per_block: 48 * 1024,
                concurrency_flags: KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE,
                dtype_mask: dtype_bit(KESTREL_DTYPE_F32)
                    | dtype_bit(KESTREL_DTYPE_F16)
                    | dtype_bit(KESTREL_DTYPE_BF16),
                quant_mask: quant_bit(KESTREL_QUANT_NONE) | quant_bit(KESTREL_QUANT_PER_TENSOR),
                feature_mask: KESTREL_FEATURE_TENSOR_CORE | KESTREL_FEATURE_FP8,
                max_concurrency_hint: 4,
            }],
        }
    }

    #[test]
    fn doctor_report_json_uses_camel_case_fields() {
        let value: Value =
            serde_json::to_value(sample_report()).expect("serialize doctor report to JSON");
        assert_eq!(value["name"], "ref");
        assert_eq!(value["pluginVersion"], "1.0.0");
        assert_eq!(value["abiMajor"], 1);
        assert_eq!(value["abiMinor"], 0);
        assert_eq!(value["deviceCount"], 1);
        assert_eq!(value["featureMask"], 129);
        assert!(value.get("plugin_version").is_none());
        let device = &value["devices"][0];
        assert_eq!(device["deviceName"], "ref-device");
        assert_eq!(device["computeMajor"], 7);
        assert_eq!(device["vramTotalBytes"], 17_179_869_184u64);
        assert_eq!(device["vramFreeBytes"], 8_589_934_592u64);
        assert_eq!(device["memoryBandwidthBytesPerSec"], 900_000_000_000u64);
        assert_eq!(device["maxSharedMemPerBlock"], 49_152);
        assert_eq!(device["maxConcurrencyHint"], 4);
        assert!(device.get("device_name").is_none());
        assert!(device.get("vram_total_bytes").is_none());
        assert!(device.get("max_concurrency_hint").is_none());
    }

    #[test]
    fn render_doctor_report_includes_identity_and_device_details() {
        let rendered = render_doctor_report(&sample_report());
        assert!(rendered.contains("plugin=ref version=1.0.0 vendor=Kestrel arch=x86_64"));
        assert!(rendered.contains("abi=1.0 devices=1 feature_mask=0x81 [tensor_core,fp8]"));
        assert!(
            rendered.contains("device[0] vendor=Kestrel name=ref-device arch=x86_64 compute=7.0")
        );
        assert!(rendered.contains("vram_total_bytes=17179869184 vram_free_bytes=8589934592"));
        assert!(rendered.contains(
            "compute_units=80 warp_size=32 max_shared_mem_per_block=49152 max_concurrency_hint=4"
        ));
        assert!(rendered.contains("concurrency_flags=0x1 [thread_safe]"));
        assert!(rendered.contains("dtype_mask=0xe [f32,f16,bf16]"));
        assert!(rendered.contains("quant_mask=0x3 [none,per_tensor]"));
        assert!(rendered.contains("feature_mask=0x81 [tensor_core,fp8]"));
    }

    #[test]
    fn format_mask_lists_known_bits_and_reports_empty_masks() {
        assert_eq!(format_mask(0, &DTYPE_LABELS), "none");
        assert_eq!(
            format_mask(dtype_bit(KESTREL_DTYPE_BF16), &DTYPE_LABELS),
            "bf16"
        );
        assert_eq!(
            format_mask(
                dtype_bit(KESTREL_DTYPE_F32) | dtype_bit(KESTREL_DTYPE_F16),
                &DTYPE_LABELS
            ),
            "f32,f16"
        );
        assert_eq!(
            format_mask(quant_bit(KESTREL_QUANT_PER_TENSOR), &QUANT_LABELS),
            "per_tensor"
        );
        assert_eq!(format_mask(KESTREL_FEATURE_FP8, &FEATURE_LABELS), "fp8");
        assert_eq!(
            format_mask(
                u64::from(KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE),
                &CONCURRENCY_LABELS
            ),
            "thread_safe"
        );
    }
}
