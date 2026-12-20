// SPDX-License-Identifier: Apache-2.0

use std::ffi::c_void;

use kestrel_backend_abi::{
    KESTREL_BACKEND_ABI_MAJOR, KESTREL_BACKEND_ABI_MINOR, KESTREL_BACKEND_API_SIZE,
    KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE, KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16,
    KESTREL_DTYPE_F32, KESTREL_DTYPE_UNKNOWN, KESTREL_FEATURE_FP4, KESTREL_FEATURE_FP8,
    KESTREL_FEATURE_TENSOR_CORE, KESTREL_OK, KESTREL_QUANT_NONE, KESTREL_QUANT_PER_GROUP,
    KestrelAddArgs, KestrelArgmaxArgs, KestrelAttentionArgs, KestrelBackendApi, KestrelBuffer,
    KestrelContext, KestrelDeviceCaps, KestrelEmbeddingArgs, KestrelEvent, KestrelExpertPool,
    KestrelExpertUpload, KestrelGemmArgs, KestrelGraph, KestrelHostBuffer, KestrelKvWriteArgs,
    KestrelPlugin, KestrelPreparedWeight, KestrelRmsNormArgs, KestrelRopeArgs, KestrelSampleArgs,
    KestrelSigmoidMulArgs, KestrelSiluMulArgs, KestrelStatus, KestrelStream, KestrelWeightView,
    dtype_bit, empty_device_caps, empty_plugin_info, quant_bit,
};

use super::{
    DeviceCaps, Plugin, PluginMetadata, compare_manifest_with_plugin, copy_vtable,
    decode_device_caps, decode_plugin_info, first_missing_vtable_function,
};
use crate::error::BackendError;
use crate::manifest::PluginManifest;
use crate::tests::{TempDir, manifest_json};

mod query_extension;
use query_extension::query_extension_success;

fn write_fixed(buffer: &mut [u8], text: &str) {
    buffer.fill(0);
    let bytes = text.as_bytes();
    let len = bytes.len().min(buffer.len().saturating_sub(1));
    buffer[..len].copy_from_slice(&bytes[..len]);
    buffer[len] = 0;
}

fn caps_with_masks(
    dtype_mask: u64,
    quant_mask: u64,
    feature_mask: u64,
    concurrency_flags: u32,
) -> DeviceCaps {
    DeviceCaps {
        vendor: String::from("test-vendor"),
        device_name: String::from("test-device"),
        arch: String::from("test-arch"),
        compute_major: 1,
        compute_minor: 2,
        vram_total_bytes: 1024,
        vram_free_bytes: 512,
        memory_bandwidth_bytes_per_sec: 64,
        compute_units: 8,
        max_shared_mem_per_block: 256,
        warp_size: 32,
        concurrency_flags,
        dtype_mask,
        quant_mask,
        feature_mask,
        max_concurrency_hint: 4,
    }
}

#[test]
fn device_caps_mask_and_flag_queries() {
    let caps = caps_with_masks(
        dtype_bit(KESTREL_DTYPE_F32) | dtype_bit(KESTREL_DTYPE_F16),
        quant_bit(KESTREL_QUANT_PER_GROUP),
        KESTREL_FEATURE_TENSOR_CORE | KESTREL_FEATURE_FP8,
        KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE,
    );
    assert!(caps.supports_dtype(KESTREL_DTYPE_F32));
    assert!(caps.supports_dtype(KESTREL_DTYPE_F16));
    assert!(!caps.supports_dtype(KESTREL_DTYPE_BF16));
    assert!(!caps.supports_dtype(KESTREL_DTYPE_UNKNOWN));
    assert!(!caps.supports_dtype(64));
    assert!(!caps.supports_dtype(u32::MAX));

    assert!(caps.supports_quant(KESTREL_QUANT_PER_GROUP));
    assert!(!caps.supports_quant(KESTREL_QUANT_NONE));
    assert!(!caps.supports_quant(64));

    assert!(caps.has_feature(KESTREL_FEATURE_TENSOR_CORE));
    assert!(caps.has_feature(KESTREL_FEATURE_FP8));
    assert!(caps.has_feature(KESTREL_FEATURE_TENSOR_CORE | KESTREL_FEATURE_FP8));
    assert!(!caps.has_feature(KESTREL_FEATURE_FP4));
    assert!(!caps.has_feature(0));
    assert!(caps.is_context_thread_safe());

    let not_thread_safe = caps_with_masks(0, 0, 0, 1 << 1);
    assert!(!not_thread_safe.is_context_thread_safe());
}

#[test]
fn plugin_load_reports_missing_and_invalid_inputs() {
    let temp = TempDir::new("plugin-load");
    let missing = temp.path().join("does-not-exist");
    match Plugin::load(&missing) {
        Err(BackendError::NotFound { path }) => assert_eq!(path, missing),
        _ => panic!("expected NotFound for missing plugin path"),
    }
    match Plugin::load_from_manifest(&missing) {
        Err(BackendError::NotFound { path }) => assert_eq!(path, missing),
        _ => panic!("expected NotFound for missing manifest path"),
    }

    let invalid_dir = temp.path().join("invalid");
    let invalid_manifest = temp.write("invalid/plugin.json", b"{");
    match Plugin::load(&invalid_dir) {
        Err(BackendError::ManifestInvalid { path, .. }) => assert_eq!(path, invalid_manifest),
        _ => panic!("expected ManifestInvalid for directory manifest"),
    }

    let invalid_json = temp.write("bad.json", b"[]");
    match Plugin::load(&invalid_json) {
        Err(BackendError::ManifestInvalid { path, .. }) => assert_eq!(path, invalid_json),
        _ => panic!("expected ManifestInvalid for json file"),
    }

    let valid_dir = temp.path().join("valid");
    let manifest_path = temp.write(
        "valid/plugin.json",
        manifest_json("missing_library.bin").as_bytes(),
    );
    let resolved_library = valid_dir.join("missing_library.bin");
    match Plugin::load(&valid_dir) {
        Err(BackendError::Library { path, .. }) => assert_eq!(path, resolved_library),
        _ => panic!("expected Library error for missing resolved library"),
    }
    match Plugin::load(&manifest_path) {
        Err(BackendError::Library { path, .. }) => assert_eq!(path, resolved_library),
        _ => panic!("expected Library error for manifest file"),
    }
    let upper_manifest = temp.write(
        "valid/PLUGIN.JSON",
        manifest_json("missing_library.bin").as_bytes(),
    );
    match Plugin::load(&upper_manifest) {
        Err(BackendError::Library { path, .. }) => assert_eq!(path, resolved_library),
        _ => panic!("expected Library error for uppercase .JSON manifest"),
    }

    let empty_dir = valid_dir.join("empty");
    std::fs::create_dir_all(&empty_dir).expect("create empty dir");
    let empty_manifest = empty_dir.join("plugin.json");
    match Plugin::load(&empty_dir) {
        Err(BackendError::NotFound { path }) => assert_eq!(path, empty_manifest),
        _ => panic!("expected NotFound for directory without plugin.json"),
    }

    let invalid_library = temp.write("valid/not_library.bin", b"not a shared library");
    match Plugin::load(&invalid_library) {
        Err(BackendError::Library { path, .. }) => assert_eq!(path, invalid_library),
        _ => panic!("expected Library error for invalid library file"),
    }
}

#[test]
fn plugin_info_decoding_validates_fields() {
    let mut info = empty_plugin_info();
    write_fixed(&mut info.name, "test-plugin");
    write_fixed(&mut info.plugin_version, "1.2.3");
    write_fixed(&mut info.vendor, "test-vendor");
    write_fixed(&mut info.arch, "test-arch");
    info.abi_major = KESTREL_BACKEND_ABI_MAJOR;
    info.abi_minor = KESTREL_BACKEND_ABI_MINOR;
    info.device_count = 2;
    info.feature_mask = 0x55;
    let metadata = decode_plugin_info(&info).expect("valid plugin info");
    assert_eq!(
        metadata,
        PluginMetadata {
            name: String::from("test-plugin"),
            plugin_version: String::from("1.2.3"),
            vendor: String::from("test-vendor"),
            arch: String::from("test-arch"),
            abi_major: KESTREL_BACKEND_ABI_MAJOR,
            abi_minor: KESTREL_BACKEND_ABI_MINOR,
            device_count: 2,
            feature_mask: 0x55,
        }
    );

    for wrong_minor in [1, 2, KESTREL_BACKEND_ABI_MINOR + 1] {
        let mut wrong_minor_info = info;
        wrong_minor_info.abi_minor = wrong_minor;
        assert!(
            matches!(
                decode_plugin_info(&wrong_minor_info),
                Err(BackendError::Abi { .. })
            ),
            "abi_minor {wrong_minor} must be rejected"
        );
    }

    let mut small = info;
    small.struct_size = 4;
    assert!(matches!(
        decode_plugin_info(&small),
        Err(BackendError::Abi { .. })
    ));

    let mut wrong_major = info;
    wrong_major.abi_major = 0;
    assert!(matches!(
        decode_plugin_info(&wrong_major),
        Err(BackendError::Abi { .. })
    ));

    let mut wrong_major = info;
    wrong_major.abi_major = KESTREL_BACKEND_ABI_MAJOR + 1;
    assert!(matches!(
        decode_plugin_info(&wrong_major),
        Err(BackendError::Abi { .. })
    ));

    let mut no_devices = info;
    no_devices.device_count = 0;
    assert!(matches!(
        decode_plugin_info(&no_devices),
        Err(BackendError::Abi { .. })
    ));

    let mut unterminated = info;
    unterminated.name = [b'a'; 64];
    assert!(matches!(
        decode_plugin_info(&unterminated),
        Err(BackendError::Abi { .. })
    ));

    let mut invalid_utf8 = info;
    invalid_utf8.name = [0; 64];
    invalid_utf8.name[0] = 0xff;
    assert!(matches!(
        decode_plugin_info(&invalid_utf8),
        Err(BackendError::Abi { .. })
    ));

    let mut empty_name = info;
    empty_name.name = [0; 64];
    assert!(matches!(
        decode_plugin_info(&empty_name),
        Err(BackendError::Abi { .. })
    ));

    let mut blank_vendor = info;
    write_fixed(&mut blank_vendor.vendor, "   ");
    assert!(matches!(
        decode_plugin_info(&blank_vendor),
        Err(BackendError::Abi { .. })
    ));
}

#[test]
fn device_caps_decoding_validates_layout_version_and_strings() {
    let mut raw = empty_device_caps();
    write_fixed(&mut raw.vendor, "test-vendor");
    write_fixed(&mut raw.device_name, "test-device");
    write_fixed(&mut raw.arch, "test-arch");
    raw.compute_major = 1;
    raw.compute_minor = 2;
    raw.vram_total_bytes = 1024;
    raw.vram_free_bytes = 512;
    raw.memory_bandwidth_bytes_per_sec = 64;
    raw.compute_units = 8;
    raw.max_shared_mem_per_block = 256;
    raw.warp_size = 32;
    raw.concurrency_flags = KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE;
    raw.dtype_mask = dtype_bit(KESTREL_DTYPE_F32);
    raw.quant_mask = quant_bit(KESTREL_QUANT_PER_GROUP);
    raw.feature_mask = KESTREL_FEATURE_TENSOR_CORE;
    raw.max_concurrency_hint = 4;

    let caps = decode_device_caps(&raw).expect("valid caps");
    assert_eq!(caps.vendor, "test-vendor");
    assert_eq!(caps.device_name, "test-device");
    assert_eq!(caps.arch, "test-arch");
    assert_eq!(caps.compute_major, 1);
    assert_eq!(caps.compute_minor, 2);
    assert_eq!(caps.vram_total_bytes, 1024);
    assert_eq!(caps.vram_free_bytes, 512);
    assert_eq!(caps.memory_bandwidth_bytes_per_sec, 64);
    assert_eq!(caps.compute_units, 8);
    assert_eq!(caps.max_shared_mem_per_block, 256);
    assert_eq!(caps.warp_size, 32);
    assert_eq!(
        caps.concurrency_flags,
        KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE
    );
    assert_eq!(caps.dtype_mask, dtype_bit(KESTREL_DTYPE_F32));
    assert_eq!(caps.quant_mask, quant_bit(KESTREL_QUANT_PER_GROUP));
    assert_eq!(caps.feature_mask, KESTREL_FEATURE_TENSOR_CORE);
    assert_eq!(caps.max_concurrency_hint, 4);

    let mut small = raw;
    small.struct_size = 4;
    assert!(matches!(
        decode_device_caps(&small),
        Err(BackendError::Abi { .. })
    ));

    let mut wrong_version = raw;
    wrong_version.caps_version = 2;
    assert!(matches!(
        decode_device_caps(&wrong_version),
        Err(BackendError::Abi { .. })
    ));

    let mut invalid_utf8 = raw;
    invalid_utf8.vendor = [0; 32];
    invalid_utf8.vendor[0] = 0xff;
    assert!(matches!(
        decode_device_caps(&invalid_utf8),
        Err(BackendError::Abi { .. })
    ));
}

#[test]
fn manifest_comparison_requires_matching_major_and_fields() {
    let manifest =
        PluginManifest::from_json_bytes(manifest_json("libtest.so").as_bytes()).expect("manifest");
    let base = PluginMetadata {
        name: manifest.name.clone(),
        plugin_version: manifest.plugin_version.clone(),
        vendor: manifest.vendor.clone(),
        arch: manifest.arch.clone(),
        abi_major: manifest.abi_major,
        abi_minor: manifest.abi_minor,
        device_count: 1,
        feature_mask: 0,
    };
    compare_manifest_with_plugin(&manifest, &base).expect("matching metadata");

    let mut mismatched = base.clone();
    mismatched.abi_major = KESTREL_BACKEND_ABI_MAJOR + 1;
    assert!(matches!(
        compare_manifest_with_plugin(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.abi_minor = 1;
    assert!(matches!(
        compare_manifest_with_plugin(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));
    let mut mismatched = base.clone();
    mismatched.abi_minor = KESTREL_BACKEND_ABI_MINOR + 2;
    assert!(matches!(
        compare_manifest_with_plugin(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.name.push_str("-other");
    assert!(matches!(
        compare_manifest_with_plugin(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.plugin_version.push_str("-other");
    assert!(matches!(
        compare_manifest_with_plugin(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.vendor.push_str("-other");
    assert!(matches!(
        compare_manifest_with_plugin(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base;
    mismatched.arch.push_str("-other");
    assert!(matches!(
        compare_manifest_with_plugin(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));
}

#[test]
fn missing_vtable_function_is_named() {
    let api = KestrelBackendApi::new();
    assert_eq!(first_missing_vtable_function(&api), Some("plugin_release"));

    let mut api = KestrelBackendApi::new();
    fill_base_vtable(&mut api);
    assert_eq!(first_missing_vtable_function(&api), Some("query_extension"));
    api.query_extension = Some(query_extension_success);
    assert_eq!(first_missing_vtable_function(&api), None);
    assert!(api.sigmoid_mul.is_none());
    assert!(api.moe_forward_cached.is_none());
    assert!(api.stream_begin_capture.is_none());
    assert!(api.stream_end_capture.is_none());
    assert!(api.graph_launch.is_none());
    assert!(api.graph_destroy.is_none());
    assert!(api.expert_pool_upload_batch.is_none());
}

macro_rules! stub_fn {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) -> KestrelStatus) => {
        unsafe extern "C" fn $name($($arg: $ty),*) -> KestrelStatus {
            $(let _ = $arg;)*
            KESTREL_OK
        }
    };
}

stub_fn!(stub_release(plugin: *mut KestrelPlugin) -> KestrelStatus);
stub_fn!(stub_device_count(plugin: *mut KestrelPlugin, out: *mut u32) -> KestrelStatus);
stub_fn!(
    stub_device_caps(
        plugin: *mut KestrelPlugin,
        index: u32,
        out: *mut KestrelDeviceCaps,
    ) -> KestrelStatus
);
stub_fn!(
    stub_context_create(
        plugin: *mut KestrelPlugin,
        index: u32,
        out: *mut *mut KestrelContext,
    ) -> KestrelStatus
);
stub_fn!(stub_context_destroy(context: *mut KestrelContext) -> KestrelStatus);
stub_fn!(
    stub_buffer_alloc(
        context: *mut KestrelContext,
        bytes: u64,
        out: *mut *mut KestrelBuffer,
    ) -> KestrelStatus
);
stub_fn!(stub_buffer_free(buffer: *mut KestrelBuffer) -> KestrelStatus);
stub_fn!(
    stub_pinned_host_alloc(
        context: *mut KestrelContext,
        bytes: u64,
        out: *mut *mut KestrelHostBuffer,
        ptr: *mut *mut c_void,
    ) -> KestrelStatus
);
stub_fn!(stub_pinned_host_free(buffer: *mut KestrelHostBuffer) -> KestrelStatus);
stub_fn!(
    stub_stream_create(context: *mut KestrelContext, out: *mut *mut KestrelStream) -> KestrelStatus
);
stub_fn!(stub_stream_destroy(stream: *mut KestrelStream) -> KestrelStatus);
stub_fn!(stub_stream_sync(stream: *mut KestrelStream) -> KestrelStatus);
stub_fn!(
    stub_event_create(context: *mut KestrelContext, out: *mut *mut KestrelEvent) -> KestrelStatus
);
stub_fn!(stub_event_destroy(event: *mut KestrelEvent) -> KestrelStatus);
stub_fn!(stub_event_record(event: *mut KestrelEvent, stream: *mut KestrelStream) -> KestrelStatus);
stub_fn!(
    stub_stream_wait_event(stream: *mut KestrelStream, event: *mut KestrelEvent) -> KestrelStatus
);
stub_fn!(
    stub_event_elapsed_ns(
        start: *mut KestrelEvent,
        end: *mut KestrelEvent,
        out: *mut u64,
    ) -> KestrelStatus
);
stub_fn!(
    stub_copy_h2d(
        stream: *mut KestrelStream,
        src: *const c_void,
        dst: *mut KestrelBuffer,
        offset: u64,
        bytes: u64,
    ) -> KestrelStatus
);
stub_fn!(
    stub_copy_d2h(
        stream: *mut KestrelStream,
        src: *mut KestrelBuffer,
        offset: u64,
        dst: *mut c_void,
        bytes: u64,
    ) -> KestrelStatus
);
stub_fn!(
    stub_copy_d2d(
        stream: *mut KestrelStream,
        dst: *mut KestrelBuffer,
        dst_offset: u64,
        src: *mut KestrelBuffer,
        src_offset: u64,
        bytes: u64,
    ) -> KestrelStatus
);
stub_fn!(
    stub_memset_bytes(
        stream: *mut KestrelStream,
        dst: *mut KestrelBuffer,
        offset: u64,
        value: u32,
        bytes: u64,
    ) -> KestrelStatus
);
stub_fn!(
    stub_prepare_weight(
        context: *mut KestrelContext,
        weight: *const KestrelWeightView,
        out: *mut *mut KestrelPreparedWeight,
    ) -> KestrelStatus
);
stub_fn!(stub_prepared_weight_destroy(weight: *mut KestrelPreparedWeight) -> KestrelStatus);
stub_fn!(
    stub_embedding_lookup(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelEmbeddingArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_rms_norm(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelRmsNormArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_add(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelAddArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_silu_and_mul(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelSiluMulArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_rope(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelRopeArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_kv_cache_write(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelKvWriteArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_paged_attention_prefill(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelAttentionArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_paged_attention_decode(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelAttentionArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_gemm(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelGemmArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_argmax(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelArgmaxArgs,
    ) -> KestrelStatus
);
stub_fn!(
    stub_sample(
        context: *mut KestrelContext,
        stream: *mut KestrelStream,
        args: *const KestrelSampleArgs,
    ) -> KestrelStatus
);

fn fill_base_vtable(api: &mut KestrelBackendApi) {
    api.plugin_release = Some(stub_release);
    api.plugin_device_count = Some(stub_device_count);
    api.plugin_device_caps = Some(stub_device_caps);
    api.context_create = Some(stub_context_create);
    api.context_destroy = Some(stub_context_destroy);
    api.buffer_alloc = Some(stub_buffer_alloc);
    api.buffer_free = Some(stub_buffer_free);
    api.pinned_host_alloc = Some(stub_pinned_host_alloc);
    api.pinned_host_free = Some(stub_pinned_host_free);
    api.stream_create = Some(stub_stream_create);
    api.stream_destroy = Some(stub_stream_destroy);
    api.stream_sync = Some(stub_stream_sync);
    api.event_create = Some(stub_event_create);
    api.event_destroy = Some(stub_event_destroy);
    api.event_record = Some(stub_event_record);
    api.stream_wait_event = Some(stub_stream_wait_event);
    api.event_elapsed_ns = Some(stub_event_elapsed_ns);
    api.copy_h2d = Some(stub_copy_h2d);
    api.copy_d2h = Some(stub_copy_d2h);
    api.copy_d2d = Some(stub_copy_d2d);
    api.memset_bytes = Some(stub_memset_bytes);
    api.prepare_weight = Some(stub_prepare_weight);
    api.prepared_weight_destroy = Some(stub_prepared_weight_destroy);
    api.embedding_lookup = Some(stub_embedding_lookup);
    api.rms_norm = Some(stub_rms_norm);
    api.add = Some(stub_add);
    api.silu_and_mul = Some(stub_silu_and_mul);
    api.rope = Some(stub_rope);
    api.kv_cache_write = Some(stub_kv_cache_write);
    api.paged_attention_prefill = Some(stub_paged_attention_prefill);
    api.paged_attention_decode = Some(stub_paged_attention_decode);
    api.gemm = Some(stub_gemm);
    api.argmax = Some(stub_argmax);
    api.sample = Some(stub_sample);
}

unsafe extern "C" fn stub_sigmoid_mul(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelSigmoidMulArgs,
) -> KestrelStatus {
    KESTREL_OK
}

#[test]
fn copy_vtable_requires_full_v1_0_table() {
    let new = KestrelBackendApi::new();
    assert_eq!(
        new.struct_size as usize,
        std::mem::size_of::<KestrelBackendApi>()
    );
    assert_eq!(new.struct_size, KESTREL_BACKEND_API_SIZE);
    assert_eq!(new.abi_major, KESTREL_BACKEND_ABI_MAJOR);
    assert_eq!(new.abi_minor, KESTREL_BACKEND_ABI_MINOR);

    for rejected_size in [
        0,
        4,
        KESTREL_BACKEND_API_SIZE / 2,
        KESTREL_BACKEND_API_SIZE - 8,
        KESTREL_BACKEND_API_SIZE - 1,
    ] {
        let mut short = KestrelBackendApi::new();
        short.struct_size = rejected_size;
        let error = copy_vtable(&short).expect_err("short vtable rejected");
        assert!(error.to_string().contains("struct_size"), "{error}");
    }

    let mut v10 = KestrelBackendApi::new();
    v10.struct_size = KESTREL_BACKEND_API_SIZE;
    v10.sigmoid_mul = Some(stub_sigmoid_mul);
    v10.stream_begin_capture = Some(stub_stream_begin_capture);
    v10.stream_end_capture = Some(stub_stream_end_capture);
    v10.graph_launch = Some(stub_graph_launch);
    v10.graph_destroy = Some(stub_graph_destroy);
    v10.expert_pool_upload_batch = Some(stub_expert_pool_upload_batch);
    let copied = copy_vtable(&v10).expect("v1.0 vtable accepted");
    assert_eq!(copied.struct_size, KESTREL_BACKEND_API_SIZE);
    assert_eq!(copied.abi_major, KESTREL_BACKEND_ABI_MAJOR);
    assert_eq!(copied.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    assert!(copied.sigmoid_mul.is_some());
    assert!(copied.topk.is_none());
    assert!(copied.stream_begin_capture.is_some());
    assert!(copied.stream_end_capture.is_some());
    assert!(copied.graph_launch.is_some());
    assert!(copied.graph_destroy.is_some());
    assert!(copied.expert_pool_upload_batch.is_some());
}

unsafe extern "C" fn stub_expert_pool_upload_batch(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _pool: *mut KestrelExpertPool,
    _uploads: *const KestrelExpertUpload,
    _count: u64,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_stream_begin_capture(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_stream_end_capture(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _out: *mut *mut KestrelGraph,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_graph_launch(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _graph: *mut KestrelGraph,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_graph_destroy(_graph: *mut KestrelGraph) -> KestrelStatus {
    KESTREL_OK
}
