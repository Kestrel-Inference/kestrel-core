// SPDX-License-Identifier: Apache-2.0

#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

use core::mem::size_of;
use core::ptr;
use std::path::{Path, PathBuf};

use kestrel_backend_abi::*;
use libloading::Library;

pub(crate) fn resolve_plugin_path() -> PathBuf {
    if let Some(path) = std::env::var_os("KESTREL_REF_PLUGIN_PATH") {
        return PathBuf::from(path);
    }
    let debug_dir = match std::env::var_os("CARGO_TARGET_DIR") {
        Some(target_dir) => PathBuf::from(target_dir).join("debug"),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("target")
            .join("debug"),
    };
    let library = if cfg!(target_os = "windows") {
        "kestrel_backend_cpu.dll"
    } else if cfg!(target_os = "macos") {
        "libkestrel_backend_cpu.dylib"
    } else {
        "libkestrel_backend_cpu.so"
    };
    debug_dir.join(library)
}

pub(crate) struct Symbols {
    _library: Library,
    pub(crate) query: KestrelPluginQueryV1Fn,
    pub(crate) open: KestrelPluginOpenV1Fn,
}

impl Symbols {
    pub(crate) fn load(path: &Path) -> Self {
        assert!(
            path.is_file(),
            "built plugin cdylib not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu`",
            path.display()
        );
        // SAFETY: loading a caller-selected conformance plugin fixture; errors map to a test failure.
        let library = unsafe { Library::new(path) }
            .unwrap_or_else(|error| panic!("load {}: {error}", path.display()));
        let query =
            match unsafe { library.get::<KestrelPluginQueryV1Fn>(b"kestrel_plugin_query_v1\0") } {
                Ok(symbol) => *symbol,
                Err(error) => panic!("missing symbol kestrel_plugin_query_v1: {error}"),
            };
        let open =
            match unsafe { library.get::<KestrelPluginOpenV1Fn>(b"kestrel_plugin_open_v1\0") } {
                Ok(symbol) => *symbol,
                Err(error) => panic!("missing symbol kestrel_plugin_open_v1: {error}"),
            };
        Self {
            _library: library,
            query,
            open,
        }
    }

    pub(crate) fn query_info(&self) -> KestrelPluginInfo {
        let mut info = empty_plugin_info();
        info.struct_size = size_of::<KestrelPluginInfo>() as u32;
        let status = unsafe {
            (self.query)(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &mut info,
            )
        };
        assert_eq!(status, KESTREL_OK, "query v1.0");
        assert_eq!(info.abi_major, KESTREL_BACKEND_ABI_MAJOR);
        assert_eq!(info.abi_major, 1);
        assert_eq!(info.abi_minor, KESTREL_BACKEND_ABI_MINOR);
        assert_eq!(info.abi_minor, 0);
        info
    }

    pub(crate) fn open_plugin(
        &self,
        info: &KestrelPluginInfo,
    ) -> (*mut KestrelPlugin, KestrelBackendApi) {
        let mut plugin = ptr::null_mut();
        let mut api_ptr: *const KestrelBackendApi = ptr::null();
        let status = unsafe {
            (self.open)(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                info,
                &mut plugin,
                &mut api_ptr,
            )
        };
        assert_eq!(status, KESTREL_OK, "open v1.0");
        assert!(!plugin.is_null(), "open returned null plugin");
        assert!(!api_ptr.is_null(), "open returned null vtable");
        let api = copy_vtable_base(api_ptr);
        assert_eq!(api.abi_major, KESTREL_BACKEND_ABI_MAJOR);
        assert_eq!(api.abi_major, 1);
        assert_eq!(api.abi_minor, KESTREL_BACKEND_ABI_MINOR);
        assert_eq!(api.abi_minor, 0);
        (plugin, api)
    }
}

pub(crate) fn copy_vtable_base(api_ptr: *const KestrelBackendApi) -> KestrelBackendApi {
    // SAFETY: api_ptr is non-null and its first field is the ABI-mandated struct_size.
    let raw_struct_size = unsafe { ptr::read_unaligned(api_ptr.cast::<u32>()) };
    assert!(
        raw_struct_size >= KESTREL_BACKEND_API_SIZE,
        "vtable struct_size {raw_struct_size} < required v1.0 size {}",
        KESTREL_BACKEND_API_SIZE
    );
    let mut api = KestrelBackendApi::new();
    let copy_len = (raw_struct_size as usize).min(size_of::<KestrelBackendApi>());
    // SAFETY: plugin guarantees api_ptr covers raw_struct_size >= v1.0 vtable size
    // bytes; the host copies min(api->struct_size, KESTREL_BACKEND_API_SIZE) into a zeroed local.
    unsafe {
        ptr::copy_nonoverlapping(
            api_ptr.cast::<u8>(),
            ptr::addr_of_mut!(api).cast::<u8>(),
            copy_len,
        );
    }
    assert_eq!(api.struct_size, raw_struct_size);
    api
}

pub(crate) fn query_extension_info(
    api: &KestrelBackendApi,
    plugin: *mut KestrelPlugin,
    name: &core::ffi::CStr,
    want_version: u32,
) -> Result<KestrelExtensionInfo, KestrelStatus> {
    let query = api.query_extension.expect("query_extension");
    let mut info = empty_extension_info();
    info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    let status = unsafe { query(plugin, name.as_ptr(), want_version, &mut info) };
    if status == KESTREL_OK {
        Ok(info)
    } else {
        Err(status)
    }
}

pub(crate) fn fixed_utf8(bytes: &[u8], label: &str) -> String {
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or_else(|| panic!("{label} is not NUL-terminated"));
    let text = String::from_utf8(bytes[..end].to_vec())
        .unwrap_or_else(|error| panic!("{label} is not valid UTF-8: {error}"));
    assert!(!text.trim().is_empty(), "{label} is empty");
    text
}

pub(crate) fn check_vtable_complete(api: &KestrelBackendApi) {
    macro_rules! assert_vtable_entry {
        ($($field:ident),+ $(,)?) => {
            $(assert!(api.$field.is_some(), "missing vtable entry {}", stringify!($field));)+
        };
    }
    assert_vtable_entry!(
        plugin_release,
        plugin_device_count,
        plugin_device_caps,
        context_create,
        context_destroy,
        buffer_alloc,
        buffer_free,
        pinned_host_alloc,
        pinned_host_free,
        stream_create,
        stream_destroy,
        stream_sync,
        event_create,
        event_destroy,
        event_record,
        stream_wait_event,
        event_elapsed_ns,
        copy_h2d,
        copy_d2h,
        copy_d2d,
        memset_bytes,
        prepare_weight,
        prepared_weight_destroy,
        embedding_lookup,
        rms_norm,
        add,
        silu_and_mul,
        rope,
        kv_cache_write,
        paged_attention_prefill,
        paged_attention_decode,
        gemm,
        argmax,
        sample,
        query_extension,
        sigmoid_mul,
        topk,
        moe_forward,
        moe_route,
        expert_pool_create,
        expert_pool_destroy,
        expert_pool_upload,
        moe_forward_cached,
        expert_pool_upload_batch,
    );
}
