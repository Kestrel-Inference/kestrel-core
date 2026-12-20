// SPDX-License-Identifier: Apache-2.0

use std::ffi::{CString, c_void};
use std::mem::size_of;
use std::path::Path;
use std::ptr::null_mut;
use std::sync::Arc;

use kestrel_backend_abi::{
    KESTREL_BACKEND_ABI_MAJOR, KESTREL_BACKEND_ABI_MINOR, KESTREL_BACKEND_API_SIZE,
    KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE, KESTREL_DEVICE_CAPS_VERSION,
    KESTREL_EXTENSION_INFO_SIZE, KestrelBackendApi, KestrelContext, KestrelDeviceCaps,
    KestrelPlugin, KestrelPluginInfo, KestrelPluginOpenV1Fn, KestrelPluginQueryV1Fn,
    empty_device_caps, empty_extension_info, empty_plugin_info,
};
use libloading::Library;

use crate::error::BackendError;
use crate::ffi::{check_status, decode_fixed_utf8, decode_required_utf8, require_fn};
use crate::handles::Context;
use crate::inner::PluginInner;
use crate::manifest::{PLUGIN_MANIFEST_FILE, PluginManifest};

pub use crate::inner::PluginMetadata;

const QUERY_SYMBOL: &[u8] = b"kestrel_plugin_query_v1\0";
const OPEN_SYMBOL: &[u8] = b"kestrel_plugin_open_v1\0";
const QUERY_OPERATION: &str = "kestrel_plugin_query_v1";
const OPEN_OPERATION: &str = "kestrel_plugin_open_v1";

/// Descriptor for a model-owned extension vtable returned by
/// [`Plugin::query_extension`] or [`Context::query_extension`].
///
/// The vtable pointer is owned by the plugin and stays valid for the plugin
/// lifetime. Extension wrapper crates validate `version` and `vtable_size`
/// before reading the table through [`ExtensionTable::raw_vtable_ptr`].
#[derive(Debug, Clone, Copy)]
pub struct ExtensionTable {
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
}

impl ExtensionTable {
    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn vtable_size(&self) -> u32 {
        self.vtable_size
    }

    /// Returns the plugin-owned extension vtable pointer.
    ///
    /// The pointer is valid for the lifetime of the plugin that returned it.
    /// Reading through the pointer is `unsafe`: callers must first validate
    /// `version` and `vtable_size`, keep the owning [`Plugin`] or [`Context`]
    /// alive, and only read within the vtable's documented layout.
    pub fn raw_vtable_ptr(&self) -> *const c_void {
        self.vtable_ptr
    }
}

#[derive(Debug)]
pub struct Plugin {
    inner: Arc<PluginInner>,
}

impl Plugin {
    pub fn load(path: &Path) -> Result<Self, BackendError> {
        let metadata = match std::fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(BackendError::NotFound {
                    path: path.to_path_buf(),
                });
            }
            Err(error) => {
                return Err(BackendError::Library {
                    path: path.to_path_buf(),
                    message: error.to_string(),
                });
            }
        };
        if metadata.is_dir() {
            return Self::load_from_manifest(&path.join(PLUGIN_MANIFEST_FILE));
        }
        let is_manifest = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
        if is_manifest {
            Self::load_from_manifest(path)
        } else {
            Self::load_library(path)
        }
    }

    pub fn load_from_manifest(manifest_path: &Path) -> Result<Self, BackendError> {
        let manifest = PluginManifest::load(manifest_path)?;
        let library_path = manifest.library_path(manifest_path)?;
        load_plugin(&library_path, Some(&manifest))
    }

    pub fn load_library(library_path: &Path) -> Result<Self, BackendError> {
        load_plugin(library_path, None)
    }

    pub fn metadata(&self) -> &PluginMetadata {
        self.inner.metadata()
    }

    pub fn device_count(&self) -> u32 {
        self.inner.metadata().device_count
    }

    pub fn device_caps(&self, device_index: u32) -> Result<DeviceCaps, BackendError> {
        let device_count = self.inner.metadata().device_count;
        if device_index >= device_count {
            return Err(BackendError::invalid_argument(format!(
                "device index {device_index} is out of range for device count {device_count}"
            )));
        }
        let call = require_fn(self.inner.api().plugin_device_caps, "plugin_device_caps")?;
        let mut raw_caps = empty_device_caps();
        // SAFETY: plugin_ptr is live for the Plugin lifetime and raw_caps is a valid out pointer.
        let status = unsafe { call(self.inner.plugin_ptr(), device_index, &mut raw_caps) };
        check_status("plugin_device_caps", status)?;
        decode_device_caps(&raw_caps)
    }

    pub fn open_context(&self, device_index: u32) -> Result<Context, BackendError> {
        let device_count = self.inner.metadata().device_count;
        if device_index >= device_count {
            return Err(BackendError::invalid_argument(format!(
                "device index {device_index} is out of range for device count {device_count}"
            )));
        }
        let call = require_fn(self.inner.api().context_create, "context_create")?;
        let mut raw: *mut KestrelContext = null_mut();
        // SAFETY: plugin_ptr is live and raw is a valid out pointer.
        let status = unsafe { call(self.inner.plugin_ptr(), device_index, &mut raw) };
        check_status("context_create", status)?;
        if raw.is_null() {
            return Err(BackendError::abi("context_create returned a null context"));
        }
        Ok(Context::from_raw(Arc::clone(&self.inner), raw))
    }

    /// Queries a model-owned extension vtable by exact NUL-terminated name and
    /// exact version.
    ///
    /// The returned table descriptor stays valid while this plugin is alive.
    pub fn query_extension(
        &self,
        name: &str,
        version: u32,
    ) -> Result<ExtensionTable, BackendError> {
        query_extension_impl(&self.inner, name, version)
    }
}

impl Context {
    /// Queries a model-owned extension vtable from the owning plugin by exact
    /// NUL-terminated name and exact version.
    ///
    /// The returned table descriptor stays valid while this context (and its
    /// plugin) are alive.
    pub fn query_extension(
        &self,
        name: &str,
        version: u32,
    ) -> Result<ExtensionTable, BackendError> {
        query_extension_impl(self.inner.plugin_inner(), name, version)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCaps {
    pub vendor: String,
    pub device_name: String,
    pub arch: String,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub memory_bandwidth_bytes_per_sec: u64,
    pub compute_units: u32,
    pub max_shared_mem_per_block: u32,
    pub warp_size: u32,
    pub concurrency_flags: u32,
    pub dtype_mask: u64,
    pub quant_mask: u64,
    pub feature_mask: u64,
    pub max_concurrency_hint: u32,
}

impl DeviceCaps {
    pub fn supports_dtype(&self, dtype: u32) -> bool {
        dtype < u64::BITS && (self.dtype_mask & (1u64 << dtype)) != 0
    }

    pub fn supports_quant(&self, kind: u32) -> bool {
        kind < u64::BITS && (self.quant_mask & (1u64 << kind)) != 0
    }

    pub fn has_feature(&self, feature_mask: u64) -> bool {
        feature_mask != 0 && (self.feature_mask & feature_mask) == feature_mask
    }

    pub fn is_context_thread_safe(&self) -> bool {
        self.concurrency_flags & KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE != 0
    }
}

fn load_plugin(
    library_path: &Path,
    manifest: Option<&PluginManifest>,
) -> Result<Plugin, BackendError> {
    // SAFETY: loading an arbitrary dynamic library is the plugin boundary; errors are mapped.
    let library = unsafe { Library::new(library_path) }.map_err(|error| BackendError::Library {
        path: library_path.to_path_buf(),
        message: error.to_string(),
    })?;

    // SAFETY: symbol lookup against the just-loaded library; the lifetime is tied to `library`.
    let query_symbol =
        unsafe { library.get::<KestrelPluginQueryV1Fn>(QUERY_SYMBOL) }.map_err(|error| {
            BackendError::Symbol {
                message: format!("kestrel_plugin_query_v1: {error}"),
            }
        })?;
    let query = *query_symbol;

    // SAFETY: symbol lookup against the just-loaded library.
    let open_symbol =
        unsafe { library.get::<KestrelPluginOpenV1Fn>(OPEN_SYMBOL) }.map_err(|error| {
            BackendError::Symbol {
                message: format!("kestrel_plugin_open_v1: {error}"),
            }
        })?;
    let open = *open_symbol;

    let mut info = empty_plugin_info();
    // SAFETY: query is the plugin's v1 entry point and info is a valid host-allocated struct.
    let status = unsafe {
        query(
            KESTREL_BACKEND_ABI_MAJOR,
            KESTREL_BACKEND_ABI_MINOR,
            &mut info,
        )
    };
    check_status(QUERY_OPERATION, status)?;

    let metadata = decode_plugin_info(&info)?;
    if let Some(manifest) = manifest {
        compare_manifest_with_plugin(manifest, &metadata)?;
    }

    let mut open_info = info;
    open_info.struct_size = kestrel_backend_abi::abi_size::<KestrelPluginInfo>();
    let mut plugin_ptr: *mut KestrelPlugin = null_mut();
    let mut api_ptr: *const KestrelBackendApi = std::ptr::null();
    // SAFETY: open is the plugin's v1 entry point; outputs are valid local pointers.
    let status = unsafe {
        open(
            KESTREL_BACKEND_ABI_MAJOR,
            KESTREL_BACKEND_ABI_MINOR,
            &open_info,
            &mut plugin_ptr,
            &mut api_ptr,
        )
    };
    check_status(OPEN_OPERATION, status)?;
    if plugin_ptr.is_null() || api_ptr.is_null() {
        return Err(BackendError::abi(
            "kestrel_plugin_open_v1 returned a null plugin or vtable pointer",
        ));
    }

    let api = copy_vtable(api_ptr)?;
    if api.abi_major != KESTREL_BACKEND_ABI_MAJOR || api.abi_minor != KESTREL_BACKEND_ABI_MINOR {
        release_open_plugin(&api, plugin_ptr);
        return Err(BackendError::abi(format!(
            "backend vtable ABI {}.{} is unsupported",
            api.abi_major, api.abi_minor
        )));
    }
    if let Some(missing) = first_missing_vtable_function(&api) {
        release_open_plugin(&api, plugin_ptr);
        return Err(BackendError::abi(format!(
            "backend vtable is missing required function pointer `{missing}`"
        )));
    }

    let inner = PluginInner::new(library, plugin_ptr, api, metadata);
    Ok(Plugin {
        inner: Arc::new(inner),
    })
}

fn query_extension_impl(
    inner: &PluginInner,
    name: &str,
    version: u32,
) -> Result<ExtensionTable, BackendError> {
    let c_name = CString::new(name).map_err(|_| {
        BackendError::invalid_argument("extension name must not contain interior NUL bytes")
    })?;
    let call = require_fn(inner.api().query_extension, "query_extension")?;
    let mut info = empty_extension_info();
    info.struct_size = KESTREL_EXTENSION_INFO_SIZE;
    // SAFETY: the plugin pointer is live for PluginInner, c_name is a valid NUL-terminated
    // string, and info is a valid host-allocated out struct with struct_size set.
    let status = unsafe { call(inner.plugin_ptr(), c_name.as_ptr(), version, &mut info) };
    check_status("query_extension", status)?;
    if info.struct_size < KESTREL_EXTENSION_INFO_SIZE {
        return Err(BackendError::abi(format!(
            "query_extension `{name}` returned struct_size {} smaller than {KESTREL_EXTENSION_INFO_SIZE}",
            info.struct_size
        )));
    }
    if info.version != version {
        return Err(BackendError::abi(format!(
            "query_extension `{name}` returned version {} but {version} was requested",
            info.version
        )));
    }
    if info.vtable.is_null() {
        return Err(BackendError::abi(format!(
            "query_extension `{name}` returned a null vtable pointer"
        )));
    }
    if info.vtable_size == 0 {
        return Err(BackendError::abi(format!(
            "query_extension `{name}` returned a zero vtable size"
        )));
    }
    Ok(ExtensionTable {
        version: info.version,
        vtable_ptr: info.vtable,
        vtable_size: info.vtable_size,
    })
}

fn copy_vtable(api_ptr: *const KestrelBackendApi) -> Result<KestrelBackendApi, BackendError> {
    let required_size = KESTREL_BACKEND_API_SIZE as usize;
    // SAFETY: api_ptr is non-null and its first field is the ABI-mandated struct_size.
    let api_struct_size = unsafe { std::ptr::read_unaligned(api_ptr.cast::<u32>()) };
    if (api_struct_size as usize) < required_size {
        return Err(BackendError::abi(format!(
            "backend vtable struct_size {api_struct_size} is smaller than {required_size}"
        )));
    }
    let mut api = KestrelBackendApi::new();
    let copy_len = usize::min(api_struct_size as usize, required_size);
    debug_assert!(copy_len <= size_of::<KestrelBackendApi>());
    // SAFETY: the plugin guarantees api_ptr covers api_struct_size bytes; the destination
    // buffer is size_of::<KestrelBackendApi>() bytes and copy_len is bounded by
    // KESTREL_BACKEND_API_SIZE.
    unsafe {
        std::ptr::copy_nonoverlapping(
            api_ptr.cast::<u8>(),
            (&mut api as *mut KestrelBackendApi).cast::<u8>(),
            copy_len,
        );
    }
    Ok(api)
}

fn decode_plugin_info(info: &KestrelPluginInfo) -> Result<PluginMetadata, BackendError> {
    let base_size = kestrel_backend_abi::abi_size::<KestrelPluginInfo>();
    if info.struct_size < base_size {
        return Err(BackendError::abi(format!(
            "KestrelPluginInfo struct_size {} is smaller than {base_size}",
            info.struct_size
        )));
    }
    if info.abi_major != KESTREL_BACKEND_ABI_MAJOR || info.abi_minor != KESTREL_BACKEND_ABI_MINOR {
        return Err(BackendError::abi(format!(
            "plugin reported unsupported ABI version {}.{}",
            info.abi_major, info.abi_minor
        )));
    }
    let metadata = PluginMetadata {
        name: decode_required_utf8(&info.name, "name")?,
        plugin_version: decode_required_utf8(&info.plugin_version, "plugin_version")?,
        vendor: decode_required_utf8(&info.vendor, "vendor")?,
        arch: decode_required_utf8(&info.arch, "arch")?,
        abi_major: info.abi_major,
        abi_minor: info.abi_minor,
        device_count: info.device_count,
        feature_mask: info.feature_mask,
    };
    if metadata.device_count == 0 {
        return Err(BackendError::abi("plugin reported zero devices"));
    }
    Ok(metadata)
}

fn compare_manifest_with_plugin(
    manifest: &PluginManifest,
    metadata: &PluginMetadata,
) -> Result<(), BackendError> {
    if manifest.abi_major != metadata.abi_major || manifest.abi_minor != metadata.abi_minor {
        return Err(BackendError::abi(format!(
            "manifest ABI version {}.{} does not match plugin ABI version {}.{}",
            manifest.abi_major, manifest.abi_minor, metadata.abi_major, metadata.abi_minor
        )));
    }
    let fields = [
        ("name", manifest.name.as_str(), metadata.name.as_str()),
        (
            "plugin_version",
            manifest.plugin_version.as_str(),
            metadata.plugin_version.as_str(),
        ),
        ("vendor", manifest.vendor.as_str(), metadata.vendor.as_str()),
        ("arch", manifest.arch.as_str(), metadata.arch.as_str()),
    ];
    for (field, manifest_value, plugin_value) in fields {
        if manifest_value != plugin_value {
            return Err(BackendError::abi(format!(
                "manifest {field} {manifest_value:?} does not match plugin {field} {plugin_value:?}"
            )));
        }
    }
    Ok(())
}

fn decode_device_caps(raw: &KestrelDeviceCaps) -> Result<DeviceCaps, BackendError> {
    let base_size = kestrel_backend_abi::abi_size::<KestrelDeviceCaps>();
    if raw.struct_size < base_size {
        return Err(BackendError::abi(format!(
            "KestrelDeviceCaps struct_size {} is smaller than {base_size}",
            raw.struct_size
        )));
    }
    if raw.caps_version != KESTREL_DEVICE_CAPS_VERSION {
        return Err(BackendError::abi(format!(
            "unsupported device caps version {}, expected {KESTREL_DEVICE_CAPS_VERSION}",
            raw.caps_version
        )));
    }
    Ok(DeviceCaps {
        vendor: decode_fixed_utf8(&raw.vendor, "device caps vendor")?,
        device_name: decode_fixed_utf8(&raw.device_name, "device caps device_name")?,
        arch: decode_fixed_utf8(&raw.arch, "device caps arch")?,
        compute_major: raw.compute_major,
        compute_minor: raw.compute_minor,
        vram_total_bytes: raw.vram_total_bytes,
        vram_free_bytes: raw.vram_free_bytes,
        memory_bandwidth_bytes_per_sec: raw.memory_bandwidth_bytes_per_sec,
        compute_units: raw.compute_units,
        max_shared_mem_per_block: raw.max_shared_mem_per_block,
        warp_size: raw.warp_size,
        concurrency_flags: raw.concurrency_flags,
        dtype_mask: raw.dtype_mask,
        quant_mask: raw.quant_mask,
        feature_mask: raw.feature_mask,
        max_concurrency_hint: raw.max_concurrency_hint,
    })
}

fn release_open_plugin(api: &KestrelBackendApi, plugin_ptr: *mut KestrelPlugin) {
    if let Some(release) = api.plugin_release {
        // SAFETY: plugin_ptr was returned by open and has not been released yet.
        let _ = unsafe { release(plugin_ptr) };
    }
}

fn first_missing_vtable_function(api: &KestrelBackendApi) -> Option<&'static str> {
    macro_rules! check_fields {
        ($($field:ident),+ $(,)?) => {
            $(
                if api.$field.is_none() {
                    return Some(stringify!($field));
                }
            )+
        };
    }
    check_fields!(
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
    );
    None
}

#[cfg(test)]
mod tests;
