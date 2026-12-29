// SPDX-License-Identifier: Apache-2.0

use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::Arc;

use kestrel_model_abi::{
    KESTREL_MODEL_ABI_MAJOR, KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_V1_0_API_SIZE, KestrelModelApi,
    KestrelModelPlugin, KestrelModelPluginInfo, KestrelModelPluginOpenV1Fn,
    KestrelModelPluginQueryV1Fn, KestrelStatus, empty_model_plugin_info, status_is_ok,
};
use libloading::Library;

use crate::error::BackendError;
use crate::ffi::{check_status, decode_required_utf8};
use crate::model::manifest::{MODEL_MANIFEST_FILE, ModelManifest, capability_mask_from_names};

const QUERY_SYMBOL: &[u8] = b"kestrel_model_plugin_query_v1\0";
const OPEN_SYMBOL: &[u8] = b"kestrel_model_plugin_open_v1\0";
const QUERY_OPERATION: &str = "kestrel_model_plugin_query_v1";
const OPEN_OPERATION: &str = "kestrel_model_plugin_open_v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPackageMetadata {
    pub name: String,
    pub package_version: String,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub model_family: String,
    pub architecture: String,
    pub capabilities: u64,
}

#[derive(Debug, Clone)]
pub struct ModelPackage {
    inner: Arc<ModelPackageInner>,
}

impl ModelPackage {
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
            return Self::load_from_manifest(&path.join(MODEL_MANIFEST_FILE));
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
        let manifest = ModelManifest::load(manifest_path)?;
        let library_path = manifest.library_path(manifest_path)?;
        load_model(&library_path, Some(&manifest))
    }

    pub fn load_library(library_path: &Path) -> Result<Self, BackendError> {
        load_model(library_path, None)
    }

    pub fn metadata(&self) -> &ModelPackageMetadata {
        self.inner.metadata()
    }

    pub(super) fn inner(&self) -> &Arc<ModelPackageInner> {
        &self.inner
    }

    #[cfg(test)]
    pub(super) fn for_test(inner: Arc<ModelPackageInner>) -> Self {
        Self { inner }
    }
}

pub(super) struct ModelPackageInner {
    _library: Option<Library>,
    plugin_ptr: *mut KestrelModelPlugin,
    api: KestrelModelApi,
    metadata: ModelPackageMetadata,
}

impl ModelPackageInner {
    fn new(
        library: Library,
        plugin_ptr: *mut KestrelModelPlugin,
        api: KestrelModelApi,
        metadata: ModelPackageMetadata,
    ) -> Self {
        Self {
            _library: Some(library),
            plugin_ptr,
            api,
            metadata,
        }
    }

    pub(super) fn plugin_ptr(&self) -> *mut KestrelModelPlugin {
        self.plugin_ptr
    }

    pub(super) fn api(&self) -> &KestrelModelApi {
        &self.api
    }

    pub(super) fn metadata(&self) -> &ModelPackageMetadata {
        &self.metadata
    }

    #[cfg(test)]
    pub(super) fn for_test_with_api(api: KestrelModelApi) -> Arc<Self> {
        Arc::new(Self {
            _library: None,
            plugin_ptr: null_mut(),
            api,
            metadata: ModelPackageMetadata {
                name: String::from("test-model"),
                package_version: String::from("0"),
                abi_major: KESTREL_MODEL_ABI_MAJOR,
                abi_minor: KESTREL_MODEL_ABI_MINOR,
                model_family: String::from("test"),
                architecture: String::from("test"),
                capabilities: 0,
            },
        })
    }
}

impl fmt::Debug for ModelPackageInner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelPackageInner")
            .field("plugin_ptr", &self.plugin_ptr)
            .field("metadata", &self.metadata)
            .finish_non_exhaustive()
    }
}

impl Drop for ModelPackageInner {
    fn drop(&mut self) {
        if let Some(release) = self.api.plugin_release
            && !self.plugin_ptr.is_null()
        {
            // SAFETY: plugin_ptr was returned by kestrel_model_plugin_open_v1 and is released
            // once while the library is still loaded because Drop::drop runs before fields drop.
            let _ = unsafe { release(self.plugin_ptr) };
        }
    }
}

pub(super) fn require_model_fn<T: Copy>(
    function: Option<T>,
    field: &'static str,
) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "model vtable is missing required function pointer `{field}`"
        ))
    })
}

/// Runs `query` at the host's minor, falling back to the oldest supported
/// minor (0) when a package built for an older minor refuses the newer one.
/// Returns the raw status of the accepted attempt.
fn query_with_minor_fallback(
    mut query: impl FnMut(u32) -> KestrelStatus,
) -> Result<KestrelStatus, BackendError> {
    let status = query(KESTREL_MODEL_ABI_MINOR);
    if status_is_ok(status) || KESTREL_MODEL_ABI_MINOR == 0 {
        return Ok(status);
    }
    if status != kestrel_model_abi::KESTREL_ERR_UNSUPPORTED {
        return Ok(status);
    }
    Ok(query(0))
}

/// Minor to request when opening the package: the minor it reported, capped
/// at the host's minor. A package that reported an older minor is opened with
/// that same minor (the host then treats its vtable as an older table).
fn query_minor_for(info: &KestrelModelPluginInfo) -> u32 {
    info.abi_minor.min(KESTREL_MODEL_ABI_MINOR)
}

/// Runs `open` at `minor`, retrying at minor 0 when a package built for an
/// older minor refuses the requested one.
fn open_with_minor_fallback(
    minor: u32,
    mut open: impl FnMut(u32) -> KestrelStatus,
) -> Result<KestrelStatus, BackendError> {
    let status = open(minor);
    if status_is_ok(status) || minor == 0 {
        return Ok(status);
    }
    if status != kestrel_model_abi::KESTREL_ERR_UNSUPPORTED {
        return Ok(status);
    }
    Ok(open(0))
}

fn load_model(
    library_path: &Path,
    manifest: Option<&ModelManifest>,
) -> Result<ModelPackage, BackendError> {
    // SAFETY: loading an arbitrary dynamic library is the model package boundary; errors mapped.
    let library = unsafe { Library::new(library_path) }.map_err(|error| BackendError::Library {
        path: library_path.to_path_buf(),
        message: error.to_string(),
    })?;

    // SAFETY: symbol lookup against the just-loaded library; lifetime tied to `library`.
    let query_symbol = unsafe { library.get::<KestrelModelPluginQueryV1Fn>(QUERY_SYMBOL) }
        .map_err(|error| BackendError::Symbol {
            message: format!("kestrel_model_plugin_query_v1: {error}"),
        })?;
    let query = *query_symbol;

    // SAFETY: symbol lookup against the just-loaded library.
    let open_symbol =
        unsafe { library.get::<KestrelModelPluginOpenV1Fn>(OPEN_SYMBOL) }.map_err(|error| {
            BackendError::Symbol {
                message: format!("kestrel_model_plugin_open_v1: {error}"),
            }
        })?;
    let open = *open_symbol;

    let mut info = empty_model_plugin_info();
    // Minor negotiation: a package built for an older minor refuses a newer
    // request, so fall back to the oldest minor the host still understands
    // (minor 0). The package reports its own minor in `info`.
    let status = query_with_minor_fallback(|want_minor| {
        // SAFETY: query is the model package v1 entry point and info is a valid host struct.
        unsafe { query(KESTREL_MODEL_ABI_MAJOR, want_minor, &mut info) }
    })?;
    check_status(QUERY_OPERATION, status)?;

    let metadata = decode_model_plugin_info(&info)?;
    if let Some(manifest) = manifest {
        compare_manifest_with_model(manifest, &metadata)?;
    }

    let mut plugin_ptr: *mut KestrelModelPlugin = null_mut();
    let mut api_ptr: *const KestrelModelApi = null();
    let open_minor = query_minor_for(&info);
    // SAFETY: open is the model package v1 entry point; outputs are valid local pointers.
    let status = open_with_minor_fallback(open_minor, |want_minor| unsafe {
        open(
            KESTREL_MODEL_ABI_MAJOR,
            want_minor,
            &mut plugin_ptr,
            &mut api_ptr,
        )
    })?;
    check_status(OPEN_OPERATION, status)?;
    if plugin_ptr.is_null() || api_ptr.is_null() {
        return Err(BackendError::abi(
            "kestrel_model_plugin_open_v1 returned a null plugin or vtable pointer",
        ));
    }

    let api = match copy_model_vtable(api_ptr) {
        Ok(api) => api,
        Err(error) => {
            release_raw_open_model(api_ptr, plugin_ptr);
            return Err(error);
        }
    };
    if api.abi_major != KESTREL_MODEL_ABI_MAJOR || api.abi_minor > KESTREL_MODEL_ABI_MINOR {
        release_open_model(&api, plugin_ptr);
        return Err(BackendError::abi(format!(
            "model vtable ABI {}.{} is unsupported; host supports {}.0..={}.{}",
            api.abi_major,
            api.abi_minor,
            KESTREL_MODEL_ABI_MAJOR,
            KESTREL_MODEL_ABI_MAJOR,
            KESTREL_MODEL_ABI_MINOR
        )));
    }
    if let Some(missing) = first_missing_model_vtable_function(&api, api.abi_minor) {
        release_open_model(&api, plugin_ptr);
        return Err(BackendError::abi(format!(
            "model vtable is missing required function pointer `{missing}`"
        )));
    }

    let inner = ModelPackageInner::new(library, plugin_ptr, api, metadata);
    Ok(ModelPackage {
        inner: Arc::new(inner),
    })
}

fn copy_model_vtable(api_ptr: *const KestrelModelApi) -> Result<KestrelModelApi, BackendError> {
    let vtable_size = size_of::<KestrelModelApi>();
    // SAFETY: api_ptr is non-null and its first field is the ABI-mandated struct_size.
    let api_struct_size = unsafe { std::ptr::read_unaligned(api_ptr.cast::<u32>()) };
    let api_base_size = KESTREL_MODEL_V1_0_API_SIZE as usize;
    if (api_struct_size as usize) < api_base_size {
        return Err(BackendError::abi(format!(
            "model vtable struct_size {api_struct_size} is smaller than {api_base_size}"
        )));
    }
    let mut api = KestrelModelApi::new();
    // SAFETY: the plugin guarantees api_ptr covers api_struct_size bytes; the copy is
    // bounded by both the reported struct_size and the host vtable size, so a minor 0
    // table (128 bytes) leaves the newer trailing entries None.
    // A future minor may report a larger table than this host knows; the copy
    // stops at the host's vtable size (newer trailing entries are ignored).
    let copy_len = usize::min(api_struct_size as usize, vtable_size);
    debug_assert!(copy_len <= vtable_size);
    unsafe {
        std::ptr::copy_nonoverlapping(
            api_ptr.cast::<u8>(),
            (&mut api as *mut KestrelModelApi).cast::<u8>(),
            copy_len,
        );
    }
    Ok(api)
}

fn decode_model_plugin_info(
    info: &KestrelModelPluginInfo,
) -> Result<ModelPackageMetadata, BackendError> {
    let base_size = kestrel_backend_abi::abi_size::<KestrelModelPluginInfo>();
    if info.struct_size < base_size {
        return Err(BackendError::abi(format!(
            "KestrelModelPluginInfo struct_size {} is smaller than {base_size}",
            info.struct_size
        )));
    }
    if info.abi_major != KESTREL_MODEL_ABI_MAJOR || info.abi_minor > KESTREL_MODEL_ABI_MINOR {
        return Err(BackendError::abi(format!(
            "model package reported unsupported ABI version {}.{}; host supports {}.0..={}.{}",
            info.abi_major,
            info.abi_minor,
            KESTREL_MODEL_ABI_MAJOR,
            KESTREL_MODEL_ABI_MAJOR,
            KESTREL_MODEL_ABI_MINOR
        )));
    }
    Ok(ModelPackageMetadata {
        name: decode_required_utf8(&info.name, "name")?,
        package_version: decode_required_utf8(&info.package_version, "package_version")?,
        model_family: decode_required_utf8(&info.model_family, "model_family")?,
        architecture: decode_required_utf8(&info.architecture, "architecture")?,
        abi_major: info.abi_major,
        abi_minor: info.abi_minor,
        capabilities: info.capability_mask,
    })
}

fn compare_manifest_with_model(
    manifest: &ModelManifest,
    metadata: &ModelPackageMetadata,
) -> Result<(), BackendError> {
    if manifest.abi_major != metadata.abi_major || manifest.abi_minor != metadata.abi_minor {
        return Err(BackendError::abi(format!(
            "manifest ABI version {}.{} does not match model package ABI version {}.{}",
            manifest.abi_major, manifest.abi_minor, metadata.abi_major, metadata.abi_minor
        )));
    }
    let manifest_capabilities = capability_mask_from_names(&manifest.capabilities);
    let fields = [
        ("name", manifest.name.as_str(), metadata.name.as_str()),
        (
            "package_version",
            manifest.package_version.as_str(),
            metadata.package_version.as_str(),
        ),
        (
            "model_family",
            manifest.model_family.as_str(),
            metadata.model_family.as_str(),
        ),
        (
            "architecture",
            manifest.architecture.as_str(),
            metadata.architecture.as_str(),
        ),
    ];
    for (field, manifest_value, package_value) in fields {
        if manifest_value != package_value {
            return Err(BackendError::abi(format!(
                "manifest {field} {manifest_value:?} does not match model package {field} {package_value:?}"
            )));
        }
    }
    if manifest_capabilities != metadata.capabilities {
        return Err(BackendError::abi(format!(
            "manifest capabilities mask {manifest_capabilities:#x} does not match model package capabilities {:#x}",
            metadata.capabilities
        )));
    }
    Ok(())
}

fn release_open_model(api: &KestrelModelApi, plugin_ptr: *mut KestrelModelPlugin) {
    if let Some(release) = api.plugin_release {
        // SAFETY: plugin_ptr was returned by open and has not been released yet.
        let _ = unsafe { release(plugin_ptr) };
    }
}

fn release_raw_open_model(api_ptr: *const KestrelModelApi, plugin_ptr: *mut KestrelModelPlugin) {
    type ReleaseFn = unsafe extern "C" fn(*mut KestrelModelPlugin) -> KestrelStatus;
    let release_offset = std::mem::offset_of!(KestrelModelApi, plugin_release);
    let pointer_size = size_of::<Option<ReleaseFn>>();
    // SAFETY: api_ptr is non-null and its first field is the ABI-mandated struct_size.
    let api_struct_size = unsafe { std::ptr::read_unaligned(api_ptr.cast::<u32>()) };
    if (api_struct_size as usize) < release_offset + pointer_size {
        return;
    }
    // SAFETY: the plugin declared its vtable covers struct_size bytes and the release
    // pointer lies within that range; read_unaligned tolerates unaligned tables.
    let release = unsafe {
        std::ptr::read_unaligned(
            api_ptr
                .cast::<u8>()
                .add(release_offset)
                .cast::<Option<ReleaseFn>>(),
        )
    };
    if let Some(release) = release {
        // SAFETY: plugin_ptr was returned by open and has not been released yet.
        let _ = unsafe { release(plugin_ptr) };
    }
}

/// Names the first `None` entry required by a table of `abi_minor`. Entries
/// added after minor 0 (`engine_generate_round`) are required only from minor 1.
fn first_missing_model_vtable_function(
    api: &KestrelModelApi,
    abi_minor: u32,
) -> Option<&'static str> {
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
        engine_create,
        engine_destroy,
        engine_generate,
        engine_stats,
        protocol_create,
        protocol_destroy,
        protocol_model_info,
        protocol_tokenize,
        protocol_detokenize,
        protocol_chat_render,
        protocol_output_parser_create,
        output_parser_destroy,
        output_parser_push,
    );
    if abi_minor >= 1 {
        check_fields!(engine_generate_round);
    }
    None
}

#[cfg(test)]
mod tests;
