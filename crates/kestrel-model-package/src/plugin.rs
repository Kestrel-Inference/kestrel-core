// SPDX-License-Identifier: Apache-2.0

//! Plugin entry points and the [`Package`] trait shared by model packages.

use std::path::Path;

use kestrel_engine::EngineError;
use kestrel_model_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_ABI_MAJOR,
    KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_API_SIZE, KESTREL_MODEL_PLUGIN_INFO_SIZE, KESTREL_OK,
    KestrelModelApi, KestrelModelPlugin, KestrelModelPluginInfo, KestrelStatus,
};
use kestrel_model_protocol::{ModelProtocol, ProtocolError};

use crate::buffers::copy_fixed;
use crate::chat::protocol_chat_render;
use crate::engine::{
    EngineCreateParams, PackageEngine, engine_create, engine_destroy, engine_generate, engine_stats,
};
use crate::protocol::{
    output_parser_destroy, output_parser_push, protocol_create, protocol_destroy,
    protocol_detokenize, protocol_model_info, protocol_output_parser_create, protocol_tokenize,
};
use crate::round::engine_generate_round;

/// Static package identity reported by `kestrel_model_plugin_query_v1`.
pub struct PackageInfo {
    pub name: &'static [u8],
    pub package_version: &'static [u8],
    pub model_family: &'static [u8],
    pub architecture: &'static [u8],
    pub capability_mask: u64,
}

/// Implemented once per model package crate.
pub trait Package: 'static {
    const INFO: PackageInfo;
    type Engine: PackageEngine + 'static;

    /// Parses model-specific options and loads the model engine.
    fn load_engine(params: EngineCreateParams<'_>) -> Result<Self::Engine, EngineError>;

    /// Opens the model tokenizer/chat/parser protocol for `model_dir`.
    fn create_protocol(model_dir: &Path) -> Result<Box<dyn ModelProtocol>, ProtocolError>;
}

#[repr(C)]
struct PluginHandle {
    _private: u8,
}

/// Returns the Model Package ABI v1.0 function table for `M`.
pub const fn api<M: Package>() -> KestrelModelApi {
    KestrelModelApi {
        struct_size: KESTREL_MODEL_API_SIZE,
        abi_major: KESTREL_MODEL_ABI_MAJOR,
        abi_minor: KESTREL_MODEL_ABI_MINOR,
        flags: 0,
        plugin_release: Some(release),
        engine_create: Some(engine_create::<M>),
        engine_destroy: Some(engine_destroy),
        engine_generate: Some(engine_generate),
        engine_stats: Some(engine_stats),
        protocol_create: Some(protocol_create::<M>),
        protocol_destroy: Some(protocol_destroy),
        protocol_model_info: Some(protocol_model_info),
        protocol_tokenize: Some(protocol_tokenize),
        protocol_detokenize: Some(protocol_detokenize),
        protocol_chat_render: Some(protocol_chat_render),
        protocol_output_parser_create: Some(protocol_output_parser_create),
        output_parser_destroy: Some(output_parser_destroy),
        output_parser_push: Some(output_parser_push),
        engine_generate_round: Some(engine_generate_round),
    }
}

/// # Safety
///
/// `out` must be null or point to a writable `KestrelModelPluginInfo` whose
/// first field (`struct_size`) is readable and whose size is at least
/// `KESTREL_MODEL_PLUGIN_INFO_SIZE` when non-zero.
pub unsafe extern "C" fn query_v1<M: Package>(
    want_major: u32,
    want_minor: u32,
    out: *mut KestrelModelPluginInfo,
) -> KestrelStatus {
    // Minor compatibility: this package (minor KESTREL_MODEL_ABI_MINOR) opens on
    // any host whose minor is at least its own and reports its own minor.
    if want_major != KESTREL_MODEL_ABI_MAJOR || KESTREL_MODEL_ABI_MINOR > want_minor {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: `out` is non-null. Read only struct_size before writing within it.
    let caller_size = unsafe { (*out).struct_size };
    if usize::try_from(caller_size).unwrap_or(usize::MAX) < KESTREL_MODEL_PLUGIN_INFO_SIZE as usize
    {
        return KESTREL_ERR_INVALID_ARG;
    }
    let info = M::INFO;
    let mut plugin_info = KestrelModelPluginInfo {
        struct_size: KESTREL_MODEL_PLUGIN_INFO_SIZE,
        abi_major: KESTREL_MODEL_ABI_MAJOR,
        abi_minor: KESTREL_MODEL_ABI_MINOR,
        reserved0: 0,
        name: [0; 64],
        package_version: [0; 32],
        model_family: [0; 64],
        architecture: [0; 64],
        capability_mask: info.capability_mask,
        reserved1: 0,
    };
    copy_fixed(&mut plugin_info.name, info.name);
    copy_fixed(&mut plugin_info.package_version, info.package_version);
    copy_fixed(&mut plugin_info.model_family, info.model_family);
    copy_fixed(&mut plugin_info.architecture, info.architecture);
    // SAFETY: caller validated struct_size >= KESTREL_MODEL_PLUGIN_INFO_SIZE;
    // copy the full current struct.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&plugin_info as *const KestrelModelPluginInfo).cast::<u8>(),
            out.cast::<u8>(),
            std::mem::size_of::<KestrelModelPluginInfo>(),
        )
    };
    KESTREL_OK
}

/// # Safety
///
/// `plugin_out` and `api_out` must be valid writable out-pointers. On success
/// the caller owns the returned plugin handle and must release it through
/// `KestrelModelApi::plugin_release`.
pub unsafe extern "C" fn open_v1(
    model_api: &'static KestrelModelApi,
    abi_major: u32,
    abi_minor: u32,
    plugin_out: *mut *mut KestrelModelPlugin,
    api_out: *mut *const KestrelModelApi,
) -> KestrelStatus {
    // Minor compatibility: a host older than this package's minor is refused.
    if abi_major != KESTREL_MODEL_ABI_MAJOR || KESTREL_MODEL_ABI_MINOR > abi_minor {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if plugin_out.is_null() || api_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let handle = Box::new(PluginHandle { _private: 0 });
    let raw = Box::into_raw(handle).cast::<KestrelModelPlugin>();
    // SAFETY: both out pointers are non-null and valid.
    unsafe {
        *plugin_out = raw;
        *api_out = model_api;
    }
    KESTREL_OK
}

pub(crate) unsafe extern "C" fn release(plugin: *mut KestrelModelPlugin) -> KestrelStatus {
    if plugin.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: pointer was produced by Box::into_raw in open_v1 and is released once.
    unsafe {
        drop(Box::from_raw(plugin.cast::<PluginHandle>()));
    }
    KESTREL_OK
}

/// Exports the Model Package ABI v1.0 C entry points for a package type.
///
/// Call as `kestrel_model_package::export_model_package!(MyPackage);` at the
/// crate root or ABI module of a model package. The package type must
/// implement [`Package`], and the consuming crate must depend directly on
/// `kestrel-model-abi` because the generated signatures name its types.
///
/// The expansion defines a private `MODEL_API` table plus the
/// `kestrel_model_plugin_query_v1` and `kestrel_model_plugin_open_v1` symbols.
#[macro_export]
macro_rules! export_model_package {
    ($package:ty) => {
        static MODEL_API: ::kestrel_model_abi::KestrelModelApi = $crate::api::<$package>();

        /// # Safety
        ///
        /// `out` must be null or point to a writable `KestrelModelPluginInfo`
        /// whose first field (`struct_size`) is readable and whose size is at
        /// least `KESTREL_MODEL_PLUGIN_INFO_SIZE` when non-zero.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn kestrel_model_plugin_query_v1(
            want_major: u32,
            want_minor: u32,
            out: *mut ::kestrel_model_abi::KestrelModelPluginInfo,
        ) -> ::kestrel_model_abi::KestrelStatus {
            unsafe { $crate::query_v1::<$package>(want_major, want_minor, out) }
        }

        /// # Safety
        ///
        /// `plugin_out` and `api_out` must be valid writable out-pointers. On
        /// success the caller owns the returned plugin handle and must release
        /// it through `KestrelModelApi::plugin_release`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn kestrel_model_plugin_open_v1(
            abi_major: u32,
            abi_minor: u32,
            plugin_out: *mut *mut ::kestrel_model_abi::KestrelModelPlugin,
            api_out: *mut *const ::kestrel_model_abi::KestrelModelApi,
        ) -> ::kestrel_model_abi::KestrelStatus {
            unsafe { $crate::open_v1(&MODEL_API, abi_major, abi_minor, plugin_out, api_out) }
        }
    };
}
