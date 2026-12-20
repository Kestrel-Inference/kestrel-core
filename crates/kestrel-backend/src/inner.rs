// SPDX-License-Identifier: Apache-2.0

use std::fmt;
use std::sync::Arc;

use kestrel_backend_abi::{KestrelBackendApi, KestrelContext, KestrelPlugin};
use libloading::Library;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginMetadata {
    pub name: String,
    pub plugin_version: String,
    pub vendor: String,
    pub arch: String,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub device_count: u32,
    pub feature_mask: u64,
}

pub(crate) struct PluginInner {
    _library: Option<Library>,
    plugin_ptr: *mut KestrelPlugin,
    api: KestrelBackendApi,
    metadata: PluginMetadata,
}

impl PluginInner {
    pub(crate) fn new(
        library: Library,
        plugin_ptr: *mut KestrelPlugin,
        api: KestrelBackendApi,
        metadata: PluginMetadata,
    ) -> Self {
        Self {
            _library: Some(library),
            plugin_ptr,
            api,
            metadata,
        }
    }

    pub(crate) fn plugin_ptr(&self) -> *mut KestrelPlugin {
        self.plugin_ptr
    }

    pub(crate) fn api(&self) -> &KestrelBackendApi {
        &self.api
    }

    pub(crate) fn metadata(&self) -> &PluginMetadata {
        &self.metadata
    }

    #[cfg(test)]
    pub(crate) fn for_test_with_api(api: KestrelBackendApi) -> Arc<Self> {
        Arc::new(Self {
            _library: None,
            plugin_ptr: std::ptr::null_mut(),
            api,
            metadata: PluginMetadata {
                name: String::from("test"),
                plugin_version: String::from("0"),
                vendor: String::from("test"),
                arch: String::from("test"),
                abi_major: kestrel_backend_abi::KESTREL_BACKEND_ABI_MAJOR,
                abi_minor: kestrel_backend_abi::KESTREL_BACKEND_ABI_MINOR,
                device_count: 0,
                feature_mask: 0,
            },
        })
    }
}

impl fmt::Debug for PluginInner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PluginInner")
            .field("plugin_ptr", &self.plugin_ptr)
            .field("metadata", &self.metadata)
            .finish_non_exhaustive()
    }
}

impl Drop for PluginInner {
    fn drop(&mut self) {
        if let Some(release) = self.api.plugin_release
            && !self.plugin_ptr.is_null()
        {
            // SAFETY: plugin_ptr was returned by kestrel_plugin_open_v1 and is released once
            // while the library is still loaded because Drop::drop runs before fields drop.
            let _ = unsafe { release(self.plugin_ptr) };
        }
    }
}

pub(crate) struct ContextInner {
    plugin: Arc<PluginInner>,
    raw: *mut KestrelContext,
}

impl fmt::Debug for ContextInner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ContextInner")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl ContextInner {
    pub(crate) fn new(plugin: Arc<PluginInner>, raw: *mut KestrelContext) -> Self {
        Self { plugin, raw }
    }

    pub(crate) fn raw(&self) -> *mut KestrelContext {
        self.raw
    }

    pub(crate) fn plugin_inner(&self) -> &Arc<PluginInner> {
        &self.plugin
    }

    pub(crate) fn api(&self) -> &KestrelBackendApi {
        self.plugin.api()
    }

    #[cfg(test)]
    pub(crate) fn for_test() -> Arc<Self> {
        Self::for_test_with_api(KestrelBackendApi::new())
    }

    #[cfg(test)]
    pub(crate) fn for_test_with_api(api: KestrelBackendApi) -> Arc<Self> {
        Arc::new(Self {
            plugin: PluginInner::for_test_with_api(api),
            raw: std::ptr::null_mut(),
        })
    }
}

impl Drop for ContextInner {
    fn drop(&mut self) {
        if let Some(destroy) = self.plugin.api().context_destroy
            && !self.raw.is_null()
        {
            // SAFETY: raw was returned by context_create and is destroyed once while the
            // plugin remains alive through the retained Arc<PluginInner>.
            let _ = unsafe { destroy(self.raw) };
        }
    }
}
