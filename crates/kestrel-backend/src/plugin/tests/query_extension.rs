// SPDX-License-Identifier: Apache-2.0

use std::ffi::{c_char, c_void};

use kestrel_backend_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_EXTENSION_INFO_SIZE, KESTREL_OK,
    KestrelBackendApi, KestrelExtensionInfo, KestrelPlugin, KestrelStatus,
};

use super::Plugin;
use crate::error::BackendError;
use crate::handles::Context;
use crate::inner::{ContextInner, PluginInner};

static FAKE_EXTENSION_TABLE: [u64; 8] = [48, 1, 0, 0, 0, 0, 0, 0];

pub(super) unsafe extern "C" fn query_extension_success(
    _plugin: *mut KestrelPlugin,
    name: *const c_char,
    want_version: u32,
    out: *mut KestrelExtensionInfo,
) -> KestrelStatus {
    if name.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the test passes a live out pointer.
    unsafe {
        (*out).struct_size = KESTREL_EXTENSION_INFO_SIZE;
        (*out).version = want_version;
        (*out).vtable = FAKE_EXTENSION_TABLE.as_ptr() as *const c_void;
        (*out).vtable_size = 64;
        (*out).reserved0 = 0;
    }
    KESTREL_OK
}

unsafe extern "C" fn query_extension_unsupported(
    _plugin: *mut KestrelPlugin,
    _name: *const c_char,
    _want_version: u32,
    _out: *mut KestrelExtensionInfo,
) -> KestrelStatus {
    KESTREL_ERR_UNSUPPORTED
}

unsafe extern "C" fn query_extension_wrong_version(
    _plugin: *mut KestrelPlugin,
    name: *const c_char,
    want_version: u32,
    out: *mut KestrelExtensionInfo,
) -> KestrelStatus {
    if name.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the test passes a live out pointer.
    unsafe {
        (*out).struct_size = KESTREL_EXTENSION_INFO_SIZE;
        (*out).version = want_version + 1;
        (*out).vtable = FAKE_EXTENSION_TABLE.as_ptr() as *const c_void;
        (*out).vtable_size = 64;
    }
    KESTREL_OK
}

unsafe extern "C" fn query_extension_null_vtable(
    _plugin: *mut KestrelPlugin,
    name: *const c_char,
    want_version: u32,
    out: *mut KestrelExtensionInfo,
) -> KestrelStatus {
    if name.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the test passes a live out pointer.
    unsafe {
        (*out).struct_size = KESTREL_EXTENSION_INFO_SIZE;
        (*out).version = want_version;
        (*out).vtable = std::ptr::null();
        (*out).vtable_size = 64;
    }
    KESTREL_OK
}

unsafe extern "C" fn query_extension_zero_size(
    _plugin: *mut KestrelPlugin,
    name: *const c_char,
    want_version: u32,
    out: *mut KestrelExtensionInfo,
) -> KestrelStatus {
    if name.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the test passes a live out pointer.
    unsafe {
        (*out).struct_size = KESTREL_EXTENSION_INFO_SIZE;
        (*out).version = want_version;
        (*out).vtable = FAKE_EXTENSION_TABLE.as_ptr() as *const c_void;
        (*out).vtable_size = 0;
    }
    KESTREL_OK
}

unsafe extern "C" fn query_extension_short_info(
    _plugin: *mut KestrelPlugin,
    name: *const c_char,
    want_version: u32,
    out: *mut KestrelExtensionInfo,
) -> KestrelStatus {
    if name.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the test passes a live out pointer.
    unsafe {
        (*out).struct_size = 4;
        (*out).version = want_version;
        (*out).vtable = FAKE_EXTENSION_TABLE.as_ptr() as *const c_void;
        (*out).vtable_size = 64;
    }
    KESTREL_OK
}

fn test_plugin(api: KestrelBackendApi) -> Plugin {
    Plugin {
        inner: PluginInner::for_test_with_api(api),
    }
}

#[test]
fn query_extension_success_and_validation_errors() {
    let mut api = KestrelBackendApi::new();
    api.query_extension = Some(query_extension_success);
    let plugin = test_plugin(api);
    let table = plugin.query_extension("qwen4.ops", 7).expect("extension");
    assert_eq!(table.version(), 7);
    assert_eq!(table.vtable_size(), 64);
    assert_eq!(
        table.raw_vtable_ptr(),
        FAKE_EXTENSION_TABLE.as_ptr() as *const c_void
    );

    let error = plugin
        .query_extension("bad\0name", 7)
        .expect_err("interior NUL");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));

    let mut api = KestrelBackendApi::new();
    api.query_extension = Some(query_extension_unsupported);
    let error = test_plugin(api)
        .query_extension("qwen4.ops", 7)
        .expect_err("unsupported extension");
    match error {
        BackendError::Status {
            operation,
            code,
            name,
        } => {
            assert_eq!(operation, "query_extension");
            assert_eq!(code, KESTREL_ERR_UNSUPPORTED);
            assert_eq!(name, "KESTREL_ERR_UNSUPPORTED");
        }
        other => panic!("expected Status UNSUPPORTED, got {other:?}"),
    }

    type QueryExtFn = unsafe extern "C" fn(
        *mut KestrelPlugin,
        *const c_char,
        u32,
        *mut KestrelExtensionInfo,
    ) -> KestrelStatus;
    let failing: [QueryExtFn; 4] = [
        query_extension_wrong_version,
        query_extension_null_vtable,
        query_extension_zero_size,
        query_extension_short_info,
    ];
    for stub in failing {
        let mut api = KestrelBackendApi::new();
        api.query_extension = Some(stub);
        let error = test_plugin(api)
            .query_extension("qwen4.ops", 7)
            .expect_err("abi violation");
        assert!(matches!(error, BackendError::Abi { .. }), "{error:?}");
    }

    let mut api = KestrelBackendApi::new();
    api.query_extension = Some(query_extension_success);
    let context = Context {
        inner: ContextInner::for_test_with_api(api),
    };
    let table = context
        .query_extension("dflash2.ops", 1)
        .expect("context delegates extension query");
    assert_eq!(table.version(), 1);
    assert_eq!(table.vtable_size(), 64);

    let error = test_plugin(KestrelBackendApi::new())
        .query_extension("qwen4.ops", 1)
        .expect_err("missing query_extension");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("query_extension"));
}
