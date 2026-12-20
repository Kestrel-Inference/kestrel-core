// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{
    KESTREL_ERR_ABORTED, KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_CANCELLED, KESTREL_ERR_DEVICE,
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_NOT_FOUND,
    KESTREL_ERR_OUT_OF_MEMORY, KESTREL_ERR_UNSUPPORTED, KESTREL_OK,
};

use super::{BackendError, status_name};

#[test]
fn status_names_match_abi_constants() {
    let cases = [
        (KESTREL_OK, "KESTREL_OK"),
        (KESTREL_ERR_INVALID_ARG, "KESTREL_ERR_INVALID_ARG"),
        (KESTREL_ERR_UNSUPPORTED, "KESTREL_ERR_UNSUPPORTED"),
        (KESTREL_ERR_OUT_OF_MEMORY, "KESTREL_ERR_OUT_OF_MEMORY"),
        (KESTREL_ERR_DEVICE, "KESTREL_ERR_DEVICE"),
        (KESTREL_ERR_CANCELLED, "KESTREL_ERR_CANCELLED"),
        (KESTREL_ERR_ABORTED, "KESTREL_ERR_ABORTED"),
        (KESTREL_ERR_INTERNAL, "KESTREL_ERR_INTERNAL"),
        (KESTREL_ERR_NOT_FOUND, "KESTREL_ERR_NOT_FOUND"),
        (KESTREL_ERR_BUFFER_TOO_SMALL, "KESTREL_ERR_BUFFER_TOO_SMALL"),
        (999, "UNKNOWN"),
    ];
    for (code, expected) in cases {
        assert_eq!(status_name(code), expected);
    }
}

#[test]
fn status_error_exposes_operation_code_and_name() {
    let error = BackendError::status("gemm", KESTREL_ERR_OUT_OF_MEMORY);
    match &error {
        BackendError::Status {
            operation,
            code,
            name,
        } => {
            assert_eq!(*operation, "gemm");
            assert_eq!(*code, KESTREL_ERR_OUT_OF_MEMORY);
            assert_eq!(*name, "KESTREL_ERR_OUT_OF_MEMORY");
        }
        other => panic!("expected Status, got {other:?}"),
    }
    let rendered = error.to_string();
    assert!(rendered.contains("gemm"));
    assert!(rendered.contains("KESTREL_ERR_OUT_OF_MEMORY"));
    assert!(rendered.contains(&KESTREL_ERR_OUT_OF_MEMORY.to_string()));
}

#[test]
fn variants_render_path_and_message() {
    let not_found = BackendError::NotFound {
        path: "plugins/demo".into(),
    };
    assert!(not_found.to_string().contains("plugins/demo"));

    let manifest_invalid = BackendError::ManifestInvalid {
        path: "plugins/demo/plugin.json".into(),
        message: "abiMajor must be 2".into(),
    };
    let rendered = manifest_invalid.to_string();
    assert!(rendered.contains("plugins/demo/plugin.json"));
    assert!(rendered.contains("abiMajor must be 2"));

    let abi = BackendError::abi("bad vtable");
    assert!(abi.to_string().contains("bad vtable"));

    let invalid = BackendError::invalid_argument("bad shape");
    assert!(invalid.to_string().contains("bad shape"));

    let symbol = BackendError::Symbol {
        message: "missing kestrel_plugin_query_v1".into(),
    };
    assert!(symbol.to_string().contains("kestrel_plugin_query_v1"));
}
