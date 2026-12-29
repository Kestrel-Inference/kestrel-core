// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use kestrel_model_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_ABI_MAJOR,
    KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_API_SIZE, KESTREL_MODEL_V1_0_API_SIZE, KESTREL_OK,
    KestrelModelApi, KestrelModelBuffer, KestrelModelChatArgs, KestrelModelChatOutput,
    KestrelModelCreateArgs, KestrelModelDetokenizeArgs, KestrelModelEngine,
    KestrelModelOutputParser, KestrelModelParserArgs, KestrelModelParserOutput,
    KestrelModelParserPushArgs, KestrelModelPlugin, KestrelModelPluginInfo, KestrelModelProtocol,
    KestrelModelProtocolCreateArgs, KestrelModelStats, KestrelModelTokenBuffer,
    KestrelModelTokenizeArgs, KestrelStatus, empty_model_plugin_info, status_is_ok,
};

use super::{
    ModelPackage, ModelPackageInner, compare_manifest_with_model, copy_model_vtable,
    decode_model_plugin_info, first_missing_model_vtable_function, open_with_minor_fallback,
    query_minor_for, query_with_minor_fallback,
};
use crate::error::BackendError;
use crate::model::manifest::ModelManifest;
use crate::tests::TempDir;

fn write_fixed(buffer: &mut [u8], text: &str) {
    buffer.fill(0);
    let bytes = text.as_bytes();
    let len = bytes.len().min(buffer.len().saturating_sub(1));
    buffer[..len].copy_from_slice(&bytes[..len]);
    buffer[len] = 0;
}

fn manifest_value(library_name: &str) -> serde_json::Value {
    serde_json::json!({
        "name": "example-model",
        "packageVersion": "1.0.0",
        "abiMajor": 1,
        "abiMinor": KESTREL_MODEL_ABI_MINOR,
        "modelFamily": "example",
        "architecture": "echo",
        "library": {
            "linuxX64": library_name,
            "linuxArm64": library_name,
            "windowsX64": library_name,
            "macosArm64": library_name,
        },
    })
}

fn model_manifest(library_name: &str) -> ModelManifest {
    ModelManifest::from_json_bytes(manifest_value(library_name).to_string().as_bytes())
        .expect("valid manifest")
}

fn base_info() -> KestrelModelPluginInfo {
    let mut info = empty_model_plugin_info();
    write_fixed(&mut info.name, "example-model");
    write_fixed(&mut info.package_version, "1.0.0");
    write_fixed(&mut info.model_family, "example");
    write_fixed(&mut info.architecture, "echo");
    info
}

#[test]
fn model_plugin_info_decoding_validates_fields() {
    let info = base_info();
    let metadata = decode_model_plugin_info(&info).expect("valid info");
    assert_eq!(metadata.name, "example-model");
    assert_eq!(metadata.package_version, "1.0.0");
    assert_eq!(metadata.model_family, "example");
    assert_eq!(metadata.architecture, "echo");
    assert_eq!(metadata.abi_major, 1);
    assert_eq!(metadata.abi_minor, KESTREL_MODEL_ABI_MINOR);
    assert_eq!(metadata.capabilities, 0);

    for wrong_minor in [KESTREL_MODEL_ABI_MINOR + 1, KESTREL_MODEL_ABI_MINOR + 2, 9] {
        let mut wrong_minor_info = info;
        wrong_minor_info.abi_minor = wrong_minor;
        assert!(
            matches!(
                decode_model_plugin_info(&wrong_minor_info),
                Err(BackendError::Abi { .. })
            ),
            "abi_minor {wrong_minor} must be rejected"
        );
    }

    let mut small = info;
    small.struct_size = 4;
    assert!(matches!(
        decode_model_plugin_info(&small),
        Err(BackendError::Abi { .. })
    ));

    let mut wrong_major = info;
    wrong_major.abi_major = 0;
    assert!(matches!(
        decode_model_plugin_info(&wrong_major),
        Err(BackendError::Abi { .. })
    ));

    let mut wrong_major = info;
    wrong_major.abi_major = 2;
    assert!(matches!(
        decode_model_plugin_info(&wrong_major),
        Err(BackendError::Abi { .. })
    ));

    let mut unterminated = info;
    unterminated.name = [b'a'; 64];
    assert!(matches!(
        decode_model_plugin_info(&unterminated),
        Err(BackendError::Abi { .. })
    ));

    let mut invalid_utf8 = info;
    invalid_utf8.name = [0; 64];
    invalid_utf8.name[0] = 0xff;
    assert!(matches!(
        decode_model_plugin_info(&invalid_utf8),
        Err(BackendError::Abi { .. })
    ));

    let mut empty_family = info;
    empty_family.model_family = [0; 64];
    assert!(matches!(
        decode_model_plugin_info(&empty_family),
        Err(BackendError::Abi { .. })
    ));
}

#[test]
fn manifest_comparison_requires_matching_major_and_fields() {
    let manifest = model_manifest("example.dll");
    let base = decode_model_plugin_info(&base_info()).expect("metadata");
    compare_manifest_with_model(&manifest, &base).expect("matching metadata");

    let mut mismatched = base.clone();
    mismatched.abi_major = 2;
    assert!(matches!(
        compare_manifest_with_model(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.abi_minor = KESTREL_MODEL_ABI_MINOR + 1;
    assert!(matches!(
        compare_manifest_with_model(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.name.push_str("-other");
    assert!(matches!(
        compare_manifest_with_model(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.package_version.push_str("-other");
    assert!(matches!(
        compare_manifest_with_model(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.model_family.push_str("-other");
    assert!(matches!(
        compare_manifest_with_model(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.architecture.push_str("-other");
    assert!(matches!(
        compare_manifest_with_model(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut mismatched = base.clone();
    mismatched.capabilities = 1;
    assert!(matches!(
        compare_manifest_with_model(&manifest, &mismatched),
        Err(BackendError::Abi { .. })
    ));

    let mut with_qsa = manifest_value("example.dll");
    with_qsa["capabilities"] = serde_json::json!(["qsa"]);
    let qsa_manifest =
        ModelManifest::from_json_bytes(with_qsa.to_string().as_bytes()).expect("valid manifest");
    let mut with_qsa_metadata = base;
    with_qsa_metadata.capabilities = kestrel_model_abi::KESTREL_MODEL_CAP_QSA;
    compare_manifest_with_model(&qsa_manifest, &with_qsa_metadata).expect("matching capabilities");
}

fn complete_api() -> KestrelModelApi {
    let mut api = KestrelModelApi::new();
    api.plugin_release = Some(stub_release);
    api.engine_create = Some(stub_engine_create);
    api.engine_destroy = Some(stub_engine_destroy);
    api.engine_generate = Some(stub_engine_generate);
    api.engine_stats = Some(stub_engine_stats);
    api.protocol_create = Some(stub_protocol_create);
    api.protocol_destroy = Some(stub_protocol_destroy);
    api.protocol_model_info = Some(stub_protocol_model_info);
    api.protocol_tokenize = Some(stub_protocol_tokenize);
    api.protocol_detokenize = Some(stub_protocol_detokenize);
    api.protocol_chat_render = Some(stub_protocol_chat_render);
    api.protocol_output_parser_create = Some(stub_protocol_output_parser_create);
    api.output_parser_destroy = Some(stub_output_parser_destroy);
    api.output_parser_push = Some(stub_output_parser_push);
    api.engine_generate_round = Some(stub_engine_generate_round);
    api
}

#[test]
fn missing_vtable_function_is_named() {
    let api = KestrelModelApi::new();
    assert_eq!(
        first_missing_model_vtable_function(&api, KESTREL_MODEL_ABI_MINOR),
        Some("plugin_release")
    );
    let full = complete_api();
    assert_eq!(
        first_missing_model_vtable_function(&full, KESTREL_MODEL_ABI_MINOR),
        None
    );

    macro_rules! assert_missing {
        ($field:ident) => {{
            let mut api = complete_api();
            api.$field = None;
            assert_eq!(
                first_missing_model_vtable_function(&api, KESTREL_MODEL_ABI_MINOR),
                Some(stringify!($field))
            );
        }};
    }
    assert_missing!(plugin_release);
    assert_missing!(engine_create);
    assert_missing!(engine_destroy);
    assert_missing!(engine_generate);
    assert_missing!(engine_stats);
    assert_missing!(protocol_create);
    assert_missing!(protocol_destroy);
    assert_missing!(protocol_model_info);
    assert_missing!(protocol_tokenize);
    assert_missing!(protocol_detokenize);
    assert_missing!(protocol_chat_render);
    assert_missing!(protocol_output_parser_create);
    assert_missing!(output_parser_destroy);
    assert_missing!(output_parser_push);
    assert_missing!(engine_generate_round);
    // A minor 0 package has no round entry: the trailing vtable slot is optional.
    let mut minor0 = complete_api();
    minor0.engine_generate_round = None;
    assert_eq!(first_missing_model_vtable_function(&minor0, 0), None);
}

unsafe extern "C" fn stub_release(_plugin: *mut KestrelModelPlugin) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_engine_create(
    _plugin: *mut KestrelModelPlugin,
    _args: *const KestrelModelCreateArgs,
    _out: *mut *mut KestrelModelEngine,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_engine_destroy(_engine: *mut KestrelModelEngine) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_engine_generate_round(
    _engine: *mut KestrelModelEngine,
    _args: *const kestrel_model_abi::KestrelModelRoundBatchArgs,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_engine_generate(
    _engine: *mut KestrelModelEngine,
    _args: *const kestrel_model_abi::KestrelModelBatchArgs,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_engine_stats(
    _engine: *mut KestrelModelEngine,
    _out: *mut KestrelModelStats,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_protocol_create(
    _plugin: *mut KestrelModelPlugin,
    _args: *const KestrelModelProtocolCreateArgs,
    _out: *mut *mut KestrelModelProtocol,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_protocol_destroy(_protocol: *mut KestrelModelProtocol) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_protocol_model_info(
    _protocol: *mut KestrelModelProtocol,
    _out: *mut KestrelModelBuffer,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_protocol_tokenize(
    _protocol: *mut KestrelModelProtocol,
    _args: *const KestrelModelTokenizeArgs,
    _out: *mut KestrelModelTokenBuffer,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_protocol_detokenize(
    _protocol: *mut KestrelModelProtocol,
    _args: *const KestrelModelDetokenizeArgs,
    _out: *mut KestrelModelBuffer,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_protocol_chat_render(
    _protocol: *mut KestrelModelProtocol,
    _args: *const KestrelModelChatArgs,
    _out: *mut KestrelModelChatOutput,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_protocol_output_parser_create(
    _protocol: *mut KestrelModelProtocol,
    _args: *const KestrelModelParserArgs,
    _parser_out: *mut *mut KestrelModelOutputParser,
    _error_text: *mut KestrelModelBuffer,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_output_parser_destroy(
    _parser: *mut KestrelModelOutputParser,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_output_parser_push(
    _parser: *mut KestrelModelOutputParser,
    _args: *const KestrelModelParserPushArgs,
    _out: *mut KestrelModelParserOutput,
) -> KestrelStatus {
    KESTREL_OK
}

#[test]
fn copy_vtable_checks_base_size_and_copies_fields() {
    let mut api = KestrelModelApi::new();
    api.plugin_release = Some(stub_release);
    api.engine_create = Some(stub_engine_create);
    api.engine_stats = Some(stub_engine_stats);
    api.protocol_create = Some(stub_protocol_create);
    api.output_parser_push = Some(stub_output_parser_push);
    api.abi_major = KESTREL_MODEL_ABI_MAJOR;
    let copied = copy_model_vtable(&api).expect("v1.0 vtable accepted");
    assert_eq!(copied.struct_size, KESTREL_MODEL_API_SIZE);
    assert_eq!(copied.abi_major, KESTREL_MODEL_ABI_MAJOR);
    assert_eq!(copied.abi_minor, KESTREL_MODEL_ABI_MINOR);
    assert!(copied.plugin_release.is_some());
    assert!(copied.engine_create.is_some());
    assert!(copied.engine_destroy.is_none());
    assert!(copied.engine_generate.is_none());
    assert!(copied.engine_stats.is_some());
    assert!(copied.protocol_create.is_some());
    assert!(copied.protocol_destroy.is_none());
    assert!(copied.output_parser_push.is_some());
    assert!(status_is_ok(KESTREL_OK));

    for rejected_size in [
        0,
        4,
        KESTREL_MODEL_V1_0_API_SIZE / 2,
        KESTREL_MODEL_V1_0_API_SIZE - 1,
    ] {
        let mut short = KestrelModelApi::new();
        short.struct_size = rejected_size;
        let error = copy_model_vtable(&short).expect_err("short vtable rejected");
        assert!(error.to_string().contains("struct_size"), "{error}");
    }

    // A minor 0 table reports a 128-byte struct: the copy accepts it and
    // leaves the minor 1 trailing entry empty.
    let mut minor0 = KestrelModelApi::new();
    minor0.abi_minor = 0;
    minor0.struct_size = KESTREL_MODEL_V1_0_API_SIZE;
    let copied = copy_model_vtable(&minor0).expect("minor 0 vtable accepted");
    assert_eq!(copied.abi_minor, 0);
    assert!(copied.engine_generate_round.is_none());
    assert!(copied.plugin_release.is_none());
}

#[test]
fn load_reports_missing_and_invalid_inputs() {
    let temp = TempDir::new("model-package-load");
    let missing = temp.path().join("does-not-exist");
    match ModelPackage::load(&missing) {
        Err(BackendError::NotFound { path }) => assert_eq!(path, missing),
        _ => panic!("expected NotFound for missing package path"),
    }
    match ModelPackage::load_from_manifest(&missing) {
        Err(BackendError::NotFound { path }) => assert_eq!(path, missing),
        _ => panic!("expected NotFound for missing manifest path"),
    }

    let invalid_dir = temp.path().join("invalid");
    let invalid_manifest = temp.write("invalid/model.json", br#"{"name":"bad""#);
    match ModelPackage::load(&invalid_dir) {
        Err(BackendError::ManifestInvalid { path, .. }) => assert_eq!(path, invalid_manifest),
        other => panic!("expected ManifestInvalid for directory manifest, got {other:?}"),
    }

    let invalid_json = temp.write("bad.json", b"[]");
    match ModelPackage::load(&invalid_json) {
        Err(BackendError::ManifestInvalid { path, .. }) => assert_eq!(path, invalid_json),
        other => panic!("expected ManifestInvalid for json file, got {other:?}"),
    }

    let valid_dir = temp.path().join("valid");
    let manifest_path = temp.write(
        "valid/model.json",
        manifest_value("missing_library.bin").to_string().as_bytes(),
    );
    let resolved_library = valid_dir.join("missing_library.bin");
    match ModelPackage::load(&valid_dir) {
        Err(BackendError::Library { path, .. }) => assert_eq!(path, resolved_library),
        other => panic!("expected Library error for missing library, got {other:?}"),
    }
    match ModelPackage::load(&manifest_path) {
        Err(BackendError::Library { path, .. }) => assert_eq!(path, resolved_library),
        other => panic!("expected Library error for manifest path, got {other:?}"),
    }

    let empty_dir = valid_dir.join("empty");
    std::fs::create_dir_all(&empty_dir).expect("create empty dir");
    let empty_manifest = empty_dir.join("model.json");
    match ModelPackage::load(&empty_dir) {
        Err(BackendError::NotFound { path }) => assert_eq!(path, empty_manifest),
        other => panic!("expected NotFound for empty dir, got {other:?}"),
    }

    let invalid_library = temp.write("valid/not_library.bin", b"not a shared library");
    match ModelPackage::load(&invalid_library) {
        Err(BackendError::Library { path, .. }) => assert_eq!(path, invalid_library),
        other => panic!("expected Library error for invalid library, got {other:?}"),
    }
}

#[test]
fn package_metadata_reports_current_abi_version() {
    let current =
        ModelPackage::for_test(ModelPackageInner::for_test_with_api(KestrelModelApi::new()));
    assert_eq!(current.metadata().abi_major, KESTREL_MODEL_ABI_MAJOR);
    assert_eq!(current.metadata().abi_minor, KESTREL_MODEL_ABI_MINOR);
}

#[test]
fn load_library_reports_missing_library() {
    let temp = TempDir::new("model-package-library");
    let missing = PathBuf::from(temp.path()).join("missing.bin");
    match ModelPackage::load_library(&missing) {
        Err(BackendError::Library { path, .. }) => assert_eq!(path, missing),
        other => panic!("expected Library error, got {other:?}"),
    }
}

#[test]
fn minor_negotiation_falls_back_only_for_unsupported() {
    let mut asked = Vec::new();
    let status = query_with_minor_fallback(|minor| {
        asked.push(minor);
        if minor == KESTREL_MODEL_ABI_MINOR {
            KESTREL_ERR_UNSUPPORTED
        } else {
            KESTREL_OK
        }
    })
    .expect("fallback query");
    assert!(status_is_ok(status));
    assert_eq!(asked, vec![KESTREL_MODEL_ABI_MINOR, 0]);

    let mut asked = Vec::new();
    let status = query_with_minor_fallback(|minor| {
        asked.push(minor);
        KESTREL_OK
    })
    .expect("first-attempt query");
    assert!(status_is_ok(status));
    assert_eq!(asked, vec![KESTREL_MODEL_ABI_MINOR]);

    let mut asked = Vec::new();
    let status = query_with_minor_fallback(|minor| {
        asked.push(minor);
        KESTREL_ERR_INVALID_ARG
    })
    .expect("invalid argument is not retried");
    assert_eq!(status, KESTREL_ERR_INVALID_ARG);
    assert_eq!(asked, vec![KESTREL_MODEL_ABI_MINOR]);

    // A package that reported minor 0 is opened at minor 0, never above the host.
    let mut info = empty_model_plugin_info();
    info.abi_minor = 0;
    assert_eq!(query_minor_for(&info), 0);
    info.abi_minor = KESTREL_MODEL_ABI_MINOR;
    assert_eq!(query_minor_for(&info), KESTREL_MODEL_ABI_MINOR);
    info.abi_minor = KESTREL_MODEL_ABI_MINOR + 3;
    assert_eq!(query_minor_for(&info), KESTREL_MODEL_ABI_MINOR);

    let mut asked = Vec::new();
    let status = open_with_minor_fallback(0, |minor| {
        asked.push(minor);
        KESTREL_OK
    })
    .expect("minor 0 open");
    assert!(status_is_ok(status));
    assert_eq!(asked, vec![0]);

    let mut asked = Vec::new();
    let status = open_with_minor_fallback(KESTREL_MODEL_ABI_MINOR, |minor| {
        asked.push(minor);
        if minor == KESTREL_MODEL_ABI_MINOR {
            KESTREL_ERR_UNSUPPORTED
        } else {
            KESTREL_OK
        }
    })
    .expect("fallback open");
    assert!(status_is_ok(status));
    assert_eq!(asked, vec![KESTREL_MODEL_ABI_MINOR, 0]);
}

#[test]
#[ignore = "requires KESTREL_MODEL_PLUGIN_MANIFEST pointing at a minor 0 model package"]
fn minor_zero_package_loads_on_new_host() {
    let Some(manifest_path) = std::env::var_os("KESTREL_MODEL_PLUGIN_MANIFEST")
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from)
    else {
        eprintln!("skipping minor 0 package load: KESTREL_MODEL_PLUGIN_MANIFEST is not set");
        return;
    };
    let package = ModelPackage::load(&manifest_path).expect("minor 0 package loads");
    assert_eq!(package.metadata().abi_major, KESTREL_MODEL_ABI_MAJOR);
    assert_eq!(package.metadata().abi_minor, 0);
    let engine = package
        .create_engine(&crate::model::ModelCreateConfig {
            model_dir: manifest_path
                .parent()
                .expect("manifest parent")
                .to_path_buf(),
            backend_plugin_path: std::path::PathBuf::from("plugin"),
            ..crate::model::ModelCreateConfig::default()
        })
        .expect("minor 0 package creates an engine through the fallback open");
    assert!(!engine.round_capable());
}
