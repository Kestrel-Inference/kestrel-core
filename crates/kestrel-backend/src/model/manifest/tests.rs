// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use serde_json::json;

use super::{ModelLibrary, ModelManifest, capability_mask_from_names};
use crate::error::BackendError;
use crate::tests::TempDir;
use kestrel_model_abi::{
    KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_CAP_CHAT, KESTREL_MODEL_CAP_DRAFTER_DFLASH2,
    KESTREL_MODEL_CAP_QSA, KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS, KESTREL_MODEL_CAP_REASONING,
    KESTREL_MODEL_CAP_TOKENIZER, KESTREL_MODEL_CAP_TOOLS, KESTREL_MODEL_CAP_VISION,
};

fn manifest_value(library_name: &str) -> serde_json::Value {
    json!({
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

fn manifest_json(library_name: &str) -> String {
    manifest_value(library_name).to_string()
}

fn assert_manifest_invalid(json: &str) {
    let error = ModelManifest::from_json_bytes(json.as_bytes())
        .expect_err("manifest should have been rejected");
    assert!(
        matches!(error, BackendError::ManifestInvalid { .. }),
        "unexpected error: {error:?}"
    );
}

#[test]
fn valid_manifest_parses_serializes_and_resolves_paths() {
    let mut value = manifest_value("libexample_model.so");
    value["capabilities"] = json!(["drafter_dflash2", "qsa", "quantized_weights"]);
    value["runtimeDependencies"] = json!(["runtime>=1"]);
    let json = value.to_string();
    let manifest = ModelManifest::from_json_bytes(json.as_bytes()).expect("valid manifest");
    assert_eq!(manifest.name, "example-model");
    assert_eq!(manifest.package_version, "1.0.0");
    assert_eq!(manifest.abi_major, 1);
    assert_eq!(manifest.abi_minor, KESTREL_MODEL_ABI_MINOR);
    assert_eq!(manifest.model_family, "example");
    assert_eq!(manifest.architecture, "echo");
    assert_eq!(
        manifest.capabilities,
        vec!["drafter_dflash2", "qsa", "quantized_weights"]
    );
    assert_eq!(manifest.runtime_dependencies, vec!["runtime>=1"]);
    assert_eq!(
        capability_mask_from_names(&manifest.capabilities),
        KESTREL_MODEL_CAP_DRAFTER_DFLASH2
            | KESTREL_MODEL_CAP_QSA
            | KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS
    );
    manifest.validate().expect("validate succeeds");
    assert_eq!(
        manifest.current_library_name().expect("selected library"),
        "libexample_model.so"
    );

    let serialized = serde_json::to_value(&manifest).expect("serialize");
    assert_eq!(serialized["packageVersion"], json!("1.0.0"));
    assert_eq!(serialized["abiMajor"], json!(1));
    assert_eq!(serialized["modelFamily"], json!("example"));
    assert_eq!(serialized["capabilities"][0], json!("drafter_dflash2"));
    let roundtrip = ModelManifest::from_json_bytes(serialized.to_string().as_bytes())
        .expect("roundtrip manifest");
    assert_eq!(roundtrip, manifest);

    let manifest_path = Path::new("models").join("demo").join("model.json");
    let expected = Path::new("models").join("demo").join("libexample_model.so");
    assert_eq!(
        manifest.library_path(&manifest_path).expect("library path"),
        expected
    );
    assert_eq!(
        manifest
            .library_path(Path::new("model.json"))
            .expect("relative manifest library path"),
        Path::new("libexample_model.so")
    );
}

#[test]
fn defaults_capabilities_and_dependencies_to_empty() {
    let manifest = ModelManifest::from_json_bytes(manifest_json("libexample_model.so").as_bytes())
        .expect("valid manifest");
    assert!(manifest.capabilities.is_empty());
    assert!(manifest.runtime_dependencies.is_empty());
}

#[test]
fn selects_library_entry_for_current_platform() {
    let mut value = manifest_value("unused");
    value["library"] = json!({
        "linuxX64": "linux_x64.so",
        "linuxArm64": "linux_arm64.so",
        "windowsX64": "windows_x64.dll",
        "macosArm64": "macos_arm64.dylib",
    });
    let manifest =
        ModelManifest::from_json_bytes(value.to_string().as_bytes()).expect("valid manifest");
    let expected = if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        "windows_x64.dll"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "linux_x64.so"
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        "linux_arm64.so"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "macos_arm64.dylib"
    } else {
        panic!("test requires a supported target platform");
    };
    assert_eq!(
        manifest.current_library_name().expect("selected library"),
        expected
    );
    let resolved = manifest
        .library_path(Path::new("models/demo/model.json"))
        .expect("library path");
    assert_eq!(resolved, Path::new("models/demo").join(expected));
}

#[test]
fn capability_names_accept_common_spellings_and_ignore_free_form_labels() {
    let cases = [
        ("drafter_dflash2", KESTREL_MODEL_CAP_DRAFTER_DFLASH2),
        ("DRAFTER_DFLASH2", KESTREL_MODEL_CAP_DRAFTER_DFLASH2),
        ("drafter-dflash2", KESTREL_MODEL_CAP_DRAFTER_DFLASH2),
        (
            "KESTREL_MODEL_CAP_DRAFTER_DFLASH2",
            KESTREL_MODEL_CAP_DRAFTER_DFLASH2,
        ),
        ("qsa", KESTREL_MODEL_CAP_QSA),
        ("QSA", KESTREL_MODEL_CAP_QSA),
        ("quantized_weights", KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS),
        (
            "KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS",
            KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS,
        ),
        ("tokenizer", KESTREL_MODEL_CAP_TOKENIZER),
        ("Tokenizer", KESTREL_MODEL_CAP_TOKENIZER),
        ("KESTREL_MODEL_CAP_TOKENIZER", KESTREL_MODEL_CAP_TOKENIZER),
        ("chat", KESTREL_MODEL_CAP_CHAT),
        ("CHAT", KESTREL_MODEL_CAP_CHAT),
        ("tools", KESTREL_MODEL_CAP_TOOLS),
        ("reasoning", KESTREL_MODEL_CAP_REASONING),
        ("vision", KESTREL_MODEL_CAP_VISION),
        ("Vision", KESTREL_MODEL_CAP_VISION),
        ("KESTREL_MODEL_CAP_REASONING", KESTREL_MODEL_CAP_REASONING),
    ];
    for (name, expected) in cases {
        assert_eq!(capability_mask_from_names(&[name.to_owned()]), expected);
    }
    assert_eq!(
        capability_mask_from_names(&[
            "tokenizer".to_owned(),
            "chat".to_owned(),
            "tools".to_owned(),
            "reasoning".to_owned(),
        ]),
        KESTREL_MODEL_CAP_TOKENIZER
            | KESTREL_MODEL_CAP_CHAT
            | KESTREL_MODEL_CAP_TOOLS
            | KESTREL_MODEL_CAP_REASONING
    );
    assert_eq!(capability_mask_from_names(&[]), 0);
    assert_eq!(capability_mask_from_names(&["unknown".to_owned()]), 0);
    assert_eq!(capability_mask_from_names(&["text".to_owned()]), 0);
    assert_eq!(
        capability_mask_from_names(&["text".to_owned(), "qsa".to_owned()]),
        KESTREL_MODEL_CAP_QSA
    );
}

#[test]
fn rejects_unknown_missing_and_malformed_fields() {
    let mut with_unknown = manifest_value("libexample.so");
    with_unknown["unexpected"] = json!(true);
    assert_manifest_invalid(&with_unknown.to_string());

    let mut library_unknown = manifest_value("libexample.so");
    library_unknown["library"]["androidX64"] = json!("libexample.so");
    assert_manifest_invalid(&library_unknown.to_string());

    for field in [
        "name",
        "packageVersion",
        "modelFamily",
        "architecture",
        "library",
    ] {
        let mut missing = manifest_value("libexample.so");
        missing.as_object_mut().expect("object").remove(field);
        assert_manifest_invalid(&missing.to_string());
    }

    assert_manifest_invalid("{ not json");
    assert_manifest_invalid("[]");
    assert_manifest_invalid(r#"{"name": 7}"#);
}

#[test]
fn validates_manifest_field_values() {
    for field in ["name", "packageVersion", "modelFamily", "architecture"] {
        for invalid in ["", "   "] {
            let mut value = manifest_value("libexample.so");
            value[field] = json!(invalid);
            assert_manifest_invalid(&value.to_string());
        }
    }
    let mut bad_major = manifest_value("libexample.so");
    bad_major["abiMajor"] = json!(0);
    assert_manifest_invalid(&bad_major.to_string());
    bad_major["abiMajor"] = json!(2);
    assert_manifest_invalid(&bad_major.to_string());

    let mut bad_minor = manifest_value("libexample.so");
    bad_minor["abiMinor"] = json!(KESTREL_MODEL_ABI_MINOR + 1);
    assert_manifest_invalid(&bad_minor.to_string());
    bad_minor["abiMinor"] = json!(9);
    assert_manifest_invalid(&bad_minor.to_string());

    let mut empty_capability = manifest_value("libexample.so");
    empty_capability["capabilities"] = json!(["qsa", "  "]);
    assert_manifest_invalid(&empty_capability.to_string());

    let mut free_form_capability = manifest_value("libexample.so");
    free_form_capability["capabilities"] = json!(["text", "quantized_weights"]);
    let manifest = ModelManifest::from_json_bytes(free_form_capability.to_string().as_bytes())
        .expect("free-form capability labels are accepted");
    assert_eq!(manifest.capabilities, vec!["text", "quantized_weights"]);

    let mut empty_dependency = manifest_value("libexample.so");
    empty_dependency["runtimeDependencies"] = json!(["runtime>=1", "  "]);
    assert_manifest_invalid(&empty_dependency.to_string());

    let mut empty_capabilities = manifest_value("libexample.so");
    empty_capabilities["capabilities"] = json!([]);
    ModelManifest::from_json_bytes(empty_capabilities.to_string().as_bytes())
        .expect("empty capability list is valid");

    let mut empty_dependencies = manifest_value("libexample.so");
    empty_dependencies["runtimeDependencies"] = json!([]);
    ModelManifest::from_json_bytes(empty_dependencies.to_string().as_bytes())
        .expect("empty dependency list is valid");

    let mut invalid_minor = manifest_value("libexample.so");
    invalid_minor["abiMinor"] = json!(9);
    assert_manifest_invalid(&invalid_minor.to_string());
}

#[test]
fn rejects_non_plain_and_missing_library_names() {
    for bad_name in [
        "",
        ".",
        "..",
        "../libexample.so",
        "dir/libexample.so",
        "dir\\libexample.so",
        "/libexample.so",
        "lib\0example.so",
    ] {
        assert_manifest_invalid(&manifest_json(bad_name));
    }

    let mut rejected_unused_platform = manifest_value("libexample.so");
    rejected_unused_platform["library"]["macosArm64"] = json!("../bad.dylib");
    assert_manifest_invalid(&rejected_unused_platform.to_string());

    let mut missing_platform = manifest_value("libexample.so");
    missing_platform["library"] = json!({});
    assert_manifest_invalid(&missing_platform.to_string());

    let mut manifest =
        ModelManifest::from_json_bytes(manifest_json("libexample.so").as_bytes()).expect("valid");
    manifest.library = ModelLibrary::default();
    assert!(matches!(
        manifest.validate(),
        Err(BackendError::ManifestInvalid { .. })
    ));
    assert!(matches!(
        manifest.current_library_name(),
        Err(BackendError::ManifestInvalid { .. })
    ));

    let mut invalid_abi = manifest;
    invalid_abi.abi_major = 0;
    assert!(matches!(
        invalid_abi.validate(),
        Err(BackendError::ManifestInvalid { .. })
    ));
    invalid_abi.abi_major = 3;
    assert!(matches!(
        invalid_abi.validate(),
        Err(BackendError::ManifestInvalid { .. })
    ));
    invalid_abi.abi_major = 1;
    invalid_abi.abi_minor = KESTREL_MODEL_ABI_MINOR + 1;
    assert!(matches!(
        invalid_abi.validate(),
        Err(BackendError::ManifestInvalid { .. })
    ));
}

#[test]
fn load_reads_manifest_and_reports_paths() {
    let temp = TempDir::new("model-manifest-load");
    let valid_path = temp.write("model.json", manifest_json("libexample.so").as_bytes());
    let manifest = ModelManifest::load(&valid_path).expect("load manifest");
    assert_eq!(manifest.name, "example-model");

    let missing_path = temp.path().join("missing.json");
    match ModelManifest::load(&missing_path) {
        Err(BackendError::NotFound { path }) => assert_eq!(path, missing_path),
        other => panic!("expected NotFound, got {other:?}"),
    }

    let malformed_path = temp.write("malformed.json", b"{");
    match ModelManifest::load(&malformed_path) {
        Err(BackendError::ManifestInvalid { path, .. }) => assert_eq!(path, malformed_path),
        other => panic!("expected ManifestInvalid, got {other:?}"),
    }

    let invalid_path = temp.write("invalid.json", manifest_json("../libexample.so").as_bytes());
    match ModelManifest::load(&invalid_path) {
        Err(BackendError::ManifestInvalid { path, .. }) => assert_eq!(path, invalid_path),
        other => panic!("expected ManifestInvalid, got {other:?}"),
    }
}
