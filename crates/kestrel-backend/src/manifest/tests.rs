// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use kestrel_backend_abi::KESTREL_BACKEND_ABI_MINOR;
use serde_json::json;

use super::{PluginLibrary, PluginManifest, discover_manifest_paths};
use crate::error::BackendError;
use crate::tests::{TempDir, manifest_json, manifest_value};

fn assert_manifest_invalid(json: &str) {
    let error = PluginManifest::from_json_bytes(json.as_bytes())
        .expect_err("manifest should have been rejected");
    assert!(
        matches!(error, BackendError::ManifestInvalid { .. }),
        "unexpected error: {error:?}"
    );
}

#[test]
fn valid_manifest_parses_serializes_and_resolves_paths() {
    let json = manifest_json("libtest_backend.so");
    let manifest = PluginManifest::from_json_bytes(json.as_bytes()).expect("valid manifest");
    assert_eq!(manifest.name, "test-backend");
    assert_eq!(manifest.plugin_version, "0.1.0");
    assert_eq!(manifest.abi_major, 1);
    assert_eq!(manifest.abi_minor, 0);
    assert_eq!(manifest.vendor, "test-vendor");
    assert_eq!(manifest.arch, "test-arch");
    assert_eq!(manifest.runtime_dependencies, vec!["runtime>=1"]);
    assert_eq!(
        manifest.library.windows_x64.as_deref(),
        Some("libtest_backend.so")
    );
    manifest.validate().expect("validate succeeds");
    assert_eq!(
        manifest.current_library_name().expect("selected library"),
        "libtest_backend.so"
    );

    let serialized = serde_json::to_value(&manifest).expect("serialize");
    assert_eq!(serialized["pluginVersion"], json!("0.1.0"));
    assert_eq!(serialized["abiMajor"], json!(1));
    assert_eq!(serialized["runtimeDependencies"][0], json!("runtime>=1"));
    let roundtrip = PluginManifest::from_json_bytes(serialized.to_string().as_bytes())
        .expect("roundtrip manifest");
    assert_eq!(roundtrip, manifest);

    let manifest_path = Path::new("plugins").join("demo").join("plugin.json");
    let expected = Path::new("plugins").join("demo").join("libtest_backend.so");
    assert_eq!(
        manifest.library_path(&manifest_path).expect("library path"),
        expected
    );
    assert_eq!(
        manifest
            .library_path(Path::new("plugin.json"))
            .expect("relative manifest library path"),
        Path::new("libtest_backend.so")
    );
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
        PluginManifest::from_json_bytes(value.to_string().as_bytes()).expect("valid manifest");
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
        .library_path(Path::new("plugins/demo/plugin.json"))
        .expect("library path");
    assert_eq!(resolved, Path::new("plugins/demo").join(expected));
}

#[test]
fn rejects_unknown_missing_and_malformed_fields() {
    let mut with_unknown = manifest_value("libtest.so");
    with_unknown["unexpected"] = json!(true);
    assert_manifest_invalid(&with_unknown.to_string());

    let mut library_unknown = manifest_value("libtest.so");
    library_unknown["library"]["androidX64"] = json!("libtest.so");
    assert_manifest_invalid(&library_unknown.to_string());

    let mut missing_vendor = manifest_value("libtest.so");
    missing_vendor
        .as_object_mut()
        .expect("object")
        .remove("vendor");
    assert_manifest_invalid(&missing_vendor.to_string());

    let mut missing_library = manifest_value("libtest.so");
    missing_library
        .as_object_mut()
        .expect("object")
        .remove("library");
    assert_manifest_invalid(&missing_library.to_string());

    let mut missing_dependencies = manifest_value("libtest.so");
    missing_dependencies
        .as_object_mut()
        .expect("object")
        .remove("runtimeDependencies");
    assert_manifest_invalid(&missing_dependencies.to_string());

    assert_manifest_invalid("{ not json");
    assert_manifest_invalid("[]");
    assert_manifest_invalid(r#"{"name": 7}"#);
}

#[test]
fn validates_manifest_field_values() {
    for invalid_name in ["", "   "] {
        let mut value = manifest_value("libtest.so");
        value["name"] = json!(invalid_name);
        assert_manifest_invalid(&value.to_string());
    }
    for field in ["pluginVersion", "vendor", "arch"] {
        let mut value = manifest_value("libtest.so");
        value[field] = json!("");
        assert_manifest_invalid(&value.to_string());
    }
    let mut bad_major = manifest_value("libtest.so");
    bad_major["abiMajor"] = json!(0);
    assert_manifest_invalid(&bad_major.to_string());
    bad_major["abiMajor"] = json!(2);
    assert_manifest_invalid(&bad_major.to_string());
    bad_major["abiMajor"] = json!(3);
    assert_manifest_invalid(&bad_major.to_string());

    let mut empty_dependency = manifest_value("libtest.so");
    empty_dependency["runtimeDependencies"] = json!(["runtime>=1", "  "]);
    assert_manifest_invalid(&empty_dependency.to_string());

    let mut empty_dependencies = manifest_value("libtest.so");
    empty_dependencies["runtimeDependencies"] = json!([]);
    PluginManifest::from_json_bytes(empty_dependencies.to_string().as_bytes())
        .expect("empty dependency list is valid");

    for wrong_minor in [1, 2, KESTREL_BACKEND_ABI_MINOR + 1] {
        let mut bad_minor = manifest_value("libtest.so");
        bad_minor["abiMinor"] = json!(wrong_minor);
        assert_manifest_invalid(&bad_minor.to_string());
    }
}

#[test]
fn rejects_non_plain_and_missing_library_names() {
    for bad_name in [
        "",
        ".",
        "..",
        "../libtest.so",
        "dir/libtest.so",
        "dir\\libtest.so",
        "/libtest.so",
        "lib\0test.so",
    ] {
        assert_manifest_invalid(&manifest_json(bad_name));
    }

    let mut missing_platform = manifest_value("libtest.so");
    missing_platform["library"] = json!({});
    assert_manifest_invalid(&missing_platform.to_string());

    let mut manifest =
        PluginManifest::from_json_bytes(manifest_json("libtest.so").as_bytes()).expect("valid");
    manifest.library = PluginLibrary::default();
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
    invalid_abi.abi_major = 2;
    assert!(matches!(
        invalid_abi.validate(),
        Err(BackendError::ManifestInvalid { .. })
    ));
    invalid_abi.abi_major = 1;
    invalid_abi.abi_minor = 1;
    assert!(matches!(
        invalid_abi.validate(),
        Err(BackendError::ManifestInvalid { .. })
    ));
    invalid_abi.abi_minor = 2;
    assert!(matches!(
        invalid_abi.validate(),
        Err(BackendError::ManifestInvalid { .. })
    ));
    invalid_abi.abi_minor = KESTREL_BACKEND_ABI_MINOR + 1;
    assert!(matches!(
        invalid_abi.validate(),
        Err(BackendError::ManifestInvalid { .. })
    ));
}

#[test]
fn load_reads_manifest_and_reports_paths() {
    let temp = TempDir::new("manifest-load");
    let valid_path = temp.write("plugin.json", manifest_json("libtest.so").as_bytes());
    let manifest = PluginManifest::load(&valid_path).expect("load manifest");
    assert_eq!(manifest.name, "test-backend");

    let missing_path = temp.path().join("missing.json");
    match PluginManifest::load(&missing_path) {
        Err(BackendError::NotFound { path }) => assert_eq!(path, missing_path),
        other => panic!("expected NotFound, got {other:?}"),
    }

    let malformed_path = temp.write("malformed.json", b"{");
    match PluginManifest::load(&malformed_path) {
        Err(BackendError::ManifestInvalid { path, .. }) => assert_eq!(path, malformed_path),
        other => panic!("expected ManifestInvalid, got {other:?}"),
    }

    let invalid_path = temp.write("invalid.json", manifest_json("../libtest.so").as_bytes());
    match PluginManifest::load(&invalid_path) {
        Err(BackendError::ManifestInvalid { path, .. }) => assert_eq!(path, invalid_path),
        other => panic!("expected ManifestInvalid, got {other:?}"),
    }
}

#[test]
fn discover_manifest_paths_handles_root_children_and_missing() {
    let temp = TempDir::new("manifest-discover");

    let missing = temp.path().join("missing");
    match discover_manifest_paths(&missing) {
        Err(BackendError::NotFound { path }) => assert_eq!(path, missing),
        other => panic!("expected NotFound, got {other:?}"),
    }

    let empty = temp.path().join("empty");
    std::fs::create_dir_all(&empty).expect("create empty dir");
    assert!(
        discover_manifest_paths(&empty)
            .expect("empty dir")
            .is_empty()
    );

    let direct = temp.path().join("direct");
    let direct_manifest = temp.write("direct/plugin.json", manifest_json("libtest.so").as_bytes());
    let _ = temp.write(
        "direct/nested/plugin.json",
        manifest_json("libtest.so").as_bytes(),
    );
    assert_eq!(
        discover_manifest_paths(&direct).expect("direct plugin.json"),
        vec![direct_manifest]
    );

    let multi = temp.path().join("multi");
    let beta = temp.write(
        "multi/beta/plugin.json",
        manifest_json("libtest.so").as_bytes(),
    );
    let alpha = temp.write(
        "multi/alpha/plugin.json",
        manifest_json("libtest.so").as_bytes(),
    );
    let zeta = temp.write(
        "multi/zeta/plugin.json",
        manifest_json("libtest.so").as_bytes(),
    );
    std::fs::create_dir_all(multi.join("gamma")).expect("create gamma");
    temp.write("multi/plain.txt", b"not a directory");
    temp.write("multi/gamma/other.txt", b"no manifest");
    assert_eq!(
        discover_manifest_paths(&multi).expect("child manifests"),
        vec![alpha, beta, zeta]
    );
}
