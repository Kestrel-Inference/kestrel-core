// SPDX-License-Identifier: Apache-2.0

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use kestrel_backend_abi::{KESTREL_BACKEND_ABI_MAJOR, KESTREL_BACKEND_ABI_MINOR};
use serde::{Deserialize, Serialize};

use crate::error::BackendError;

pub(crate) const PLUGIN_MANIFEST_FILE: &str = "plugin.json";
const PARSED_BYTES_PATH: &str = "<manifest-bytes>";
const IN_MEMORY_MANIFEST_PATH: &str = "<manifest>";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PluginManifest {
    pub name: String,
    pub plugin_version: String,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub vendor: String,
    pub arch: String,
    pub library: PluginLibrary,
    pub runtime_dependencies: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PluginLibrary {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linux_x64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linux_arm64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub windows_x64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub macos_arm64: Option<String>,
}

impl PluginManifest {
    pub fn load(path: &Path) -> Result<Self, BackendError> {
        let bytes = fs::read(path).map_err(|error| read_error(path, error))?;
        Self::parse_at(&bytes, path)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, BackendError> {
        Self::parse_at(bytes, Path::new(PARSED_BYTES_PATH))
    }

    pub fn validate(&self) -> Result<(), BackendError> {
        self.validate_at(Path::new(IN_MEMORY_MANIFEST_PATH))
    }

    pub fn current_library_name(&self) -> Result<&str, BackendError> {
        let name = self.select_library_name().map_err(invalid_manifest)?;
        validate_library_file_name(name).map_err(invalid_manifest)?;
        Ok(name)
    }

    pub fn library_path(&self, manifest_path: &Path) -> Result<PathBuf, BackendError> {
        let name = self.current_library_name()?;
        match manifest_path.parent() {
            Some(parent) => Ok(parent.join(name)),
            None => Ok(PathBuf::from(name)),
        }
    }

    fn parse_at(bytes: &[u8], path: &Path) -> Result<Self, BackendError> {
        let manifest: Self =
            serde_json::from_slice(bytes).map_err(|error| BackendError::ManifestInvalid {
                path: path.to_path_buf(),
                message: error.to_string(),
            })?;
        manifest.validate_at(path)?;
        Ok(manifest)
    }

    fn validate_at(&self, path: &Path) -> Result<(), BackendError> {
        self.validate_fields()
            .map_err(|message| BackendError::ManifestInvalid {
                path: path.to_path_buf(),
                message,
            })
    }

    fn validate_fields(&self) -> Result<(), String> {
        require_nonempty("name", &self.name)?;
        require_nonempty("pluginVersion", &self.plugin_version)?;
        require_nonempty("vendor", &self.vendor)?;
        require_nonempty("arch", &self.arch)?;
        if self.abi_major != KESTREL_BACKEND_ABI_MAJOR {
            return Err(format!(
                "abiMajor must be {KESTREL_BACKEND_ABI_MAJOR}, got {}",
                self.abi_major
            ));
        }
        if self.abi_minor != KESTREL_BACKEND_ABI_MINOR {
            return Err(format!(
                "abiMinor must be {KESTREL_BACKEND_ABI_MINOR}, got {}",
                self.abi_minor
            ));
        }
        for (index, dependency) in self.runtime_dependencies.iter().enumerate() {
            if dependency.trim().is_empty() {
                return Err(format!("runtimeDependencies[{index}] must not be empty"));
            }
        }
        let library_name = self.select_library_name()?;
        validate_library_file_name(library_name)?;
        Ok(())
    }

    fn select_library_name(&self) -> Result<&str, String> {
        let (platform, selected) = select_current_platform_library(&self.library);
        match selected {
            Some(name) => Ok(name),
            None => Err(format!(
                "library has no entry for current platform {platform}"
            )),
        }
    }
}

pub fn discover_manifest_paths(plugin_dir: &Path) -> Result<Vec<PathBuf>, BackendError> {
    let direct = plugin_dir.join(PLUGIN_MANIFEST_FILE);
    if direct.exists() {
        return Ok(vec![direct]);
    }
    if !plugin_dir.is_dir() {
        return Err(BackendError::NotFound {
            path: plugin_dir.to_path_buf(),
        });
    }
    let entries = fs::read_dir(plugin_dir).map_err(|error| BackendError::Manifest {
        path: plugin_dir.to_path_buf(),
        message: error.to_string(),
    })?;
    let mut manifests = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| BackendError::Manifest {
            path: plugin_dir.to_path_buf(),
            message: error.to_string(),
        })?;
        let child_path = entry.path();
        let file_type = entry.file_type().map_err(|error| BackendError::Manifest {
            path: child_path.clone(),
            message: error.to_string(),
        })?;
        if !file_type.is_dir() {
            continue;
        }
        let manifest = child_path.join(PLUGIN_MANIFEST_FILE);
        if manifest.exists() {
            manifests.push(manifest);
        }
    }
    manifests.sort();
    Ok(manifests)
}

fn select_current_platform_library(library: &PluginLibrary) -> (&'static str, Option<&str>) {
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        ("windowsX64", library.windows_x64.as_deref())
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        ("linuxX64", library.linux_x64.as_deref())
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        ("linuxArm64", library.linux_arm64.as_deref())
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        ("macosArm64", library.macos_arm64.as_deref())
    } else {
        ("unsupported", None)
    }
}

fn require_nonempty(field: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("{field} must not be empty"));
    }
    Ok(())
}

fn validate_library_file_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("library file name must not be empty".to_owned());
    }
    if name == "." || name == ".." {
        return Err(format!(
            "library file name {name:?} must not be a directory reference"
        ));
    }
    if name.contains('/') || name.contains('\\') || name.contains('\0') {
        return Err(format!(
            "library file name {name:?} must not contain path separators or NUL"
        ));
    }
    let path = Path::new(name);
    let mut components = path.components();
    let is_single_normal = matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(part)), None) if part == OsStr::new(name)
    );
    if !is_single_normal || path.file_name() != Some(OsStr::new(name)) {
        return Err(format!(
            "library file name {name:?} must be a plain file name"
        ));
    }
    Ok(())
}

fn read_error(path: &Path, error: io::Error) -> BackendError {
    if error.kind() == io::ErrorKind::NotFound {
        BackendError::NotFound {
            path: path.to_path_buf(),
        }
    } else {
        BackendError::Manifest {
            path: path.to_path_buf(),
            message: error.to_string(),
        }
    }
}

fn invalid_manifest(message: String) -> BackendError {
    BackendError::ManifestInvalid {
        path: PathBuf::from(IN_MEMORY_MANIFEST_PATH),
        message,
    }
}

#[cfg(test)]
mod tests;
