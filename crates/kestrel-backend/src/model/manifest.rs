// SPDX-License-Identifier: Apache-2.0

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use kestrel_model_abi::{
    KESTREL_MODEL_ABI_MAJOR, KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_CAP_CHAT,
    KESTREL_MODEL_CAP_DRAFTER_DFLASH2, KESTREL_MODEL_CAP_QSA, KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS,
    KESTREL_MODEL_CAP_REASONING, KESTREL_MODEL_CAP_TOKENIZER, KESTREL_MODEL_CAP_TOOLS,
    KESTREL_MODEL_CAP_VISION,
};
use serde::{Deserialize, Serialize};

use crate::error::BackendError;

pub(crate) const MODEL_MANIFEST_FILE: &str = "model.json";
const PARSED_BYTES_PATH: &str = "<manifest-bytes>";
const IN_MEMORY_MANIFEST_PATH: &str = "<manifest>";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelManifest {
    pub name: String,
    pub package_version: String,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub model_family: String,
    pub architecture: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    pub library: ModelLibrary,
    #[serde(default)]
    pub runtime_dependencies: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelLibrary {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linux_x64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linux_arm64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub windows_x64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub macos_arm64: Option<String>,
}

impl ModelManifest {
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
        require_nonempty("packageVersion", &self.package_version)?;
        require_nonempty("modelFamily", &self.model_family)?;
        require_nonempty("architecture", &self.architecture)?;
        if self.abi_major != KESTREL_MODEL_ABI_MAJOR {
            return Err(format!(
                "abiMajor must be {KESTREL_MODEL_ABI_MAJOR}, got {}",
                self.abi_major
            ));
        }
        // Minor compatibility: a package (or manifest) may target any minor no
        // newer than the host's; newer minors are refused.
        if self.abi_minor > KESTREL_MODEL_ABI_MINOR {
            return Err(format!(
                "abiMinor must be at most {KESTREL_MODEL_ABI_MINOR}, got {}",
                self.abi_minor
            ));
        }
        for (index, capability) in self.capabilities.iter().enumerate() {
            if capability.trim().is_empty() {
                return Err(format!("capabilities[{index}] must not be empty"));
            }
        }
        for (index, dependency) in self.runtime_dependencies.iter().enumerate() {
            if dependency.trim().is_empty() {
                return Err(format!("runtimeDependencies[{index}] must not be empty"));
            }
        }
        for (field, name) in [
            ("library.linuxX64", self.library.linux_x64.as_deref()),
            ("library.linuxArm64", self.library.linux_arm64.as_deref()),
            ("library.windowsX64", self.library.windows_x64.as_deref()),
            ("library.macosArm64", self.library.macos_arm64.as_deref()),
        ] {
            if let Some(name) = name {
                validate_library_file_name(name)
                    .map_err(|message| format!("{field}: {message}"))?;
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

/// Maps known capability names to the ABI capability mask. Free-form labels
/// (for example `"text"`) are accepted in the manifest and contribute no bit.
pub(super) fn capability_mask_from_names(names: &[String]) -> u64 {
    let mut mask = 0u64;
    for name in names {
        let normalized = name.trim().to_ascii_lowercase().replace('-', "_");
        let suffix = normalized
            .strip_prefix("kestrel_model_cap_")
            .unwrap_or(&normalized);
        let bit = match suffix {
            "drafter_dflash2" | "drafterdflash2" => KESTREL_MODEL_CAP_DRAFTER_DFLASH2,
            "qsa" => KESTREL_MODEL_CAP_QSA,
            "quantized_weights" | "quantizedweights" => KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS,
            "tokenizer" => KESTREL_MODEL_CAP_TOKENIZER,
            "chat" => KESTREL_MODEL_CAP_CHAT,
            "tools" => KESTREL_MODEL_CAP_TOOLS,
            "reasoning" => KESTREL_MODEL_CAP_REASONING,
            "vision" => KESTREL_MODEL_CAP_VISION,
            _ => continue,
        };
        mask |= bit;
    }
    mask
}

fn select_current_platform_library(library: &ModelLibrary) -> (&'static str, Option<&str>) {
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
