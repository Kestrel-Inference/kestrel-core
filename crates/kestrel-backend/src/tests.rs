// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

pub(crate) struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub(crate) fn new(label: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "kestrel-backend-test-{label}-{}-{timestamp}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn write(&self, relative: &str, contents: &[u8]) -> PathBuf {
        let target = self.path.join(relative);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).expect("create parent dir");
        }
        std::fs::write(&target, contents).expect("write temp file");
        target
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

pub(crate) fn manifest_value(library_name: &str) -> serde_json::Value {
    serde_json::json!({
        "name": "test-backend",
        "pluginVersion": "0.1.0",
        "abiMajor": 1,
        "abiMinor": 0,
        "vendor": "test-vendor",
        "arch": "test-arch",
        "library": {
            "linuxX64": library_name,
            "linuxArm64": library_name,
            "windowsX64": library_name,
            "macosArm64": library_name,
        },
        "runtimeDependencies": ["runtime>=1"],
    })
}

pub(crate) fn manifest_json(library_name: &str) -> String {
    manifest_value(library_name).to_string()
}
