use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use kestrel_storage::PAGE_SIZE;

static NEXT_TEMP_FILE: AtomicU64 = AtomicU64::new(1);

pub struct TempPath {
    path: PathBuf,
}

impl TempPath {
    pub fn new(label: &str) -> Self {
        let sequence = NEXT_TEMP_FILE.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "kestrel-storage-{}-{label}-{sequence}.pages",
            std::process::id()
        );
        Self {
            path: std::env::temp_dir().join(name),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub fn page(fill: u8) -> [u8; PAGE_SIZE] {
    [fill; PAGE_SIZE]
}
