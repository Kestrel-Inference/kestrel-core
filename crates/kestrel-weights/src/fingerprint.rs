// SPDX-License-Identifier: Apache-2.0

//! Cheap deterministic source-weight fingerprint used to validate persisted
//! host quantized packs against checkpoint files.
//!
//! The fingerprint is content-derived: it hashes the reader kind, the number
//! of distinct source files, each file's byte length, and sampled head/tail
//! bytes (up to 64 KiB each). It never uses file paths, timestamps, or
//! platform-specific metadata, so copies and moves of the same checkpoint
//! produce identical fingerprints on every OS.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use crate::WeightError;
use crate::reader::io_error;

/// 128-bit source fingerprint digested from checkpoint files and optional
/// caller context (for example model geometry).
pub type SourceFingerprint = [u8; 16];

const SAMPLE_BYTES: u64 = 64 * 1024;
const READER_KIND_SAFETENSORS: u8 = 1;
const READER_KIND_GGUF: u8 = 2;

// Standard FNV-1a 128-bit offset basis and prime.
const FNV128_OFFSET_BASIS: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const FNV128_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

struct Fnv128(u128);

impl Fnv128 {
    fn new() -> Self {
        Self(FNV128_OFFSET_BASIS)
    }

    fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u128::from(byte);
            self.0 = self.0.wrapping_mul(FNV128_PRIME);
        }
    }

    fn update_u64(&mut self, value: u64) {
        self.update(&value.to_le_bytes());
    }

    fn finish(&self) -> u128 {
        self.0
    }
}

fn hash_file(path: &std::path::Path) -> Result<u128, WeightError> {
    let path_string = path.display().to_string();
    let mut file = File::open(path).map_err(|error| io_error(&path_string, &error))?;
    let metadata = file
        .metadata()
        .map_err(|error| io_error(&path_string, &error))?;
    let len = metadata.len();
    let sample_len = usize::try_from(len.min(SAMPLE_BYTES))
        .map_err(|_| WeightError::Shape("fingerprint sample length exceeds usize".to_string()))?;
    let mut head = vec![0_u8; sample_len];
    file.read_exact(&mut head)
        .map_err(|error| io_error(&path_string, &error))?;
    let mut digest = Fnv128::new();
    digest.update_u64(len);
    digest.update_u64(head.len() as u64);
    digest.update(&head);
    if len > SAMPLE_BYTES {
        let tail_start = len - SAMPLE_BYTES;
        file.seek(SeekFrom::Start(tail_start))
            .map_err(|error| io_error(&path_string, &error))?;
        let mut tail =
            vec![0_u8; usize::try_from(SAMPLE_BYTES).expect("64 KiB sample fits in usize")];
        file.read_exact(&mut tail)
            .map_err(|error| io_error(&path_string, &error))?;
        digest.update_u64(tail.len() as u64);
        digest.update(&tail);
    } else {
        digest.update_u64(0);
    }
    Ok(digest.finish())
}

fn hash_files(
    kind: u8,
    paths: &[PathBuf],
    context: &[u8],
) -> Result<SourceFingerprint, WeightError> {
    let mut unique: BTreeSet<&std::path::Path> = BTreeSet::new();
    for path in paths {
        unique.insert(path.as_path());
    }
    let mut digests = Vec::with_capacity(unique.len());
    for path in unique {
        digests.push(hash_file(path)?);
    }
    digests.sort_unstable();
    let mut digest = Fnv128::new();
    digest.update(&[kind]);
    digest.update_u64(digests.len() as u64);
    for file_digest in digests {
        digest.update(&file_digest.to_le_bytes());
    }
    digest.update_u64(context.len() as u64);
    digest.update(context);
    Ok(digest.finish().to_le_bytes())
}

pub(crate) fn safetensors_reader_kind() -> u8 {
    READER_KIND_SAFETENSORS
}

pub(crate) fn gguf_reader_kind() -> u8 {
    READER_KIND_GGUF
}

pub(crate) fn source_fingerprint_from_files(
    kind: u8,
    paths: &[PathBuf],
    context: &[u8],
) -> Result<SourceFingerprint, WeightError> {
    hash_files(kind, paths, context)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::WeightReader;
    use crate::fingerprint::{
        gguf_reader_kind, safetensors_reader_kind, source_fingerprint_from_files,
    };

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|value| value.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "kestrel-weights-fingerprint-{tag}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_safetensors(path: &Path, shape: &[u64], values: &[f32]) {
        let mut data = Vec::with_capacity(values.len() * 4);
        for &value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let mut header = serde_json::Map::new();
        header.insert(
            "weight".to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [0, data.len()],
            }),
        );
        let header_bytes = serde_json::Value::Object(header).to_string().into_bytes();
        let mut bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header_bytes);
        bytes.extend_from_slice(&data);
        fs::write(path, bytes).expect("write safetensors fixture");
    }

    fn sample_values(count: usize) -> Vec<f32> {
        (0..count)
            .map(|index| (index % 37) as f32 * 0.125 - 1.0)
            .collect()
    }

    #[test]
    fn fingerprint_is_stable_across_copies_and_sensitive_to_content_and_context() {
        let temp = TempDir::new("copy");
        let original_path = temp.path.join("a").join("model.safetensors");
        let copy_dir = temp.path.join("b");
        fs::create_dir_all(original_path.parent().expect("parent")).expect("create a");
        fs::create_dir_all(&copy_dir).expect("create b");
        let values = sample_values(32);
        write_safetensors(&original_path, &[4, 8], &values);
        let copy_path = copy_dir.join("model.safetensors");
        fs::copy(&original_path, &copy_path).expect("copy fixture");

        let original = WeightReader::open(&original_path).expect("open original");
        let copy = WeightReader::open(&copy_path).expect("open copy");
        let original_fp = original.source_fingerprint().expect("original fingerprint");
        assert_eq!(
            original_fp,
            copy.source_fingerprint().expect("copy fingerprint"),
            "copied checkpoint must hash identically regardless of directory"
        );

        let mut changed_values = values.clone();
        changed_values[0] += 0.5;
        let changed_path = temp.path.join("changed.safetensors");
        write_safetensors(&changed_path, &[4, 8], &changed_values);
        let changed = WeightReader::open(&changed_path).expect("open changed");
        assert_ne!(
            original_fp,
            changed.source_fingerprint().expect("changed fingerprint"),
            "same geometry with different weights must differ"
        );

        let resized_path = temp.path.join("resized.safetensors");
        let resized_values = sample_values(64);
        write_safetensors(&resized_path, &[8, 8], &resized_values);
        let resized = WeightReader::open(&resized_path).expect("open resized");
        assert_ne!(
            original_fp,
            resized.source_fingerprint().expect("resized fingerprint"),
            "different source byte length must differ"
        );

        let context_a = original
            .source_fingerprint_with_context(b"geometry-a")
            .expect("context a");
        let context_b = original
            .source_fingerprint_with_context(b"geometry-b")
            .expect("context b");
        let context_a_again = copy
            .source_fingerprint_with_context(b"geometry-a")
            .expect("context a again");
        assert_ne!(context_a, context_b, "context must be part of the digest");
        assert_eq!(
            context_a, context_a_again,
            "context fingerprint must be copy-stable"
        );
    }

    #[test]
    fn fingerprint_covers_head_and_tail_samples_for_large_files() {
        let temp = TempDir::new("large");
        let count = 64 * 1024;
        let values = sample_values(count);
        let base_path = temp.path.join("base.safetensors");
        write_safetensors(&base_path, &[64, 1024], &values);
        let base = WeightReader::open(&base_path).expect("open base");
        let base_fp = base.source_fingerprint().expect("base fingerprint");

        let mut head_changed = values.clone();
        head_changed[0] += 1.0;
        let head_path = temp.path.join("head.safetensors");
        write_safetensors(&head_path, &[64, 1024], &head_changed);
        let head = WeightReader::open(&head_path).expect("open head changed");
        assert_ne!(
            base_fp,
            head.source_fingerprint().expect("head changed fingerprint"),
            "first data bytes are part of the head sample"
        );

        let mut tail_changed = values;
        let last = tail_changed.len() - 1;
        tail_changed[last] -= 1.0;
        let tail_path = temp.path.join("tail.safetensors");
        write_safetensors(&tail_path, &[64, 1024], &tail_changed);
        let tail = WeightReader::open(&tail_path).expect("open tail changed");
        assert_ne!(
            base_fp,
            tail.source_fingerprint().expect("tail changed fingerprint"),
            "last data bytes are part of the tail sample"
        );

        let copy_path = temp.path.join("copy.safetensors");
        fs::copy(&base_path, &copy_path).expect("copy large fixture");
        let copy = WeightReader::open(&copy_path).expect("open large copy");
        assert_eq!(
            base_fp,
            copy.source_fingerprint().expect("copy fingerprint"),
            "large checkpoint copy must hash identically"
        );
    }

    #[test]
    fn fingerprint_includes_reader_kind_and_file_count() {
        let temp = TempDir::new("kind");
        let first = temp.path.join("first.safetensors");
        let second = temp.path.join("second.safetensors");
        write_safetensors(&first, &[2, 4], &sample_values(8));
        write_safetensors(
            &second,
            &[2, 4],
            &sample_values(8)
                .into_iter()
                .map(|v| v + 0.25)
                .collect::<Vec<_>>(),
        );
        let single = std::slice::from_ref(&first);
        let st_fp = source_fingerprint_from_files(safetensors_reader_kind(), single, &[])
            .expect("safetensors fingerprint");
        let gguf_fp =
            source_fingerprint_from_files(gguf_reader_kind(), single, &[]).expect("gguf fp");
        assert_ne!(st_fp, gguf_fp, "reader kind must be included");

        let two_files = source_fingerprint_from_files(
            safetensors_reader_kind(),
            &[first.clone(), second.clone()],
            &[],
        )
        .expect("two-file fingerprint");
        let duplicate_paths = source_fingerprint_from_files(
            safetensors_reader_kind(),
            &[first.clone(), first.clone()],
            &[],
        )
        .expect("duplicate path fingerprint");
        assert_eq!(
            st_fp, duplicate_paths,
            "duplicate tensor references to one file must deduplicate"
        );
        assert_ne!(st_fp, two_files, "file count must be included");
    }
}
