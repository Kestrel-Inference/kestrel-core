// SPDX-License-Identifier: Apache-2.0
#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_weights::{WeightError, WeightReader, encode_f32_values};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);

pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(label: &str) -> Self {
        let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-weights-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.path.join(name);
        fs::write(&path, bytes).expect("write fixture file");
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub struct FixtureTensor<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [u64],
    pub data: &'a [u8],
}

pub fn header_file(header: &serde_json::Value, data: &[u8]) -> Vec<u8> {
    let header_bytes = serde_json::to_vec(header).expect("serialize header");
    let mut bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
    bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(data);
    bytes
}

pub fn raw_header_file(header: &str, data: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + header.len() + data.len());
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    bytes
}

pub fn safetensors_bytes(tensors: &[FixtureTensor<'_>]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for tensor in tensors {
        let start = data.len() as u64;
        data.extend_from_slice(tensor.data);
        let end = data.len() as u64;
        header.insert(
            tensor.name.to_string(),
            serde_json::json!({
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    header_file(&serde_json::Value::Object(header), &data)
}

pub fn encode(values: &[f32], dtype: u32) -> Vec<u8> {
    encode_f32_values(values, dtype).expect("encode fixture values")
}

pub fn sample_file() -> Vec<u8> {
    let f32_data = encode(&[1.0, -2.0, 3.5, 4.25], KESTREL_DTYPE_F32);
    let f16_data = encode(&[0.5, 1.5], KESTREL_DTYPE_F16);
    let bf16_data = encode(&[2.0, -4.0], KESTREL_DTYPE_BF16);
    safetensors_bytes(&[
        FixtureTensor {
            name: "w_f32",
            dtype: "F32",
            shape: &[2, 2],
            data: &f32_data,
        },
        FixtureTensor {
            name: "w_f16",
            dtype: "F16",
            shape: &[2],
            data: &f16_data,
        },
        FixtureTensor {
            name: "w_bf16",
            dtype: "BF16",
            shape: &[2],
            data: &bf16_data,
        },
    ])
}

pub fn write_index(dir: &TempDir, index: &serde_json::Value) -> PathBuf {
    let bytes = serde_json::to_vec(index).expect("serialize index");
    dir.write("model.safetensors.index.json", &bytes)
}

pub fn open_bytes(dir: &TempDir, bytes: &[u8]) -> Result<WeightReader, WeightError> {
    let path = dir.write("bad.safetensors", bytes);
    WeightReader::open(&path)
}
