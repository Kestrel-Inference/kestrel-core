// SPDX-License-Identifier: Apache-2.0

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use crate::WeightError;
use crate::reader::{TensorStorage, WeightReader, io_error};

/// Location and storage encoding of one readable tensor in a `WeightReader`.
#[derive(Debug, Clone)]
pub struct StorageInfo {
    pub path: PathBuf,
    pub data_offset: u64,
    pub stored_len: u64,
    /// GGML quantization type code for quantized GGUF tensors, `None` for
    /// directly stored tensors.
    pub ggml_quant_type: Option<u32>,
}

impl WeightReader {
    pub fn is_gguf(&self) -> bool {
        self.hf_gguf_names
    }

    pub fn storage_info(&self, name: &str) -> Result<StorageInfo, WeightError> {
        let entry = self.entry(name)?;
        let (stored_len, ggml_quant_type) = match entry.storage {
            TensorStorage::Direct => (entry.info.data_len, None),
            TensorStorage::Quantized {
                raw_len, ggml_type, ..
            } => (raw_len, Some(ggml_type)),
        };
        Ok(StorageInfo {
            path: entry.path.clone(),
            data_offset: entry.data_offset,
            stored_len,
            ggml_quant_type,
        })
    }

    /// Reads the tensor's stored bytes exactly as they appear in the file:
    /// raw direct bytes for unquantized tensors, or packed GGML blocks for
    /// quantized GGUF tensors (no dequantization).
    pub fn read_stored(&self, name: &str) -> Result<Vec<u8>, WeightError> {
        let entry = self.entry(name)?;
        let stored_len = match entry.storage {
            TensorStorage::Direct => entry.info.data_len,
            TensorStorage::Quantized { raw_len, .. } => raw_len,
        };
        let capacity = usize::try_from(stored_len).map_err(|_| {
            WeightError::Shape(format!(
                "tensor '{name}' stored length {stored_len} exceeds addressable memory"
            ))
        })?;
        let mut data = vec![0u8; capacity];
        let path_string = entry.path.display().to_string();
        let mut file = File::open(&entry.path).map_err(|error| io_error(&path_string, &error))?;
        file.seek(SeekFrom::Start(entry.data_offset))
            .map_err(|error| io_error(&path_string, &error))?;
        file.read_exact(&mut data)
            .map_err(|error| io_error(&path_string, &error))?;
        Ok(data)
    }

    /// Reads a byte range from a directly stored tensor without materializing
    /// the whole tensor. Used by streaming FP8/NVFP4 model weight loaders.
    /// Quantized GGUF tensors are rejected because their logical element
    /// offsets differ from stored byte offsets.
    pub fn read_stored_range(
        &self,
        name: &str,
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<Vec<u8>, WeightError> {
        let entry = self.entry(name)?;
        let stored_len = match entry.storage {
            TensorStorage::Direct => entry.info.data_len,
            TensorStorage::Quantized { .. } => {
                return Err(WeightError::Conversion(format!(
                    "read_stored_range requires a direct tensor, '{name}' is GGUF-quantized"
                )));
            }
        };
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| WeightError::Conversion(format!("range for '{name}' overflows")))?;
        if end > stored_len {
            return Err(WeightError::Conversion(format!(
                "range {byte_offset}..{end} for '{name}' exceeds stored length {stored_len}"
            )));
        }
        let capacity = usize::try_from(byte_len).map_err(|_| {
            WeightError::Shape(format!(
                "read length {byte_len} for '{name}' exceeds addressable memory"
            ))
        })?;
        let mut data = Vec::new();
        data.try_reserve_exact(capacity).map_err(|_| {
            WeightError::Shape(format!("failed to allocate {byte_len} bytes for '{name}'"))
        })?;
        data.resize(capacity, 0);
        let file_offset = entry.data_offset.checked_add(byte_offset).ok_or_else(|| {
            WeightError::Conversion(format!("file offset for '{name}' overflows"))
        })?;
        let path_string = entry.path.display().to_string();
        let mut file = File::open(&entry.path).map_err(|error| io_error(&path_string, &error))?;
        file.seek(SeekFrom::Start(file_offset))
            .map_err(|error| io_error(&path_string, &error))?;
        file.read_exact(&mut data)
            .map_err(|error| io_error(&path_string, &error))?;
        Ok(data)
    }
}
