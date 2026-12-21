// SPDX-License-Identifier: Apache-2.0
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::mem::size_of;
use std::path::{Component, Path, PathBuf};

use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_INT8, KESTREL_DTYPE_INT32, KESTREL_DTYPE_INT64,
    KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_DTYPE_UINT64, KESTREL_DTYPE_UNKNOWN,
};
use serde::de::{self, Deserialize, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::Value;

use crate::convert::supported_convert_size;
use crate::fingerprint::{self, SourceFingerprint};
use crate::gguf_quant::GgufQuantType;
use crate::{TensorInfo, WeightError};

const MODEL_FILE_NAME: &str = "model.safetensors";
const INDEX_FILE_NAME: &str = "model.safetensors.index.json";
const GGUF_MODEL_FILE_NAME: &str = "model.gguf";
const GGUF_EXTENSION: &str = "gguf";
const WEIGHT_MAP_KEY: &str = "weight_map";
const METADATA_KEY: &str = "__metadata__";
const DTYPE_FIELD: &str = "dtype";
const SHAPE_FIELD: &str = "shape";
const DATA_OFFSETS_FIELD: &str = "data_offsets";
const HEADER_LEN_PREFIX_BYTES: usize = 8;
const MIN_HEADER_BYTES: u64 = 2;
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_INDEX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TENSOR_RANK: usize = 8;
const MAX_TENSORS: usize = 1_000_000;
const DATA_OFFSETS_LEN: usize = 2;
const CONTEXT_CONCAT: &str = "concat_rows_converted";

mod split;
mod storage;
pub use storage::StorageInfo;

#[derive(Debug, Clone)]
pub(crate) enum TensorStorage {
    Direct,
    Quantized {
        quant: GgufQuantType,
        raw_len: u64,
        ggml_type: u32,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct TensorEntry {
    pub(crate) info: TensorInfo,
    pub(crate) path: PathBuf,
    pub(crate) data_offset: u64,
    pub(crate) storage: TensorStorage,
}

#[derive(Debug)]
pub struct WeightReader {
    tensors: BTreeMap<String, TensorEntry>,
    total_bytes: u64,
    hf_gguf_names: bool,
}

struct HeaderEntries {
    tensors: BTreeMap<String, Value>,
}

impl<'de> Deserialize<'de> for HeaderEntries {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = HeaderEntries;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object header")
            }

            fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut tensors = BTreeMap::new();
                while let Some(key) = access.next_key::<String>()? {
                    let value: Value = access.next_value()?;
                    if key == METADATA_KEY {
                        continue;
                    }
                    if key.is_empty() {
                        return Err(de::Error::custom("tensor name is empty"));
                    }
                    if tensors.len() >= MAX_TENSORS {
                        return Err(de::Error::custom(format!(
                            "tensor count exceeds limit of {MAX_TENSORS}"
                        )));
                    }
                    if tensors.insert(key.clone(), value).is_some() {
                        return Err(de::Error::custom(format!("duplicate tensor entry: {key}")));
                    }
                }
                Ok(HeaderEntries { tensors })
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

struct ParsedIndex {
    weight_map: BTreeMap<String, String>,
}

struct WeightMap {
    entries: BTreeMap<String, String>,
}

impl<'de> Deserialize<'de> for ParsedIndex {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct IndexVisitor;

        impl<'de> Visitor<'de> for IndexVisitor {
            type Value = ParsedIndex;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object index")
            }

            fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut weight_map: Option<BTreeMap<String, String>> = None;
                while let Some(key) = access.next_key::<String>()? {
                    if key == WEIGHT_MAP_KEY {
                        if weight_map.is_some() {
                            return Err(de::Error::custom("duplicate weight_map field"));
                        }
                        let parsed: WeightMap = access.next_value()?;
                        weight_map = Some(parsed.entries);
                    } else {
                        let _: IgnoredAny = access.next_value()?;
                    }
                }
                match weight_map {
                    Some(weight_map) => Ok(ParsedIndex { weight_map }),
                    None => Err(de::Error::custom("missing weight_map field")),
                }
            }
        }

        deserializer.deserialize_map(IndexVisitor)
    }
}

impl<'de> Deserialize<'de> for WeightMap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct WeightMapVisitor;

        impl<'de> Visitor<'de> for WeightMapVisitor {
            type Value = WeightMap;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object mapping tensor names to shard file names")
            }

            fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut entries = BTreeMap::new();
                while let Some((name, shard)) = access.next_entry::<String, String>()? {
                    if entries.insert(name.clone(), shard).is_some() {
                        return Err(de::Error::custom(format!(
                            "duplicate tensor name in weight_map: {name}"
                        )));
                    }
                }
                Ok(WeightMap { entries })
            }
        }

        deserializer.deserialize_map(WeightMapVisitor)
    }
}

impl WeightReader {
    pub fn open(path: &Path) -> Result<Self, WeightError> {
        let path_string = path.display().to_string();
        let metadata = fs::metadata(path).map_err(|error| io_error(&path_string, &error))?;
        if metadata.is_file() {
            if has_gguf_extension(path) {
                let tensors = match split::split_group_for_path(path)? {
                    Some(paths) => split::parse_gguf_paths(&paths)?,
                    None => crate::gguf::parse_gguf(path)?,
                };
                return Ok(Self::from_tensor_map(tensors, true));
            }
            let tensors = parse_safetensors(path)?;
            return Ok(Self::from_tensor_map(tensors, false));
        }
        if metadata.is_dir() {
            return Self::open_directory(path);
        }
        Err(invalid_format(
            &path_string,
            "path is neither a regular file nor a directory",
        ))
    }

    fn open_directory(directory: &Path) -> Result<Self, WeightError> {
        let index_path = directory.join(INDEX_FILE_NAME);
        match fs::metadata(&index_path) {
            Ok(metadata) => {
                if !metadata.is_file() {
                    return Err(invalid_format(
                        &index_path.display().to_string(),
                        "index path is not a regular file",
                    ));
                }
                return Self::open_index(directory, &index_path);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(io_error(&index_path.display().to_string(), &error)),
        }

        let model_path = directory.join(MODEL_FILE_NAME);
        match fs::metadata(&model_path) {
            Ok(metadata) if metadata.is_file() => {
                let tensors = parse_safetensors(&model_path)?;
                return Ok(Self::from_tensor_map(tensors, false));
            }
            Ok(_) => {
                return Err(invalid_format(
                    &model_path.display().to_string(),
                    "model path is not a regular file",
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(io_error(&model_path.display().to_string(), &error)),
        }

        match split::find_gguf_models(directory)? {
            Some(gguf_paths) => {
                let tensors = split::parse_gguf_paths(&gguf_paths)?;
                Ok(Self::from_tensor_map(tensors, true))
            }
            None => Err(invalid_format(
                &directory.display().to_string(),
                "directory contains neither model.safetensors, model.safetensors.index.json, nor a GGUF file",
            )),
        }
    }

    fn open_index(directory: &Path, index_path: &Path) -> Result<Self, WeightError> {
        let path_string = index_path.display().to_string();
        let metadata = fs::metadata(index_path).map_err(|error| io_error(&path_string, &error))?;
        if metadata.len() > MAX_INDEX_BYTES {
            return Err(invalid_format(
                &path_string,
                format!("index file exceeds {MAX_INDEX_BYTES} byte limit"),
            ));
        }
        let bytes = fs::read(index_path).map_err(|error| io_error(&path_string, &error))?;
        let parsed: ParsedIndex = serde_json::from_slice(&bytes).map_err(|error| {
            invalid_format(&path_string, format!("invalid JSON index: {error}"))
        })?;
        if parsed.weight_map.is_empty() {
            return Err(invalid_format(&path_string, "weight_map is empty"));
        }

        let mut shard_paths: BTreeMap<String, PathBuf> = BTreeMap::new();
        for (tensor_name, shard_name) in &parsed.weight_map {
            if tensor_name.is_empty() {
                return Err(invalid_format(
                    &path_string,
                    "weight_map contains an empty tensor name",
                ));
            }
            if !is_plain_file_name(shard_name) {
                return Err(invalid_format(
                    &path_string,
                    format!(
                        "weight_map tensor '{tensor_name}' references non-plain shard name '{shard_name}'"
                    ),
                ));
            }
            shard_paths
                .entry(shard_name.clone())
                .or_insert_with(|| directory.join(shard_name));
        }

        let mut shard_tensors: BTreeMap<String, BTreeMap<String, TensorEntry>> = BTreeMap::new();
        let mut seen_shard_tensors: BTreeMap<String, String> = BTreeMap::new();
        for (shard_name, shard_path) in &shard_paths {
            let entries = parse_safetensors(shard_path)?;
            for tensor_name in entries.keys() {
                if let Some(previous_shard) =
                    seen_shard_tensors.insert(tensor_name.clone(), shard_name.clone())
                {
                    return Err(invalid_format(
                        &path_string,
                        format!(
                            "duplicate tensor '{tensor_name}' across shards '{previous_shard}' and '{shard_name}'"
                        ),
                    ));
                }
            }
            shard_tensors.insert(shard_name.clone(), entries);
        }

        let mut tensors = BTreeMap::new();
        for (tensor_name, shard_name) in &parsed.weight_map {
            let shard_map = shard_tensors.get(shard_name).ok_or_else(|| {
                invalid_format(&path_string, format!("shard '{shard_name}' was not loaded"))
            })?;
            let entry = shard_map.get(tensor_name).ok_or_else(|| {
                invalid_format(
                    &path_string,
                    format!(
                        "tensor '{tensor_name}' listed in weight_map was not found in shard '{shard_name}'"
                    ),
                )
            })?;
            if tensors.insert(tensor_name.clone(), entry.clone()).is_some() {
                return Err(invalid_format(
                    &path_string,
                    format!("duplicate tensor name in weight_map: {tensor_name}"),
                ));
            }
        }
        Ok(Self::from_tensor_map(tensors, false))
    }

    fn from_tensor_map(tensors: BTreeMap<String, TensorEntry>, hf_gguf_names: bool) -> Self {
        // Quantized tensors contribute logical F32 data_len, so total_bytes may exceed raw file bytes.
        let total_bytes = tensors.values().fold(0u64, |total, entry| {
            total.saturating_add(entry.info.data_len)
        });
        Self {
            tensors,
            total_bytes,
            hf_gguf_names,
        }
    }

    fn resolve(&self, name: &str) -> Option<&TensorEntry> {
        if self.hf_gguf_names
            && let Some(mapped) = crate::gguf::hf_to_gguf_name(name)
            && let Some(entry) = self.tensors.get(&mapped)
        {
            return Some(entry);
        }
        self.tensors.get(name)
    }

    fn entry(&self, name: &str) -> Result<&TensorEntry, WeightError> {
        self.resolve(name)
            .ok_or_else(|| WeightError::MissingTensor {
                name: name.to_string(),
            })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.resolve(name).is_some()
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.resolve(name).map(|entry| &entry.info)
    }

    pub fn shape(&self, name: &str) -> Result<&[u64], WeightError> {
        Ok(&self.entry(name)?.info.shape)
    }

    pub fn dtype(&self, name: &str) -> Result<u32, WeightError> {
        Ok(self.entry(name)?.info.dtype)
    }

    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>, WeightError> {
        let entry = self.entry(name)?;
        let data = self.read_stored(name)?;
        match entry.storage {
            TensorStorage::Direct => Ok(data),
            TensorStorage::Quantized { quant, .. } => {
                let numel = entry.info.data_len / size_of::<f32>() as u64;
                crate::gguf_quant::dequantize_f32_le(quant, &data, numel, name)
            }
        }
    }

    pub fn read_converted(&self, name: &str, dst_dtype: u32) -> Result<Vec<u8>, WeightError> {
        let src_dtype = self.entry(name)?.info.dtype;
        if dst_dtype == src_dtype {
            return self.read_raw(name);
        }
        let raw = self.read_raw(name)?;
        crate::convert::convert_tensor_bytes(&raw, src_dtype, dst_dtype)
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, WeightError> {
        let dtype = self.dtype(name)?;
        let raw = self.read_raw(name)?;
        crate::decode_to_f32(&raw, dtype)
    }

    pub fn concat_rows_converted(
        &self,
        names: &[&str],
        dst_dtype: u32,
    ) -> Result<(Vec<u8>, Vec<u64>), WeightError> {
        if names.is_empty() {
            return Err(WeightError::Shape(
                "concat_rows_converted requires at least one tensor".to_string(),
            ));
        }
        let dst_size = supported_convert_size(dst_dtype, CONTEXT_CONCAT)?;
        let (total_rows, cols) = self.row_concat_layout(names)?;
        let total_bytes = total_rows
            .checked_mul(cols)
            .and_then(|elements| elements.checked_mul(dst_size as u64))
            .ok_or_else(|| {
                WeightError::Shape("concatenated tensor byte length overflows u64".to_string())
            })?;
        let capacity = usize::try_from(total_bytes).map_err(|_| {
            WeightError::Shape(format!(
                "concatenated tensor byte length {total_bytes} exceeds addressable memory"
            ))
        })?;
        let mut data = Vec::with_capacity(capacity);
        for &name in names {
            let converted = self.read_converted(name, dst_dtype)?;
            data.extend_from_slice(&converted);
        }
        Ok((data, vec![total_rows, cols]))
    }

    fn row_concat_layout(&self, names: &[&str]) -> Result<(u64, u64), WeightError> {
        let mut cols: Option<u64> = None;
        let mut total_rows: u64 = 0;
        for &name in names {
            let shape = &self.entry(name)?.info.shape;
            let (rows, tensor_cols) = match shape.as_slice() {
                [rows, cols] => (*rows, *cols),
                _ => {
                    return Err(WeightError::Shape(format!(
                        "tensor '{name}' must be rank 2 for row concatenation, got rank {}",
                        shape.len()
                    )));
                }
            };
            if tensor_cols == 0 {
                return Err(WeightError::Shape(format!(
                    "tensor '{name}' has zero columns"
                )));
            }
            match cols {
                Some(expected) if expected != tensor_cols => {
                    return Err(WeightError::Shape(format!(
                        "column count mismatch: expected {expected}, tensor '{name}' has {tensor_cols}"
                    )));
                }
                Some(_) => {}
                None => cols = Some(tensor_cols),
            }
            total_rows = total_rows.checked_add(rows).ok_or_else(|| {
                WeightError::Shape(format!(
                    "row count overflows u64 while concatenating tensor '{name}'"
                ))
            })?;
        }
        let cols = cols.ok_or_else(|| {
            WeightError::Shape("concat_rows_converted requires at least one tensor".to_string())
        })?;
        Ok((total_rows, cols))
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Cheap deterministic content fingerprint of the checkpoint's source
    /// files (reader kind, file count, sizes, and sampled head/tail bytes).
    /// Paths and timestamps are not hashed, so copies and moves of the same
    /// weights produce identical fingerprints on every platform.
    pub fn source_fingerprint(&self) -> Result<SourceFingerprint, WeightError> {
        self.source_fingerprint_with_context(&[])
    }

    /// Like [`Self::source_fingerprint`], additionally mixing `context` bytes
    /// (for example serialized model geometry) into the digest.
    pub fn source_fingerprint_with_context(
        &self,
        context: &[u8],
    ) -> Result<SourceFingerprint, WeightError> {
        let mut paths: Vec<PathBuf> = self
            .tensors
            .values()
            .map(|entry| entry.path.clone())
            .collect();
        paths.sort();
        paths.dedup();
        let kind = if self.hf_gguf_names {
            fingerprint::gguf_reader_kind()
        } else {
            fingerprint::safetensors_reader_kind()
        };
        fingerprint::source_fingerprint_from_files(kind, &paths, context)
    }
}

fn parse_safetensors(path: &Path) -> Result<BTreeMap<String, TensorEntry>, WeightError> {
    let path_string = path.display().to_string();
    let mut file = File::open(path).map_err(|e| io_error(&path_string, &e))?;
    let metadata = file.metadata().map_err(|e| io_error(&path_string, &e))?;
    if !metadata.is_file() {
        return Err(invalid_format(
            &path_string,
            "safetensors path is not a regular file",
        ));
    }
    let file_len = metadata.len();
    if file_len < HEADER_LEN_PREFIX_BYTES as u64 {
        return Err(invalid_format(
            &path_string,
            "file is shorter than the 8-byte header length prefix",
        ));
    }
    let mut prefix = [0u8; HEADER_LEN_PREFIX_BYTES];
    file.read_exact(&mut prefix)
        .map_err(|e| io_error(&path_string, &e))?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len < MIN_HEADER_BYTES {
        return Err(invalid_format(
            &path_string,
            format!("header length {header_len} is below minimum {MIN_HEADER_BYTES}"),
        ));
    }
    if header_len > MAX_HEADER_BYTES {
        return Err(invalid_format(
            &path_string,
            format!("header length {header_len} exceeds limit {MAX_HEADER_BYTES}"),
        ));
    }
    let data_start = HEADER_LEN_PREFIX_BYTES as u64 + header_len;
    if data_start > file_len {
        return Err(invalid_format(
            &path_string,
            format!("header length {header_len} with prefix exceeds file length {file_len}"),
        ));
    }
    let header_len_usize = usize::try_from(header_len).map_err(|_| {
        invalid_format(
            &path_string,
            format!("header length {header_len} exceeds addressable memory"),
        )
    })?;
    let mut header_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut header_bytes)
        .map_err(|e| io_error(&path_string, &e))?;
    let header: HeaderEntries = serde_json::from_slice(&header_bytes)
        .map_err(|e| invalid_format(&path_string, format!("invalid JSON header: {e}")))?;
    let data_region_len = file_len - data_start;
    let mut entries = BTreeMap::new();
    for (name, value) in header.tensors {
        let entry = parse_tensor_entry(
            path,
            &path_string,
            &name,
            &value,
            data_start,
            data_region_len,
        )?;
        entries.insert(name, entry);
    }
    Ok(entries)
}

fn parse_tensor_entry(
    path: &Path,
    path_string: &str,
    name: &str,
    value: &Value,
    data_start: u64,
    data_region_len: u64,
) -> Result<TensorEntry, WeightError> {
    let object = value.as_object().ok_or_else(|| {
        invalid_format(
            path_string,
            format!("tensor '{name}' entry is not an object"),
        )
    })?;
    let dtype_value = object
        .get(DTYPE_FIELD)
        .ok_or_else(|| invalid_format(path_string, format!("tensor '{name}' is missing dtype")))?;
    let dtype_name = dtype_value.as_str().ok_or_else(|| {
        invalid_format(
            path_string,
            format!("tensor '{name}' dtype is not a string"),
        )
    })?;
    let dtype = safetensors_dtype(dtype_name);
    let dtype_size = match dtype {
        KESTREL_DTYPE_F32 => size_of::<u32>(),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => size_of::<u16>(),
        KESTREL_DTYPE_FP8_E4M3
        | KESTREL_DTYPE_FP8_E5M2
        | KESTREL_DTYPE_INT8
        | KESTREL_DTYPE_UINT8 => size_of::<u8>(),
        KESTREL_DTYPE_INT64 | KESTREL_DTYPE_UINT64 => size_of::<u64>(),
        _ => {
            return Err(WeightError::UnsupportedDtype {
                dtype,
                context: format!("safetensors tensor '{name}' dtype '{dtype_name}'"),
            });
        }
    };

    let shape_value = object
        .get(SHAPE_FIELD)
        .ok_or_else(|| invalid_format(path_string, format!("tensor '{name}' is missing shape")))?;
    let (shape, numel) = parse_tensor_shape(shape_value, path_string, name)?;
    let offsets_value = object.get(DATA_OFFSETS_FIELD).ok_or_else(|| {
        invalid_format(
            path_string,
            format!("tensor '{name}' is missing data_offsets"),
        )
    })?;
    let offsets_array = offsets_value.as_array().ok_or_else(|| {
        invalid_format(
            path_string,
            format!("tensor '{name}' data_offsets is not an array"),
        )
    })?;
    let (start_value, end_value) = match offsets_array.as_slice() {
        [start, end] => (start, end),
        _ => {
            return Err(invalid_format(
                path_string,
                format!(
                    "tensor '{name}' data_offsets must contain exactly {DATA_OFFSETS_LEN} integers"
                ),
            ));
        }
    };
    let start = start_value.as_u64().ok_or_else(|| {
        invalid_format(
            path_string,
            format!("tensor '{name}' data_offsets start is not an unsigned integer"),
        )
    })?;
    let end = end_value.as_u64().ok_or_else(|| {
        invalid_format(
            path_string,
            format!("tensor '{name}' data_offsets end is not an unsigned integer"),
        )
    })?;
    if start > end {
        return Err(invalid_format(
            path_string,
            format!("tensor '{name}' data_offsets start {start} exceeds end {end}"),
        ));
    }
    if end > data_region_len {
        return Err(invalid_format(
            path_string,
            format!(
                "tensor '{name}' data_offsets end {end} exceeds data region length {data_region_len}"
            ),
        ));
    }
    let expected_bytes = numel.checked_mul(dtype_size as u64).ok_or_else(|| {
        invalid_format(
            path_string,
            format!("tensor '{name}' byte length overflows u64"),
        )
    })?;
    let actual_bytes = end - start;
    if actual_bytes != expected_bytes {
        return Err(invalid_format(
            path_string,
            format!(
                "tensor '{name}' data length {actual_bytes} does not match shape/dtype size {expected_bytes}"
            ),
        ));
    }
    Ok(TensorEntry {
        info: TensorInfo {
            dtype,
            shape,
            data_len: actual_bytes,
        },
        path: path.to_path_buf(),
        data_offset: data_start + start,
        storage: TensorStorage::Direct,
    })
}

fn parse_tensor_shape(
    shape_value: &Value,
    path_string: &str,
    name: &str,
) -> Result<(Vec<u64>, u64), WeightError> {
    let shape_array = shape_value.as_array().ok_or_else(|| {
        invalid_format(
            path_string,
            format!("tensor '{name}' shape is not an array"),
        )
    })?;
    if shape_array.len() > MAX_TENSOR_RANK {
        return Err(invalid_format(
            path_string,
            format!(
                "tensor '{name}' rank {} exceeds limit {MAX_TENSOR_RANK}",
                shape_array.len()
            ),
        ));
    }
    let mut shape = Vec::with_capacity(shape_array.len());
    let mut numel: u64 = 1;
    for dimension in shape_array {
        let dim = dimension.as_u64().ok_or_else(|| {
            invalid_format(
                path_string,
                format!("tensor '{name}' shape contains a non-integer dimension"),
            )
        })?;
        numel = numel.checked_mul(dim).ok_or_else(|| {
            invalid_format(
                path_string,
                format!("tensor '{name}' element count overflows u64"),
            )
        })?;
        shape.push(dim);
    }

    Ok((shape, numel))
}

fn safetensors_dtype(dtype_name: &str) -> u32 {
    match dtype_name {
        "F32" => KESTREL_DTYPE_F32,
        "F16" => KESTREL_DTYPE_F16,
        "BF16" => KESTREL_DTYPE_BF16,
        "F8_E4M3" | "FP8_E4M3" => KESTREL_DTYPE_FP8_E4M3,
        "F8_E5M2" | "FP8_E5M2" => KESTREL_DTYPE_FP8_E5M2,
        "I8" => KESTREL_DTYPE_INT8,
        "U8" => KESTREL_DTYPE_UINT8,
        "I32" => KESTREL_DTYPE_INT32,
        "U32" => KESTREL_DTYPE_UINT32,
        "I64" => KESTREL_DTYPE_INT64,
        "U64" => KESTREL_DTYPE_UINT64,
        _ => KESTREL_DTYPE_UNKNOWN,
    }
}

fn is_plain_file_name(name: &str) -> bool {
    if name.is_empty() || name == "." || name == ".." {
        return false;
    }
    if name.contains('/') || name.contains('\\') || name.contains('\0') || name.contains(':') {
        return false;
    }
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn has_gguf_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case(GGUF_EXTENSION))
}

pub(crate) fn io_error(path: &str, error: &std::io::Error) -> WeightError {
    WeightError::Io {
        path: path.to_string(),
        message: error.to_string(),
    }
}

pub(crate) fn invalid_format(path: &str, message: impl Into<String>) -> WeightError {
    WeightError::InvalidFormat {
        path: path.to_string(),
        message: message.into(),
    }
}
