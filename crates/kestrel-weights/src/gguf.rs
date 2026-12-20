// SPDX-License-Identifier: Apache-2.0
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};

use crate::gguf_quant::GgufQuantType;
use crate::reader::{TensorEntry, TensorStorage, invalid_format, io_error};
use crate::{TensorInfo, WeightError};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION_2: u32 = 2;
const GGUF_VERSION_3: u32 = 3;
const MAX_TENSOR_COUNT: u64 = 1_000_000;
const MAX_METADATA_COUNT: u64 = 1_000_000;
const MAX_NAME_BYTES: u64 = 4096;
const MAX_METADATA_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_ELEMENTS: u64 = 1_000_000;
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_ALIGNMENT: u64 = 1024 * 1024;
const MAX_TENSOR_DIMS: u32 = 4;
const ALIGNMENT_KEY: &str = "general.alignment";

const VALUE_TYPE_UINT8: u32 = 0;
const VALUE_TYPE_INT8: u32 = 1;
const VALUE_TYPE_UINT16: u32 = 2;
const VALUE_TYPE_INT16: u32 = 3;
const VALUE_TYPE_UINT32: u32 = 4;
const VALUE_TYPE_INT32: u32 = 5;
const VALUE_TYPE_FLOAT32: u32 = 6;
const VALUE_TYPE_BOOL: u32 = 7;
const VALUE_TYPE_STRING: u32 = 8;
const VALUE_TYPE_ARRAY: u32 = 9;
const VALUE_TYPE_UINT64: u32 = 10;
const VALUE_TYPE_INT64: u32 = 11;
const VALUE_TYPE_FLOAT64: u32 = 12;

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_BF16: u32 = 30;

struct GgufCursor {
    reader: BufReader<File>,
    path_string: String,
    file_len: u64,
    position: u64,
}

impl GgufCursor {
    fn open(path: &Path, path_string: &str) -> Result<Self, WeightError> {
        let file = File::open(path).map_err(|error| io_error(path_string, &error))?;
        let metadata = file
            .metadata()
            .map_err(|error| io_error(path_string, &error))?;
        if !metadata.is_file() {
            return Err(invalid_format(
                path_string,
                "GGUF path is not a regular file",
            ));
        }
        Ok(Self {
            reader: BufReader::new(file),
            path_string: path_string.to_string(),
            file_len: metadata.len(),
            position: 0,
        })
    }

    fn invalid(&self, message: impl Into<String>) -> WeightError {
        invalid_format(&self.path_string, message)
    }

    fn read_exact(&mut self, buffer: &mut [u8]) -> Result<(), WeightError> {
        let length = buffer.len() as u64;
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(|| self.invalid("file offset overflows u64"))?;
        if end > self.file_len {
            return Err(self.invalid(format!(
                "unexpected end of file at offset {} reading {length} bytes",
                self.position
            )));
        }
        self.reader
            .read_exact(buffer)
            .map_err(|error| io_error(&self.path_string, &error))?;
        self.position = end;
        Ok(())
    }

    fn read_u32(&mut self) -> Result<u32, WeightError> {
        let mut bytes = [0u8; 4];
        self.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_u64(&mut self) -> Result<u64, WeightError> {
        let mut bytes = [0u8; 8];
        self.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn skip(&mut self, length: u64, context: &str) -> Result<(), WeightError> {
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(|| self.invalid(format!("{context} length overflows u64")))?;
        if end > self.file_len {
            return Err(self.invalid(format!(
                "{context} at offset {} with length {length} exceeds file length {}",
                self.position, self.file_len
            )));
        }
        self.reader
            .seek(SeekFrom::Start(end))
            .map_err(|error| io_error(&self.path_string, &error))?;
        self.position = end;
        Ok(())
    }

    fn read_string(&mut self, max_length: u64, label: &str) -> Result<String, WeightError> {
        let length = self.read_u64()?;
        if length > max_length {
            return Err(self.invalid(format!(
                "{label} length {length} exceeds limit {max_length}"
            )));
        }
        let length_usize = usize::try_from(length).map_err(|_| {
            self.invalid(format!(
                "{label} length {length} exceeds addressable memory"
            ))
        })?;
        let mut bytes = vec![0u8; length_usize];
        self.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| self.invalid(format!("{label} is not valid UTF-8")))
    }

    fn skip_string(&mut self, label: &str) -> Result<(), WeightError> {
        let length = self.read_u64()?;
        if length > MAX_METADATA_STRING_BYTES {
            return Err(self.invalid(format!(
                "{label} length {length} exceeds limit {MAX_METADATA_STRING_BYTES}"
            )));
        }
        self.skip(length, label)
    }
}

struct RawTensor {
    name: String,
    info: TensorInfo,
    relative_offset: u64,
    storage: TensorStorage,
}

pub(crate) fn parse_gguf(path: &Path) -> Result<BTreeMap<String, TensorEntry>, WeightError> {
    let path_string = path.display().to_string();
    let mut cursor = GgufCursor::open(path, &path_string)?;

    let mut magic = [0u8; 4];
    cursor.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(cursor.invalid("invalid GGUF magic"));
    }
    let version = cursor.read_u32()?;
    if version != GGUF_VERSION_2 && version != GGUF_VERSION_3 {
        return Err(cursor.invalid(format!(
            "unsupported GGUF version {version}; expected {GGUF_VERSION_2} or {GGUF_VERSION_3}"
        )));
    }
    let tensor_count = cursor.read_u64()?;
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(cursor.invalid(format!(
            "tensor count {tensor_count} exceeds limit {MAX_TENSOR_COUNT}"
        )));
    }
    let metadata_count = cursor.read_u64()?;
    if metadata_count > MAX_METADATA_COUNT {
        return Err(cursor.invalid(format!(
            "metadata count {metadata_count} exceeds limit {MAX_METADATA_COUNT}"
        )));
    }

    let alignment = read_metadata(&mut cursor, metadata_count)?;
    let tensors = read_tensor_infos(&mut cursor, tensor_count, alignment)?;
    let data_start = align_up(cursor.position, alignment)
        .ok_or_else(|| cursor.invalid("GGUF data section offset overflows u64"))?;
    if data_start > cursor.file_len {
        return Err(cursor.invalid(format!(
            "GGUF data section offset {data_start} exceeds file length {}",
            cursor.file_len
        )));
    }

    let mut entries = BTreeMap::new();
    for tensor in tensors {
        let start = data_start
            .checked_add(tensor.relative_offset)
            .ok_or_else(|| {
                cursor.invalid(format!("tensor '{}' offset overflows u64", tensor.name))
            })?;
        let stored_len = match tensor.storage {
            TensorStorage::Direct => tensor.info.data_len,
            TensorStorage::Quantized { raw_len, .. } => raw_len,
        };
        let end = start.checked_add(stored_len).ok_or_else(|| {
            cursor.invalid(format!("tensor '{}' end offset overflows u64", tensor.name))
        })?;
        if end > cursor.file_len {
            return Err(cursor.invalid(format!(
                "tensor '{}' data range [{start}, {end}) exceeds file length {}",
                tensor.name, cursor.file_len
            )));
        }
        entries.insert(
            tensor.name,
            TensorEntry {
                info: tensor.info,
                path: path.to_path_buf(),
                data_offset: start,
                storage: tensor.storage,
            },
        );
    }
    Ok(entries)
}

fn read_metadata(cursor: &mut GgufCursor, metadata_count: u64) -> Result<u64, WeightError> {
    let mut alignment = DEFAULT_ALIGNMENT;
    let mut array_elements: u64 = 0;
    for _ in 0..metadata_count {
        let key = cursor.read_string(MAX_NAME_BYTES, "metadata key")?;
        if key.is_empty() {
            return Err(cursor.invalid("metadata key is empty"));
        }
        let value_type = cursor.read_u32()?;
        if key == ALIGNMENT_KEY {
            alignment = match value_type {
                VALUE_TYPE_UINT32 => u64::from(cursor.read_u32()?),
                VALUE_TYPE_UINT64 => cursor.read_u64()?,
                _ => {
                    return Err(cursor.invalid(format!(
                        "{ALIGNMENT_KEY} has unsupported value type {value_type}; expected UINT32 or UINT64"
                    )));
                }
            };
        } else {
            skip_value(cursor, value_type, &mut array_elements)?;
        }
    }
    validate_alignment(cursor, alignment)?;
    Ok(alignment)
}

fn validate_alignment(cursor: &GgufCursor, alignment: u64) -> Result<(), WeightError> {
    if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_ALIGNMENT {
        return Err(cursor.invalid(format!(
            "invalid {ALIGNMENT_KEY} {alignment}; expected a power of two in 1..={MAX_ALIGNMENT}"
        )));
    }
    Ok(())
}

fn skip_value(
    cursor: &mut GgufCursor,
    value_type: u32,
    array_elements: &mut u64,
) -> Result<(), WeightError> {
    match value_type {
        VALUE_TYPE_UINT8 | VALUE_TYPE_INT8 | VALUE_TYPE_BOOL => cursor.skip(1, "metadata value"),
        VALUE_TYPE_UINT16 | VALUE_TYPE_INT16 => cursor.skip(2, "metadata value"),
        VALUE_TYPE_UINT32 | VALUE_TYPE_INT32 | VALUE_TYPE_FLOAT32 => {
            cursor.skip(4, "metadata value")
        }
        VALUE_TYPE_UINT64 | VALUE_TYPE_INT64 | VALUE_TYPE_FLOAT64 => {
            cursor.skip(8, "metadata value")
        }
        VALUE_TYPE_STRING => cursor.skip_string("metadata string value"),
        VALUE_TYPE_ARRAY => skip_array(cursor, array_elements),
        _ => Err(cursor.invalid(format!("unknown GGUF metadata value type {value_type}"))),
    }
}

fn skip_array(cursor: &mut GgufCursor, array_elements: &mut u64) -> Result<(), WeightError> {
    let element_type = cursor.read_u32()?;
    let count = cursor.read_u64()?;
    let total = array_elements
        .checked_add(count)
        .ok_or_else(|| cursor.invalid("GGUF metadata array element count overflows u64"))?;
    if total > MAX_ARRAY_ELEMENTS {
        return Err(cursor.invalid(format!(
            "GGUF metadata array element count {total} exceeds limit {MAX_ARRAY_ELEMENTS}"
        )));
    }
    *array_elements = total;
    match element_type {
        VALUE_TYPE_UINT8 | VALUE_TYPE_INT8 | VALUE_TYPE_BOOL => skip_array_fixed(cursor, count, 1),
        VALUE_TYPE_UINT16 | VALUE_TYPE_INT16 => skip_array_fixed(cursor, count, 2),
        VALUE_TYPE_UINT32 | VALUE_TYPE_INT32 | VALUE_TYPE_FLOAT32 => {
            skip_array_fixed(cursor, count, 4)
        }
        VALUE_TYPE_UINT64 | VALUE_TYPE_INT64 | VALUE_TYPE_FLOAT64 => {
            skip_array_fixed(cursor, count, 8)
        }
        VALUE_TYPE_STRING => {
            for _ in 0..count {
                cursor.skip_string("metadata array string element")?;
            }
            Ok(())
        }
        VALUE_TYPE_ARRAY => Err(cursor.invalid("nested GGUF metadata arrays are unsupported")),
        _ => Err(cursor.invalid(format!(
            "unknown GGUF metadata array element type {element_type}"
        ))),
    }
}

fn skip_array_fixed(
    cursor: &mut GgufCursor,
    count: u64,
    element_size: u64,
) -> Result<(), WeightError> {
    let bytes = count
        .checked_mul(element_size)
        .ok_or_else(|| cursor.invalid("GGUF metadata array byte length overflows u64"))?;
    cursor.skip(bytes, "metadata array")
}

fn read_tensor_infos(
    cursor: &mut GgufCursor,
    tensor_count: u64,
    alignment: u64,
) -> Result<Vec<RawTensor>, WeightError> {
    let mut tensors = Vec::new();
    let mut names = BTreeSet::new();
    for _ in 0..tensor_count {
        let name = cursor.read_string(MAX_NAME_BYTES, "tensor name")?;
        if name.is_empty() {
            return Err(cursor.invalid("tensor name is empty"));
        }
        if !names.insert(name.clone()) {
            return Err(cursor.invalid(format!("duplicate tensor name '{name}'")));
        }
        let dims_count = cursor.read_u32()?;
        if !(1..=MAX_TENSOR_DIMS).contains(&dims_count) {
            return Err(cursor.invalid(format!(
                "tensor '{name}' rank {dims_count} is outside 1..={MAX_TENSOR_DIMS}"
            )));
        }
        let mut dims = Vec::with_capacity(dims_count as usize);
        let mut numel: u64 = 1;
        for _ in 0..dims_count {
            let dim = cursor.read_u64()?;
            if dim == 0 {
                return Err(cursor.invalid(format!("tensor '{name}' has zero dimension")));
            }
            numel = numel.checked_mul(dim).ok_or_else(|| {
                cursor.invalid(format!("tensor '{name}' element count overflows u64"))
            })?;
            dims.push(dim);
        }
        let ggml_type = cursor.read_u32()?;
        let (dtype, element_size, quant) = match ggml_type {
            GGML_TYPE_F32 => (KESTREL_DTYPE_F32, 4u64, None),
            GGML_TYPE_F16 => (KESTREL_DTYPE_F16, 2u64, None),
            GGML_TYPE_BF16 => (KESTREL_DTYPE_BF16, 2u64, None),
            _ => match GgufQuantType::from_ggml_type(ggml_type) {
                Some(quant) => (KESTREL_DTYPE_F32, 4u64, Some(quant)),
                None => {
                    return Err(WeightError::UnsupportedDtype {
                        dtype: ggml_type,
                        context: format!("GGUF tensor '{name}' ggml type {ggml_type}"),
                    });
                }
            },
        };
        let relative_offset = cursor.read_u64()?;
        if relative_offset % alignment != 0 {
            return Err(cursor.invalid(format!(
                "tensor '{name}' offset {relative_offset} is not aligned to {alignment}"
            )));
        }
        let data_len = numel
            .checked_mul(element_size)
            .ok_or_else(|| cursor.invalid(format!("tensor '{name}' byte length overflows u64")))?;
        let storage = match quant {
            Some(quant) => {
                let ne0 = dims
                    .first()
                    .copied()
                    .ok_or_else(|| cursor.invalid(format!("tensor '{name}' has no dimensions")))?;
                let block_elements = quant.block_elements() as u64;
                if ne0 % block_elements != 0 {
                    return Err(cursor.invalid(format!(
                        "tensor '{name}' innermost dimension {ne0} is not divisible by GGML block size {block_elements} for type {ggml_type}"
                    )));
                }
                let blocks = numel / block_elements;
                let raw_len = blocks
                    .checked_mul(quant.block_bytes() as u64)
                    .ok_or_else(|| {
                        cursor.invalid(format!("tensor '{name}' raw byte length overflows u64"))
                    })?;
                TensorStorage::Quantized {
                    quant,
                    raw_len,
                    ggml_type,
                }
            }
            None => TensorStorage::Direct,
        };
        // Quantized tensors are exposed as logical F32 views; data_len is dequantized bytes.
        dims.reverse();
        tensors.push(RawTensor {
            name,
            info: TensorInfo {
                dtype,
                shape: dims,
                data_len,
            },
            relative_offset,
            storage,
        });
    }
    Ok(tensors)
}

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded & !(alignment - 1))
}

pub(crate) fn hf_to_gguf_name(name: &str) -> Option<String> {
    let fixed = match name {
        "model.embed_tokens.weight" => Some("token_embd.weight"),
        "model.norm.weight" => Some("output_norm.weight"),
        "lm_head.weight" => Some("output.weight"),
        "lm_head.bias" => Some("output.bias"),
        _ => None,
    };
    if let Some(mapped) = fixed {
        return Some(mapped.to_string());
    }
    let rest = name.strip_prefix("model.layers.")?;
    let (layer_text, suffix) = rest.split_once('.')?;
    if layer_text.is_empty() || !layer_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let layer: u64 = layer_text.parse().ok()?;
    let mapped = layer_suffix_to_gguf(suffix)?;
    Some(format!("blk.{layer}.{mapped}"))
}

fn layer_suffix_to_gguf(suffix: &str) -> Option<&'static str> {
    match suffix {
        "input_layernorm.weight" => Some("attn_norm.weight"),
        "post_attention_layernorm.weight" => Some("ffn_norm.weight"),
        "self_attn.q_proj.weight" => Some("attn_q.weight"),
        "self_attn.k_proj.weight" => Some("attn_k.weight"),
        "self_attn.v_proj.weight" => Some("attn_v.weight"),
        "self_attn.o_proj.weight" => Some("attn_output.weight"),
        "self_attn.q_proj.bias" => Some("attn_q.bias"),
        "self_attn.k_proj.bias" => Some("attn_k.bias"),
        "self_attn.v_proj.bias" => Some("attn_v.bias"),
        "self_attn.o_proj.bias" => Some("attn_output.bias"),
        "self_attn.q_norm.weight" => Some("attn_q_norm.weight"),
        "self_attn.k_norm.weight" => Some("attn_k_norm.weight"),
        "mlp.gate_proj.weight" => Some("ffn_gate.weight"),
        "mlp.up_proj.weight" => Some("ffn_up.weight"),
        "mlp.down_proj.weight" => Some("ffn_down.weight"),
        "mlp.gate_proj.bias" => Some("ffn_gate.bias"),
        "mlp.up_proj.bias" => Some("ffn_up.bias"),
        "mlp.down_proj.bias" => Some("ffn_down.bias"),
        _ => None,
    }
}
