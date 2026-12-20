// SPDX-License-Identifier: Apache-2.0
#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

use crate::common::{TempDir, encode};
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_weights::{WeightError, WeightReader};

pub(crate) const ALIGNMENT: u64 = 32;
pub(crate) const GGML_TYPE_F32: u32 = 0;
pub(crate) const GGML_TYPE_F16: u32 = 1;
pub(crate) const GGML_TYPE_BF16: u32 = 30;
pub(crate) const DEFAULT_GGUF_ALIGNMENT: u64 = 32;
pub(crate) const MAX_GGUF_ALIGNMENT: u64 = 1024 * 1024;
pub(crate) const MAX_ARRAY_ELEMENTS: u64 = 1_000_000;
pub(crate) const MAX_NAME_BYTES: u64 = 4096;
pub(crate) const MAX_METADATA_STRING_BYTES: u64 = 16 * 1024 * 1024;
pub(crate) const SAMPLE_TOTAL_BYTES: u64 = 252;

pub(crate) const EMBED_VALUES: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
pub(crate) const OUTPUT_VALUES: [f32; 6] = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0];
pub(crate) const Q_VALUES: [f32; 8] = [1.5, -2.0, 0.25, 4.0, -0.5, 3.0, 2.0, -1.0];
pub(crate) const GATE_VALUES: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
pub(crate) const UP_VALUES: [f32; 6] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];

#[derive(Default)]
pub(crate) struct ByteWriter {
    pub(crate) bytes: Vec<u8>,
}

impl ByteWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn raw(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    pub(crate) fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    pub(crate) fn u16(&mut self, value: u16) {
        self.raw(&value.to_le_bytes());
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.raw(&value.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.raw(&value.to_le_bytes());
    }

    pub(crate) fn f32(&mut self, value: f32) {
        self.raw(&value.to_le_bytes());
    }

    pub(crate) fn f64(&mut self, value: f64) {
        self.raw(&value.to_le_bytes());
    }

    pub(crate) fn string(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.raw(value.as_bytes());
    }
}

pub(crate) struct MetaWriter {
    pub(crate) bytes: ByteWriter,
    pub(crate) count: u64,
}

impl MetaWriter {
    pub(crate) fn new() -> Self {
        Self {
            bytes: ByteWriter::new(),
            count: 0,
        }
    }

    pub(crate) fn add(&mut self, key: &str, value_type: u32, write: impl FnOnce(&mut ByteWriter)) {
        self.bytes.string(key);
        self.bytes.u32(value_type);
        write(&mut self.bytes);
        self.count += 1;
    }

    pub(crate) fn payload(&self) -> &[u8] {
        &self.bytes.bytes
    }
}

pub(crate) struct GgufTensor<'a> {
    pub(crate) name: &'a str,
    pub(crate) dims: &'a [u64],
    pub(crate) ggml_type: u32,
    pub(crate) data: &'a [u8],
}

fn align_up(value: u64, alignment: u64) -> u64 {
    (value + alignment - 1) & !(alignment - 1)
}

pub(crate) fn build_gguf(
    version: u32,
    alignment: u64,
    include_alignment: bool,
    metadata: &[u8],
    metadata_count: u64,
    tensors: &[GgufTensor<'_>],
) -> Vec<u8> {
    let mut out = ByteWriter::new();
    out.raw(b"GGUF");
    out.u32(version);
    out.u64(tensors.len() as u64);
    out.u64(metadata_count + u64::from(include_alignment));
    if include_alignment {
        out.string("general.alignment");
        out.u32(10);
        out.u64(alignment);
    }
    out.raw(metadata);

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut next_offset = 0u64;
    for tensor in tensors {
        out.string(tensor.name);
        out.u32(tensor.dims.len() as u32);
        for &dim in tensor.dims {
            out.u64(dim);
        }
        out.u32(tensor.ggml_type);
        let offset = align_up(next_offset, alignment);
        out.u64(offset);
        next_offset = offset + tensor.data.len() as u64;
        offsets.push(offset);
    }

    let data_start = align_up(out.bytes.len() as u64, alignment);
    out.bytes.resize(
        usize::try_from(data_start).expect("data start fits usize"),
        0,
    );
    for (tensor, offset) in tensors.iter().zip(offsets) {
        let start = usize::try_from(data_start + offset).expect("tensor data offset fits usize");
        if out.bytes.len() < start {
            out.bytes.resize(start, 0);
        }
        out.raw(tensor.data);
    }
    out.bytes
}

pub(crate) fn sample_gguf(version: u32) -> Vec<u8> {
    let embed = encode(&EMBED_VALUES, KESTREL_DTYPE_F32);
    let norm = encode(&[0.5, 1.5, 2.5, 3.5], KESTREL_DTYPE_F32);
    let output = encode(&OUTPUT_VALUES, KESTREL_DTYPE_F16);
    let attn_norm = encode(&[1.0; 4], KESTREL_DTYPE_F32);
    let ffn_norm = encode(&[2.0; 4], KESTREL_DTYPE_F32);
    let q_proj = encode(&Q_VALUES, KESTREL_DTYPE_BF16);
    let k_proj = encode(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let v_proj = encode(&[5.0, 6.0, 7.0, 8.0], KESTREL_DTYPE_F16);
    let o_proj = encode(&[1.0, 0.0, 0.0, 1.0], KESTREL_DTYPE_F32);
    let gate = encode(&GATE_VALUES, KESTREL_DTYPE_F32);
    let up = encode(&UP_VALUES, KESTREL_DTYPE_F16);
    let down = encode(&[7.0, 8.0, 9.0, 10.0], KESTREL_DTYPE_F32);
    let q_norm = encode(&[0.75, 1.25], KESTREL_DTYPE_F32);
    let k_norm = encode(&[1.5, 2.5], KESTREL_DTYPE_F32);
    let q_bias = encode(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let gate_bias = encode(&[5.0, 6.0, 7.0], KESTREL_DTYPE_F32);
    let extra = encode(&[9.0, 10.0], KESTREL_DTYPE_F32);

    let tensors = [
        GgufTensor {
            name: "token_embd.weight",
            dims: &[4, 2],
            ggml_type: GGML_TYPE_F32,
            data: &embed,
        },
        GgufTensor {
            name: "output_norm.weight",
            dims: &[4],
            ggml_type: GGML_TYPE_F32,
            data: &norm,
        },
        GgufTensor {
            name: "output.weight",
            dims: &[2, 3],
            ggml_type: GGML_TYPE_F16,
            data: &output,
        },
        GgufTensor {
            name: "blk.0.attn_norm.weight",
            dims: &[4],
            ggml_type: GGML_TYPE_F32,
            data: &attn_norm,
        },
        GgufTensor {
            name: "blk.0.ffn_norm.weight",
            dims: &[4],
            ggml_type: GGML_TYPE_F32,
            data: &ffn_norm,
        },
        GgufTensor {
            name: "blk.0.attn_q.weight",
            dims: &[4, 2],
            ggml_type: GGML_TYPE_BF16,
            data: &q_proj,
        },
        GgufTensor {
            name: "blk.0.attn_k.weight",
            dims: &[2, 2],
            ggml_type: GGML_TYPE_F32,
            data: &k_proj,
        },
        GgufTensor {
            name: "blk.0.attn_v.weight",
            dims: &[2, 2],
            ggml_type: GGML_TYPE_F16,
            data: &v_proj,
        },
        GgufTensor {
            name: "blk.0.attn_output.weight",
            dims: &[2, 2],
            ggml_type: GGML_TYPE_F32,
            data: &o_proj,
        },
        GgufTensor {
            name: "blk.0.ffn_gate.weight",
            dims: &[2, 3],
            ggml_type: GGML_TYPE_F32,
            data: &gate,
        },
        GgufTensor {
            name: "blk.0.ffn_up.weight",
            dims: &[2, 3],
            ggml_type: GGML_TYPE_F16,
            data: &up,
        },
        GgufTensor {
            name: "blk.0.ffn_down.weight",
            dims: &[2, 2],
            ggml_type: GGML_TYPE_F32,
            data: &down,
        },
        GgufTensor {
            name: "blk.0.attn_q_norm.weight",
            dims: &[2],
            ggml_type: GGML_TYPE_F32,
            data: &q_norm,
        },
        GgufTensor {
            name: "blk.0.attn_k_norm.weight",
            dims: &[2],
            ggml_type: GGML_TYPE_F32,
            data: &k_norm,
        },
        GgufTensor {
            name: "blk.0.attn_q.bias",
            dims: &[4],
            ggml_type: GGML_TYPE_F32,
            data: &q_bias,
        },
        GgufTensor {
            name: "blk.0.ffn_gate.bias",
            dims: &[3],
            ggml_type: GGML_TYPE_F32,
            data: &gate_bias,
        },
        GgufTensor {
            name: "extra.unmapped.weight",
            dims: &[2],
            ggml_type: GGML_TYPE_F32,
            data: &extra,
        },
    ];
    build_gguf(version, ALIGNMENT, true, &[], 0, &tensors)
}

pub(crate) fn single_tensor_gguf(name: &str, value: f32) -> Vec<u8> {
    let data = encode(&[value], KESTREL_DTYPE_F32);
    build_gguf(
        3,
        ALIGNMENT,
        true,
        &[],
        0,
        &[GgufTensor {
            name,
            dims: &[1],
            ggml_type: GGML_TYPE_F32,
            data: &data,
        }],
    )
}

pub(crate) fn header_writer(version: u32, tensor_count: u64, metadata_count: u64) -> ByteWriter {
    let mut writer = ByteWriter::new();
    writer.raw(b"GGUF");
    writer.u32(version);
    writer.u64(tensor_count);
    writer.u64(metadata_count);
    writer
}

pub(crate) fn write_tensor_info(
    writer: &mut ByteWriter,
    name: &str,
    dims: &[u64],
    ggml_type: u32,
    offset: u64,
) {
    writer.string(name);
    writer.u32(dims.len() as u32);
    for &dim in dims {
        writer.u64(dim);
    }
    writer.u32(ggml_type);
    writer.u64(offset);
}

fn open_gguf(dir: &TempDir, bytes: &[u8]) -> Result<WeightReader, WeightError> {
    let path = dir.write("bad.gguf", bytes);
    WeightReader::open(&path)
}

pub(crate) fn assert_invalid(dir: &TempDir, bytes: &[u8]) {
    match open_gguf(dir, bytes) {
        Err(WeightError::InvalidFormat { .. }) => {}
        Err(other) => panic!("expected InvalidFormat, got {other:?}"),
        Ok(_) => panic!("expected InvalidFormat, opened successfully"),
    }
}
