// SPDX-License-Identifier: Apache-2.0
mod common;
mod gguf_support;

use common::{TempDir, encode};
use gguf_support::{ALIGNMENT, GgufTensor, build_gguf, header_writer, write_tensor_info};
use kestrel_backend_abi::{KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_weights::{TensorInfo, WeightError, WeightReader};

const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q4_1: u32 = 3;
const GGML_TYPE_Q5_0: u32 = 6;
const GGML_TYPE_Q5_1: u32 = 7;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q8_1: u32 = 9;
const GGML_TYPE_Q2_K: u32 = 10;
const GGML_TYPE_Q3_K: u32 = 11;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_Q5_K: u32 = 13;
const GGML_TYPE_Q6_K: u32 = 14;
const GGML_TYPE_Q8_K: u32 = 15;
const GGML_TYPE_IQ2_XXS: u32 = 16;
const GGML_TYPE_IQ2_XS: u32 = 17;
const GGML_TYPE_IQ3_XXS: u32 = 18;
const GGML_TYPE_IQ1_S: u32 = 19;
const GGML_TYPE_IQ4_NL: u32 = 20;
const GGML_TYPE_IQ3_S: u32 = 21;
const GGML_TYPE_IQ2_S: u32 = 22;
const GGML_TYPE_IQ4_XS: u32 = 23;
const GGML_TYPE_I8: u32 = 24;
const GGML_TYPE_IQ1_M: u32 = 29;

const F16_QUARTER: u16 = 0x3400;
const F16_HALF: u16 = 0x3800;
const F16_ONE: u16 = 0x3C00;
const F16_THREE_HALVES: u16 = 0x3E00;
const F16_NEG_THREE_HALVES: u16 = 0xBE00;

const F32_BYTES: usize = 4;

fn write_f16(bytes: &mut [u8], offset: usize, bits: u16) {
    bytes[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
}

fn expected_le(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * F32_BYTES);
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn open_single(name: &str, dims: &[u64], ggml_type: u32, raw: &[u8]) -> (TempDir, WeightReader) {
    let bytes = build_gguf(
        3,
        ALIGNMENT,
        true,
        &[],
        0,
        &[GgufTensor {
            name,
            dims,
            ggml_type,
            data: raw,
        }],
    );
    let dir = TempDir::new("gguf-quant");
    let path = dir.write("model.gguf", &bytes);
    let reader = WeightReader::open(&path).expect("open quantized GGUF");
    (dir, reader)
}

fn dequant_single(ggml_type: u32, dims: &[u64], raw: &[u8]) -> Vec<f32> {
    let (_dir, reader) = open_single("t", dims, ggml_type, raw);
    reader.read_f32("t").expect("read quantized f32")
}

#[test]
fn q4_0_dequantizes_and_exposes_logical_f32_view() {
    let mut block = vec![0u8; 18];
    write_f16(&mut block, 0, F16_HALF);
    for j in 0..16usize {
        block[2 + j] = (j as u8 & 0x0F) | (((15 - j) as u8) << 4);
    }
    let mut expected = Vec::with_capacity(32);
    for j in 0..16usize {
        expected.push(0.5 * (j as i32 - 8) as f32);
    }
    for j in 0..16usize {
        expected.push(0.5 * ((15 - j) as i32 - 8) as f32);
    }

    let (_dir, reader) = open_single("blk.0.attn_q.weight", &[32, 1], GGML_TYPE_Q4_0, &block);
    let hf_name = "model.layers.0.self_attn.q_proj.weight";
    assert!(reader.has_tensor(hf_name));
    assert!(reader.has_tensor("blk.0.attn_q.weight"));
    assert_eq!(
        reader.tensor_info(hf_name),
        Some(&TensorInfo {
            dtype: KESTREL_DTYPE_F32,
            shape: vec![1, 32],
            data_len: 128,
        })
    );
    assert_eq!(reader.dtype(hf_name).expect("dtype"), KESTREL_DTYPE_F32);
    assert_eq!(reader.shape(hf_name).expect("shape"), &[1, 32]);
    assert_eq!(reader.total_bytes(), 128);
    assert_eq!(
        reader.read_raw(hf_name).expect("raw"),
        expected_le(&expected)
    );
    assert_eq!(reader.read_f32(hf_name).expect("f32"), expected);
    assert_eq!(
        reader
            .read_converted(hf_name, KESTREL_DTYPE_F32)
            .expect("converted f32"),
        expected_le(&expected)
    );
    assert_eq!(
        reader
            .read_converted(hf_name, KESTREL_DTYPE_F16)
            .expect("converted f16"),
        encode(&expected, KESTREL_DTYPE_F16)
    );
}

#[test]
fn q4_1_q5_0_q5_1_q8_0_q8_1_dequantize_exact_values() {
    let d = 0.25f32;
    let m = -1.5f32;
    let mut q4_1 = vec![0u8; 20];
    write_f16(&mut q4_1, 0, F16_QUARTER);
    write_f16(&mut q4_1, 2, F16_NEG_THREE_HALVES);
    let mut q4_1_expected = Vec::with_capacity(32);
    for j in 0..16usize {
        let low = ((2 * j) % 16) as u8;
        let high = ((j + 5) % 16) as u8;
        q4_1[4 + j] = low | (high << 4);
    }
    for j in 0..16usize {
        let low = ((2 * j) % 16) as f32;
        q4_1_expected.push(d * low + m);
    }
    for j in 0..16usize {
        let high = ((j + 5) % 16) as f32;
        q4_1_expected.push(d * high + m);
    }
    assert_eq!(dequant_single(GGML_TYPE_Q4_1, &[32], &q4_1), q4_1_expected);

    let qh: u32 = 0xA5C3_5A96;
    let quants: Vec<u8> = (0..16u8).map(|j| j | (((j * 3) % 16) << 4)).collect();

    let mut q5_0 = vec![0u8; 22];
    write_f16(&mut q5_0, 0, F16_HALF);
    q5_0[2..6].copy_from_slice(&qh.to_le_bytes());
    q5_0[6..22].copy_from_slice(&quants);
    let mut q5_0_expected = Vec::with_capacity(32);
    for (j, &byte) in quants.iter().enumerate() {
        let high_bit = (((qh >> j) & 1) as u8) << 4;
        let value = i32::from((byte & 0x0F) | high_bit) - 16;
        q5_0_expected.push(0.5 * value as f32);
    }
    for (j, &byte) in quants.iter().enumerate() {
        let high_bit = (((qh >> (j + 16)) & 1) as u8) << 4;
        let value = i32::from((byte >> 4) | high_bit) - 16;
        q5_0_expected.push(0.5 * value as f32);
    }
    assert_eq!(dequant_single(GGML_TYPE_Q5_0, &[32], &q5_0), q5_0_expected);

    let mut q5_1 = vec![0u8; 24];
    write_f16(&mut q5_1, 0, F16_QUARTER);
    write_f16(&mut q5_1, 2, F16_THREE_HALVES);
    q5_1[4..8].copy_from_slice(&qh.to_le_bytes());
    q5_1[8..24].copy_from_slice(&quants);
    let mut q5_1_expected = Vec::with_capacity(32);
    for (j, &byte) in quants.iter().enumerate() {
        let high_bit = (((qh >> j) & 1) as u8) << 4;
        let value = f32::from((byte & 0x0F) | high_bit);
        q5_1_expected.push(d * value + 1.5);
    }
    for (j, &byte) in quants.iter().enumerate() {
        let high_bit = (((qh >> (j + 16)) & 1) as u8) << 4;
        let value = f32::from((byte >> 4) | high_bit);
        q5_1_expected.push(d * value + 1.5);
    }
    assert_eq!(dequant_single(GGML_TYPE_Q5_1, &[32], &q5_1), q5_1_expected);

    let mut q8_0 = vec![0u8; 34];
    write_f16(&mut q8_0, 0, F16_HALF);
    for j in 0..32usize {
        q8_0[2 + j] = (j as i32 - 16) as i8 as u8;
    }
    let q8_0_expected: Vec<f32> = (0..32).map(|j| 0.5 * (j - 16) as f32).collect();
    assert_eq!(dequant_single(GGML_TYPE_Q8_0, &[32], &q8_0), q8_0_expected);

    let mut q8_1 = vec![0u8; 36];
    write_f16(&mut q8_1, 0, F16_QUARTER);
    write_f16(&mut q8_1, 2, F16_ONE);
    for j in 0..32usize {
        q8_1[4 + j] = (15 - j as i32) as i8 as u8;
    }
    let q8_1_expected: Vec<f32> = (0..32).map(|j| 0.25 * (15 - j) as f32).collect();
    assert_eq!(dequant_single(GGML_TYPE_Q8_1, &[32], &q8_1), q8_1_expected);
}

#[test]
fn q2_k_dequantizes_exact_pattern() {
    let mut block = vec![0u8; 84];
    block[0..16].fill((1 << 4) | 2);
    block[16..80].fill(0xE4);
    write_f16(&mut block, 80, F16_HALF);
    write_f16(&mut block, 82, F16_QUARTER);
    let mut expected = Vec::with_capacity(256);
    for _ in 0..2 {
        for value in [-0.25f32, 0.75, 1.75, 2.75] {
            for _ in 0..32 {
                expected.push(value);
            }
        }
    }
    assert_eq!(dequant_single(GGML_TYPE_Q2_K, &[256], &block), expected);
}

#[test]
fn q3_k_dequantizes_exact_pattern_and_hmask() {
    let mut block = vec![0u8; 110];
    block[0..32].fill(0xFF);
    block[32..96].fill(0xE4);
    block[96..104].fill(0x11);
    block[104..108].fill(0xAA);
    write_f16(&mut block, 108, F16_HALF);
    let mut expected = Vec::with_capacity(256);
    for _ in 0..2 {
        for value in [0.0f32, 0.5, 1.0, 1.5] {
            for _ in 0..32 {
                expected.push(value);
            }
        }
    }
    assert_eq!(dequant_single(GGML_TYPE_Q3_K, &[256], &block), expected);

    block[0..32].fill(0x00);
    let mut hmask_zero_expected = Vec::with_capacity(256);
    for _ in 0..2 {
        for value in [-2.0f32, -1.5, -1.0, -0.5] {
            for _ in 0..32 {
                hmask_zero_expected.push(value);
            }
        }
    }
    assert_eq!(
        dequant_single(GGML_TYPE_Q3_K, &[256], &block),
        hmask_zero_expected
    );
}

const K4_SCALE_BYTES: [u8; 12] = [
    0x81, 0x82, 0xC3, 0x04, 0x85, 0x86, 0x47, 0x08, 0x19, 0x2A, 0x3B, 0x4C,
];
const K4_SCALE_MIN: [(u8, u8); 8] = [
    (1, 5),
    (2, 6),
    (3, 7),
    (4, 8),
    (41, 33),
    (42, 34),
    (59, 19),
    (12, 4),
];

#[test]
fn q4_k_dequantizes_exact_values() {
    let d = 0.5f32;
    let dmin = 0.25f32;
    let mut block = vec![0u8; 144];
    write_f16(&mut block, 0, F16_HALF);
    write_f16(&mut block, 2, F16_QUARTER);
    block[4..16].copy_from_slice(&K4_SCALE_BYTES);
    let qs: Vec<u8> = (0..128)
        .map(|i| {
            let low = (i % 16) as u8;
            low | ((15 - low) << 4)
        })
        .collect();
    block[16..144].copy_from_slice(&qs);
    let mut expected = Vec::with_capacity(256);
    for group in 0..4usize {
        let (sc1, mn1) = K4_SCALE_MIN[group * 2];
        let (sc2, mn2) = K4_SCALE_MIN[group * 2 + 1];
        let d1 = d * f32::from(sc1);
        let m1 = dmin * f32::from(mn1);
        let d2 = d * f32::from(sc2);
        let m2 = dmin * f32::from(mn2);
        let q = &qs[group * 32..group * 32 + 32];
        for &byte in q {
            expected.push(d1 * f32::from(byte & 0x0F) - m1);
        }
        for &byte in q {
            expected.push(d2 * f32::from(byte >> 4) - m2);
        }
    }
    assert_eq!(dequant_single(GGML_TYPE_Q4_K, &[256], &block), expected);
}

#[test]
fn q5_k_dequantizes_exact_values() {
    let d = 0.5f32;
    let dmin = 0.25f32;
    let mut block = vec![0u8; 176];
    write_f16(&mut block, 0, F16_HALF);
    write_f16(&mut block, 2, F16_QUARTER);
    block[4..16].copy_from_slice(&K4_SCALE_BYTES);
    let qh: Vec<u8> = (0..32)
        .map(|i| ((i as u8).wrapping_mul(13)) ^ 0xA5)
        .collect();
    let qs: Vec<u8> = (0..128)
        .map(|i| {
            let low = (i % 16) as u8;
            let high = ((i / 16) % 16) as u8;
            low | (high << 4)
        })
        .collect();
    block[16..48].copy_from_slice(&qh);
    block[48..176].copy_from_slice(&qs);
    let mut expected = Vec::with_capacity(256);
    for group in 0..4usize {
        let (sc1, mn1) = K4_SCALE_MIN[group * 2];
        let (sc2, mn2) = K4_SCALE_MIN[group * 2 + 1];
        let d1 = d * f32::from(sc1);
        let m1 = dmin * f32::from(mn1);
        let d2 = d * f32::from(sc2);
        let m2 = dmin * f32::from(mn2);
        let high1 = 1u8 << (2 * group);
        let high2 = 1u8 << (2 * group + 1);
        let q = &qs[group * 32..group * 32 + 32];
        for (l, &byte) in q.iter().enumerate() {
            let extra = if (qh[l] & high1) != 0 { 16 } else { 0 };
            expected.push(d1 * f32::from((byte & 0x0F) + extra) - m1);
        }
        for (l, &byte) in q.iter().enumerate() {
            let extra = if (qh[l] & high2) != 0 { 16 } else { 0 };
            expected.push(d2 * f32::from((byte >> 4) + extra) - m2);
        }
    }
    assert_eq!(dequant_single(GGML_TYPE_Q5_K, &[256], &block), expected);
}

#[test]
fn q6_k_dequantizes_exact_values() {
    let mut block = vec![0u8; 210];
    for (i, slot) in block.iter_mut().enumerate().take(128) {
        *slot = (i as u8).wrapping_mul(29).wrapping_add(7);
    }
    for (i, slot) in block[128..192].iter_mut().enumerate() {
        *slot = ((i as u8).wrapping_mul(41).wrapping_add(13)) ^ 0x5A;
    }
    let scales: [i8; 16] = [-8, -4, -2, -1, 1, 2, 3, 4, 5, -5, 6, -6, 7, -7, 8, 0];
    for (i, &scale) in scales.iter().enumerate() {
        block[192 + i] = scale as u8;
    }
    write_f16(&mut block, 208, F16_HALF);
    let ql = &block[0..128];
    let qh = &block[128..192];
    let mut expected = Vec::with_capacity(256);
    for half in 0..2usize {
        let ql_base = 64 * half;
        let qh_base = 32 * half;
        let scale_base = 8 * half;
        for quarter in 0..4usize {
            for l in 0..32usize {
                let qh_byte = qh[qh_base + l];
                let ql_byte = ql[ql_base + l + (quarter & 1) * 32];
                let nibble = if quarter < 2 {
                    ql_byte & 0x0F
                } else {
                    ql_byte >> 4
                };
                let high_bits = (qh_byte >> (2 * quarter)) & 0x03;
                let quant = i32::from(nibble | (high_bits << 4)) - 32;
                let scale = scales[scale_base + l / 16 + 2 * quarter];
                expected.push(0.5 * f32::from(scale) * quant as f32);
            }
        }
    }
    assert_eq!(dequant_single(GGML_TYPE_Q6_K, &[256], &block), expected);
}

#[test]
fn q8_k_dequantizes_exact_values() {
    let mut block = vec![0u8; 292];
    block[0..4].copy_from_slice(&0.5f32.to_le_bytes());
    for i in 0..256usize {
        let quant = i as i32 - 128;
        block[4 + i] = (quant as i8) as u8;
    }
    block[260..292].fill(0x7F);
    let expected: Vec<f32> = (0..256).map(|i| 0.5 * (i - 128) as f32).collect();
    assert_eq!(dequant_single(GGML_TYPE_Q8_K, &[256], &block), expected);
}

#[test]
fn multi_block_q8_0_preserves_row_order() {
    let mut embed_raw = vec![0u8; 34];
    let d0 = 0.5f32;
    let d1 = 0.25f32;
    write_f16(&mut embed_raw, 0, F16_HALF);
    for j in 0..32usize {
        embed_raw[2 + j] = (j as i32 - 16) as i8 as u8;
    }
    let mut block1 = vec![0u8; 34];
    write_f16(&mut block1, 0, F16_QUARTER);
    for j in 0..32usize {
        block1[2 + j] = (15 - j as i32) as i8 as u8;
    }
    embed_raw.extend_from_slice(&block1);
    let mut embed_expected = Vec::with_capacity(64);
    for j in 0..32usize {
        embed_expected.push(d0 * (j as i32 - 16) as f32);
    }
    for j in 0..32usize {
        embed_expected.push(d1 * (15 - j as i32) as f32);
    }
    let (_dir, reader) = open_single("token_embd.weight", &[32, 2], GGML_TYPE_Q8_0, &embed_raw);
    let hf_name = "model.embed_tokens.weight";
    assert_eq!(reader.shape(hf_name).expect("shape"), &[2, 32]);
    assert_eq!(
        reader.tensor_info(hf_name),
        Some(&TensorInfo {
            dtype: KESTREL_DTYPE_F32,
            shape: vec![2, 32],
            data_len: 256,
        })
    );
    assert_eq!(reader.read_f32(hf_name).expect("f32"), embed_expected);
    assert_eq!(
        reader.read_raw(hf_name).expect("raw"),
        expected_le(&embed_expected)
    );
}

#[test]
fn gguf_quantized_mapping_and_concat_rows() {
    let mut embed_raw = vec![0u8; 34];
    write_f16(&mut embed_raw, 0, F16_HALF);
    for j in 0..32usize {
        embed_raw[2 + j] = (j as i32 - 16) as i8 as u8;
    }
    let mut embed_block1 = vec![0u8; 34];
    write_f16(&mut embed_block1, 0, F16_QUARTER);
    for j in 0..32usize {
        embed_block1[2 + j] = (15 - j as i32) as i8 as u8;
    }
    embed_raw.extend_from_slice(&embed_block1);

    let mut gate_raw = vec![0u8; 18];
    write_f16(&mut gate_raw, 0, F16_HALF);
    for j in 0..16usize {
        gate_raw[2 + j] = (j as u8 & 0x0F) | (((15 - j) as u8) << 4);
    }
    let mut up_raw = vec![0u8; 18];
    write_f16(&mut up_raw, 0, F16_QUARTER);
    for j in 0..16usize {
        up_raw[2 + j] = (((j + 1) % 16) as u8) | ((j % 16) as u8) << 4;
    }

    let bytes = build_gguf(
        3,
        ALIGNMENT,
        true,
        &[],
        0,
        &[
            GgufTensor {
                name: "token_embd.weight",
                dims: &[32, 2],
                ggml_type: GGML_TYPE_Q8_0,
                data: &embed_raw,
            },
            GgufTensor {
                name: "blk.0.ffn_gate.weight",
                dims: &[32, 1],
                ggml_type: GGML_TYPE_Q4_0,
                data: &gate_raw,
            },
            GgufTensor {
                name: "blk.0.ffn_up.weight",
                dims: &[32, 1],
                ggml_type: GGML_TYPE_Q4_0,
                data: &up_raw,
            },
        ],
    );
    let dir = TempDir::new("gguf-quant-mapping");
    let path = dir.write("model.gguf", &bytes);
    let reader = WeightReader::open(&path).expect("open mapped quantized GGUF");

    let mut embed_expected = Vec::with_capacity(64);
    for j in 0..32usize {
        embed_expected.push(0.5 * (j as i32 - 16) as f32);
    }
    for j in 0..32usize {
        embed_expected.push(0.25 * (15 - j as i32) as f32);
    }
    assert_eq!(
        reader.read_f32("model.embed_tokens.weight").expect("embed"),
        embed_expected
    );
    assert_eq!(
        reader
            .read_raw("token_embd.weight")
            .expect("embed raw literal"),
        expected_le(&embed_expected)
    );

    let mut gate_expected = Vec::with_capacity(32);
    for j in 0..16usize {
        gate_expected.push(0.5 * (j as i32 - 8) as f32);
    }
    for j in 0..16usize {
        gate_expected.push(0.5 * ((15 - j) as i32 - 8) as f32);
    }
    let mut up_expected = Vec::with_capacity(32);
    for j in 0..16usize {
        up_expected.push(0.25 * (((j + 1) % 16) as i32 - 8) as f32);
    }
    for j in 0..16usize {
        up_expected.push(0.25 * ((j % 16) as i32 - 8) as f32);
    }

    let mut concat_expected = gate_expected.clone();
    concat_expected.extend_from_slice(&up_expected);
    let (bytes, shape) = reader
        .concat_rows_converted(
            &[
                "model.layers.0.mlp.gate_proj.weight",
                "model.layers.0.mlp.up_proj.weight",
            ],
            KESTREL_DTYPE_F32,
        )
        .expect("concat f32");
    assert_eq!(shape, vec![2, 32]);
    assert_eq!(bytes, expected_le(&concat_expected));

    let (bytes, shape) = reader
        .concat_rows_converted(
            &["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            KESTREL_DTYPE_F16,
        )
        .expect("concat f16");
    assert_eq!(shape, vec![2, 32]);
    assert_eq!(bytes, encode(&concat_expected, KESTREL_DTYPE_F16));
}

#[test]
fn gguf_quantized_rejects_malformed_geometry_and_truncation() {
    let dir = TempDir::new("gguf-quant-malformed");
    let raw_q4_0 = vec![0u8; 18];

    let bytes = build_gguf(
        3,
        ALIGNMENT,
        true,
        &[],
        0,
        &[GgufTensor {
            name: "q",
            dims: &[16],
            ggml_type: GGML_TYPE_Q4_0,
            data: &raw_q4_0,
        }],
    );
    let path = dir.write("bad-divisible.gguf", &bytes);
    assert!(matches!(
        WeightReader::open(&path).expect_err("ne0 not divisible"),
        WeightError::InvalidFormat { .. }
    ));

    let bytes = build_gguf(
        3,
        ALIGNMENT,
        true,
        &[],
        0,
        &[GgufTensor {
            name: "q",
            dims: &[48, 2],
            ggml_type: GGML_TYPE_Q4_0,
            data: &raw_q4_0,
        }],
    );
    let path = dir.write("bad-2d-divisible.gguf", &bytes);
    assert!(matches!(
        WeightReader::open(&path).expect_err("2D ne0 not divisible"),
        WeightError::InvalidFormat { .. }
    ));

    let bytes = build_gguf(
        3,
        ALIGNMENT,
        true,
        &[],
        0,
        &[GgufTensor {
            name: "q",
            dims: &[32],
            ggml_type: GGML_TYPE_Q4_0,
            data: &raw_q4_0,
        }],
    );
    let mut truncated = bytes.clone();
    truncated.pop();
    let path = dir.write("truncated.gguf", &truncated);
    assert!(matches!(
        WeightReader::open(&path).expect_err("truncated quant data"),
        WeightError::InvalidFormat { .. }
    ));

    let mut writer = header_writer(3, 1, 0);
    write_tensor_info(&mut writer, "q", &[32], GGML_TYPE_Q4_0, 1);
    writer.bytes.resize(writer.bytes.len() + 64, 0);
    let path = dir.write("misaligned.gguf", &writer.bytes);
    assert!(matches!(
        WeightReader::open(&path).expect_err("misaligned quant offset"),
        WeightError::InvalidFormat { .. }
    ));

    let bytes = build_gguf(
        3,
        ALIGNMENT,
        true,
        &[],
        0,
        &[GgufTensor {
            name: "q",
            dims: &[32],
            ggml_type: GGML_TYPE_I8,
            data: &[0u8; 66],
        }],
    );
    let path = dir.write("unsupported-iq.gguf", &bytes);
    match WeightReader::open(&path) {
        Err(WeightError::UnsupportedDtype { dtype, context }) => {
            assert_eq!(dtype, GGML_TYPE_I8);
            assert!(context.contains('q'));
        }
        other => panic!("expected UnsupportedDtype, got {other:?}"),
    }
}

#[test]
fn iq4_nl_dequantizes_through_reader() {
    let mut block = vec![0u8; 18];
    write_f16(&mut block, 0, F16_HALF);
    block[2 + 3] = 0x8f;
    block[2 + 15] = 0x70;
    let (_dir, reader) = open_single("iq4nl", &[32], GGML_TYPE_IQ4_NL, &block);
    let values = reader.read_f32("iq4nl").expect("iq4nl values");
    assert_eq!(values.len(), 32);
    assert_eq!(values[0], 0.5 * -127.0);
    assert_eq!(values[3], 0.5 * 113.0);
    assert_eq!(values[15], 0.5 * -127.0);
    assert_eq!(values[19], 0.5 * 1.0);
    assert_eq!(values[31], 0.5 * -10.0);
    let info = reader.storage_info("iq4nl").expect("storage info");
    assert_eq!(info.stored_len, 18);
    assert_eq!(info.ggml_quant_type, Some(GGML_TYPE_IQ4_NL));
    assert_eq!(reader.read_stored("iq4nl").expect("stored"), block);
}

#[test]
fn iq4_xs_dequantizes_through_reader() {
    let mut block = vec![0u8; 136];
    write_f16(&mut block, 0, F16_HALF);
    block[4] = 0x43; // ib0 ls=3, ib1 ls=4
    block[8] = 0x0f; // ib0 first byte: low 15 (113), high 0 (-127)
    let (_dir, reader) = open_single("iq4xs", &[256], GGML_TYPE_IQ4_XS, &block);
    let values = reader.read_f32("iq4xs").expect("iq4xs values");
    assert_eq!(values.len(), 256);
    let d0 = 0.5 * (3.0 - 32.0);
    let d1 = 0.5 * (4.0 - 32.0);
    assert_eq!(values[0], d0 * 113.0);
    assert_eq!(values[16], d0 * -127.0);
    assert_eq!(values[32], d1 * -127.0);
    assert_eq!(values[255], 0.5 * (0.0 - 32.0) * -127.0);
    let info = reader.storage_info("iq4xs").expect("storage info");
    assert_eq!(info.stored_len, 136);
    assert_eq!(info.ggml_quant_type, Some(GGML_TYPE_IQ4_XS));
}

#[test]
fn iq_grid_types_dequantize_through_reader() {
    let cases: [(u32, usize, f32, bool); 7] = [
        (GGML_TYPE_IQ2_XXS, 66, 0.5, true),
        (GGML_TYPE_IQ2_XS, 74, 0.5, true),
        (GGML_TYPE_IQ2_S, 82, 0.5, true),
        (GGML_TYPE_IQ3_XXS, 98, 0.5, true),
        (GGML_TYPE_IQ3_S, 110, 0.5, true),
        (GGML_TYPE_IQ1_S, 66, -0.4375, true),
        (GGML_TYPE_IQ1_M, 56, -0.4375, false),
    ];
    for (ggml_type, block_bytes, expected, has_f16_scale) in cases {
        let mut block = vec![0u8; block_bytes];
        if has_f16_scale {
            write_f16(&mut block, 0, F16_HALF);
        }
        if ggml_type == GGML_TYPE_IQ1_M {
            // Assemble binary16 scale 0.5 from high nibbles of scales[5]/[7].
            block[53] = 0x80;
            block[55] = 0x30;
        }
        let raw = [&block[..], &block[..]].concat();
        let (_dir, reader) = open_single("iq", &[256, 2], ggml_type, &raw);
        assert_eq!(reader.read_stored("iq").expect("stored"), raw);
        let info = reader.storage_info("iq").expect("storage info");
        assert_eq!(info.stored_len, (2 * block_bytes) as u64);
        assert_eq!(info.ggml_quant_type, Some(ggml_type));
        let values = reader.read_f32("iq").expect("iq values");
        assert_eq!(values.len(), 512);
        for (index, value) in values.iter().enumerate() {
            assert_eq!(
                *value, expected,
                "ggml type {ggml_type} element {index}: got {value}, expected {expected}"
            );
        }
    }
}
