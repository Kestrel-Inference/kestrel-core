// SPDX-License-Identifier: Apache-2.0
#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

use kestrel_quant::{NativeQuantFormat, NativeQuantMatrixRef, silu_f32};
use kestrel_weights::{GgufQuantType, MX_BLOCK_ELEMENTS, MxFormat, dequantize_gguf_quant_f32};

const F16_QUARTER: u16 = 0x3400;
const F16_HALF: u16 = 0x3800;
const F16_ONE: u16 = 0x3C00;
const F16_NEG_ONE_AND_HALF: u16 = 0xBE00;
const Q2_K_SCALE_OFFSET: usize = 80;
const Q2_K_DMIN_OFFSET: usize = 82;
const Q3_K_SCALE_OFFSET: usize = 108;
const Q4_K_SCALE_OFFSET: usize = 0;
const Q4_K_DMIN_OFFSET: usize = 2;
const Q6_K_SCALE_OFFSET: usize = 208;
const Q8_K_SCALE_OFFSET: usize = 0;

pub const ALL_GGUF: [GgufQuantType; 21] = [
    GgufQuantType::Q4_0,
    GgufQuantType::Q4_1,
    GgufQuantType::Q5_0,
    GgufQuantType::Q5_1,
    GgufQuantType::Q8_0,
    GgufQuantType::Q8_1,
    GgufQuantType::Q2_K,
    GgufQuantType::Q3_K,
    GgufQuantType::Q4_K,
    GgufQuantType::Q5_K,
    GgufQuantType::Q6_K,
    GgufQuantType::Q8_K,
    GgufQuantType::IQ4_NL,
    GgufQuantType::IQ4_XS,
    GgufQuantType::IQ3_XXS,
    GgufQuantType::IQ3_S,
    GgufQuantType::IQ2_XXS,
    GgufQuantType::IQ2_XS,
    GgufQuantType::IQ2_S,
    GgufQuantType::IQ1_S,
    GgufQuantType::IQ1_M,
];

pub const ALL_MX: [MxFormat; 3] = [
    MxFormat::MxFp4E2M1,
    MxFormat::MxFp8E4M3,
    MxFormat::MxFp8E5M2,
];

fn set_f16(bytes: &mut [u8], offset: usize, bits: u16) {
    bytes[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
}

fn set_f32(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn deterministic_gguf_block(quant: GgufQuantType, seed: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..quant.block_bytes())
        .map(|index| ((index * 29 + seed * 47 + 7) % 251) as u8)
        .collect();
    match quant {
        GgufQuantType::Q4_0 => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::Q4_1 => {
            set_f16(&mut bytes, 0, F16_QUARTER);
            set_f16(&mut bytes, 2, F16_NEG_ONE_AND_HALF);
        }
        GgufQuantType::Q5_0 => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::Q5_1 => {
            set_f16(&mut bytes, 0, F16_QUARTER);
            set_f16(&mut bytes, 2, F16_ONE);
        }
        GgufQuantType::Q8_0 => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::Q8_1 => {
            set_f16(&mut bytes, 0, F16_QUARTER);
            set_f16(&mut bytes, 2, F16_ONE);
        }
        GgufQuantType::Q2_K => {
            set_f16(&mut bytes, Q2_K_SCALE_OFFSET, F16_HALF);
            set_f16(&mut bytes, Q2_K_DMIN_OFFSET, F16_QUARTER);
        }
        GgufQuantType::Q3_K => set_f16(&mut bytes, Q3_K_SCALE_OFFSET, F16_HALF),
        GgufQuantType::Q4_K => {
            set_f16(&mut bytes, Q4_K_SCALE_OFFSET, F16_HALF);
            set_f16(&mut bytes, Q4_K_DMIN_OFFSET, F16_QUARTER);
        }
        GgufQuantType::Q5_K => {
            set_f16(&mut bytes, Q4_K_SCALE_OFFSET, F16_HALF);
            set_f16(&mut bytes, Q4_K_DMIN_OFFSET, F16_QUARTER);
        }
        GgufQuantType::Q6_K => set_f16(&mut bytes, Q6_K_SCALE_OFFSET, F16_HALF),
        GgufQuantType::Q8_K => set_f32(&mut bytes, Q8_K_SCALE_OFFSET, 0.125),
        GgufQuantType::IQ4_NL => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ4_XS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ3_XXS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ3_S => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ2_XXS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ2_XS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ2_S => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ1_S => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ1_M => {
            bytes[53] = (bytes[53] & 0x0F) | 0x80;
            bytes[55] = (bytes[55] & 0x0F) | 0x30;
        }
    }
    bytes
}

fn dequantized_gguf_values(quant: GgufQuantType, raw: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let numel = rows * cols;
    let bytes =
        dequantize_gguf_quant_f32(quant.ggml_type(), raw, numel as u64, "native-quant-test")
            .expect("dequantize native gguf fixture");
    let (chunks, _) = bytes.as_chunks::<4>();
    let values: Vec<f32> = chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(values.len(), numel);
    values
}

pub struct GgufFixture {
    pub quant: GgufQuantType,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
    pub values: Vec<f32>,
}

impl GgufFixture {
    pub fn new(quant: GgufQuantType, rows: usize, cols: usize, seed: usize) -> Self {
        let block_elements = quant.block_elements();
        assert!(rows > 0 && cols > 0 && cols.is_multiple_of(block_elements));
        let blocks_per_row = cols / block_elements;
        let block_bytes = quant.block_bytes();
        let mut data = Vec::with_capacity(rows * blocks_per_row * block_bytes);
        for row in 0..rows {
            for block in 0..blocks_per_row {
                data.extend_from_slice(&deterministic_gguf_block(
                    quant,
                    seed + row * blocks_per_row + block,
                ));
            }
        }
        let values = dequantized_gguf_values(quant, &data, rows, cols);
        Self {
            quant,
            rows,
            cols,
            data,
            values,
        }
    }

    pub fn view(&self) -> NativeQuantMatrixRef<'_> {
        NativeQuantMatrixRef {
            format: NativeQuantFormat::Gguf(self.quant),
            rows: self.rows,
            cols: self.cols,
            data: &self.data,
        }
    }
}

pub struct MxFixture {
    pub format: MxFormat,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
    pub values: Vec<f32>,
}

impl MxFixture {
    pub fn new(format: MxFormat, rows: usize, cols: usize, seed: usize) -> Self {
        assert!(rows > 0 && cols > 0 && cols.is_multiple_of(MX_BLOCK_ELEMENTS));
        let values = sample_matrix_values(rows, cols, seed);
        let data = format.encode(&values).expect("encode MX fixture");
        let decoded = format.decode(&data).expect("decode MX fixture");
        Self {
            format,
            rows,
            cols,
            data,
            values: decoded,
        }
    }

    pub fn view(&self) -> NativeQuantMatrixRef<'_> {
        NativeQuantMatrixRef {
            format: NativeQuantFormat::Mx(self.format),
            rows: self.rows,
            cols: self.cols,
            data: &self.data,
        }
    }
}

pub fn sample_x(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let value = (index + seed * 3) as f32;
            value.sin() * 1.25 + (value * 0.37).cos() * 0.5 - 0.125
        })
        .collect()
}

pub fn sample_matrix_values(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        let factor = match row % 3 {
            0 => 1.0f32,
            1 => 100.0f32,
            _ => 0.01f32,
        };
        for col in 0..cols {
            let index = row * cols + col;
            let angle = (index + seed * 7) as f32 * 0.21;
            let base = angle.sin() * 3.25 + (angle * 1.7).cos() * 0.75;
            values.push(if col % 9 == 0 { 0.0 } else { base * factor });
        }
    }
    values
}

pub fn initial_out(len: usize) -> Vec<f32> {
    (0..len).map(|index| (index as f32 - 1.5) * 0.125).collect()
}

pub fn row_dot_reference(values: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&value, &x_value) in values.iter().zip(x) {
        acc += value * x_value;
    }
    acc
}

pub fn naive_expert_forward(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up_values: &[f32],
    down_values: &[f32],
    intermediate: usize,
) {
    let hidden = x.len();
    assert_eq!(gate_up_values.len(), 2 * intermediate * hidden);
    assert_eq!(down_values.len(), hidden * intermediate);
    let mut mid = vec![0.0f32; intermediate];
    for d in 0..intermediate {
        let mut gate = 0.0f32;
        let mut up = 0.0f32;
        for h in 0..hidden {
            gate += gate_up_values[d * hidden + h] * x[h];
            up += gate_up_values[(intermediate + d) * hidden + h] * x[h];
        }
        mid[d] = silu_f32(gate) * up;
    }
    for h in 0..hidden {
        let mut acc = 0.0f32;
        for d in 0..intermediate {
            acc += down_values[h * intermediate + d] * mid[d];
        }
        out[h] += prob * acc;
    }
}

pub fn assert_close(actual: f32, expected: f32, context: &str) {
    let tolerance = 1e-4 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance,
        "{context}: actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

pub fn assert_bits_equal(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: output length mismatch"
    );
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{context}: index {index} differs: actual={actual} expected={expected}"
        );
    }
}
