// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_weights::{
    GgufQuantError, GgufQuantType, decode_to_f32, dequantize_gguf_quant_f32, gguf_quant_block_info,
};

const GGML_Q4_0: u32 = 2;
const GGML_Q4_1: u32 = 3;
const GGML_Q5_0: u32 = 6;
const GGML_Q5_1: u32 = 7;
const GGML_Q8_0: u32 = 8;
const GGML_Q8_1: u32 = 9;
const GGML_Q2_K: u32 = 10;
const GGML_Q3_K: u32 = 11;
const GGML_Q4_K: u32 = 12;
const GGML_Q5_K: u32 = 13;
const GGML_Q6_K: u32 = 14;
const GGML_Q8_K: u32 = 15;
const GGML_IQ2_XXS: u32 = 16;
const GGML_IQ2_XS: u32 = 17;
const GGML_IQ3_XXS: u32 = 18;
const GGML_IQ1_S: u32 = 19;
const GGML_IQ4_NL: u32 = 20;
const GGML_IQ3_S: u32 = 21;
const GGML_IQ2_S: u32 = 22;
const GGML_IQ4_XS: u32 = 23;
const GGML_IQ1_M: u32 = 29;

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

const ALL_TYPES: [(u32, GgufQuantType, usize, usize); 21] = [
    (GGML_Q4_0, GgufQuantType::Q4_0, 32, 18),
    (GGML_Q4_1, GgufQuantType::Q4_1, 32, 20),
    (GGML_Q5_0, GgufQuantType::Q5_0, 32, 22),
    (GGML_Q5_1, GgufQuantType::Q5_1, 32, 24),
    (GGML_Q8_0, GgufQuantType::Q8_0, 32, 34),
    (GGML_Q8_1, GgufQuantType::Q8_1, 32, 36),
    (GGML_Q2_K, GgufQuantType::Q2_K, 256, 84),
    (GGML_Q3_K, GgufQuantType::Q3_K, 256, 110),
    (GGML_Q4_K, GgufQuantType::Q4_K, 256, 144),
    (GGML_Q5_K, GgufQuantType::Q5_K, 256, 176),
    (GGML_Q6_K, GgufQuantType::Q6_K, 256, 210),
    (GGML_Q8_K, GgufQuantType::Q8_K, 256, 292),
    (GGML_IQ2_XXS, GgufQuantType::IQ2_XXS, 256, 66),
    (GGML_IQ2_XS, GgufQuantType::IQ2_XS, 256, 74),
    (GGML_IQ3_XXS, GgufQuantType::IQ3_XXS, 256, 98),
    (GGML_IQ1_S, GgufQuantType::IQ1_S, 256, 66),
    (GGML_IQ4_NL, GgufQuantType::IQ4_NL, 32, 18),
    (GGML_IQ3_S, GgufQuantType::IQ3_S, 256, 110),
    (GGML_IQ2_S, GgufQuantType::IQ2_S, 256, 82),
    (GGML_IQ4_XS, GgufQuantType::IQ4_XS, 256, 136),
    (GGML_IQ1_M, GgufQuantType::IQ1_M, 256, 56),
];

fn set_f16(bytes: &mut [u8], offset: usize, bits: u16) {
    bytes[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
}

fn set_f32(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn deterministic_block(quant: GgufQuantType, block_index: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..quant.block_bytes())
        .map(|index| ((index * 29 + block_index * 47 + 7) % 251) as u8)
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
        GgufQuantType::IQ1_S => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ1_M => {
            // Assemble binary16 scale 0.5 (0x3800) from the high nibbles of
            // scales[5] and scales[7]; low nibbles keep deterministic values.
            bytes[53] = (bytes[53] & 0x0F) | 0x80;
            bytes[55] = (bytes[55] & 0x0F) | 0x30;
        }
        GgufQuantType::IQ2_XXS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ2_XS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ2_S => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ3_XXS => set_f16(&mut bytes, 0, F16_HALF),
        GgufQuantType::IQ3_S => set_f16(&mut bytes, 0, F16_HALF),
    }
    bytes
}

fn native_matrix(quant: GgufQuantType, rows: usize, blocks_per_row: usize) -> Vec<u8> {
    let mut raw = Vec::new();
    for row in 0..rows {
        for block in 0..blocks_per_row {
            raw.extend_from_slice(&deterministic_block(quant, row * blocks_per_row + block));
        }
    }
    raw
}

fn dequantized_reference(quant: GgufQuantType, raw: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let numel = rows * cols;
    let bytes = dequantize_gguf_quant_f32(quant.ggml_type(), raw, numel as u64, "native-test")
        .expect("dequantize native blocks");
    let values = decode_to_f32(&bytes, KESTREL_DTYPE_F32).expect("decode f32 reference");
    assert_eq!(values.len(), numel);
    values
}

fn sample_x(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let value = (index + seed * 3) as f32;
            value.sin() * 1.25 + (value * 0.37).cos() * 0.5 - 0.125
        })
        .collect()
}

fn row_dot_reference(row_values: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&value, &x_value) in row_values.iter().zip(x) {
        acc += value * x_value;
    }
    acc
}

#[test]
fn descriptors_cover_all_supported_ggml_types() {
    assert_eq!(GgufQuantType::from_ggml_type(0), None);
    assert_eq!(GgufQuantType::from_ggml_type(1), None);
    assert_eq!(GgufQuantType::from_ggml_type(24), None);
    assert_eq!(GgufQuantType::from_ggml_type(30), None);
    assert_eq!(GgufQuantType::from_ggml_type(255), None);
    assert_eq!(gguf_quant_block_info(0), None);
    assert_eq!(gguf_quant_block_info(24), None);

    for (ggml_type, quant, block_elements, block_bytes) in ALL_TYPES {
        assert_eq!(GgufQuantType::from_ggml_type(ggml_type), Some(quant));
        assert_eq!(quant.ggml_type(), ggml_type);
        assert_eq!(quant.block_elements(), block_elements);
        assert_eq!(quant.block_bytes(), block_bytes);
        assert_eq!(
            gguf_quant_block_info(ggml_type),
            Some((block_elements as u64, block_bytes as u64))
        );
    }
}

#[test]
fn direct_dot_and_block_decode_match_dequantized_reference_bit_for_bit() {
    for (_, quant, block_elements, block_bytes) in ALL_TYPES {
        for blocks_per_row in [1usize, 3] {
            let rows = 3usize;
            let cols = blocks_per_row * block_elements;
            let raw = native_matrix(quant, rows, blocks_per_row);
            assert_eq!(raw.len(), rows * blocks_per_row * block_bytes);
            let reference = dequantized_reference(quant, &raw, rows, cols);
            let row_bytes = blocks_per_row * block_bytes;

            for row in 0..rows {
                let x = sample_x(cols, row + 1);
                let row_values = &reference[row * cols..(row + 1) * cols];
                let row_data = &raw[row * row_bytes..(row + 1) * row_bytes];

                let expected = row_dot_reference(row_values, &x);
                let actual = quant
                    .dot_row(row_data, &x)
                    .unwrap_or_else(|error| panic!("{quant:?} dot_row failed: {error}"));
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{quant:?} row {row} blocks {blocks_per_row} dot_row differs"
                );
                assert_eq!(
                    quant.dot_row(row_data, &x).expect("repeat dot_row"),
                    actual,
                    "{quant:?} dot_row must be repeatable"
                );

                let mut decoded = vec![0.0f32; block_elements];
                for block in 0..blocks_per_row {
                    let block_start = block * block_bytes;
                    let block_data = &row_data[block_start..block_start + block_bytes];
                    let block_x = &x[block * block_elements..(block + 1) * block_elements];
                    let block_values =
                        &row_values[block * block_elements..(block + 1) * block_elements];

                    let expected_block = row_dot_reference(block_values, block_x);
                    let actual_block = quant
                        .dot_block(block_data, block_x)
                        .unwrap_or_else(|error| panic!("{quant:?} dot_block failed: {error}"));
                    assert_eq!(
                        actual_block.to_bits(),
                        expected_block.to_bits(),
                        "{quant:?} row {row} block {block} dot_block differs"
                    );

                    quant
                        .decode_block(block_data, &mut decoded)
                        .unwrap_or_else(|error| panic!("{quant:?} decode_block failed: {error}"));
                    for (index, (decoded_value, &reference_value)) in
                        decoded.iter().zip(block_values).enumerate()
                    {
                        assert_eq!(
                            decoded_value.to_bits(),
                            reference_value.to_bits(),
                            "{quant:?} row {row} block {block} element {index} decode differs"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dot_and_decode_helpers_reject_unaligned_and_mismatched_lengths() {
    for (_, quant, block_elements, block_bytes) in ALL_TYPES {
        let raw = deterministic_block(quant, 0);
        let aligned_x = vec![0.5f32; block_elements];

        assert_eq!(
            quant.dot_row(&raw, &[]),
            Err(GgufQuantError::Unaligned {
                quant,
                what: "x",
                actual: 0,
                block_len: block_elements,
            })
        );
        assert_eq!(
            quant.dot_row(&raw, &vec![0.0f32; block_elements - 1]),
            Err(GgufQuantError::Unaligned {
                quant,
                what: "x",
                actual: block_elements - 1,
                block_len: block_elements,
            })
        );
        assert_eq!(
            quant.dot_row(&raw, &vec![0.0f32; block_elements + 1]),
            Err(GgufQuantError::Unaligned {
                quant,
                what: "x",
                actual: block_elements + 1,
                block_len: block_elements,
            })
        );
        assert_eq!(
            quant.dot_row(&raw[..block_bytes - 1], &aligned_x),
            Err(GgufQuantError::Length {
                quant,
                what: "row bytes",
                actual: block_bytes - 1,
                expected: block_bytes,
            })
        );
        assert_eq!(
            quant.dot_row(&raw, &vec![0.0f32; 2 * block_elements]),
            Err(GgufQuantError::Length {
                quant,
                what: "row bytes",
                actual: block_bytes,
                expected: 2 * block_bytes,
            })
        );

        assert_eq!(
            quant.dot_block(&raw[..block_bytes - 1], &aligned_x),
            Err(GgufQuantError::BlockLength {
                quant,
                actual: block_bytes - 1,
                expected: block_bytes,
            })
        );
        assert_eq!(
            quant.dot_block(&raw, &aligned_x[..block_elements - 1]),
            Err(GgufQuantError::Length {
                quant,
                what: "x",
                actual: block_elements - 1,
                expected: block_elements,
            })
        );

        let mut decoded = vec![0.0f32; block_elements];
        assert_eq!(
            quant.decode_block(&raw[..block_bytes - 1], &mut decoded),
            Err(GgufQuantError::BlockLength {
                quant,
                actual: block_bytes - 1,
                expected: block_bytes,
            })
        );
        let mut short_decoded = vec![0.0f32; block_elements - 1];
        assert_eq!(
            quant.decode_block(&raw, &mut short_decoded),
            Err(GgufQuantError::Length {
                quant,
                what: "out",
                actual: block_elements - 1,
                expected: block_elements,
            })
        );
    }
}
