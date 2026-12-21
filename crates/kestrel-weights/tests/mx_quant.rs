// SPDX-License-Identifier: Apache-2.0

use kestrel_weights::{MX_BLOCK_ELEMENTS, MxError, MxFormat};

const MXFP4_BLOCK_BYTES: usize = 17;
const MXFP8_BLOCK_BYTES: usize = 33;
const E8M0_ONE_CODE: u8 = 127;
const MX_FORMATS: [MxFormat; 3] = [
    MxFormat::MxFp4E2M1,
    MxFormat::MxFp8E4M3,
    MxFormat::MxFp8E5M2,
];
const F32_NEG_ZERO_BITS: u32 = 0x8000_0000;

fn sample_x(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let value = (index + seed * 5) as f32;
            value.sin() * 1.5 + (value * 0.31).cos() * 0.25 - 0.125
        })
        .collect()
}

fn sample_matrix_values(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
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

fn row_dot_reference(values: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&value, &x_value) in values.iter().zip(x) {
        acc += value * x_value;
    }
    acc
}

fn assert_bits_equal(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{context}: element {index} differs: actual={actual} expected={expected}"
        );
    }
}

#[test]
fn descriptors_report_mx_block_sizes() {
    assert_eq!(MX_BLOCK_ELEMENTS, 32);
    for format in MX_FORMATS {
        assert_eq!(format.block_elements(), MX_BLOCK_ELEMENTS);
    }
    assert_eq!(MxFormat::MxFp4E2M1.block_bytes(), MXFP4_BLOCK_BYTES);
    assert_eq!(MxFormat::MxFp8E4M3.block_bytes(), MXFP8_BLOCK_BYTES);
    assert_eq!(MxFormat::MxFp8E5M2.block_bytes(), MXFP8_BLOCK_BYTES);
}

#[test]
fn mxfp4_encodes_exact_values_packing_and_signed_zero() {
    let mut values = vec![0.0f32; MX_BLOCK_ELEMENTS];
    let pattern = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    values[..16].copy_from_slice(&pattern);
    values[16..].copy_from_slice(&pattern);
    values[3] = -0.0;

    let encoded = MxFormat::MxFp4E2M1.encode(&values).expect("mxfp4 encode");
    assert_eq!(encoded.len(), MXFP4_BLOCK_BYTES);
    assert_eq!(encoded[0], E8M0_ONE_CODE);
    assert_eq!(encoded[1], 0x10);
    assert_eq!(encoded[2], 0x82);
    assert_eq!(encoded[3], 0x54);
    assert_eq!(encoded[4], 0x76);
    assert_eq!(encoded[5], 0x98);
    assert_eq!(encoded[6], 0xBA);
    assert_eq!(encoded[7], 0xDC);
    assert_eq!(encoded[8], 0xFE);
    assert_eq!(encoded[9], 0x10);
    assert_eq!(encoded[10], 0x32);
    assert_eq!(encoded[13], 0x98);
    assert_eq!(encoded[16], 0xFE);

    let decoded = MxFormat::MxFp4E2M1.decode(&encoded).expect("mxfp4 decode");
    for (index, (&decoded_value, &expected)) in decoded.iter().zip(&values).enumerate() {
        assert_eq!(
            decoded_value.to_bits(),
            expected.to_bits(),
            "mxfp4 element {index}"
        );
    }

    let x = sample_x(MX_BLOCK_ELEMENTS, 2);
    let expected = row_dot_reference(&decoded, &x);
    let actual_block = MxFormat::MxFp4E2M1
        .dot_block(&encoded, &x)
        .expect("mxfp4 dot_block");
    assert_eq!(actual_block.to_bits(), expected.to_bits());
    let actual_row = MxFormat::MxFp4E2M1
        .dot_row(&encoded, &x)
        .expect("mxfp4 dot_row");
    assert_eq!(actual_row.to_bits(), expected.to_bits());
}

#[test]
fn mxfp4_scale_selection_rounding_and_negative_zero_block() {
    let mut zeros = vec![0.0f32; MX_BLOCK_ELEMENTS];
    zeros[5] = -0.0;
    let encoded = MxFormat::MxFp4E2M1.encode(&zeros).expect("zero encode");
    assert_eq!(encoded[0], E8M0_ONE_CODE);
    assert_eq!(encoded[1 + 2], 0x80);
    let decoded = MxFormat::MxFp4E2M1.decode(&encoded).expect("zero decode");
    assert!(decoded.iter().all(|value| *value == 0.0));
    assert_eq!(decoded[5].to_bits(), F32_NEG_ZERO_BITS);

    let mut down_scale = vec![0.0f32; MX_BLOCK_ELEMENTS];
    down_scale[0] = 3.0;
    down_scale[1] = 1.0;
    let encoded = MxFormat::MxFp4E2M1.encode(&down_scale).expect("en code");
    assert_eq!(encoded[0], E8M0_ONE_CODE - 1);
    let decoded = MxFormat::MxFp4E2M1.decode(&encoded).expect("de code");
    assert_eq!(decoded[0], 3.0);
    assert_eq!(decoded[1], 1.0);

    let mut up_scale = vec![0.0f32; MX_BLOCK_ELEMENTS];
    up_scale[0] = 12.0;
    let encoded = MxFormat::MxFp4E2M1.encode(&up_scale).expect("up encode");
    assert_eq!(encoded[0], E8M0_ONE_CODE + 1);
    let decoded = MxFormat::MxFp4E2M1.decode(&encoded).expect("up decode");
    assert_eq!(decoded[0], 12.0);

    let mut ties = vec![0.0f32; MX_BLOCK_ELEMENTS];
    let tie_inputs = [
        (0, 6.0f32),
        (1, 3.5),
        (2, 5.0),
        (3, 2.5),
        (4, 1.75),
        (5, 0.25),
        (6, 0.75),
    ];
    for (index, value) in tie_inputs {
        ties[index] = value;
    }
    let encoded = MxFormat::MxFp4E2M1.encode(&ties).expect("tie encode");
    assert_eq!(encoded[0], E8M0_ONE_CODE);
    let decoded = MxFormat::MxFp4E2M1.decode(&encoded).expect("tie decode");
    let expected = [6.0f32, 4.0, 4.0, 2.0, 2.0, 0.0, 1.0];
    for (index, &expected_value) in expected.iter().enumerate() {
        assert_eq!(
            decoded[index].to_bits(),
            expected_value.to_bits(),
            "tie element {index}"
        );
    }
}

#[test]
fn mxfp8_encodes_exact_values_ties_and_scales() {
    let mut e4m3_values = vec![0.0f32; MX_BLOCK_ELEMENTS];
    let e4m3_pattern = [
        448.0f32,
        -448.0,
        1.0,
        -1.0,
        1.125,
        1.25,
        3.5,
        0.015_625,
        0.001_953_125,
        -0.0,
    ];
    e4m3_values[..e4m3_pattern.len()].copy_from_slice(&e4m3_pattern);
    let e4m3_encoded = MxFormat::MxFp8E4M3
        .encode(&e4m3_values)
        .expect("e4m3 encode");
    assert_eq!(e4m3_encoded[0], E8M0_ONE_CODE);
    assert_eq!(e4m3_encoded[1], 0x7E);
    assert_eq!(e4m3_encoded[2], 0xFE);
    let e4m3_decoded = MxFormat::MxFp8E4M3
        .decode(&e4m3_encoded)
        .expect("e4m3 decode");
    assert_bits_equal(&e4m3_decoded, &e4m3_values, "e4m3 exact roundtrip");

    let mut e4m3_scale = vec![0.0f32; MX_BLOCK_ELEMENTS];
    e4m3_scale[0] = 3.0;
    let encoded = MxFormat::MxFp8E4M3.encode(&e4m3_scale).expect("e4m3 scale");
    assert_eq!(encoded[0], 120);
    assert_eq!(MxFormat::MxFp8E4M3.decode(&encoded).unwrap()[0], 3.0);

    let mut e4m3_ties = vec![0.0f32; MX_BLOCK_ELEMENTS];
    e4m3_ties[0] = 448.0;
    e4m3_ties[1] = 1.0625;
    e4m3_ties[2] = 1.1875;
    e4m3_ties[3] = -0.0;
    let encoded = MxFormat::MxFp8E4M3
        .encode(&e4m3_ties)
        .expect("e4m3 tie encode");
    assert_eq!(encoded[0], E8M0_ONE_CODE);
    let decoded = MxFormat::MxFp8E4M3.decode(&encoded).unwrap();
    assert_eq!(decoded[1].to_bits(), 1.0f32.to_bits());
    assert_eq!(decoded[2].to_bits(), 1.25f32.to_bits());
    assert_eq!(decoded[3].to_bits(), F32_NEG_ZERO_BITS);

    let mut e5m2_values = vec![0.0f32; MX_BLOCK_ELEMENTS];
    let e5m2_pattern = [
        57_344.0f32,
        -57_344.0,
        1.0,
        -1.0,
        1.25,
        3.0,
        2.5,
        2.0f32.powi(-14),
        2.0f32.powi(-16),
        -0.0,
    ];
    e5m2_values[..e5m2_pattern.len()].copy_from_slice(&e5m2_pattern);
    let e5m2_encoded = MxFormat::MxFp8E5M2
        .encode(&e5m2_values)
        .expect("e5m2 encode");
    assert_eq!(e5m2_encoded[0], E8M0_ONE_CODE);
    assert_eq!(e5m2_encoded[1], 0x7B);
    assert_eq!(e5m2_encoded[2], 0xFB);
    let e5m2_decoded = MxFormat::MxFp8E5M2
        .decode(&e5m2_encoded)
        .expect("e5m2 decode");
    assert_bits_equal(&e5m2_decoded, &e5m2_values, "e5m2 exact roundtrip");

    let mut e5m2_scale = vec![0.0f32; MX_BLOCK_ELEMENTS];
    e5m2_scale[0] = 3.0;
    let encoded = MxFormat::MxFp8E5M2.encode(&e5m2_scale).expect("e5m2 scale");
    assert_eq!(encoded[0], 113);
    assert_eq!(MxFormat::MxFp8E5M2.decode(&encoded).unwrap()[0], 3.0);

    let mut e5m2_ties = vec![0.0f32; MX_BLOCK_ELEMENTS];
    e5m2_ties[0] = 57_344.0;
    e5m2_ties[1] = 1.125;
    e5m2_ties[2] = 1.375;
    let encoded = MxFormat::MxFp8E5M2
        .encode(&e5m2_ties)
        .expect("e5m2 tie encode");
    assert_eq!(encoded[0], E8M0_ONE_CODE);
    let decoded = MxFormat::MxFp8E5M2.decode(&encoded).unwrap();
    assert_eq!(decoded[1].to_bits(), 1.0f32.to_bits());
    assert_eq!(decoded[2].to_bits(), 1.5f32.to_bits());
}

#[test]
fn mx_decode_handles_scale_specials_and_fp8_specials() {
    let min_scale = f32::from_bits(0x0040_0000);
    let mut block = [0u8; MXFP8_BLOCK_BYTES];
    block[0] = 0;
    block[1] = 0x38;
    let mut decoded = [0.0f32; MX_BLOCK_ELEMENTS];
    MxFormat::MxFp8E4M3
        .decode_block(&block, &mut decoded)
        .unwrap();
    assert_eq!(decoded[0].to_bits(), min_scale.to_bits());

    block[0] = 1;
    MxFormat::MxFp8E4M3
        .decode_block(&block, &mut decoded)
        .unwrap();
    assert_eq!(decoded[0].to_bits(), 2.0f32.powi(-126).to_bits());

    block[0] = 0xFF;
    block[1] = 0x00;
    MxFormat::MxFp8E4M3
        .decode_block(&block, &mut decoded)
        .unwrap();
    assert!(decoded.iter().all(|value| value.is_nan()));

    block[0] = E8M0_ONE_CODE;
    block[1] = 0x7F;
    MxFormat::MxFp8E4M3
        .decode_block(&block, &mut decoded)
        .unwrap();
    assert!(decoded[0].is_nan());

    block[1] = 0x80;
    MxFormat::MxFp8E4M3
        .decode_block(&block, &mut decoded)
        .unwrap();
    assert_eq!(decoded[0].to_bits(), F32_NEG_ZERO_BITS);

    block[0] = E8M0_ONE_CODE;
    block[1] = 0x7C;
    MxFormat::MxFp8E5M2
        .decode_block(&block, &mut decoded)
        .unwrap();
    assert_eq!(decoded[0], f32::INFINITY);
    block[1] = 0xFC;
    MxFormat::MxFp8E5M2
        .decode_block(&block, &mut decoded)
        .unwrap();
    assert_eq!(decoded[0], f32::NEG_INFINITY);
    block[1] = 0x7D;
    MxFormat::MxFp8E5M2
        .decode_block(&block, &mut decoded)
        .unwrap();
    assert!(decoded[0].is_nan());

    let mut fp4_block = [0u8; MXFP4_BLOCK_BYTES];
    fp4_block[0] = E8M0_ONE_CODE;
    fp4_block[1] = 0x80;
    MxFormat::MxFp4E2M1
        .decode_block(&fp4_block, &mut decoded)
        .unwrap();
    assert_eq!(decoded[1].to_bits(), F32_NEG_ZERO_BITS);
    fp4_block[0] = 0xFF;
    MxFormat::MxFp4E2M1
        .decode_block(&fp4_block, &mut decoded)
        .unwrap();
    assert!(decoded.iter().all(|value| value.is_nan()));
}

#[test]
fn mx_encode_rejects_non_finite_values() {
    for format in MX_FORMATS {
        for (bad_index, bad_value) in [
            (0usize, f32::NAN),
            (7, f32::INFINITY),
            (31, f32::NEG_INFINITY),
        ] {
            let mut values = vec![1.0f32; MX_BLOCK_ELEMENTS];
            values[bad_index] = bad_value;
            assert_eq!(
                format.encode(&values),
                Err(MxError::NonFinite {
                    format,
                    index: bad_index,
                })
            );
            assert_eq!(
                format.encode_block(&values, &mut vec![0u8; format.block_bytes()]),
                Err(MxError::NonFinite {
                    format,
                    index: bad_index,
                })
            );
        }
        let mut two_blocks = vec![1.0f32; 2 * MX_BLOCK_ELEMENTS];
        two_blocks[MX_BLOCK_ELEMENTS + 5] = f32::NAN;
        assert_eq!(
            format.encode(&two_blocks),
            Err(MxError::NonFinite {
                format,
                index: MX_BLOCK_ELEMENTS + 5,
            })
        );
    }
}

#[test]
fn mx_row_dot_matches_decoded_reference_bit_for_bit() {
    for format in MX_FORMATS {
        for blocks_per_row in [1usize, 3] {
            let rows = 3usize;
            let cols = blocks_per_row * MX_BLOCK_ELEMENTS;
            let block_bytes = format.block_bytes();
            let values = sample_matrix_values(rows, cols, rows + blocks_per_row);
            let encoded = format
                .encode(&values)
                .unwrap_or_else(|error| panic!("{format:?} encode failed: {error}"));
            assert_eq!(encoded.len(), rows * blocks_per_row * block_bytes);
            let decoded = format
                .decode(&encoded)
                .unwrap_or_else(|error| panic!("{format:?} decode failed: {error}"));
            let row_bytes = blocks_per_row * block_bytes;

            for row in 0..rows {
                let x = sample_x(cols, row + 2);
                let row_values = &decoded[row * cols..(row + 1) * cols];
                let row_data = &encoded[row * row_bytes..(row + 1) * row_bytes];
                let expected = row_dot_reference(row_values, &x);
                let actual = format
                    .dot_row(row_data, &x)
                    .unwrap_or_else(|error| panic!("{format:?} dot_row failed: {error}"));
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{format:?} row {row} blocks {blocks_per_row} dot_row differs"
                );
                assert_eq!(
                    format.dot_row(row_data, &x).expect("repeat dot_row"),
                    actual
                );

                let mut decoded_block = vec![0.0f32; MX_BLOCK_ELEMENTS];
                for block in 0..blocks_per_row {
                    let block_start = block * block_bytes;
                    let block_data = &row_data[block_start..block_start + block_bytes];
                    let block_x = &x[block * MX_BLOCK_ELEMENTS..(block + 1) * MX_BLOCK_ELEMENTS];
                    let block_values =
                        &row_values[block * MX_BLOCK_ELEMENTS..(block + 1) * MX_BLOCK_ELEMENTS];
                    let expected_block = row_dot_reference(block_values, block_x);
                    let actual_block = format
                        .dot_block(block_data, block_x)
                        .unwrap_or_else(|error| panic!("{format:?} dot_block failed: {error}"));
                    assert_eq!(
                        actual_block.to_bits(),
                        expected_block.to_bits(),
                        "{format:?} row {row} block {block} dot_block differs"
                    );
                    format
                        .decode_block(block_data, &mut decoded_block)
                        .unwrap_or_else(|error| panic!("{format:?} decode_block failed: {error}"));
                    assert_bits_equal(
                        &decoded_block,
                        block_values,
                        &format!("{format:?} row {row} block {block} decode_block"),
                    );
                }
            }
        }
    }
}

#[test]
fn mx_helpers_reject_unaligned_and_mismatched_lengths() {
    for format in MX_FORMATS {
        let block_bytes = format.block_bytes();
        let mut block = vec![0u8; block_bytes];
        block[0] = E8M0_ONE_CODE;
        let aligned_x = vec![0.5f32; MX_BLOCK_ELEMENTS];

        assert_eq!(
            format.encode(&[]),
            Err(MxError::Unaligned {
                format,
                what: "values",
                actual: 0,
                block_len: MX_BLOCK_ELEMENTS,
            })
        );
        assert_eq!(
            format.encode(&[0.0f32; MX_BLOCK_ELEMENTS - 1]),
            Err(MxError::Unaligned {
                format,
                what: "values",
                actual: MX_BLOCK_ELEMENTS - 1,
                block_len: MX_BLOCK_ELEMENTS,
            })
        );
        assert_eq!(
            format.encode(&[0.0f32; MX_BLOCK_ELEMENTS + 1]),
            Err(MxError::Unaligned {
                format,
                what: "values",
                actual: MX_BLOCK_ELEMENTS + 1,
                block_len: MX_BLOCK_ELEMENTS,
            })
        );
        assert_eq!(
            format.encode_block(
                &[0.0f32; MX_BLOCK_ELEMENTS - 1],
                &mut vec![0u8; block_bytes]
            ),
            Err(MxError::Length {
                format,
                what: "values",
                actual: MX_BLOCK_ELEMENTS - 1,
                expected: MX_BLOCK_ELEMENTS,
            })
        );
        assert_eq!(
            format.encode_block(&aligned_x, &mut vec![0u8; block_bytes - 1],),
            Err(MxError::BlockLength {
                format,
                actual: block_bytes - 1,
                expected: block_bytes,
            })
        );

        assert_eq!(
            format.decode(&[]),
            Err(MxError::Unaligned {
                format,
                what: "bytes",
                actual: 0,
                block_len: block_bytes,
            })
        );
        assert_eq!(
            format.decode(&vec![0u8; block_bytes - 1]),
            Err(MxError::Unaligned {
                format,
                what: "bytes",
                actual: block_bytes - 1,
                block_len: block_bytes,
            })
        );
        assert_eq!(
            format.decode(&vec![0u8; block_bytes + 1]),
            Err(MxError::Unaligned {
                format,
                what: "bytes",
                actual: block_bytes + 1,
                block_len: block_bytes,
            })
        );
        assert_eq!(
            format.decode_block(&block[..block_bytes - 1], &mut [0.0f32; MX_BLOCK_ELEMENTS]),
            Err(MxError::BlockLength {
                format,
                actual: block_bytes - 1,
                expected: block_bytes,
            })
        );
        assert_eq!(
            format.decode_block(&block, &mut [0.0f32; MX_BLOCK_ELEMENTS - 1]),
            Err(MxError::Length {
                format,
                what: "out",
                actual: MX_BLOCK_ELEMENTS - 1,
                expected: MX_BLOCK_ELEMENTS,
            })
        );

        assert_eq!(
            format.dot_block(&block, &[0.0f32; MX_BLOCK_ELEMENTS - 1]),
            Err(MxError::Length {
                format,
                what: "x",
                actual: MX_BLOCK_ELEMENTS - 1,
                expected: MX_BLOCK_ELEMENTS,
            })
        );
        assert_eq!(
            format.dot_block(&block[..block_bytes - 1], &aligned_x),
            Err(MxError::BlockLength {
                format,
                actual: block_bytes - 1,
                expected: block_bytes,
            })
        );
        assert_eq!(
            format.dot_row(&block, &[]),
            Err(MxError::Unaligned {
                format,
                what: "x",
                actual: 0,
                block_len: MX_BLOCK_ELEMENTS,
            })
        );
        assert_eq!(
            format.dot_row(&block, &[0.0f32; MX_BLOCK_ELEMENTS + 1]),
            Err(MxError::Unaligned {
                format,
                what: "x",
                actual: MX_BLOCK_ELEMENTS + 1,
                block_len: MX_BLOCK_ELEMENTS,
            })
        );
        assert_eq!(
            format.dot_row(&block[..block_bytes - 1], &aligned_x),
            Err(MxError::Length {
                format,
                what: "row bytes",
                actual: block_bytes - 1,
                expected: block_bytes,
            })
        );
        assert_eq!(
            format.dot_row(&block, &[0.0f32; 2 * MX_BLOCK_ELEMENTS]),
            Err(MxError::Length {
                format,
                what: "row bytes",
                actual: block_bytes,
                expected: 2 * block_bytes,
            })
        );
    }
}

#[test]
fn mx_fp8_power_of_two_scaling_preserves_midpoint_rounding_and_sign() {
    for (format, max, half_step) in [
        (MxFormat::MxFp8E4M3, 448.0, 0.0625),
        (MxFormat::MxFp8E5M2, 57344.0, 0.125),
    ] {
        for exponent in [-127, -64, 0, 32, 110] {
            let scale = 2.0_f32.powi(exponent);
            let mut values = [0.0; 32];
            values[0] = max * scale;
            values[1] = -0.0;
            values[2] = (1.0 + half_step) * scale;
            values[3] = -(1.0 + 3.0 * half_step) * scale;
            values[4] = values[2].next_up();
            let encoded = format.encode(&values).expect("encode");
            assert_eq!(i32::from(encoded[0]), 127 + exponent);
            let decoded = format.decode(&encoded).expect("decode");
            assert_bits_equal(
                &decoded[..5],
                &[
                    values[0],
                    -0.0,
                    scale,
                    -(1.0 + 4.0 * half_step) * scale,
                    (1.0 + 2.0 * half_step) * scale,
                ],
                "scaled FP8 ties",
            );
        }
    }
}
