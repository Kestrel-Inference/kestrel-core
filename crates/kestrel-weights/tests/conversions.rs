// SPDX-License-Identifier: Apache-2.0
use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_INT4, KESTREL_DTYPE_INT8, KESTREL_DTYPE_INT32,
    KESTREL_DTYPE_INT64, KESTREL_DTYPE_MXFP4, KESTREL_DTYPE_MXFP8, KESTREL_DTYPE_NVFP4,
    KESTREL_DTYPE_UINT4, KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_DTYPE_UINT64,
    KESTREL_DTYPE_UNKNOWN,
};
use kestrel_weights::{
    WeightError, convert_tensor_bytes, decode_to_f32, dtype_size_bytes, encode_f32_values,
};

fn encode_single(value: f32, dtype: u32) -> u16 {
    let bytes = encode_f32_values(&[value], dtype).expect("single value encodes");
    assert_eq!(bytes.len(), 2);
    u16::from_ne_bytes([bytes[0], bytes[1]])
}

fn decode_single(bytes: [u8; 2], dtype: u32) -> f32 {
    let values = decode_to_f32(&bytes, dtype).expect("single value decodes");
    assert_eq!(values.len(), 1);
    values[0]
}

#[test]
fn dtype_size_bytes_covers_fixed_width_and_rejects_packed() {
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_F32), Some(4));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_F16), Some(2));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_BF16), Some(2));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_FP8_E4M3), Some(1));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_FP8_E5M2), Some(1));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_INT8), Some(1));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_UINT8), Some(1));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_INT32), Some(4));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_UINT32), Some(4));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_INT64), Some(8));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_UINT64), Some(8));
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_UNKNOWN), None);
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_INT4), None);
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_UINT4), None);
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_NVFP4), None);
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_MXFP4), None);
    assert_eq!(dtype_size_bytes(KESTREL_DTYPE_MXFP8), None);
    assert_eq!(dtype_size_bytes(999), None);
}

#[test]
fn f16_encodes_known_values() {
    assert_eq!(encode_single(1.0, KESTREL_DTYPE_F16), 0x3c00);
    assert_eq!(encode_single(-2.0, KESTREL_DTYPE_F16), 0xc000);
    assert_eq!(encode_single(0.5, KESTREL_DTYPE_F16), 0x3800);
    assert_eq!(encode_single(65504.0, KESTREL_DTYPE_F16), 0x7bff);
    assert_eq!(encode_single(-65504.0, KESTREL_DTYPE_F16), 0xfbff);
    assert_eq!(encode_single(0.0, KESTREL_DTYPE_F16), 0x0000);
    assert_eq!(encode_single(-0.0, KESTREL_DTYPE_F16), 0x8000);
    assert_eq!(encode_single(f32::INFINITY, KESTREL_DTYPE_F16), 0x7c00);
    assert_eq!(encode_single(f32::NEG_INFINITY, KESTREL_DTYPE_F16), 0xfc00);
}

#[test]
fn f16_rounds_ties_to_even_and_handles_overflow() {
    // 1.0 + 2^-11 is exactly halfway between f16 1.0 and 1.0 + 2^-10.
    assert_eq!(
        encode_single(f32::from_bits(0x3f80_1000), KESTREL_DTYPE_F16),
        0x3c00
    );
    // 1.0 + 3*2^-11 is halfway between odd 0x3c01 and even 0x3c02.
    assert_eq!(
        encode_single(f32::from_bits(0x3f80_3000), KESTREL_DTYPE_F16),
        0x3c02
    );
    // Just above the halfway point rounds up.
    assert_eq!(
        encode_single(f32::from_bits(0x3f80_1001), KESTREL_DTYPE_F16),
        0x3c01
    );
    // Just below the halfway point rounds down.
    assert_eq!(
        encode_single(f32::from_bits(0x3f80_0fff), KESTREL_DTYPE_F16),
        0x3c00
    );
    // Negative sign is preserved through rounding.
    assert_eq!(
        encode_single(f32::from_bits(0xbf80_3000), KESTREL_DTYPE_F16),
        0xbc02
    );
    // Halfway between max finite and infinity rounds to infinity.
    assert_eq!(encode_single(65520.0, KESTREL_DTYPE_F16), 0x7c00);
    assert_eq!(encode_single(1.0e6, KESTREL_DTYPE_F16), 0x7c00);
    assert_eq!(encode_single(-1.0e6, KESTREL_DTYPE_F16), 0xfc00);
}

#[test]
fn f16_encodes_subnormals_and_rounds_them() {
    let min_subnormal = f32::from_bits(0x3380_0000); // 2^-24
    assert_eq!(encode_single(min_subnormal, KESTREL_DTYPE_F16), 0x0001);
    let min_normal = f32::from_bits(0x3880_0000); // 2^-14
    assert_eq!(encode_single(min_normal, KESTREL_DTYPE_F16), 0x0400);
    assert_eq!(encode_single(2.0f32.powi(-15), KESTREL_DTYPE_F16), 0x0200);
    // Half of min subnormal ties to even zero.
    assert_eq!(
        encode_single(f32::from_bits(0x3300_0000), KESTREL_DTYPE_F16),
        0x0000
    );
    // Three quarters of min subnormal rounds up to min subnormal.
    assert_eq!(
        encode_single(f32::from_bits(0x3340_0000), KESTREL_DTYPE_F16),
        0x0001
    );
    // Largest subnormal rounds up into the minimum normal.
    let largest_subnormal = f32::from_bits(0x387f_ffff);
    assert_eq!(encode_single(largest_subnormal, KESTREL_DTYPE_F16), 0x0400);
    // Tiny negative values round toward negative zero.
    assert_eq!(
        encode_single(-f32::from_bits(0x3300_0000), KESTREL_DTYPE_F16),
        0x8000
    );
}

#[test]
fn f16_encodes_nan_and_decodes_specials() {
    assert_eq!(encode_single(f32::NAN, KESTREL_DTYPE_F16), 0x7e00);
    assert_eq!(
        encode_single(f32::from_bits(0xffc0_0000), KESTREL_DTYPE_F16),
        0xfe00
    );

    assert_eq!(
        decode_single(0x3c00u16.to_ne_bytes(), KESTREL_DTYPE_F16),
        1.0
    );
    assert_eq!(
        decode_single(0xc000u16.to_ne_bytes(), KESTREL_DTYPE_F16),
        -2.0
    );
    assert!(decode_single(0x8000u16.to_ne_bytes(), KESTREL_DTYPE_F16).is_sign_negative());
    assert_eq!(
        decode_single(0x8000u16.to_ne_bytes(), KESTREL_DTYPE_F16),
        0.0
    );
    assert_eq!(
        decode_single(0x7c00u16.to_ne_bytes(), KESTREL_DTYPE_F16),
        f32::INFINITY
    );
    assert_eq!(
        decode_single(0xfc00u16.to_ne_bytes(), KESTREL_DTYPE_F16),
        f32::NEG_INFINITY
    );
    assert!(decode_single(0x7e00u16.to_ne_bytes(), KESTREL_DTYPE_F16).is_nan());
    assert!(decode_single(0x7c01u16.to_ne_bytes(), KESTREL_DTYPE_F16).is_nan());

    let min_subnormal = decode_single(0x0001u16.to_ne_bytes(), KESTREL_DTYPE_F16);
    assert_eq!(min_subnormal.to_bits(), 0x3380_0000);
    let min_normal = decode_single(0x0400u16.to_ne_bytes(), KESTREL_DTYPE_F16);
    assert_eq!(min_normal.to_bits(), 0x3880_0000);
    let half_min_normal = decode_single(0x0200u16.to_ne_bytes(), KESTREL_DTYPE_F16);
    assert_eq!(half_min_normal.to_bits(), 0x3800_0000);
}

#[test]
fn f16_round_trips_every_bit_pattern() {
    for raw in 0..=u16::MAX {
        let bytes = raw.to_ne_bytes();
        let decoded = decode_to_f32(&bytes, KESTREL_DTYPE_F16).expect("f16 decodes");
        assert_eq!(decoded.len(), 1);
        let encoded = encode_f32_values(&decoded, KESTREL_DTYPE_F16).expect("f16 encodes");
        assert_eq!(encoded.len(), 2);
        let round = u16::from_ne_bytes([encoded[0], encoded[1]]);
        let is_nan = (raw & 0x7c00) == 0x7c00 && (raw & 0x03ff) != 0;
        if is_nan {
            assert!(decoded[0].is_nan());
            assert_eq!(round & 0x7c00, 0x7c00);
            assert_ne!(round & 0x03ff, 0);
        } else {
            assert_eq!(round, raw, "f16 pattern 0x{raw:04x} did not round-trip");
        }
    }
}

#[test]
fn bf16_encodes_rounds_and_handles_specials() {
    assert_eq!(encode_single(1.0, KESTREL_DTYPE_BF16), 0x3f80);
    assert_eq!(encode_single(-2.0, KESTREL_DTYPE_BF16), 0xc000);
    assert_eq!(encode_single(0.5, KESTREL_DTYPE_BF16), 0x3f00);
    assert_eq!(encode_single(0.0, KESTREL_DTYPE_BF16), 0x0000);
    assert_eq!(encode_single(-0.0, KESTREL_DTYPE_BF16), 0x8000);
    assert_eq!(encode_single(f32::INFINITY, KESTREL_DTYPE_BF16), 0x7f80);
    assert_eq!(encode_single(f32::NEG_INFINITY, KESTREL_DTYPE_BF16), 0xff80);
    assert_eq!(encode_single(f32::NAN, KESTREL_DTYPE_BF16), 0x7fc0);
    assert_eq!(
        encode_single(f32::from_bits(0xffc0_0000), KESTREL_DTYPE_BF16),
        0xffc0
    );
    // Largest finite f32 rounds to infinity.
    assert_eq!(encode_single(f32::MAX, KESTREL_DTYPE_BF16), 0x7f80);
    assert_eq!(encode_single(f32::MIN, KESTREL_DTYPE_BF16), 0xff80);

    // Tie between 0x3f80 and 0x3f81 rounds to even 0x3f80.
    assert_eq!(
        encode_single(f32::from_bits(0x3f80_8000), KESTREL_DTYPE_BF16),
        0x3f80
    );
    // Tie between odd 0x3f81 and even 0x3f82 rounds to 0x3f82.
    assert_eq!(
        encode_single(f32::from_bits(0x3f81_8000), KESTREL_DTYPE_BF16),
        0x3f82
    );
    assert_eq!(
        encode_single(f32::from_bits(0x3f80_7fff), KESTREL_DTYPE_BF16),
        0x3f80
    );
    assert_eq!(
        encode_single(f32::from_bits(0x3f80_8001), KESTREL_DTYPE_BF16),
        0x3f81
    );

    assert_eq!(
        decode_single(0x3f80u16.to_ne_bytes(), KESTREL_DTYPE_BF16).to_bits(),
        0x3f80_0000
    );
    assert_eq!(
        decode_single(0x8000u16.to_ne_bytes(), KESTREL_DTYPE_BF16).to_bits(),
        0x8000_0000
    );
    assert_eq!(
        decode_single(0x7f80u16.to_ne_bytes(), KESTREL_DTYPE_BF16),
        f32::INFINITY
    );
    assert!(decode_single(0x7fc0u16.to_ne_bytes(), KESTREL_DTYPE_BF16).is_nan());
}

#[test]
fn bf16_round_trips_every_non_nan_bit_pattern() {
    for raw in 0..=u16::MAX {
        let bytes = raw.to_ne_bytes();
        let decoded = decode_to_f32(&bytes, KESTREL_DTYPE_BF16).expect("bf16 decodes");
        assert_eq!(decoded.len(), 1);
        let encoded = encode_f32_values(&decoded, KESTREL_DTYPE_BF16).expect("bf16 encodes");
        assert_eq!(encoded.len(), 2);
        let round = u16::from_ne_bytes([encoded[0], encoded[1]]);
        let is_nan = (raw & 0x7f80) == 0x7f80 && (raw & 0x007f) != 0;
        if is_nan {
            assert!(decoded[0].is_nan());
            assert_eq!(round & 0x7f80, 0x7f80);
            assert_ne!(round & 0x007f, 0);
        } else {
            assert_eq!(round, raw, "bf16 pattern 0x{raw:04x} did not round-trip");
        }
    }
}

#[test]
fn f32_encode_decode_pass_through() {
    let values = [0.0, -0.0, 1.0, -3.5, f32::MAX, f32::MIN_POSITIVE, f32::NAN];
    let encoded = encode_f32_values(&values, KESTREL_DTYPE_F32).expect("f32 encodes");
    let expected: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    assert_eq!(encoded, expected);
    let decoded = decode_to_f32(&encoded, KESTREL_DTYPE_F32).expect("f32 decodes");
    assert_eq!(decoded.len(), values.len());
    for (decoded_value, original) in decoded.iter().zip(values.iter()) {
        if original.is_nan() {
            assert!(decoded_value.is_nan());
        } else {
            assert_eq!(decoded_value.to_bits(), original.to_bits());
        }
    }
}

#[test]
fn encode_and_decode_empty_inputs() {
    for dtype in [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
        assert!(
            encode_f32_values(&[], dtype)
                .expect("empty encode succeeds")
                .is_empty()
        );
        assert!(
            decode_to_f32(&[], dtype)
                .expect("empty decode succeeds")
                .is_empty()
        );
    }
}

#[test]
fn encode_decode_reject_bad_lengths_and_unsupported_dtypes() {
    for (bytes_len, dtype) in [
        (3, KESTREL_DTYPE_F32),
        (1, KESTREL_DTYPE_F16),
        (1, KESTREL_DTYPE_BF16),
    ] {
        let bytes = vec![0u8; bytes_len];
        let error = decode_to_f32(&bytes, dtype).expect_err("misaligned length fails");
        assert!(matches!(error, WeightError::Conversion(_)));
    }

    for dtype in [
        KESTREL_DTYPE_INT8,
        KESTREL_DTYPE_INT32,
        KESTREL_DTYPE_UNKNOWN,
        999,
    ] {
        let error = encode_f32_values(&[1.0], dtype).expect_err("unsupported encode dtype fails");
        assert!(
            matches!(error, WeightError::UnsupportedDtype { dtype: seen, .. } if seen == dtype)
        );
        let error = decode_to_f32(&[0, 0], dtype).expect_err("unsupported decode dtype fails");
        assert!(
            matches!(error, WeightError::UnsupportedDtype { dtype: seen, .. } if seen == dtype)
        );
    }
}

#[test]
fn convert_tensor_bytes_handles_all_supported_pairs() {
    let values = [1.0f32, -2.5, 0.0, 0.5];
    let f32_bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let f16_bytes = encode_f32_values(&values, KESTREL_DTYPE_F16).expect("f32 to f16");
    let bf16_bytes = encode_f32_values(&values, KESTREL_DTYPE_BF16).expect("f32 to bf16");

    assert_eq!(
        convert_tensor_bytes(&f32_bytes, KESTREL_DTYPE_F32, KESTREL_DTYPE_F16).expect("f32->f16"),
        f16_bytes
    );
    assert_eq!(
        convert_tensor_bytes(&f32_bytes, KESTREL_DTYPE_F32, KESTREL_DTYPE_BF16).expect("f32->bf16"),
        bf16_bytes
    );
    assert_eq!(
        convert_tensor_bytes(&f16_bytes, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32).expect("f16->f32"),
        f32_bytes
    );
    assert_eq!(
        convert_tensor_bytes(&bf16_bytes, KESTREL_DTYPE_BF16, KESTREL_DTYPE_F32)
            .expect("bf16->f32"),
        f32_bytes
    );
    assert_eq!(
        convert_tensor_bytes(&f16_bytes, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16).expect("f16->bf16"),
        bf16_bytes
    );
    assert_eq!(
        convert_tensor_bytes(&bf16_bytes, KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16)
            .expect("bf16->f16"),
        f16_bytes
    );
    assert_eq!(
        convert_tensor_bytes(&f32_bytes, KESTREL_DTYPE_F32, KESTREL_DTYPE_F32).expect("f32->f32"),
        f32_bytes
    );
    assert_eq!(
        convert_tensor_bytes(&f16_bytes, KESTREL_DTYPE_F16, KESTREL_DTYPE_F16).expect("f16->f16"),
        f16_bytes
    );
    assert!(
        convert_tensor_bytes(&[], KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16)
            .expect("empty conversion succeeds")
            .is_empty()
    );
}

#[test]
fn convert_tensor_bytes_rejects_bad_inputs() {
    let error = convert_tensor_bytes(&[0, 0, 0], KESTREL_DTYPE_F32, KESTREL_DTYPE_F16)
        .expect_err("misaligned source fails");
    assert!(matches!(error, WeightError::Conversion(_)));
    let error = convert_tensor_bytes(&[0, 0], KESTREL_DTYPE_F32, KESTREL_DTYPE_F16)
        .expect_err("misaligned source fails");
    assert!(matches!(error, WeightError::Conversion(_)));

    let error = convert_tensor_bytes(&[0, 0], KESTREL_DTYPE_INT8, KESTREL_DTYPE_F32)
        .expect_err("unsupported source dtype fails");
    assert!(matches!(
        error,
        WeightError::UnsupportedDtype {
            dtype: KESTREL_DTYPE_INT8,
            ..
        }
    ));
    let error = convert_tensor_bytes(&[0, 0, 0, 0], KESTREL_DTYPE_F32, KESTREL_DTYPE_INT8)
        .expect_err("unsupported destination dtype fails");
    assert!(matches!(
        error,
        WeightError::UnsupportedDtype {
            dtype: KESTREL_DTYPE_INT8,
            ..
        }
    ));
}

fn decode_fp8_once(byte: u8, dtype: u32) -> f32 {
    let values = decode_to_f32(&[byte], dtype).expect("fp8 byte decodes");
    assert_eq!(values.len(), 1);
    values[0]
}

#[test]
fn fp8_decode_known_bit_patterns() {
    assert_eq!(decode_fp8_once(0x00, KESTREL_DTYPE_FP8_E4M3).to_bits(), 0);
    assert_eq!(
        decode_fp8_once(0x80, KESTREL_DTYPE_FP8_E4M3).to_bits(),
        0x8000_0000
    );
    assert_eq!(decode_fp8_once(0x01, KESTREL_DTYPE_FP8_E4M3), 0.001_953_125);
    assert_eq!(decode_fp8_once(0x38, KESTREL_DTYPE_FP8_E4M3), 1.0);
    assert_eq!(decode_fp8_once(0x7e, KESTREL_DTYPE_FP8_E4M3), 448.0);
    assert!(decode_fp8_once(0x7f, KESTREL_DTYPE_FP8_E4M3).is_nan());
    assert!(decode_fp8_once(0xff, KESTREL_DTYPE_FP8_E4M3).is_nan());

    assert_eq!(decode_fp8_once(0x00, KESTREL_DTYPE_FP8_E5M2).to_bits(), 0);
    assert_eq!(
        decode_fp8_once(0x80, KESTREL_DTYPE_FP8_E5M2).to_bits(),
        0x8000_0000
    );
    assert_eq!(
        decode_fp8_once(0x03, KESTREL_DTYPE_FP8_E5M2),
        3.0 * 2.0f32.powi(-16)
    );
    assert_eq!(decode_fp8_once(0x3c, KESTREL_DTYPE_FP8_E5M2), 1.0);
    assert_eq!(decode_fp8_once(0x7b, KESTREL_DTYPE_FP8_E5M2), 57_344.0);
    assert_eq!(decode_fp8_once(0x7c, KESTREL_DTYPE_FP8_E5M2), f32::INFINITY);
    assert_eq!(
        decode_fp8_once(0xfc, KESTREL_DTYPE_FP8_E5M2),
        f32::NEG_INFINITY
    );
    assert!(decode_fp8_once(0x7f, KESTREL_DTYPE_FP8_E5M2).is_nan());
}

#[test]
fn fp8_conversion_goes_through_f32() {
    let e4m3_bytes = [0x00u8, 0x38, 0x39, 0x40, 0x7e, 0xb8];
    let e4m3_values = [0.0f32, 1.0, 1.125, 2.0, 448.0, -1.0];
    assert_eq!(
        decode_to_f32(&e4m3_bytes, KESTREL_DTYPE_FP8_E4M3).expect("e4m3 decode"),
        e4m3_values
    );
    assert_eq!(
        convert_tensor_bytes(&e4m3_bytes, KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_F16)
            .expect("e4m3 to f16"),
        encode_f32_values(&e4m3_values, KESTREL_DTYPE_F16).expect("f16 encode")
    );
    assert_eq!(
        convert_tensor_bytes(&e4m3_bytes, KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_BF16)
            .expect("e4m3 to bf16"),
        encode_f32_values(&e4m3_values, KESTREL_DTYPE_BF16).expect("bf16 encode")
    );
    let e4m3_f32: Vec<u8> = e4m3_values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    assert_eq!(
        convert_tensor_bytes(&e4m3_bytes, KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_F32)
            .expect("e4m3 to f32"),
        e4m3_f32
    );

    let e5m2_bytes = [0x3cu8, 0x41, 0x7b, 0xbc];
    let e5m2_values = [1.0f32, 2.5, 57_344.0, -1.0];
    assert_eq!(
        decode_to_f32(&e5m2_bytes, KESTREL_DTYPE_FP8_E5M2).expect("e5m2 decode"),
        e5m2_values
    );
    assert_eq!(
        convert_tensor_bytes(&e5m2_bytes, KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_F16)
            .expect("e5m2 to f16"),
        encode_f32_values(&e5m2_values, KESTREL_DTYPE_F16).expect("f16 encode")
    );
    assert_eq!(
        convert_tensor_bytes(&e5m2_bytes, KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_BF16)
            .expect("e5m2 to bf16"),
        encode_f32_values(&e5m2_values, KESTREL_DTYPE_BF16).expect("bf16 encode")
    );
    assert!(
        decode_to_f32(&[], KESTREL_DTYPE_FP8_E4M3)
            .expect("empty e4m3 decode")
            .is_empty()
    );
    assert!(
        decode_to_f32(&[], KESTREL_DTYPE_FP8_E5M2)
            .expect("empty e5m2 decode")
            .is_empty()
    );
}

#[test]
fn fp8_encoding_destination_is_rejected() {
    let f32_bytes = encode_f32_values(&[1.0], KESTREL_DTYPE_F32).expect("f32 encode");
    for dtype in [KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_FP8_E5M2] {
        let error = encode_f32_values(&[1.0], dtype).expect_err("fp8 encode rejected");
        assert!(
            matches!(error, WeightError::UnsupportedDtype { dtype: seen, .. } if seen == dtype)
        );
        let error = convert_tensor_bytes(&f32_bytes, KESTREL_DTYPE_F32, dtype)
            .expect_err("conversion to fp8 rejected");
        assert!(
            matches!(error, WeightError::UnsupportedDtype { dtype: seen, .. } if seen == dtype)
        );
    }
}
