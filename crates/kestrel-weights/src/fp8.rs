// SPDX-License-Identifier: Apache-2.0

const SIGN_MASK: u8 = 0x80;
const F32_SIGN_SHIFT: u32 = 24;
const F32_EXP_BIAS: i32 = 127;
const F32_EXP_SHIFT: u32 = 23;
const F32_FRAC_BITS: u32 = 23;
const F32_INF_BITS: u32 = 0x7f80_0000;
const F32_NAN_BITS: u32 = 0x7fc0_0000;

const E4M3_EXP_BIAS: i32 = 7;
const E4M3_MANTISSA_BITS: u32 = 3;
const E4M3_MAX_EXP: u8 = 0x0f;
const E4M3_MIN_NORMAL_EXP: i32 = 1 - E4M3_EXP_BIAS;
const E4M3_NAN_FRAC: u32 = 0x07;

const E5M2_EXP_BIAS: i32 = 15;
const E5M2_MANTISSA_BITS: u32 = 2;
const E5M2_MAX_EXP: u8 = 0x1f;
const E5M2_MIN_NORMAL_EXP: i32 = 1 - E5M2_EXP_BIAS;

/// Decodes one OCP FP8 E4M3FN byte into IEEE 754 binary32.
#[inline]
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    decode_e4m3(byte)
}

/// Decodes one OCP FP8 E5M2 byte into IEEE 754 binary32.
#[inline]
pub fn fp8_e5m2_to_f32(byte: u8) -> f32 {
    decode_e5m2(byte)
}

/// The caller handles NaNs, infinities and the largest finite magnitude.
/// Round the combined exponent and fraction so a carry also promotes the
/// largest subnormal to the smallest normal.
#[inline]
fn encode_finite(bits: u32, bias: i32, mantissa_bits: u32) -> u8 {
    let exp = ((bits >> F32_EXP_SHIFT) & 0xff) as i32 - F32_EXP_BIAS;
    let frac = bits & 0x007f_ffff;
    let min_normal = 1 - bias;
    let discarded = F32_FRAC_BITS - mantissa_bits;
    let (prefix, significand, shift) = if exp >= min_normal {
        (((exp + bias) as u32) << mantissa_bits, frac, discarded)
    } else {
        let extra = (min_normal - exp) as u32;
        if extra > mantissa_bits + 1 {
            return 0;
        }
        (0, frac | (1 << F32_FRAC_BITS), discarded + extra)
    };
    let code = prefix | (significand >> shift);
    let remainder = significand & ((1 << shift) - 1);
    let halfway = 1 << (shift - 1);
    let increment = remainder > halfway || (remainder == halfway && code & 1 != 0);
    (code + u32::from(increment)) as u8
}

/// Exact IEEE 754 binary32 -> OCP FP8 E4M3FN conversion with
/// round-to-nearest-even and sat-finite clamp to 448.0 (matching upstream
/// Kestrel `f32_to_fp8_e4m3`).
#[inline]
pub fn f32_to_fp8_e4m3(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        return sign | 0x7F; // NaN
    }
    let abs_value = f32::from_bits(abs_bits);
    if abs_value >= 448.0 {
        return sign | 0x7E; // Max finite E4M3FN = 448.0
    }
    if abs_value == 0.0 {
        return sign;
    }
    sign | encode_finite(abs_bits, E4M3_EXP_BIAS, E4M3_MANTISSA_BITS)
}

/// IEEE 754 binary32 -> OCP FP8 E5M2 with round-to-nearest-even. Finite
/// overflow saturates to the maximum finite code (57344); infinities and NaNs
/// map to their E5M2 encodings.
#[inline]
pub fn f32_to_fp8_e5m2(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        let payload = ((abs_bits >> 21) & 0x03) as u8;
        return sign | 0x7C | payload.max(1);
    }
    if abs_bits == 0x7F80_0000 {
        return sign | 0x7C;
    }
    let abs_value = f32::from_bits(abs_bits);
    if abs_value >= 57_344.0 {
        return sign | 0x7B;
    }
    if abs_value == 0.0 {
        return sign;
    }
    sign | encode_finite(abs_bits, E5M2_EXP_BIAS, E5M2_MANTISSA_BITS)
}

/// Multiplies every OCP FP8 E4M3FN scale byte in-place by `ratio` in FP32 and
/// re-encodes (upstream `rescale_fp8_e4m3_inplace`).
pub fn rescale_fp8_e4m3_inplace(scales: &mut [u8], ratio: f32) {
    for byte in scales.iter_mut() {
        let value = fp8_e4m3_to_f32(*byte) * ratio;
        *byte = f32_to_fp8_e4m3(value);
    }
}

pub(crate) fn decode_e4m3(byte: u8) -> f32 {
    let sign = u32::from(byte & SIGN_MASK) << F32_SIGN_SHIFT;
    let exp = (byte >> 3) & E4M3_MAX_EXP;
    let frac = u32::from(byte & 0x07);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        return decode_subnormal(sign, frac, E4M3_MANTISSA_BITS, E4M3_MIN_NORMAL_EXP);
    }
    if exp == E4M3_MAX_EXP && frac == E4M3_NAN_FRAC {
        return f32::from_bits(sign | F32_NAN_BITS);
    }
    decode_normal(
        sign,
        frac,
        E4M3_MANTISSA_BITS,
        i32::from(exp) - E4M3_EXP_BIAS,
    )
}

pub(crate) fn decode_e5m2(byte: u8) -> f32 {
    let sign = u32::from(byte & SIGN_MASK) << F32_SIGN_SHIFT;
    let exp = (byte >> 2) & E5M2_MAX_EXP;
    let frac = u32::from(byte & 0x03);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        return decode_subnormal(sign, frac, E5M2_MANTISSA_BITS, E5M2_MIN_NORMAL_EXP);
    }
    if exp == E5M2_MAX_EXP {
        if frac == 0 {
            return f32::from_bits(sign | F32_INF_BITS);
        }
        let payload = frac << (F32_FRAC_BITS - E5M2_MANTISSA_BITS);
        return f32::from_bits(sign | F32_NAN_BITS | payload);
    }
    decode_normal(
        sign,
        frac,
        E5M2_MANTISSA_BITS,
        i32::from(exp) - E5M2_EXP_BIAS,
    )
}

fn decode_normal(sign: u32, frac: u32, mantissa_bits: u32, unbiased_exp: i32) -> f32 {
    let exp_bits = ((unbiased_exp + F32_EXP_BIAS) as u32) << F32_EXP_SHIFT;
    let frac_bits = frac << (F32_FRAC_BITS - mantissa_bits);
    f32::from_bits(sign | exp_bits | frac_bits)
}

fn decode_subnormal(sign: u32, frac: u32, mantissa_bits: u32, min_normal_exp: i32) -> f32 {
    let implicit_bit = 1u32 << mantissa_bits;
    let mut mantissa = frac;
    let mut unbiased_exp = min_normal_exp;
    while (mantissa & implicit_bit) == 0 {
        mantissa <<= 1;
        unbiased_exp -= 1;
    }
    let exp_bits = ((unbiased_exp + F32_EXP_BIAS) as u32) << F32_EXP_SHIFT;
    let frac_bits = (mantissa & (implicit_bit - 1)) << (F32_FRAC_BITS - mantissa_bits);
    f32::from_bits(sign | exp_bits | frac_bits)
}

#[cfg(test)]
mod tests {
    use super::{decode_e4m3, decode_e5m2};

    fn check_fp8_rounding(max: u8, decode: fn(u8) -> f32, encode: fn(f32) -> u8) {
        for sign in [0u8, 0x80] {
            for lo in 0..max {
                let a = decode(lo | sign);
                let b = decode((lo + 1) | sign);
                let mid = (a + b) * 0.5;
                assert_eq!(encode(a), lo | sign);
                assert_eq!(encode(f32::from_bits(mid.to_bits() - 1)), lo | sign);
                assert_eq!(encode(mid), (lo + (lo & 1)) | sign);
                assert_eq!(encode(f32::from_bits(mid.to_bits() + 1)), (lo + 1) | sign);
            }
            assert_eq!(encode(decode(max | sign)), max | sign);
        }
    }

    #[test]
    fn encoders_round_every_finite_midpoint_to_even() {
        check_fp8_rounding(0x7e, decode_e4m3, super::f32_to_fp8_e4m3);
        check_fp8_rounding(0x7b, decode_e5m2, super::f32_to_fp8_e5m2);
    }

    #[test]
    fn e4m3_decodes_known_bit_patterns() {
        assert_eq!(decode_e4m3(0x00).to_bits(), 0);
        assert_eq!(decode_e4m3(0x80).to_bits(), 0x8000_0000);
        assert_eq!(decode_e4m3(0x01), 0.001_953_125);
        assert_eq!(decode_e4m3(0x07), 0.013_671_875);
        assert_eq!(decode_e4m3(0x81), -0.001_953_125);
        assert_eq!(decode_e4m3(0x08), 0.015_625);
        assert_eq!(decode_e4m3(0x38), 1.0);
        assert_eq!(decode_e4m3(0x39), 1.125);
        assert_eq!(decode_e4m3(0x3c), 1.5);
        assert_eq!(decode_e4m3(0x40), 2.0);
        assert_eq!(decode_e4m3(0xb8), -1.0);
        assert_eq!(decode_e4m3(0x7e), 448.0);
        assert_eq!(decode_e4m3(0xfe), -448.0);
        assert!(decode_e4m3(0x7f).is_nan());
        assert!(decode_e4m3(0xff).is_nan());
        assert!(decode_e4m3(0xff).is_sign_negative());
    }

    #[test]
    fn e4m3_only_max_exponent_all_ones_mantissa_is_nan() {
        for raw in 0..=u8::MAX {
            let value = decode_e4m3(raw);
            if raw == 0x7f || raw == 0xff {
                assert!(value.is_nan(), "e4m3 0x{raw:02x} must be NaN");
                continue;
            }
            assert!(value.is_finite(), "e4m3 0x{raw:02x} must be finite");
            assert!(value.abs() <= 448.0);
            assert_eq!(value.is_sign_negative(), raw & 0x80 != 0);
        }
    }

    #[test]
    fn e5m2_decodes_known_bit_patterns() {
        assert_eq!(decode_e5m2(0x00).to_bits(), 0);
        assert_eq!(decode_e5m2(0x80).to_bits(), 0x8000_0000);
        assert_eq!(decode_e5m2(0x01), 2.0f32.powi(-16));
        assert_eq!(decode_e5m2(0x03), 3.0 * 2.0f32.powi(-16));
        assert_eq!(decode_e5m2(0x04), 2.0f32.powi(-14));
        assert_eq!(decode_e5m2(0x3c), 1.0);
        assert_eq!(decode_e5m2(0x3d), 1.25);
        assert_eq!(decode_e5m2(0x41), 2.5);
        assert_eq!(decode_e5m2(0xbc), -1.0);
        assert_eq!(decode_e5m2(0x7b), 57_344.0);
        assert_eq!(decode_e5m2(0xfb), -57_344.0);
        assert_eq!(decode_e5m2(0x7c), f32::INFINITY);
        assert_eq!(decode_e5m2(0xfc), f32::NEG_INFINITY);
        for raw in [0x7d, 0x7e, 0x7f, 0xfd, 0xfe, 0xff] {
            assert!(decode_e5m2(raw).is_nan(), "e5m2 0x{raw:02x} must be NaN");
        }
        assert!(decode_e5m2(0xfd).is_sign_negative());
    }

    #[test]
    fn e5m2_infinity_and_nan_cover_all_max_exponent_patterns() {
        for raw in 0..=u8::MAX {
            let value = decode_e5m2(raw);
            match raw & 0x7f {
                0x7c => assert!(value.is_infinite()),
                0x7d..=0x7f => assert!(value.is_nan(), "e5m2 0x{raw:02x} must be NaN"),
                _ => {
                    assert!(value.is_finite(), "e5m2 0x{raw:02x} must be finite");
                    assert!(value.abs() <= 57_344.0);
                }
            }
            if !value.is_nan() {
                assert_eq!(value.is_sign_negative(), raw & 0x80 != 0);
            }
        }
    }
}
