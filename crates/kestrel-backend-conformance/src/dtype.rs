// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32,
    KESTREL_DTYPE_UINT32,
};

const F16_SIGN_MASK: u32 = 0x8000;
const F16_EXP_MASK: u16 = 0x7C00;
const F16_MANT_MASK: u32 = 0x03FF;
const F16_IMPLICIT_BIT: u16 = 0x0400;
const F16_QUIET_NAN_BIT: u16 = 0x0200;
const F16_EXP_BIAS: u16 = 15;
const F16_MIN_NORMAL_EXP: i32 = -14;
const F16_MAX_NORMAL_EXP: i32 = 15;
const F16_SUBNORMAL_LIMIT_EXP: i32 = -25;
const F16_MANT_SHIFT: u32 = 13;
const F32_EXP_MASK_ALL: u32 = 0xFF;
const F32_INF_BITS: u32 = 0x7F80_0000;
const F32_MANT_MASK: u32 = 0x007F_FFFF;
const F32_EXP_BIAS: u16 = 127;
const BF16_QUIET_NAN_BIT: u16 = 0x0040;
const BF16_ROUND_MASK: u32 = 0x7FFF;

/// Golden models use binary64 arithmetic between FP32 tensor writes.
pub(crate) fn round_f32(value: f64) -> f32 {
    value as f32
}

pub(crate) fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (&a, &b) in left.iter().zip(right) {
        sum += f64::from(a) * f64::from(b);
    }
    round_f32(sum)
}

pub(crate) fn elem_size(dtype: u32) -> Result<u64, String> {
    match dtype {
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_UINT32 | KESTREL_DTYPE_INT32 => Ok(4),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Ok(2),
        other => Err(format!(
            "unsupported dtype for conformance buffers: {other}"
        )),
    }
}

pub(crate) fn dtype_label(dtype: u32) -> &'static str {
    match dtype {
        KESTREL_DTYPE_F32 => "f32",
        KESTREL_DTYPE_F16 => "f16",
        KESTREL_DTYPE_BF16 => "bf16",
        KESTREL_DTYPE_UINT32 => "u32",
        KESTREL_DTYPE_INT32 => "i32",
        _ => "unknown",
    }
}

fn round_shift_right(value: u32, shift: u32) -> u32 {
    let mask = (1u32 << shift) - 1;
    let truncated = value >> shift;
    let remainder = value & mask;
    let half = 1u32 << (shift - 1);
    let round_up = remainder > half || (remainder == half && (truncated & 1) == 1);
    if round_up { truncated + 1 } else { truncated }
}

pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & F16_SIGN_MASK) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let mant = (bits as u32) & F16_MANT_MASK;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut normalized = mant;
        let mut unbiased = F16_MIN_NORMAL_EXP;
        while normalized & u32::from(F16_IMPLICIT_BIT) == 0 {
            normalized <<= 1;
            unbiased -= 1;
        }
        let f32_exp = ((unbiased + i32::from(F32_EXP_BIAS)) as u32) << 23;
        let fraction = (normalized & F16_MANT_MASK) << F16_MANT_SHIFT;
        return f32::from_bits(sign | f32_exp | fraction);
    }
    if exp == 0x1F {
        return f32::from_bits(sign | F32_INF_BITS | (mant << F16_MANT_SHIFT));
    }
    let f32_exp = (exp + u32::from(F32_EXP_BIAS - F16_EXP_BIAS)) << 23;
    f32::from_bits(sign | f32_exp | (mant << F16_MANT_SHIFT))
}

pub(crate) fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & F16_SIGN_MASK) as u16;
    let exp = ((bits >> 23) & F32_EXP_MASK_ALL) as u16;
    let mant = bits & F32_MANT_MASK;
    if u32::from(exp) == F32_EXP_MASK_ALL {
        if mant == 0 {
            return sign | F16_EXP_MASK;
        }
        let payload = (mant >> F16_MANT_SHIFT) as u16 | F16_QUIET_NAN_BIT;
        return sign | F16_EXP_MASK | payload;
    }
    if exp == 0 {
        return sign;
    }
    let unbiased = i32::from(exp) - i32::from(F32_EXP_BIAS);
    if unbiased > F16_MAX_NORMAL_EXP {
        return sign | F16_EXP_MASK;
    }
    if unbiased >= F16_MIN_NORMAL_EXP {
        let mut half_exp = exp - (F32_EXP_BIAS - F16_EXP_BIAS);
        let rounded = round_shift_right(mant, F16_MANT_SHIFT);
        if rounded >= u32::from(F16_IMPLICIT_BIT) {
            half_exp += 1;
            if half_exp >= 0x1F {
                return sign | F16_EXP_MASK;
            }
            return sign | (half_exp << 10);
        }
        return sign | (half_exp << 10) | (rounded & F16_MANT_MASK) as u16;
    }
    if unbiased < F16_SUBNORMAL_LIMIT_EXP {
        return sign;
    }
    let full = mant | (1u32 << 23);
    let shift = (-unbiased - 1) as u32;
    let rounded = round_shift_right(full, shift);
    if rounded >= u32::from(F16_IMPLICIT_BIT) {
        return sign | F16_IMPLICIT_BIT;
    }
    sign | (rounded & F16_MANT_MASK) as u16
}

pub(crate) fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub(crate) fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) as u16) | BF16_QUIET_NAN_BIT;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = BF16_ROUND_MASK + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

pub(crate) fn encode_f32(values: &[f32], dtype: u32) -> Result<Vec<u8>, String> {
    match dtype {
        KESTREL_DTYPE_F32 => {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for &value in values {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            Ok(bytes)
        }
        KESTREL_DTYPE_F16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for &value in values {
                bytes.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
            }
            Ok(bytes)
        }
        KESTREL_DTYPE_BF16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for &value in values {
                bytes.extend_from_slice(&f32_to_bf16_bits(value).to_le_bytes());
            }
            Ok(bytes)
        }
        other => Err(format!("cannot encode f32 values as dtype {other}")),
    }
}

pub(crate) fn decode_f32(bytes: &[u8], dtype: u32) -> Result<Vec<f32>, String> {
    let size = usize::try_from(elem_size(dtype)?)
        .map_err(|_| format!("dtype {dtype} element size exceeds usize"))?;
    if !bytes.len().is_multiple_of(size) {
        return Err(format!(
            "decoded byte length {} is not a multiple of dtype {} element size {size}",
            bytes.len(),
            dtype_label(dtype)
        ));
    }
    let count = bytes.len() / size;
    let mut values = Vec::with_capacity(count);
    match dtype {
        KESTREL_DTYPE_F32 => {
            let (chunks, _) = bytes.as_chunks::<4>();
            for chunk in chunks {
                values.push(f32::from_bits(u32::from_le_bytes(*chunk)));
            }
        }
        KESTREL_DTYPE_F16 => {
            let (chunks, _) = bytes.as_chunks::<2>();
            for chunk in chunks {
                values.push(f16_bits_to_f32(u16::from_le_bytes(*chunk)));
            }
        }
        KESTREL_DTYPE_BF16 => {
            let (chunks, _) = bytes.as_chunks::<2>();
            for chunk in chunks {
                values.push(bf16_bits_to_f32(u16::from_le_bytes(*chunk)));
            }
        }
        other => return Err(format!("cannot decode f32 values from dtype {other}")),
    }
    Ok(values)
}

pub(crate) fn encode_u32(values: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

pub(crate) fn decode_u32(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "u32 byte length {} is not a multiple of 4",
            bytes.len()
        ));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    let mut values = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        values.push(u32::from_le_bytes(*chunk));
    }
    Ok(values)
}

pub(crate) fn encode_i32(values: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXACT_VALUES: [f32; 15] = [
        -2.0, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0,
    ];

    #[test]
    fn elem_size_known_and_unknown() {
        assert_eq!(elem_size(KESTREL_DTYPE_F32), Ok(4));
        assert_eq!(elem_size(KESTREL_DTYPE_F16), Ok(2));
        assert_eq!(elem_size(KESTREL_DTYPE_BF16), Ok(2));
        assert_eq!(elem_size(KESTREL_DTYPE_UINT32), Ok(4));
        assert_eq!(elem_size(KESTREL_DTYPE_INT32), Ok(4));
        assert!(elem_size(999).is_err());
    }

    #[test]
    fn f16_special_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65536.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(-65536.0), 0xFC00);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        let nan = f32_to_f16_bits(f32::NAN);
        assert_eq!(nan & 0x7C00, 0x7C00);
        assert_ne!(nan & 0x03FF, 0);
        assert_ne!(nan & 0x0200, 0);
        let signaling = f32_to_f16_bits(f32::from_bits(0x7F80_0001));
        assert_eq!(signaling & 0x7C00, 0x7C00);
        assert_ne!(signaling & 0x0200, 0);
    }

    #[test]
    fn f16_round_ties_to_even_and_subnormals() {
        assert_eq!(f32_to_f16_bits(1.0 + 2f32.powi(-11)), 0x3C00);
        assert_eq!(
            f32_to_f16_bits(1.0 + 2f32.powi(-10) + 2f32.powi(-11)),
            0x3C02
        );
        assert_eq!(f32_to_f16_bits(2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_bits(3.0 * 2f32.powi(-25)), 0x0002);
        assert_eq!(f32_to_f16_bits(1023.0 * 2f32.powi(-24)), 0x03FF);
        assert_eq!(f32_to_f16_bits(1024.0 * 2f32.powi(-24)), 0x0400);
        assert_eq!(f32_to_f16_bits(-3.0 * 2f32.powi(-25)), 0x8002);
    }

    #[test]
    fn f16_decode_and_round_trip() {
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x7BFF), 65504.0);
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0xFC00).is_infinite());
        assert!(f16_bits_to_f32(0xFC00).is_sign_negative());
        assert!(f16_bits_to_f32(0x7E00).is_nan());
        for &value in &EXACT_VALUES {
            let bits = f32_to_f16_bits(value);
            assert_eq!(f16_bits_to_f32(bits).to_bits(), value.to_bits());
        }
    }

    #[test]
    fn bf16_special_values_and_ties() {
        assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
        assert_eq!(f32_to_bf16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xFF80);
        let nan = f32_to_bf16_bits(f32::from_bits(0x7F80_0001));
        assert_eq!(nan & 0x7F80, 0x7F80);
        assert_ne!(nan & BF16_QUIET_NAN_BIT, 0);
        assert_eq!(f32_to_bf16_bits(1.0 + 2f32.powi(-8)), 0x3F80);
        assert_eq!(
            f32_to_bf16_bits(1.0 + 2f32.powi(-7) + 2f32.powi(-8)),
            0x3F82
        );
        assert_eq!(f32_to_bf16_bits(f32::MAX), 0x7F80);
    }

    #[test]
    fn bf16_decode_and_round_trip() {
        assert_eq!(bf16_bits_to_f32(0x3F80), 1.0);
        // The smallest BF16 subnormal is 2^-133. A reciprocal of 2^133
        // overflows the intermediate FP32 denominator on some platforms.
        assert_eq!(bf16_bits_to_f32(0x0001).to_bits(), 0x0001_0000);
        assert_eq!(bf16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert!(bf16_bits_to_f32(0x7F80).is_infinite());
        assert!(bf16_bits_to_f32(0x7FC0).is_nan());
        for &value in &EXACT_VALUES {
            let bits = f32_to_bf16_bits(value);
            assert_eq!(bf16_bits_to_f32(bits).to_bits(), value.to_bits());
        }
    }

    #[test]
    fn encode_decode_round_trip_all_float_dtypes() {
        for dtype in [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
            let mut values = EXACT_VALUES.to_vec();
            values.push(f32::NAN);
            values.push(-0.0);
            let bytes = encode_f32(&values, dtype).expect("encode");
            let decoded = decode_f32(&bytes, dtype).expect("decode");
            assert_eq!(decoded.len(), values.len());
            for (actual, expected) in decoded.iter().zip(values.iter()) {
                if expected.is_nan() {
                    assert!(actual.is_nan(), "expected NaN, got {actual}");
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
        assert!(encode_f32(&[1.0], 999).is_err());
        assert!(decode_f32(&[0u8; 3], KESTREL_DTYPE_F32).is_err());
    }

    #[test]
    fn u32_and_i32_encoding() {
        assert_eq!(encode_u32(&[0x0102_0304]), vec![4, 3, 2, 1]);
        assert_eq!(
            decode_u32(&encode_u32(&[1, 2, 3])).expect("decode"),
            [1, 2, 3]
        );
        assert!(decode_u32(&[0, 1, 2]).is_err());
        assert_eq!(encode_i32(&[-1, 1]), [0xFF, 0xFF, 0xFF, 0xFF, 1, 0, 0, 0]);
    }
}
