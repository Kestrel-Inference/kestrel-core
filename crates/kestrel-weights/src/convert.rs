// SPDX-License-Identifier: Apache-2.0
use std::mem::size_of;

use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_INT8, KESTREL_DTYPE_INT32, KESTREL_DTYPE_INT64,
    KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_DTYPE_UINT64,
};

use crate::WeightError;
use crate::fp8::{decode_e4m3, decode_e5m2};

const CONTEXT_ENCODE: &str = "encode_f32_values";
const CONTEXT_DECODE: &str = "decode_to_f32";
const CONTEXT_CONVERT: &str = "convert_tensor_bytes";

const F32_SIGNIFICAND_BITS: u32 = 23;
const F32_EXP_BIAS: u16 = 127;
const F32_EXP_MASK: u32 = 0xff;
const F32_FRAC_MASK: u32 = 0x007f_ffff;
const F32_ABS_MASK: u32 = 0x7fff_ffff;
const F32_INF_BITS: u32 = 0x7f80_0000;
const F32_NAN_BASE_BITS: u32 = 0x7fc0_0000;

const F16_FRAC_BITS: u32 = 10;
const F16_FRAC_MASK: u32 = 0x03ff;
const F16_EXP_MASK: u32 = 0x1f;
const F16_SIGN_MASK: u32 = 0x8000;
const F16_IMPLICIT_BIT: u32 = 1 << F16_FRAC_BITS;
const F16_EXP_BIAS: u16 = 15;
const F16_MAX_EXP: i32 = 15;
const F16_MIN_NORMAL_EXP: i32 = -14;
const F16_DISCARDED_BITS: u32 = F32_SIGNIFICAND_BITS - F16_FRAC_BITS;
const F16_INF_BITS: u16 = 0x7c00;
const F16_QUIET_NAN_BITS: u16 = 0x7e00;

const BF16_QUIET_NAN_BIT: u16 = 0x0040;
const BF16_ROUND_BIAS: u32 = 0x7fff;

pub fn dtype_size_bytes(dtype: u32) -> Option<usize> {
    match dtype {
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_INT32 | KESTREL_DTYPE_UINT32 => Some(size_of::<u32>()),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Some(size_of::<u16>()),
        KESTREL_DTYPE_FP8_E4M3
        | KESTREL_DTYPE_FP8_E5M2
        | KESTREL_DTYPE_INT8
        | KESTREL_DTYPE_UINT8 => Some(size_of::<u8>()),
        KESTREL_DTYPE_INT64 | KESTREL_DTYPE_UINT64 => Some(size_of::<u64>()),
        _ => None,
    }
}

pub(crate) fn supported_convert_size(dtype: u32, context: &str) -> Result<usize, WeightError> {
    match dtype {
        KESTREL_DTYPE_F32 => Ok(size_of::<f32>()),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Ok(size_of::<u16>()),
        _ => Err(WeightError::UnsupportedDtype {
            dtype,
            context: context.to_string(),
        }),
    }
}

fn decode_elem_size(dtype: u32, context: &str) -> Result<usize, WeightError> {
    match dtype {
        KESTREL_DTYPE_F32 => Ok(size_of::<f32>()),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Ok(size_of::<u16>()),
        KESTREL_DTYPE_FP8_E4M3 | KESTREL_DTYPE_FP8_E5M2 => Ok(size_of::<u8>()),
        _ => Err(WeightError::UnsupportedDtype {
            dtype,
            context: context.to_string(),
        }),
    }
}

pub fn encode_f32_values(values: &[f32], dtype: u32) -> Result<Vec<u8>, WeightError> {
    let elem_size = supported_convert_size(dtype, CONTEXT_ENCODE)?;
    let capacity = values.len().checked_mul(elem_size).ok_or_else(|| {
        WeightError::Conversion("encoded byte length overflows usize".to_string())
    })?;
    let mut out = Vec::with_capacity(capacity);
    match dtype {
        KESTREL_DTYPE_F32 => {
            for &value in values {
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
        KESTREL_DTYPE_F16 => {
            for &value in values {
                out.extend_from_slice(&f32_to_f16_bits(value).to_ne_bytes());
            }
        }
        KESTREL_DTYPE_BF16 => {
            for &value in values {
                out.extend_from_slice(&f32_to_bf16_bits(value).to_ne_bytes());
            }
        }
        _ => {
            return Err(WeightError::UnsupportedDtype {
                dtype,
                context: CONTEXT_ENCODE.to_string(),
            });
        }
    }
    Ok(out)
}

/// Appends little-endian f32 bytes converted to `dtype` into `out` without an
/// intermediate f32 vector allocation.
pub fn append_f32_le_bytes_to_dtype(
    values_le: &[u8],
    dtype: u32,
    out: &mut Vec<u8>,
) -> Result<(), WeightError> {
    let _ = supported_convert_size(dtype, CONTEXT_ENCODE)?;
    if !values_le.len().is_multiple_of(4) {
        return Err(WeightError::Conversion(format!(
            "f32 input byte length {} is not a multiple of 4",
            values_le.len()
        )));
    }
    let count = values_le.len() / 4;
    match dtype {
        KESTREL_DTYPE_F32 => {
            out.extend_from_slice(values_le);
        }
        KESTREL_DTYPE_F16 => {
            if let Some(extra) = count.checked_mul(2) {
                out.reserve(extra);
            }
            for chunk in values_le.as_chunks::<4>().0 {
                let value = f32::from_le_bytes(*chunk);
                out.extend_from_slice(&f32_to_f16_bits(value).to_ne_bytes());
            }
        }
        KESTREL_DTYPE_BF16 => {
            if let Some(extra) = count.checked_mul(2) {
                out.reserve(extra);
            }
            for chunk in values_le.as_chunks::<4>().0 {
                let value = f32::from_le_bytes(*chunk);
                out.extend_from_slice(&f32_to_bf16_bits(value).to_ne_bytes());
            }
        }
        _ => {
            return Err(WeightError::UnsupportedDtype {
                dtype,
                context: CONTEXT_ENCODE.to_string(),
            });
        }
    }
    Ok(())
}

pub fn decode_to_f32(bytes: &[u8], dtype: u32) -> Result<Vec<f32>, WeightError> {
    let elem_size = decode_elem_size(dtype, CONTEXT_DECODE)?;
    if !bytes.len().is_multiple_of(elem_size) {
        return Err(WeightError::Conversion(format!(
            "byte length {} is not a multiple of dtype {dtype} element size {elem_size}",
            bytes.len()
        )));
    }
    let mut values = Vec::with_capacity(bytes.len() / elem_size);
    match dtype {
        KESTREL_DTYPE_F32 => {
            for chunk in bytes.chunks_exact(elem_size) {
                values.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        KESTREL_DTYPE_F16 => {
            for chunk in bytes.chunks_exact(elem_size) {
                let bits = u16::from_ne_bytes([chunk[0], chunk[1]]);
                values.push(f16_bits_to_f32(bits));
            }
        }
        KESTREL_DTYPE_BF16 => {
            for chunk in bytes.chunks_exact(elem_size) {
                let bits = u16::from_ne_bytes([chunk[0], chunk[1]]);
                values.push(f32::from_bits((bits as u32) << 16));
            }
        }
        KESTREL_DTYPE_FP8_E4M3 => {
            for chunk in bytes.chunks_exact(elem_size) {
                values.push(decode_e4m3(chunk[0]));
            }
        }
        KESTREL_DTYPE_FP8_E5M2 => {
            for chunk in bytes.chunks_exact(elem_size) {
                values.push(decode_e5m2(chunk[0]));
            }
        }
        _ => {
            return Err(WeightError::UnsupportedDtype {
                dtype,
                context: CONTEXT_DECODE.to_string(),
            });
        }
    }
    Ok(values)
}

pub fn convert_tensor_bytes(
    src: &[u8],
    src_dtype: u32,
    dst_dtype: u32,
) -> Result<Vec<u8>, WeightError> {
    let src_size = decode_elem_size(src_dtype, CONTEXT_CONVERT)?;
    if !src.len().is_multiple_of(src_size) {
        return Err(WeightError::Conversion(format!(
            "byte length {} is not a multiple of dtype {src_dtype} element size {src_size}",
            src.len()
        )));
    }
    if src_dtype == dst_dtype {
        return Ok(src.to_vec());
    }
    supported_convert_size(dst_dtype, CONTEXT_CONVERT)?;
    let values = decode_to_f32(src, src_dtype)?;
    encode_f32_values(&values, dst_dtype)
}

/// Rounds a checkpoint scalar to the kernel dtype. A nonzero scale or
/// multiplier cannot become an explicit zero during conversion.
pub fn checked_f32(value: f64) -> Option<f32> {
    let rounded = value as f32;
    (rounded.is_finite() && (value == 0.0 || rounded != 0.0)).then_some(rounded)
}

pub(crate) fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & F16_SIGN_MASK) as u16;
    let exp_bits = ((bits >> F32_SIGNIFICAND_BITS) & F32_EXP_MASK) as u16;
    let frac = bits & F32_FRAC_MASK;

    if u32::from(exp_bits) == F32_EXP_MASK {
        if frac == 0 {
            return sign | F16_INF_BITS;
        }
        let payload = (frac >> F16_DISCARDED_BITS) as u16;
        return sign | F16_QUIET_NAN_BITS | payload;
    }
    if exp_bits == 0 {
        return sign;
    }

    let unbiased_exp = i32::from(exp_bits) - i32::from(F32_EXP_BIAS);
    if unbiased_exp > F16_MAX_EXP {
        return sign | F16_INF_BITS;
    }
    let (prefix, significand, shift) = if unbiased_exp >= F16_MIN_NORMAL_EXP {
        let exponent = exp_bits - (F32_EXP_BIAS - F16_EXP_BIAS);
        (exponent << F16_FRAC_BITS, frac, F16_DISCARDED_BITS)
    } else {
        if unbiased_exp < F16_MIN_NORMAL_EXP - F16_FRAC_BITS as i32 - 1 {
            return sign;
        }
        (
            0,
            (1 << F32_SIGNIFICAND_BITS) | frac,
            (-unbiased_exp - 1) as u32,
        )
    };
    let mantissa = ((significand >> shift) & F16_FRAC_MASK) as u16;
    let halfway = 1u32 << (shift - 1);
    let remainder = significand & ((1u32 << shift) - 1);
    let increment = remainder > halfway || (remainder == halfway && mantissa & 1 != 0);
    // Adding after packing carries into the exponent at both normal boundaries.
    sign | ((prefix | mantissa) + u16::from(increment))
}

pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & F16_SIGN_MASK) << 16;
    let exp = ((bits as u32) >> F16_FRAC_BITS) & F16_EXP_MASK;
    let frac = (bits as u32) & F16_FRAC_MASK;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut mantissa = frac;
        let mut unbiased_exp = F16_MIN_NORMAL_EXP;
        while (mantissa & F16_IMPLICIT_BIT) == 0 {
            mantissa <<= 1;
            unbiased_exp -= 1;
        }
        let frac32 = (mantissa & F16_FRAC_MASK) << F16_DISCARDED_BITS;
        let exp32 = ((unbiased_exp + i32::from(F32_EXP_BIAS)) as u32) << F32_SIGNIFICAND_BITS;
        return f32::from_bits(sign | exp32 | frac32);
    }
    if exp == F16_EXP_MASK {
        if frac == 0 {
            return f32::from_bits(sign | F32_INF_BITS);
        }
        return f32::from_bits(sign | F32_NAN_BASE_BITS | (frac << F16_DISCARDED_BITS));
    }
    let exp32 = (exp + u32::from(F32_EXP_BIAS - F16_EXP_BIAS)) << F32_SIGNIFICAND_BITS;
    f32::from_bits(sign | exp32 | (frac << F16_DISCARDED_BITS))
}

fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let abs_bits = bits & F32_ABS_MASK;
    if abs_bits > F32_INF_BITS {
        return ((bits >> 16) as u16) | BF16_QUIET_NAN_BIT;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = BF16_ROUND_BIAS + lsb;
    ((bits + rounding_bias) >> 16) as u16
}
