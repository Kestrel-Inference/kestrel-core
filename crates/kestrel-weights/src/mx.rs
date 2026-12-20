// SPDX-License-Identifier: Apache-2.0

//! OCP MX block formats: MXFP4 (E2M1) and MXFP8 (E4M3/E5M2) with a shared
//! E8M0 block scale.
//!
//! Every block holds 32 elements: the E8M0 scale byte first, then the element
//! codes. MXFP4 packs two signed E2M1 nibbles per byte (low nibble for the even
//! element, high nibble for the odd element); MXFP8 stores one E4M3 or E5M2 byte
//! per element. Encoding accepts finite f32 values only, preserves signed zero,
//! picks the smallest E8M0 exponent that keeps the block maximum representable
//! (clamped to `2^-127..=2^127`; all-zero blocks use scale `2^0`), and rounds to
//! nearest-even. Decoding maps E8M0 `0xFF` to NaN and preserves signed zero.

use crate::fp8::{decode_e4m3, decode_e5m2};

pub const MX_BLOCK_ELEMENTS: usize = 32;

const SCALE_BYTES: usize = 1;
const FP4_BLOCK_BYTES: usize = SCALE_BYTES + MX_BLOCK_ELEMENTS / 2;
const FP8_BLOCK_BYTES: usize = SCALE_BYTES + MX_BLOCK_ELEMENTS;

const E8M0_BIAS: i32 = 127;
const E8M0_NAN_CODE: u8 = 0xFF;
const E8M0_ZERO_CODE: u8 = 0x00;
const F32_QUIET_NAN_BITS: u32 = 0x7fc0_0000;
const F32_E8M0_MIN_BITS: u32 = 0x0040_0000;

const NIBBLE_MASK: u8 = 0x0F;
const HIGH_NIBBLE_SHIFT: u32 = 4;
const E2M1_SIGN_MASK: u8 = 0x08;
const E2M1_MAGNITUDE_MASK: u8 = 0x07;
const E2M1_MAX_CODE: u8 = 0x07;
const E2M1_MAX: f64 = 6.0;
const E2M1_MAX_FLOOR_LOG2: i32 = 2;
const E2M1_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

const FP8_SIGN_MASK: u8 = 0x80;
const E4M3_MAX: f64 = 448.0;
const E4M3_MAX_FLOOR_LOG2: i32 = 8;
const E5M2_MAX: f64 = 57344.0;
const E5M2_MAX_FLOOR_LOG2: i32 = 15;

/// OCP MX block format variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MxFormat {
    /// MXFP4 with signed E2M1 elements and a shared E8M0 scale.
    MxFp4E2M1,
    /// MXFP8 with E4M3 elements and a shared E8M0 scale.
    MxFp8E4M3,
    /// MXFP8 with E5M2 elements and a shared E8M0 scale.
    MxFp8E5M2,
}

impl MxFormat {
    pub const fn block_elements(self) -> usize {
        MX_BLOCK_ELEMENTS
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::MxFp4E2M1 => FP4_BLOCK_BYTES,
            Self::MxFp8E4M3 | Self::MxFp8E5M2 => FP8_BLOCK_BYTES,
        }
    }

    /// Encodes one 32-element block into `out` (scale byte followed by codes).
    pub fn encode_block(self, values: &[f32], out: &mut [u8]) -> Result<(), MxError> {
        let elements = self.block_elements();
        if values.len() != elements {
            return Err(MxError::Length {
                format: self,
                what: "values",
                actual: values.len(),
                expected: elements,
            });
        }
        let expected_bytes = self.block_bytes();
        if out.len() != expected_bytes {
            return Err(MxError::BlockLength {
                format: self,
                actual: out.len(),
                expected: expected_bytes,
            });
        }
        if let Some(index) = values.iter().position(|value| !value.is_finite()) {
            return Err(MxError::NonFinite {
                format: self,
                index,
            });
        }
        encode_block_unchecked(self, values, out);
        Ok(())
    }

    /// Decodes one block into `out[..32]`.
    pub fn decode_block(self, block: &[u8], out: &mut [f32]) -> Result<(), MxError> {
        let expected_bytes = self.block_bytes();
        if block.len() != expected_bytes {
            return Err(MxError::BlockLength {
                format: self,
                actual: block.len(),
                expected: expected_bytes,
            });
        }
        let expected_values = self.block_elements();
        if out.len() != expected_values {
            return Err(MxError::Length {
                format: self,
                what: "out",
                actual: out.len(),
                expected: expected_values,
            });
        }
        decode_block_unchecked(self, block, out);
        Ok(())
    }

    /// Encodes a non-empty multiple of 32 finite f32 values to MX blocks.
    pub fn encode(self, values: &[f32]) -> Result<Vec<u8>, MxError> {
        let block_elements = self.block_elements();
        if values.is_empty() || !values.len().is_multiple_of(block_elements) {
            return Err(MxError::Unaligned {
                format: self,
                what: "values",
                actual: values.len(),
                block_len: block_elements,
            });
        }
        if let Some(index) = values.iter().position(|value| !value.is_finite()) {
            return Err(MxError::NonFinite {
                format: self,
                index,
            });
        }
        let block_bytes = self.block_bytes();
        let blocks = values.len() / block_elements;
        let total = blocks.checked_mul(block_bytes).ok_or(MxError::Overflow {
            format: self,
            what: "encoded bytes",
        })?;
        let mut out = vec![0u8; total];
        for (block_index, value_block) in values.chunks_exact(block_elements).enumerate() {
            let start = block_index * block_bytes;
            encode_block_unchecked(self, value_block, &mut out[start..start + block_bytes]);
        }
        Ok(out)
    }

    /// Decodes a non-empty multiple of encoded MX blocks back to f32 values.
    pub fn decode(self, bytes: &[u8]) -> Result<Vec<f32>, MxError> {
        let block_bytes = self.block_bytes();
        if bytes.is_empty() || !bytes.len().is_multiple_of(block_bytes) {
            return Err(MxError::Unaligned {
                format: self,
                what: "bytes",
                actual: bytes.len(),
                block_len: block_bytes,
            });
        }
        let block_elements = self.block_elements();
        let blocks = bytes.len() / block_bytes;
        let total = blocks
            .checked_mul(block_elements)
            .ok_or(MxError::Overflow {
                format: self,
                what: "decoded elements",
            })?;
        let mut out = vec![0.0f32; total];
        for (block_index, block) in bytes.chunks_exact(block_bytes).enumerate() {
            let start = block_index * block_elements;
            decode_block_unchecked(self, block, &mut out[start..start + block_elements]);
        }
        Ok(out)
    }

    /// Dot product of one block with `x`, decoded without matrix expansion.
    pub fn dot_block(self, block: &[u8], x: &[f32]) -> Result<f32, MxError> {
        let elements = self.block_elements();
        if x.len() != elements {
            return Err(MxError::Length {
                format: self,
                what: "x",
                actual: x.len(),
                expected: elements,
            });
        }
        let mut decoded = [0.0f32; MX_BLOCK_ELEMENTS];
        self.decode_block(block, &mut decoded)?;
        Ok(dot_decoded(&decoded, x))
    }

    /// Dot product of one row of MX blocks with `x`.
    pub fn dot_row(self, row: &[u8], x: &[f32]) -> Result<f32, MxError> {
        let block_elements = self.block_elements();
        if x.is_empty() || !x.len().is_multiple_of(block_elements) {
            return Err(MxError::Unaligned {
                format: self,
                what: "x",
                actual: x.len(),
                block_len: block_elements,
            });
        }
        let block_bytes = self.block_bytes();
        let blocks = x.len() / block_elements;
        let expected_bytes = blocks.checked_mul(block_bytes).ok_or(MxError::Overflow {
            format: self,
            what: "row bytes",
        })?;
        if row.len() != expected_bytes {
            return Err(MxError::Length {
                format: self,
                what: "row bytes",
                actual: row.len(),
                expected: expected_bytes,
            });
        }
        let mut decoded = [0.0f32; MX_BLOCK_ELEMENTS];
        let mut acc = 0.0f32;
        for (block, x_block) in row
            .chunks_exact(block_bytes)
            .zip(x.chunks_exact(block_elements))
        {
            decode_block_unchecked(self, block, &mut decoded);
            for (&value, &x_value) in decoded.iter().zip(x_block) {
                acc += value * x_value;
            }
        }
        Ok(acc)
    }
}

/// Errors returned by MX block encoding, decoding, and dot helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MxError {
    #[error("invalid {format:?} block byte length {actual}; expected {expected}")]
    BlockLength {
        format: MxFormat,
        actual: usize,
        expected: usize,
    },
    #[error("{format:?} {what} length {actual} must be a positive multiple of {block_len}")]
    Unaligned {
        format: MxFormat,
        what: &'static str,
        actual: usize,
        block_len: usize,
    },
    #[error("{format:?} {what} length {actual} does not match expected {expected}")]
    Length {
        format: MxFormat,
        what: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error("{format:?} {what} length overflows usize")]
    Overflow {
        format: MxFormat,
        what: &'static str,
    },
    #[error("{format:?} input value at index {index} is not finite")]
    NonFinite { format: MxFormat, index: usize },
}

#[derive(Clone, Copy)]
struct Fp8EncodeSpec {
    mantissa_bits: u32,
    bias: i32,
    max_finite_exp: i32,
    min_normal_value: f64,
    subnormal_step: f64,
    max_finite_value: f64,
    max_finite_code: u8,
}

const E4M3_ENCODE_SPEC: Fp8EncodeSpec = Fp8EncodeSpec {
    mantissa_bits: 3,
    bias: 7,
    max_finite_exp: 8,
    min_normal_value: 1.0 / 64.0,
    subnormal_step: 1.0 / 512.0,
    max_finite_value: E4M3_MAX,
    max_finite_code: 0x7E,
};

const E5M2_ENCODE_SPEC: Fp8EncodeSpec = Fp8EncodeSpec {
    mantissa_bits: 2,
    bias: 15,
    max_finite_exp: 15,
    min_normal_value: 1.0 / 16384.0,
    subnormal_step: 1.0 / 65536.0,
    max_finite_value: E5M2_MAX,
    max_finite_code: 0x7B,
};

fn encode_block_unchecked(format: MxFormat, values: &[f32], block: &mut [u8]) {
    let max_abs = values
        .iter()
        .fold(0.0f32, |acc, &value| acc.max(value.abs()));
    let scale_code = select_scale_code(format, max_abs);
    block[0] = scale_code;
    let exponent = i32::from(scale_code) - E8M0_BIAS;
    let inverse_scale = pow2_f64(-exponent);
    match format {
        MxFormat::MxFp4E2M1 => {
            let (pairs, _) = values.as_chunks::<2>();
            for (slot, pair) in block[1..].iter_mut().zip(pairs) {
                let low = encode_e2m1(pair[0], inverse_scale);
                let high = encode_e2m1(pair[1], inverse_scale);
                *slot = low | (high << HIGH_NIBBLE_SHIFT);
            }
        }
        MxFormat::MxFp8E4M3 => {
            for (slot, &value) in block[1..].iter_mut().zip(values) {
                *slot = encode_fp8(value, inverse_scale, E4M3_ENCODE_SPEC);
            }
        }
        MxFormat::MxFp8E5M2 => {
            for (slot, &value) in block[1..].iter_mut().zip(values) {
                *slot = encode_fp8(value, inverse_scale, E5M2_ENCODE_SPEC);
            }
        }
    }
}

fn decode_block_unchecked(format: MxFormat, block: &[u8], out: &mut [f32]) {
    let scale = decode_e8m0(block[0]);
    match format {
        MxFormat::MxFp4E2M1 => {
            let (pairs, _) = out.as_chunks_mut::<2>();
            for (pair, &byte) in pairs.iter_mut().zip(&block[1..]) {
                pair[0] = decode_e2m1(byte & NIBBLE_MASK) * scale;
                pair[1] = decode_e2m1(byte >> HIGH_NIBBLE_SHIFT) * scale;
            }
        }
        MxFormat::MxFp8E4M3 => {
            for (slot, &byte) in out.iter_mut().zip(&block[1..]) {
                *slot = decode_e4m3(byte) * scale;
            }
        }
        MxFormat::MxFp8E5M2 => {
            for (slot, &byte) in out.iter_mut().zip(&block[1..]) {
                *slot = decode_e5m2(byte) * scale;
            }
        }
    }
}

fn select_scale_code(format: MxFormat, max_abs: f32) -> u8 {
    if max_abs == 0.0 {
        return E8M0_BIAS as u8;
    }
    let (max_element, max_element_floor_log2) = match format {
        MxFormat::MxFp4E2M1 => (E2M1_MAX, E2M1_MAX_FLOOR_LOG2),
        MxFormat::MxFp8E4M3 => (E4M3_MAX, E4M3_MAX_FLOOR_LOG2),
        MxFormat::MxFp8E5M2 => (E5M2_MAX, E5M2_MAX_FLOOR_LOG2),
    };
    let mut exponent = floor_log2_f32(max_abs) - max_element_floor_log2;
    if f64::from(max_abs) * pow2_f64(-exponent) > max_element {
        exponent += 1;
    }
    let clamped = exponent.clamp(-E8M0_BIAS, E8M0_BIAS);
    (clamped + E8M0_BIAS) as u8
}

fn decode_e8m0(code: u8) -> f32 {
    if code == E8M0_NAN_CODE {
        return f32::from_bits(F32_QUIET_NAN_BITS);
    }
    if code == E8M0_ZERO_CODE {
        return f32::from_bits(F32_E8M0_MIN_BITS);
    }
    f32::from_bits(u32::from(code) << 23)
}

fn decode_e2m1(code: u8) -> f32 {
    let magnitude = E2M1_VALUES[usize::from(code & E2M1_MAGNITUDE_MASK)];
    if (code & E2M1_SIGN_MASK) != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn encode_e2m1(value: f32, inverse_scale: f64) -> u8 {
    let negative = value.is_sign_negative();
    let scaled = f64::from(value.abs()) * inverse_scale;
    let magnitude_code = nearest_e2m1_code(scaled);
    if negative {
        magnitude_code | E2M1_SIGN_MASK
    } else {
        magnitude_code
    }
}

fn nearest_e2m1_code(magnitude: f64) -> u8 {
    if magnitude >= E2M1_MAX {
        return E2M1_MAX_CODE;
    }
    let mut low_code = 0u8;
    let mut low_value = E2M1_VALUES[0];
    for (high_code, &high_value) in E2M1_VALUES.iter().enumerate().skip(1) {
        if magnitude <= f64::from(high_value) {
            let high_value = f64::from(high_value);
            let low_distance = magnitude - f64::from(low_value);
            let high_distance = high_value - magnitude;
            if high_distance < low_distance {
                return high_code as u8;
            }
            if low_distance < high_distance {
                return low_code;
            }
            return if high_code % 2 == 0 {
                high_code as u8
            } else {
                low_code
            };
        }
        low_code = high_code as u8;
        low_value = high_value;
    }
    E2M1_MAX_CODE
}

fn encode_fp8(value: f32, inverse_scale: f64, spec: Fp8EncodeSpec) -> u8 {
    let negative = value.is_sign_negative();
    let scaled = f64::from(value.abs()) * inverse_scale;
    let magnitude = encode_fp8_magnitude(scaled, spec);
    if negative {
        magnitude | FP8_SIGN_MASK
    } else {
        magnitude
    }
}

fn encode_fp8_magnitude(magnitude: f64, spec: Fp8EncodeSpec) -> u8 {
    if magnitude >= spec.max_finite_value {
        return spec.max_finite_code;
    }
    if magnitude <= 0.0 {
        return 0;
    }
    if magnitude < spec.min_normal_value {
        let units = round_half_even(magnitude / spec.subnormal_step);
        return units as u8;
    }
    let exponent = floor_log2_f64(magnitude);
    let step = pow2_f64(exponent - spec.mantissa_bits as i32);
    let units = round_half_even(magnitude / step);
    let base = 1u64 << spec.mantissa_bits;
    let (adjusted_exponent, significand) = if units >= base << 1 {
        (exponent + 1, base)
    } else {
        (exponent, units)
    };
    if adjusted_exponent > spec.max_finite_exp {
        return spec.max_finite_code;
    }
    let exp_field = (adjusted_exponent + spec.bias) as u32;
    let mantissa = (significand - base) as u32;
    ((exp_field << spec.mantissa_bits) | mantissa) as u8
}

fn floor_log2_f32(value: f32) -> i32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32;
    if exponent == 0 {
        let mantissa = bits & 0x007f_ffff;
        (31 - mantissa.leading_zeros() as i32) - 149
    } else {
        exponent - 127
    }
}

fn floor_log2_f64(value: f64) -> i32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    if exponent == 0 {
        let mantissa = bits & 0x000f_ffff_ffff_ffff;
        (63 - mantissa.leading_zeros() as i32) - 1074
    } else {
        exponent - 1023
    }
}

fn pow2_f64(exponent: i32) -> f64 {
    if (-1022..=1023).contains(&exponent) {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    } else if exponent < -1074 {
        0.0
    } else if exponent < -1022 {
        f64::from_bits(1u64 << (exponent + 1074))
    } else {
        f64::INFINITY
    }
}

fn round_half_even(value: f64) -> u64 {
    let floor = value.floor() as u64;
    let fraction = value - floor as f64;
    if fraction > 0.5 || (fraction == 0.5 && floor % 2 == 1) {
        floor + 1
    } else {
        floor
    }
}

fn dot_decoded(values: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&value, &x_value) in values.iter().zip(x) {
        acc += value * x_value;
    }
    acc
}
