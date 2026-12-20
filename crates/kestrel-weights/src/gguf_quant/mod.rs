// SPDX-License-Identifier: Apache-2.0

mod classical;
mod iq1_quants;
mod iq2_quants;
mod iq3_quants;
mod iq_grids;
mod iq_quants;
mod k_quants;

use crate::WeightError;
use crate::convert::f16_bits_to_f32;

const F32_BYTES: u64 = 4;
const QK4_BLOCK_ELEMENTS: usize = 32;
const QK_K_BLOCK_ELEMENTS: usize = 256;

const Q4_0_BLOCK_BYTES: usize = 18;
const Q4_1_BLOCK_BYTES: usize = 20;
const Q5_0_BLOCK_BYTES: usize = 22;
const Q5_1_BLOCK_BYTES: usize = 24;
const Q8_0_BLOCK_BYTES: usize = 34;
const Q8_1_BLOCK_BYTES: usize = 36;
const Q2_K_BLOCK_BYTES: usize = 84;
const Q3_K_BLOCK_BYTES: usize = 110;
const Q4_K_BLOCK_BYTES: usize = 144;
const Q5_K_BLOCK_BYTES: usize = 176;
const Q6_K_BLOCK_BYTES: usize = 210;
const Q8_K_BLOCK_BYTES: usize = 292;
const IQ4_NL_BLOCK_BYTES: usize = 18;
const IQ4_XS_BLOCK_BYTES: usize = 136;
const IQ1_S_BLOCK_BYTES: usize = 66;
const IQ1_M_BLOCK_BYTES: usize = 56;
const IQ2_XXS_BLOCK_BYTES: usize = 66;
const IQ2_XS_BLOCK_BYTES: usize = 74;
const IQ2_S_BLOCK_BYTES: usize = 82;
const IQ3_XXS_BLOCK_BYTES: usize = 98;
const IQ3_S_BLOCK_BYTES: usize = 110;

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
const GGML_TYPE_IQ1_M: u32 = 29;

/// Native GGML block quantization descriptors decoded directly from stored
/// block bytes without expanding a whole matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    non_camel_case_types,
    reason = "Keep quantization names aligned with the wire format"
)]
pub enum GgufQuantType {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ4_NL,
    IQ4_XS,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
}

impl GgufQuantType {
    pub const fn from_ggml_type(ggml_type: u32) -> Option<Self> {
        match ggml_type {
            GGML_TYPE_Q4_0 => Some(Self::Q4_0),
            GGML_TYPE_Q4_1 => Some(Self::Q4_1),
            GGML_TYPE_Q5_0 => Some(Self::Q5_0),
            GGML_TYPE_Q5_1 => Some(Self::Q5_1),
            GGML_TYPE_Q8_0 => Some(Self::Q8_0),
            GGML_TYPE_Q8_1 => Some(Self::Q8_1),
            GGML_TYPE_Q2_K => Some(Self::Q2_K),
            GGML_TYPE_Q3_K => Some(Self::Q3_K),
            GGML_TYPE_Q4_K => Some(Self::Q4_K),
            GGML_TYPE_Q5_K => Some(Self::Q5_K),
            GGML_TYPE_Q6_K => Some(Self::Q6_K),
            GGML_TYPE_Q8_K => Some(Self::Q8_K),
            GGML_TYPE_IQ4_NL => Some(Self::IQ4_NL),
            GGML_TYPE_IQ4_XS => Some(Self::IQ4_XS),
            GGML_TYPE_IQ1_S => Some(Self::IQ1_S),
            GGML_TYPE_IQ1_M => Some(Self::IQ1_M),
            GGML_TYPE_IQ2_XXS => Some(Self::IQ2_XXS),
            GGML_TYPE_IQ2_XS => Some(Self::IQ2_XS),
            GGML_TYPE_IQ2_S => Some(Self::IQ2_S),
            GGML_TYPE_IQ3_XXS => Some(Self::IQ3_XXS),
            GGML_TYPE_IQ3_S => Some(Self::IQ3_S),
            _ => None,
        }
    }

    pub const fn ggml_type(self) -> u32 {
        match self {
            Self::Q4_0 => GGML_TYPE_Q4_0,
            Self::Q4_1 => GGML_TYPE_Q4_1,
            Self::Q5_0 => GGML_TYPE_Q5_0,
            Self::Q5_1 => GGML_TYPE_Q5_1,
            Self::Q8_0 => GGML_TYPE_Q8_0,
            Self::Q8_1 => GGML_TYPE_Q8_1,
            Self::Q2_K => GGML_TYPE_Q2_K,
            Self::Q3_K => GGML_TYPE_Q3_K,
            Self::Q4_K => GGML_TYPE_Q4_K,
            Self::Q5_K => GGML_TYPE_Q5_K,
            Self::Q6_K => GGML_TYPE_Q6_K,
            Self::Q8_K => GGML_TYPE_Q8_K,
            Self::IQ4_NL => GGML_TYPE_IQ4_NL,
            Self::IQ4_XS => GGML_TYPE_IQ4_XS,
            Self::IQ1_S => GGML_TYPE_IQ1_S,
            Self::IQ1_M => GGML_TYPE_IQ1_M,
            Self::IQ2_XXS => GGML_TYPE_IQ2_XXS,
            Self::IQ2_XS => GGML_TYPE_IQ2_XS,
            Self::IQ2_S => GGML_TYPE_IQ2_S,
            Self::IQ3_XXS => GGML_TYPE_IQ3_XXS,
            Self::IQ3_S => GGML_TYPE_IQ3_S,
        }
    }

    pub const fn block_elements(self) -> usize {
        match self {
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4_NL => QK4_BLOCK_ELEMENTS,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::Q8_K
            | Self::IQ4_XS
            | Self::IQ1_S
            | Self::IQ1_M
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ2_S
            | Self::IQ3_XXS
            | Self::IQ3_S => QK_K_BLOCK_ELEMENTS,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => Q4_0_BLOCK_BYTES,
            Self::Q4_1 => Q4_1_BLOCK_BYTES,
            Self::Q5_0 => Q5_0_BLOCK_BYTES,
            Self::Q5_1 => Q5_1_BLOCK_BYTES,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
            Self::Q8_1 => Q8_1_BLOCK_BYTES,
            Self::Q2_K => Q2_K_BLOCK_BYTES,
            Self::Q3_K => Q3_K_BLOCK_BYTES,
            Self::Q4_K => Q4_K_BLOCK_BYTES,
            Self::Q5_K => Q5_K_BLOCK_BYTES,
            Self::Q6_K => Q6_K_BLOCK_BYTES,
            Self::Q8_K => Q8_K_BLOCK_BYTES,
            Self::IQ4_NL => IQ4_NL_BLOCK_BYTES,
            Self::IQ4_XS => IQ4_XS_BLOCK_BYTES,
            Self::IQ1_S => IQ1_S_BLOCK_BYTES,
            Self::IQ1_M => IQ1_M_BLOCK_BYTES,
            Self::IQ2_XXS => IQ2_XXS_BLOCK_BYTES,
            Self::IQ2_XS => IQ2_XS_BLOCK_BYTES,
            Self::IQ2_S => IQ2_S_BLOCK_BYTES,
            Self::IQ3_XXS => IQ3_XXS_BLOCK_BYTES,
            Self::IQ3_S => IQ3_S_BLOCK_BYTES,
        }
    }

    /// Decodes one native block into `out[..block_elements]`.
    pub fn decode_block(self, block: &[u8], out: &mut [f32]) -> Result<(), GgufQuantError> {
        let expected_bytes = self.block_bytes();
        if block.len() != expected_bytes {
            return Err(GgufQuantError::BlockLength {
                quant: self,
                actual: block.len(),
                expected: expected_bytes,
            });
        }
        let expected_elements = self.block_elements();
        if out.len() != expected_elements {
            return Err(GgufQuantError::Length {
                quant: self,
                what: "out",
                actual: out.len(),
                expected: expected_elements,
            });
        }
        decode_block_values(self, block, out)?;
        Ok(())
    }

    /// Dot product of one native block with `x`, decoded directly from the
    /// block bytes without expanding a whole matrix.
    pub fn dot_block(self, block: &[u8], x: &[f32]) -> Result<f32, GgufQuantError> {
        let elements = self.block_elements();
        if x.len() != elements {
            return Err(GgufQuantError::Length {
                quant: self,
                what: "x",
                actual: x.len(),
                expected: elements,
            });
        }
        let mut decoded = [0.0f32; QK_K_BLOCK_ELEMENTS];
        self.decode_block(block, &mut decoded[..elements])?;
        Ok(dot_decoded(&decoded[..elements], x))
    }

    /// Dot product of one native row of blocks with `x`; the row byte length
    /// must match `x.len()` in whole blocks.
    pub fn dot_row(self, row: &[u8], x: &[f32]) -> Result<f32, GgufQuantError> {
        let block_elements = self.block_elements();
        if x.is_empty() || !x.len().is_multiple_of(block_elements) {
            return Err(GgufQuantError::Unaligned {
                quant: self,
                what: "x",
                actual: x.len(),
                block_len: block_elements,
            });
        }
        let block_bytes = self.block_bytes();
        let blocks = x.len() / block_elements;
        let expected_bytes = blocks
            .checked_mul(block_bytes)
            .ok_or(GgufQuantError::Overflow {
                quant: self,
                what: "row bytes",
            })?;
        if row.len() != expected_bytes {
            return Err(GgufQuantError::Length {
                quant: self,
                what: "row bytes",
                actual: row.len(),
                expected: expected_bytes,
            });
        }
        let mut decoded = [0.0f32; QK_K_BLOCK_ELEMENTS];
        let mut acc = 0.0f32;
        for (block, x_block) in row
            .chunks_exact(block_bytes)
            .zip(x.chunks_exact(block_elements))
        {
            decode_block_values(self, block, &mut decoded[..block_elements])?;
            for (&value, &x_value) in decoded[..block_elements].iter().zip(x_block) {
                acc += value * x_value;
            }
        }
        Ok(acc)
    }
}

/// Errors returned by native GGUF block decode and dot helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum GgufQuantError {
    #[error("invalid {quant:?} block byte length {actual}; expected {expected}")]
    BlockLength {
        quant: GgufQuantType,
        actual: usize,
        expected: usize,
    },
    #[error("{quant:?} {what} length {actual} must be a positive multiple of {block_len}")]
    Unaligned {
        quant: GgufQuantType,
        what: &'static str,
        actual: usize,
        block_len: usize,
    },
    #[error("{quant:?} {what} length {actual} does not match expected {expected}")]
    Length {
        quant: GgufQuantType,
        what: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error("{quant:?} {what} length overflows usize")]
    Overflow {
        quant: GgufQuantType,
        what: &'static str,
    },
}

fn block_ref<const N: usize>(
    quant: GgufQuantType,
    block: &[u8],
) -> Result<&[u8; N], GgufQuantError> {
    block.try_into().map_err(|_| GgufQuantError::BlockLength {
        quant,
        actual: block.len(),
        expected: N,
    })
}

fn output_mut<const N: usize>(
    quant: GgufQuantType,
    out: &mut [f32],
) -> Result<&mut [f32; N], GgufQuantError> {
    let actual = out.len();
    out.try_into().map_err(|_| GgufQuantError::Length {
        quant,
        what: "out",
        actual,
        expected: N,
    })
}

fn decode_block_values(
    quant: GgufQuantType,
    block: &[u8],
    out: &mut [f32],
) -> Result<(), GgufQuantError> {
    match quant {
        GgufQuantType::Q4_0 => {
            classical::decode_q4_0(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q4_1 => {
            classical::decode_q4_1(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q5_0 => {
            classical::decode_q5_0(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q5_1 => {
            classical::decode_q5_1(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q8_0 => {
            classical::decode_q8_0(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q8_1 => {
            classical::decode_q8_1(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q2_K => {
            k_quants::decode_q2_k(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q3_K => {
            k_quants::decode_q3_k(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q4_K => {
            k_quants::decode_q4_k(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q5_K => {
            k_quants::decode_q5_k(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q6_K => {
            k_quants::decode_q6_k(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::Q8_K => {
            k_quants::decode_q8_k(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::IQ4_NL => {
            iq_quants::decode_iq4_nl(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::IQ4_XS => {
            iq_quants::decode_iq4_xs(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::IQ1_S => {
            iq1_quants::decode_iq1_s(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::IQ1_M => {
            iq1_quants::decode_iq1_m(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::IQ2_XXS => {
            iq2_quants::decode_iq2_xxs(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::IQ2_XS => {
            iq2_quants::decode_iq2_xs(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::IQ2_S => {
            iq2_quants::decode_iq2_s(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::IQ3_XXS => {
            iq3_quants::decode_iq3_xxs(block_ref(quant, block)?, output_mut(quant, out)?)
        }
        GgufQuantType::IQ3_S => {
            iq3_quants::decode_iq3_s(block_ref(quant, block)?, output_mut(quant, out)?)
        }
    }
    Ok(())
}

fn dot_decoded(values: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&value, &x_value) in values.iter().zip(x) {
        acc += value * x_value;
    }
    acc
}

pub(crate) fn dequantize_f32_le(
    quant: GgufQuantType,
    raw: &[u8],
    numel: u64,
    context: &str,
) -> Result<Vec<u8>, WeightError> {
    let block_elements = quant.block_elements();
    let block_elements_u64 = block_elements as u64;
    if !numel.is_multiple_of(block_elements_u64) {
        return Err(WeightError::Conversion(format!(
            "quantized tensor '{context}' element count {numel} is not divisible by block size {block_elements}"
        )));
    }
    let block_bytes = quant.block_bytes();
    let blocks = numel / block_elements_u64;
    let expected_raw = blocks.checked_mul(block_bytes as u64).ok_or_else(|| {
        WeightError::Conversion(format!(
            "quantized tensor '{context}' raw byte length overflows u64"
        ))
    })?;
    let raw_len = u64::try_from(raw.len()).map_err(|_| {
        WeightError::Conversion(format!(
            "quantized tensor '{context}' raw byte length exceeds u64"
        ))
    })?;
    if raw_len != expected_raw {
        return Err(WeightError::Conversion(format!(
            "quantized tensor '{context}' raw byte length {raw_len} does not match expected {expected_raw}"
        )));
    }
    let output_len = numel
        .checked_mul(F32_BYTES)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| {
            WeightError::Conversion(format!(
                "quantized tensor '{context}' output byte length exceeds addressable memory"
            ))
        })?;

    let mut out = Vec::with_capacity(output_len);
    let mut decoded = [0.0f32; QK_K_BLOCK_ELEMENTS];
    for block in raw.chunks_exact(block_bytes) {
        quant
            .decode_block(block, &mut decoded[..block_elements])
            .map_err(|error| {
                WeightError::Conversion(format!("quantized tensor '{context}': {error}"))
            })?;
        for &value in &decoded[..block_elements] {
            push_f32_le(&mut out, value);
        }
    }
    if out.len() != output_len {
        return Err(WeightError::Conversion(format!(
            "quantized tensor '{context}' dequantized byte length {} does not match expected {output_len}",
            out.len()
        )));
    }
    Ok(out)
}

pub(super) fn f16_at(low: u8, high: u8) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes([low, high]))
}

pub(super) fn push_f32_le(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Returns `(block_elements, block_bytes)` for a supported GGML quant type.
pub fn gguf_quant_block_info(ggml_type: u32) -> Option<(u64, u64)> {
    GgufQuantType::from_ggml_type(ggml_type)
        .map(|quant| (quant.block_elements() as u64, quant.block_bytes() as u64))
}

/// Dequantizes `numel` GGML-quantized elements to little-endian f32 bytes.
pub fn dequantize_gguf_quant_f32(
    ggml_type: u32,
    raw: &[u8],
    numel: u64,
    context: &str,
) -> Result<Vec<u8>, WeightError> {
    let quant =
        GgufQuantType::from_ggml_type(ggml_type).ok_or_else(|| WeightError::UnsupportedDtype {
            dtype: ggml_type,
            context: format!("{context} ggml type {ggml_type}"),
        })?;
    dequantize_f32_le(quant, raw, numel, context)
}
