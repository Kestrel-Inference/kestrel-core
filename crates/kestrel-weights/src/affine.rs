// SPDX-License-Identifier: Apache-2.0

//! Canonical symmetric affine quantization used by the ABI v1.0 weight
//! contract: INT4 block-scaled (group size 32) and INT8 per-channel.

use crate::WeightError;
use crate::convert::{f16_bits_to_f32, f32_to_f16_bits};

/// Elements per scale group for the canonical INT4 layout.
pub const W4_GROUP_SIZE: u64 = 32;
const W4_MAX_ABS_CODE: f32 = 7.0;
const W4_MIN_CODE: i8 = -8;
const W4_MAX_CODE: i8 = 7;
const W8_MAX_ABS_CODE: f32 = 127.0;
const W8_MIN_CODE: i8 = -127;
const W8_MAX_CODE: i8 = 127;

fn checked_usize(value: u64, what: &str) -> Result<usize, WeightError> {
    usize::try_from(value)
        .map_err(|_| WeightError::Shape(format!("{what} exceeds addressable memory")))
}

fn checked_elements(rows: u64, cols: u64) -> Result<usize, WeightError> {
    let numel = rows
        .checked_mul(cols)
        .ok_or_else(|| WeightError::Shape("weight element count overflows u64".to_string()))?;
    checked_usize(numel, "weight element count")
}

fn require_finite(values: &[f32], context: &str) -> Result<(), WeightError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(WeightError::Conversion(format!(
            "{context}: cannot quantize non-finite values"
        )));
    }
    Ok(())
}

fn quantized_code_with(value: f32, scale: f32, min: i8, max: i8, round: fn(f32) -> f32) -> i8 {
    if scale == 0.0 {
        return 0;
    }
    round(value / scale).clamp(f32::from(min), f32::from(max)) as i8
}

fn quantized_code(value: f32, scale: f32, min: i8, max: i8) -> i8 {
    quantized_code_with(value, scale, min, max, f32::round)
}

/// Quantizes `value / scale` with ties-to-even rounding and clamps to
/// `[min, max]`. A zero scale produces a zero code.
pub fn quantized_code_ties_even(value: f32, scale: f32, min: i8, max: i8) -> i8 {
    quantized_code_with(value, scale, min, max, f32::round_ties_even)
}

fn scale_to_f16(scale: f32, context: &str) -> Result<(u16, f32), WeightError> {
    let bits = f32_to_f16_bits(scale);
    let rounded = f16_bits_to_f32(bits);
    if !rounded.is_finite() {
        return Err(WeightError::Conversion(format!(
            "{context}: scale {scale} exceeds binary16 range"
        )));
    }
    Ok((bits, rounded))
}

/// Quantizes row-major `[rows, cols]` f32 values to canonical INT4 group-32
/// symmetric block-scaled storage. Returns `(packed_data, f16_scales)` bytes.
pub fn quantize_w4_group32(
    values: &[f32],
    rows: u64,
    cols: u64,
    context: &str,
) -> Result<(Vec<u8>, Vec<u8>), WeightError> {
    if cols == 0 || !cols.is_multiple_of(W4_GROUP_SIZE) {
        return Err(WeightError::Shape(format!(
            "{context}: INT4 group-32 weight columns {cols} must be positive and divisible by {W4_GROUP_SIZE}"
        )));
    }
    if checked_elements(rows, cols)? != values.len() {
        return Err(WeightError::Shape(format!(
            "{context}: value count {} does not match shape [{rows}, {cols}]",
            values.len()
        )));
    }
    require_finite(values, context)?;
    let data_len = checked_usize(
        rows.checked_mul(cols)
            .and_then(|numel| numel.checked_div(2))
            .ok_or_else(|| WeightError::Shape("packed INT4 byte length overflows".to_string()))?,
        "packed INT4 data",
    )?;
    let scale_count = rows
        .checked_mul(cols / W4_GROUP_SIZE)
        .ok_or_else(|| WeightError::Shape("INT4 scale count overflows".to_string()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(data_len)
        .map_err(|_| WeightError::Shape("failed to allocate packed INT4 data".to_string()))?;
    data.resize(data_len, 0);
    let mut scales = Vec::new();
    scales
        .try_reserve_exact(checked_usize(scale_count, "INT4 scale count")? * 2)
        .map_err(|_| WeightError::Shape("failed to allocate INT4 scales".to_string()))?;

    let cols_usize = checked_usize(cols, "columns")?;
    let group_size = checked_usize(W4_GROUP_SIZE, "W4 group size")?;
    let groups_per_row = cols_usize / group_size;
    let mut data_pos = 0usize;
    for row in 0..checked_usize(rows, "rows")? {
        let row_start = row * cols_usize;
        for group in 0..groups_per_row {
            let group_start = row_start + group * group_size;
            let chunk = &values[group_start..group_start + group_size];
            let max_abs = chunk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let (scale_bits, scale) = scale_to_f16(max_abs / W4_MAX_ABS_CODE, context)?;
            scales.extend_from_slice(&scale_bits.to_le_bytes());
            for pair in 0..(group_size / 2) {
                let mut byte = 0u8;
                for half in 0..2 {
                    let value = chunk[pair * 2 + half];
                    let code = quantized_code(value, scale, W4_MIN_CODE, W4_MAX_CODE);
                    byte |= ((code.cast_unsigned()) & 0x0f) << (half * 4);
                }
                data[data_pos] = byte;
                data_pos += 1;
            }
        }
    }
    Ok((data, scales))
}

/// Dequantizes canonical INT4 group-32 storage back to row-major f32 values.
pub fn dequantize_w4_group32(
    data: &[u8],
    scales: &[u8],
    rows: u64,
    cols: u64,
) -> Result<Vec<f32>, WeightError> {
    if cols == 0 || !cols.is_multiple_of(W4_GROUP_SIZE) {
        return Err(WeightError::Shape(format!(
            "dequantize INT4: columns {cols} must be positive and divisible by {W4_GROUP_SIZE}"
        )));
    }
    let numel = checked_elements(rows, cols)?;
    let groups = rows
        .checked_mul(cols / W4_GROUP_SIZE)
        .ok_or_else(|| WeightError::Shape("INT4 group count overflows".to_string()))?;
    let scale_bytes = checked_usize(groups, "INT4 group count")?
        .checked_mul(2)
        .ok_or_else(|| WeightError::Shape("INT4 scale bytes overflow".to_string()))?;
    if data.len() != numel / 2 {
        return Err(WeightError::Conversion(format!(
            "dequantize INT4: packed data has {} bytes, expected {}",
            data.len(),
            numel / 2
        )));
    }
    if scales.len() != scale_bytes {
        return Err(WeightError::Conversion(format!(
            "dequantize INT4: scales have {} bytes, expected {scale_bytes}",
            scales.len()
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(numel)
        .map_err(|_| WeightError::Shape("failed to allocate INT4 dequant output".to_string()))?;
    let cols_usize = checked_usize(cols, "columns")?;
    let group_size = checked_usize(W4_GROUP_SIZE, "W4 group size")?;
    let mut byte_pos = 0usize;
    let mut scale_pos = 0usize;
    for _row in 0..checked_usize(rows, "rows")? {
        let mut written = 0usize;
        while written < cols_usize {
            let bits = u16::from_le_bytes([scales[scale_pos], scales[scale_pos + 1]]);
            scale_pos += 2;
            let scale = f16_bits_to_f32(bits);
            for _pair in 0..(group_size / 2) {
                let byte = data[byte_pos];
                byte_pos += 1;
                for half in 0..2 {
                    let nibble = (byte >> (half * 4)) & 0x0f;
                    let signed = ((nibble as i8) << 4) >> 4;
                    out.push(f32::from(signed) * scale);
                }
            }
            written += group_size;
        }
    }
    Ok(out)
}

/// Quantizes row-major `[rows, cols]` f32 values to canonical INT8 per-channel
/// symmetric storage. Returns `(int8_data, f16_scales)` bytes.
pub fn quantize_w8_per_channel(
    values: &[f32],
    rows: u64,
    cols: u64,
    context: &str,
) -> Result<(Vec<u8>, Vec<u8>), WeightError> {
    if rows == 0 || cols == 0 {
        return Err(WeightError::Shape(format!(
            "{context}: INT8 weight shape [{rows}, {cols}] must be positive"
        )));
    }
    if checked_elements(rows, cols)? != values.len() {
        return Err(WeightError::Shape(format!(
            "{context}: value count {} does not match shape [{rows}, {cols}]",
            values.len()
        )));
    }
    require_finite(values, context)?;
    let cols_usize = checked_usize(cols, "columns")?;
    let rows_usize = checked_usize(rows, "rows")?;
    let mut data = Vec::new();
    data.try_reserve_exact(values.len())
        .map_err(|_| WeightError::Shape("failed to allocate INT8 data".to_string()))?;
    let mut scales = Vec::new();
    scales
        .try_reserve_exact(rows_usize * 2)
        .map_err(|_| WeightError::Shape("failed to allocate INT8 scales".to_string()))?;
    for row in 0..rows_usize {
        let row_values = &values[row * cols_usize..(row + 1) * cols_usize];
        let max_abs = row_values.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let (scale_bits, scale) = scale_to_f16(max_abs / W8_MAX_ABS_CODE, context)?;
        scales.extend_from_slice(&scale_bits.to_le_bytes());
        for &value in row_values {
            let code = quantized_code(value, scale, W8_MIN_CODE, W8_MAX_CODE);
            data.push(code.cast_unsigned());
        }
    }
    Ok((data, scales))
}

/// Dequantizes canonical INT8 per-channel storage back to row-major f32 values.
pub fn dequantize_w8_per_channel(
    data: &[u8],
    scales: &[u8],
    rows: u64,
    cols: u64,
) -> Result<Vec<f32>, WeightError> {
    if rows == 0 || cols == 0 {
        return Err(WeightError::Shape(
            "dequantize INT8: dimensions must be positive".to_string(),
        ));
    }
    let numel = checked_elements(rows, cols)?;
    let rows_usize = checked_usize(rows, "rows")?;
    let cols_usize = checked_usize(cols, "columns")?;
    if data.len() != numel {
        return Err(WeightError::Conversion(format!(
            "dequantize INT8: data has {} bytes, expected {numel}",
            data.len()
        )));
    }
    if scales.len() != rows_usize * 2 {
        return Err(WeightError::Conversion(format!(
            "dequantize INT8: scales have {} bytes, expected {}",
            scales.len(),
            rows_usize * 2
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(numel)
        .map_err(|_| WeightError::Shape("failed to allocate INT8 dequant output".to_string()))?;
    for row in 0..rows_usize {
        let bits = u16::from_le_bytes([scales[row * 2], scales[row * 2 + 1]]);
        let scale = f16_bits_to_f32(bits);
        for &byte in &data[row * cols_usize..(row + 1) * cols_usize] {
            out.push(f32::from(byte as i8) * scale);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w4_group32_roundtrip_error_is_bounded_and_layout_is_little_nibble_first() {
        let mut values = vec![0.0f32; 32];
        values[0] = 1.0;
        values[1] = -1.0;
        values[2] = 0.5;
        values[3] = -0.5;
        let (data, scales) = quantize_w4_group32(&values, 1, 32, "w4").expect("quantize");
        assert_eq!(data.len(), 16);
        assert_eq!(scales.len(), 2);
        let decoded = dequantize_w4_group32(&data, &scales, 1, 32).expect("dequantize");
        assert_eq!(decoded.len(), 32);
        let max_err = decoded[..8]
            .iter()
            .zip(&values[..8])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 0.08, "max_err={max_err}");
        assert_eq!(data[0] & 0x0f, 7);
        assert_eq!(data[0] >> 4, 0x09);
    }

    #[test]
    fn w4_group32_zero_group_dequantizes_to_zero() {
        let values = vec![0.0f32; 32];
        let (data, scales) = quantize_w4_group32(&values, 1, 32, "zeros").expect("quantize");
        assert!(scales.iter().all(|&b| b == 0));
        let decoded = dequantize_w4_group32(&data, &scales, 1, 32).expect("dequantize");
        assert!(decoded.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn w4_rejects_bad_shapes_non_finite_and_bad_lengths() {
        assert!(quantize_w4_group32(&[0.0; 16], 1, 16, "bad-cols").is_err());
        let mut values = vec![0.0f32; 32];
        values[0] = f32::NAN;
        assert!(quantize_w4_group32(&values, 1, 32, "nan").is_err());
        assert!(quantize_w4_group32(&[0.0; 31], 1, 32, "short").is_err());
        assert!(dequantize_w4_group32(&[0u8; 15], &[0u8; 2], 1, 32).is_err());
        assert!(dequantize_w4_group32(&[0u8; 16], &[0u8; 1], 1, 32).is_err());
    }

    #[test]
    fn w8_per_channel_roundtrip_and_layout() {
        let values: Vec<f32> = (0..16).map(|index| (index as f32 - 8.0) * 0.125).collect();
        let (data, scales) = quantize_w8_per_channel(&values, 2, 8, "w8").expect("quantize");
        assert_eq!(data.len(), 16);
        assert_eq!(scales.len(), 4);
        let decoded = dequantize_w8_per_channel(&data, &scales, 2, 8).expect("dequantize");
        let max_err = decoded
            .iter()
            .zip(&values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 0.006, "max_err={max_err}");
        assert_eq!(data[0], 0x81); // -127
        assert_eq!(data[7], 0xf0); // -16
        assert_eq!(data[15], 0x7f); // +127
    }

    #[test]
    fn w8_rejects_invalid_inputs() {
        assert!(quantize_w8_per_channel(&[], 0, 8, "empty").is_err());
        let mut values = vec![0.0f32; 8];
        values[3] = f32::INFINITY;
        assert!(quantize_w8_per_channel(&values, 1, 8, "inf").is_err());
        assert!(quantize_w8_per_channel(&[0.0; 7], 1, 8, "short").is_err());
        assert!(dequantize_w8_per_channel(&[0u8; 8], &[0u8; 1], 1, 8).is_err());
    }

    #[test]
    fn scale_overflow_is_rejected() {
        let values = vec![1.0e9f32; 32];
        assert!(quantize_w4_group32(&values, 1, 32, "huge").is_err());
    }
}
