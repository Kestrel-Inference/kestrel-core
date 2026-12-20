// SPDX-License-Identifier: Apache-2.0

//! NVFP4 (E2M1 codes with per-16-element FP8 E4M3 scales and a global scale)
//! helpers for block-scaled checkpoint tensors.
//!
//! Canonical payload layout for a `[rows, cols]` matrix (`cols % 16 == 0`):
//! - data bytes: `rows * cols / 2` raw row-major E2M1 nibbles, low nibble for
//!   the even column and high nibble for the odd column;
//! - scale bytes: `rows * (cols / 16)` E4M3FN scale bytes in row-major group
//!   order, optionally followed by a 4-byte little-endian F32 effective global
//!   scale for the self-contained canonical ABI layout;
//! - decoded weight `[r, c] = NVFP4_E2M1_LUT[nibble] *
//!   fp8_e4m3_to_f32(scale[r * (cols / 16) + c / 16]) * effective_global_scale`.

use crate::WeightError;
use crate::fp8::{f32_to_fp8_e4m3, fp8_e4m3_to_f32};

/// Elements per NVFP4 scale group.
pub const NVFP4_GROUP_SIZE: usize = 16;
/// Bytes of the trailing little-endian F32 effective global scale.
pub const NVFP4_GLOBAL_SCALE_BYTES: usize = 4;

/// Exact NVFP4 E2M1 4-bit code lookup table matching upstream Kestrel and SM70
/// kernels (`[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]`).
pub const NVFP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decodes one E2M1 code (low 4 bits used) from [`NVFP4_E2M1_LUT`].
#[inline]
pub const fn nvfp4_e2m1_to_f32(code: u8) -> f32 {
    NVFP4_E2M1_LUT[(code & 0x0F) as usize]
}

/// Effective global scale for Compressed-Tensors NVFP4:
/// `1.0 / weight_global_scale` when nonzero, else `1.0`.
#[inline]
pub fn nvfp4_effective_global_scale_ct(raw: f32) -> f32 {
    if raw != 0.0 { 1.0 / raw } else { 1.0 }
}

/// Effective global scale for ModelOpt NVFP4: direct `weight_scale_2`.
#[inline]
pub const fn nvfp4_effective_global_scale_modelopt(raw: f32) -> f32 {
    raw
}

fn conversion_error(message: impl Into<String>) -> WeightError {
    WeightError::Conversion(message.into())
}

/// Number of 16-element scale groups in a matrix with `cols` columns.
pub fn nvfp4_groups_per_row(cols: usize) -> Result<usize, WeightError> {
    if cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(conversion_error(format!(
            "NVFP4 requires positive cols divisible by {NVFP4_GROUP_SIZE}, got {cols}"
        )));
    }
    Ok(cols / NVFP4_GROUP_SIZE)
}

/// Exact raw code-byte length for `[rows, cols]` NVFP4 storage.
pub fn nvfp4_data_bytes(rows: usize, cols: usize) -> Result<usize, WeightError> {
    if rows == 0 {
        return Err(conversion_error("NVFP4 rows must be positive"));
    }
    let groups = nvfp4_groups_per_row(cols)?;
    let p = rows
        .checked_mul(groups)
        .ok_or_else(|| conversion_error("NVFP4 group count overflows"))?;
    p.checked_mul(NVFP4_GROUP_SIZE / 2)
        .ok_or_else(|| conversion_error("NVFP4 data byte length overflows"))
}

/// Exact E4M3 scale-byte length (without the canonical global-scale tail).
pub fn nvfp4_scales_bytes(rows: usize, cols: usize) -> Result<usize, WeightError> {
    if rows == 0 {
        return Err(conversion_error("NVFP4 rows must be positive"));
    }
    let groups = nvfp4_groups_per_row(cols)?;
    rows.checked_mul(groups)
        .ok_or_else(|| conversion_error("NVFP4 scale byte length overflows"))
}

/// Canonical scales source length: E4M3 scales plus trailing F32 global scale.
pub fn nvfp4_canonical_scales_bytes(rows: usize, cols: usize) -> Result<usize, WeightError> {
    nvfp4_scales_bytes(rows, cols)?
        .checked_add(NVFP4_GLOBAL_SCALE_BYTES)
        .ok_or_else(|| conversion_error("NVFP4 canonical scale byte length overflows"))
}

/// Splits a canonical scales buffer into `(e4m3_scales, effective_global_scale)`.
/// Requires a finite positive global scale.
pub fn split_nvfp4_scales_with_global(
    scales_with_global: &[u8],
) -> Result<(&[u8], f32), WeightError> {
    if scales_with_global.len() < NVFP4_GLOBAL_SCALE_BYTES {
        return Err(conversion_error(format!(
            "NVFP4 canonical scales buffer has {} bytes, needs trailing {NVFP4_GLOBAL_SCALE_BYTES}-byte global scale",
            scales_with_global.len()
        )));
    }
    let split = scales_with_global.len() - NVFP4_GLOBAL_SCALE_BYTES;
    let tail = &scales_with_global[split..];
    let global_scale = f32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
    if !global_scale.is_finite() || global_scale <= 0.0 {
        return Err(conversion_error(format!(
            "NVFP4 effective global scale {global_scale} must be finite and positive"
        )));
    }
    Ok((&scales_with_global[..split], global_scale))
}

/// Appends the trailing little-endian F32 effective global scale to E4M3
/// scales, producing canonical NVFP4 scales bytes.
pub fn nvfp4_scales_with_global(
    scales_e4m3: &[u8],
    global_scale: f32,
) -> Result<Vec<u8>, WeightError> {
    if !global_scale.is_finite() || global_scale <= 0.0 {
        return Err(conversion_error(format!(
            "NVFP4 effective global scale {global_scale} must be finite and positive"
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(scales_e4m3.len() + NVFP4_GLOBAL_SCALE_BYTES)
        .map_err(|_| conversion_error("failed to allocate NVFP4 scales"))?;
    out.extend_from_slice(scales_e4m3);
    out.extend_from_slice(&global_scale.to_le_bytes());
    Ok(out)
}

/// Dequantizes raw NVFP4 codes with E4M3 scales (no trailing global scale)
/// into row-major f32 values.
pub fn dequantize_nvfp4_f32(
    codes: &[u8],
    scales_e4m3: &[u8],
    rows: usize,
    cols: usize,
    effective_global_scale: f32,
) -> Result<Vec<f32>, WeightError> {
    let mut out = Vec::new();
    dequantize_nvfp4_rows_into(
        codes,
        scales_e4m3,
        rows,
        cols,
        0,
        rows,
        effective_global_scale,
        &mut out,
    )?;
    if out.len() != rows * cols {
        return Err(conversion_error("NVFP4 dequantized length mismatch"));
    }
    Ok(out)
}

/// Dequantizes a canonical NVFP4 payload (`scales` includes the trailing
/// little-endian global scale) into row-major f32 values.
pub fn dequantize_nvfp4_canonical_f32(
    codes: &[u8],
    scales_with_global: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, WeightError> {
    let (scales, global_scale) = split_nvfp4_scales_with_global(scales_with_global)?;
    dequantize_nvfp4_f32(codes, scales, rows, cols, global_scale)
}

/// Dequantizes a contiguous row range `[row_start, row_start + row_count)` of
/// a full `[total_rows, cols]` NVFP4 matrix into row-major f32 values.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub fn dequantize_nvfp4_rows_f32(
    codes: &[u8],
    scales_e4m3: &[u8],
    total_rows: usize,
    cols: usize,
    row_start: usize,
    row_count: usize,
    effective_global_scale: f32,
) -> Result<Vec<f32>, WeightError> {
    let mut out = Vec::new();
    dequantize_nvfp4_rows_into(
        codes,
        scales_e4m3,
        total_rows,
        cols,
        row_start,
        row_count,
        effective_global_scale,
        &mut out,
    )?;
    Ok(out)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
fn dequantize_nvfp4_rows_into(
    codes: &[u8],
    scales_e4m3: &[u8],
    total_rows: usize,
    cols: usize,
    row_start: usize,
    row_count: usize,
    effective_global_scale: f32,
    out: &mut Vec<f32>,
) -> Result<(), WeightError> {
    if !effective_global_scale.is_finite() || effective_global_scale <= 0.0 {
        return Err(conversion_error(format!(
            "NVFP4 effective global scale {effective_global_scale} must be finite and positive"
        )));
    }
    let groups_per_row = nvfp4_groups_per_row(cols)?;
    let row_code_bytes = cols / 2;
    let expected_codes = total_rows
        .checked_mul(row_code_bytes)
        .ok_or_else(|| conversion_error("NVFP4 code length overflows"))?;
    if codes.len() != expected_codes {
        return Err(conversion_error(format!(
            "NVFP4 codes length {} != expected {expected_codes} for [{total_rows}, {cols}]",
            codes.len()
        )));
    }
    let expected_scales = total_rows
        .checked_mul(groups_per_row)
        .ok_or_else(|| conversion_error("NVFP4 scale length overflows"))?;
    if scales_e4m3.len() != expected_scales {
        return Err(conversion_error(format!(
            "NVFP4 E4M3 scale length {} != expected {expected_scales} for [{total_rows}, {cols}]",
            scales_e4m3.len()
        )));
    }
    let row_end = row_start
        .checked_add(row_count)
        .ok_or_else(|| conversion_error("NVFP4 row range overflows"))?;
    if row_end > total_rows {
        return Err(conversion_error(format!(
            "NVFP4 row range {row_start}..{row_end} exceeds {total_rows} rows"
        )));
    }
    let add = row_count
        .checked_mul(cols)
        .ok_or_else(|| conversion_error("NVFP4 output element count overflows"))?;
    out.try_reserve_exact(add)
        .map_err(|_| conversion_error("failed to allocate NVFP4 output"))?;
    for row in row_start..row_end {
        let c_row = &codes[row * row_code_bytes..(row + 1) * row_code_bytes];
        let s_row = &scales_e4m3[row * groups_per_row..(row + 1) * groups_per_row];
        for (group, &scale_byte) in s_row.iter().enumerate() {
            let scale = fp8_e4m3_to_f32(scale_byte) * effective_global_scale;
            let byte_base = group * 8;
            for j in 0..8 {
                let byte = c_row[byte_base + j];
                out.push(NVFP4_E2M1_LUT[usize::from(byte & 0x0F)] * scale);
                out.push(NVFP4_E2M1_LUT[usize::from(byte >> 4)] * scale);
            }
        }
    }
    Ok(())
}

/// Computes `weight[row] . x` for an NVFP4 matrix without expanding the row.
pub fn nvfp4_row_dot_f32(
    codes: &[u8],
    scales_e4m3: &[u8],
    rows: usize,
    cols: usize,
    row: usize,
    effective_global_scale: f32,
    x: &[f32],
) -> Result<f32, WeightError> {
    if row >= rows {
        return Err(conversion_error(format!(
            "NVFP4 row {row} out of bounds for {rows} rows"
        )));
    }
    if x.len() != cols {
        return Err(conversion_error(format!(
            "NVFP4 dot input length {} does not match cols {cols}",
            x.len()
        )));
    }
    let groups_per_row = nvfp4_groups_per_row(cols)?;
    let row_code_bytes = cols / 2;
    let expected_codes = rows
        .checked_mul(row_code_bytes)
        .ok_or_else(|| conversion_error("NVFP4 code length overflows"))?;
    let expected_scales = rows
        .checked_mul(groups_per_row)
        .ok_or_else(|| conversion_error("NVFP4 scale length overflows"))?;
    if codes.len() != expected_codes || scales_e4m3.len() != expected_scales {
        return Err(conversion_error(format!(
            "NVFP4 payload length mismatch for [{rows}, {cols}]"
        )));
    }
    if !effective_global_scale.is_finite() || effective_global_scale <= 0.0 {
        return Err(conversion_error(format!(
            "NVFP4 effective global scale {effective_global_scale} must be finite and positive"
        )));
    }
    let c_row = &codes[row * row_code_bytes..(row + 1) * row_code_bytes];
    let s_row = &scales_e4m3[row * groups_per_row..(row + 1) * groups_per_row];
    let mut acc = 0.0f64;
    for (group, &scale_byte) in s_row.iter().enumerate() {
        let scale = f64::from(fp8_e4m3_to_f32(scale_byte) * effective_global_scale);
        let byte_base = group * 8;
        let x_base = group * NVFP4_GROUP_SIZE;
        for j in 0..8 {
            let byte = c_row[byte_base + j];
            let low = f64::from(NVFP4_E2M1_LUT[usize::from(byte & 0x0F)]);
            let high = f64::from(NVFP4_E2M1_LUT[usize::from(byte >> 4)]);
            acc += low * scale * f64::from(x[x_base + j * 2]);
            acc += high * scale * f64::from(x[x_base + j * 2 + 1]);
        }
    }
    Ok(acc as f32)
}

fn encode_e2m1_code(value: f32) -> u8 {
    let mut best_code = 0u8;
    let mut best_error = f32::INFINITY;
    for (code, &lut) in NVFP4_E2M1_LUT.iter().enumerate() {
        let error = (value - lut).abs();
        if error < best_error {
            best_error = error;
            best_code = code as u8;
        }
    }
    best_code
}

/// Quantizes row-major f32 values to canonical NVFP4 (`data` = raw nibbles,
/// `scales_with_global` = E4M3 group scales + trailing little-endian effective
/// global scale). Encoding is deterministic nearest-code for test fixtures and
/// conversions; it is not a calibration-quality NVFP4 quantizer.
pub fn quantize_nvfp4_canonical(
    values: &[f32],
    rows: usize,
    cols: usize,
    effective_global_scale: f32,
    context: &str,
) -> Result<(Vec<u8>, Vec<u8>), WeightError> {
    if !effective_global_scale.is_finite() || effective_global_scale <= 0.0 {
        return Err(conversion_error(format!(
            "{context}: NVFP4 effective global scale must be finite and positive"
        )));
    }
    let groups_per_row = nvfp4_groups_per_row(cols)?;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| conversion_error(format!("{context}: element count overflows")))?;
    if values.len() != expected {
        return Err(conversion_error(format!(
            "{context}: value count {} does not match shape [{rows}, {cols}]",
            values.len()
        )));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(conversion_error(format!(
            "{context}: cannot quantize non-finite values"
        )));
    }
    let data_len = nvfp4_data_bytes(rows, cols)?;
    let scale_len = nvfp4_scales_bytes(rows, cols)?;
    let mut data = Vec::new();
    data.try_reserve_exact(data_len)
        .map_err(|_| conversion_error(format!("{context}: failed to allocate NVFP4 data")))?;
    let mut scales = Vec::new();
    scales
        .try_reserve_exact(scale_len + NVFP4_GLOBAL_SCALE_BYTES)
        .map_err(|_| conversion_error(format!("{context}: failed to allocate NVFP4 scales")))?;
    for row in 0..rows {
        let row_values = &values[row * cols..(row + 1) * cols];
        for group in 0..groups_per_row {
            let group_values =
                &row_values[group * NVFP4_GROUP_SIZE..(group + 1) * NVFP4_GROUP_SIZE];
            let max_abs = group_values
                .iter()
                .fold(0.0f32, |acc, &value| acc.max(value.abs()));
            let scaled_max = max_abs / effective_global_scale;
            let mut scale_byte = if scaled_max == 0.0 {
                0
            } else {
                f32_to_fp8_e4m3(scaled_max / 6.0)
            };
            if scaled_max > 0.0 && (scale_byte & 0x7F) == 0 {
                scale_byte = 0x01;
            }
            scales.push(scale_byte);
            let scale = fp8_e4m3_to_f32(scale_byte) * effective_global_scale;
            for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                let low = if scale == 0.0 {
                    0
                } else {
                    encode_e2m1_code(group_values[pair * 2] / scale)
                };
                let high = if scale == 0.0 {
                    0
                } else {
                    encode_e2m1_code(group_values[pair * 2 + 1] / scale)
                };
                data.push(low | (high << 4));
            }
        }
    }
    scales.extend_from_slice(&effective_global_scale.to_le_bytes());
    Ok((data, scales))
}

/// Effective global scale stored in a canonical NVFP4 scale tail.
pub fn nvfp4_global_scale_from_canonical(scales_with_global: &[u8]) -> Result<f32, WeightError> {
    split_nvfp4_scales_with_global(scales_with_global).map(|(_, scale)| scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::{f32_to_fp8_e4m3, fp8_e4m3_to_f32};

    #[test]
    fn lut_and_e4m3_edge_codes_match_upstream_golden() {
        assert_eq!(NVFP4_E2M1_LUT[0], 0.0);
        assert_eq!(NVFP4_E2M1_LUT[1], 0.5);
        assert_eq!(NVFP4_E2M1_LUT[7], 6.0);
        assert_eq!(NVFP4_E2M1_LUT[8].to_bits(), (-0.0f32).to_bits());
        assert_eq!(NVFP4_E2M1_LUT[15], -6.0);
        for byte in 0u8..=255 {
            let value = fp8_e4m3_to_f32(byte);
            if (byte & 0x7F) == 0x7F {
                assert!(value.is_nan(), "0x{byte:02x}");
                assert_eq!(f32_to_fp8_e4m3(value) & 0x7F, 0x7F);
            } else {
                assert_eq!(f32_to_fp8_e4m3(value), byte, "roundtrip 0x{byte:02x}");
            }
        }
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3(-0.0), 0x80);
    }

    #[test]
    fn global_scale_ct_reciprocal_and_modelopt_direct() {
        assert_eq!(nvfp4_effective_global_scale_ct(0.5), 2.0);
        assert_eq!(nvfp4_effective_global_scale_ct(0.0), 1.0);
        assert_eq!(nvfp4_effective_global_scale_ct(-0.25), -4.0);
        assert_eq!(nvfp4_effective_global_scale_modelopt(0.125), 0.125);
    }

    #[test]
    fn group16_decode_matches_upstream_golden_vector() {
        // Same fixture as upstream pack_ops::tests::nvfp4_dequant_and_deinterleave_match_reference
        let mut codes = vec![0u8; 16];
        for byte in &mut codes[0..8] {
            *byte = 2u8 | (4u8 << 4); // 1.0, 2.0
        }
        for byte in &mut codes[8..16] {
            *byte = 7u8 | (10u8 << 4); // 6.0, -1.0
        }
        let scales = [0x38u8, 0x40u8]; // 1.0, 2.0
        let values = dequantize_nvfp4_f32(&codes, &scales, 2, 16, 0.5).expect("dequant");
        for c in 0..8 {
            assert_eq!(values[c * 2], 0.5);
            assert_eq!(values[c * 2 + 1], 1.0);
            assert_eq!(values[16 + c * 2], 6.0);
            assert_eq!(values[16 + c * 2 + 1], -1.0);
        }
        let canonical = nvfp4_scales_with_global(&scales, 0.5).expect("scales");
        assert_eq!(
            dequantize_nvfp4_canonical_f32(&codes, &canonical, 2, 16).expect("canonical"),
            values
        );
        let row_x = [1.0f32; 16];
        let dot = nvfp4_row_dot_f32(&codes, &scales, 2, 16, 0, 0.5, &row_x).expect("dot");
        let expected: f32 = values[..16].iter().sum();
        assert!((dot - expected).abs() < 1e-5);
    }

    #[test]
    fn rejects_invalid_lengths_and_global_scales() {
        let codes = vec![0u8; 32];
        let scales = vec![0x38u8; 2];
        assert!(dequantize_nvfp4_f32(&codes[..31], &scales, 2, 16, 1.0).is_err());
        assert!(dequantize_nvfp4_f32(&codes, &scales[..1], 2, 16, 1.0).is_err());
        assert!(dequantize_nvfp4_f32(&codes, &scales, 2, 16, 0.0).is_err());
        assert!(dequantize_nvfp4_f32(&codes, &scales, 2, 16, f32::NAN).is_err());
        assert!(split_nvfp4_scales_with_global(&[0; 4]).is_err());
        let mut bad = nvfp4_scales_with_global(&scales, 1.0).expect("scales");
        let end = bad.len();
        bad[end - 4..].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(split_nvfp4_scales_with_global(&bad).is_err());
    }

    #[test]
    fn canonical_quantize_roundtrips_through_decode() {
        let values: Vec<f32> = (0..2 * 32)
            .map(|index| ((index % 13) as f32 - 6.0) * 0.25)
            .collect();
        let (codes, scales) =
            quantize_nvfp4_canonical(&values, 2, 32, 0.5, "test").expect("quantize");
        assert_eq!(codes.len(), 32);
        assert_eq!(scales.len(), 4 + 4);
        let decoded = dequantize_nvfp4_canonical_f32(&codes, &scales, 2, 32).expect("decode");
        assert!(decoded.iter().all(|value| value.is_finite()));
        let max_err = decoded
            .iter()
            .zip(&values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1.0, "max_err={max_err}");
    }
}
