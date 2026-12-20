// SPDX-License-Identifier: Apache-2.0

//! Block-scaled FP8 (E4M3/E5M2) helpers matching upstream Kestrel
//! `hf_fp8.rs` / `pack_ops.rs`: block-size inference and dequantization with
//! FP32 `weight_scale_inv` / `weight_scale` tiles.

use crate::WeightError;
use crate::fp8::{fp8_e4m3_to_f32, fp8_e5m2_to_f32};

fn conversion_error(message: impl Into<String>) -> WeightError {
    WeightError::Conversion(message.into())
}

/// Infers the FP8 quantization block size along an axis of length `dim` with
/// `s_dim` scale tiles. Prefers standard power-of-two block sizes matching
/// `ceil(dim / block) == s_dim` and falls back to `max(ceil(dim / s_dim), 1)`.
#[inline]
pub fn infer_fp8_block_size(dim: usize, s_dim: usize) -> usize {
    if dim == 0 {
        return 1;
    }
    if s_dim <= 1 {
        return dim;
    }
    for candidate in [128usize, 64, 32, 16, 256] {
        if dim.div_ceil(candidate) == s_dim {
            return candidate;
        }
    }
    dim.div_ceil(s_dim).max(1)
}

/// Normalizes a 2D `[s_rows, s_cols]`, 1D `[s_rows]`, or scalar `[]` FP8 scale
/// shape into `(s_rows, s_cols)`.
pub fn fp8_scale_dims(shape: &[u64]) -> Option<(usize, usize)> {
    match shape {
        [rows, cols] => Some((usize::try_from(*rows).ok()?, usize::try_from(*cols).ok()?)),
        [rows] => Some((usize::try_from(*rows).ok()?, 1)),
        [] => Some((1, 1)),
        _ => None,
    }
}

/// Converts a scale tensor's raw dtype bytes to little-endian FP32 bytes
/// (supports F32/F16/BF16/FP8 source dtypes).
pub fn fp8_scale_bytes_to_f32(
    value_bytes: &[u8],
    scale_dtype: u32,
) -> Result<Vec<u8>, WeightError> {
    let values = crate::decode_to_f32(value_bytes, scale_dtype)?;
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(out)
}

fn parse_scale_bytes(
    scale_inv_f32_le: &[u8],
    s_rows: usize,
    s_cols: usize,
) -> Result<Vec<f32>, WeightError> {
    let expected = s_rows
        .checked_mul(s_cols)
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| conversion_error("FP8 scale byte length overflows"))?;
    if scale_inv_f32_le.len() != expected {
        return Err(conversion_error(format!(
            "FP8 scale buffer has {} bytes, expected {expected} for [{s_rows}, {s_cols}] F32",
            scale_inv_f32_le.len()
        )));
    }
    let mut scales = Vec::with_capacity(s_rows * s_cols);
    for chunk in scale_inv_f32_le.as_chunks::<4>().0 {
        scales.push(f32::from_le_bytes(*chunk));
    }
    Ok(scales)
}

/// Dequantizes a block-scaled FP8 matrix `[rows, cols]` using FP32
/// `weight_scale_inv` LE bytes `[s_rows, s_cols]` into row-major f32.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub fn dequantize_fp8_block_to_f32(
    weight_fp8: &[u8],
    scale_inv_f32_le: &[u8],
    rows: usize,
    cols: usize,
    s_rows: usize,
    s_cols: usize,
    e5m2: bool,
) -> Result<Vec<f32>, WeightError> {
    if rows == 0 || cols == 0 || s_rows == 0 || s_cols == 0 {
        return Err(conversion_error(
            "FP8 block dequant requires positive weight and scale dimensions",
        ));
    }
    let scale_values = parse_scale_bytes(scale_inv_f32_le, s_rows, s_cols)?;
    dequantize_fp8_block_values_f32(weight_fp8, &scale_values, rows, cols, s_rows, s_cols, e5m2)
}

/// Like [`dequantize_fp8_block_to_f32`] but with already-decoded FP32 scale
/// values in row-major `[s_rows, s_cols]` order.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub fn dequantize_fp8_block_values_f32(
    weight_fp8: &[u8],
    scale_values: &[f32],
    rows: usize,
    cols: usize,
    s_rows: usize,
    s_cols: usize,
    e5m2: bool,
) -> Result<Vec<f32>, WeightError> {
    if s_rows == 0 || s_cols == 0 {
        return Err(conversion_error(
            "FP8 block dequant requires nonzero scale dimensions",
        ));
    }
    let expected_weights = rows
        .checked_mul(cols)
        .ok_or_else(|| conversion_error("FP8 weight element count overflows"))?;
    let expected_scales = s_rows
        .checked_mul(s_cols)
        .ok_or_else(|| conversion_error("FP8 scale element count overflows"))?;
    if weight_fp8.len() != expected_weights {
        return Err(conversion_error(format!(
            "FP8 weight has {} bytes, expected {expected_weights} for [{rows}, {cols}]",
            weight_fp8.len()
        )));
    }
    if scale_values.len() != expected_scales {
        return Err(conversion_error(format!(
            "FP8 scale has {} values, expected {expected_scales} for [{s_rows}, {s_cols}]",
            scale_values.len()
        )));
    }
    let bn = infer_fp8_block_size(rows, s_rows);
    let bk = infer_fp8_block_size(cols, s_cols);
    let mut out = Vec::new();
    out.try_reserve_exact(expected_weights)
        .map_err(|_| conversion_error("failed to allocate FP8 dequant output"))?;
    for r in 0..rows {
        let sr = (r / bn).min(s_rows - 1);
        for c in 0..cols {
            let sc_col = (c / bk).min(s_cols - 1);
            let scale = scale_values[sr * s_cols + sc_col];
            let code = weight_fp8[r * cols + c];
            let value = if e5m2 {
                fp8_e5m2_to_f32(code)
            } else {
                fp8_e4m3_to_f32(code)
            };
            out.push(value * scale);
        }
    }
    Ok(out)
}

/// Dequantizes a contiguous row range `[row_start, row_start + row_count)` of
/// a block-scaled FP8 matrix without materializing the full matrix. Global row
/// indices determine scale rows, so partial 128-row blocks map identically to
/// the full-matrix formula.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub fn dequantize_fp8_block_rows_f32(
    weight_fp8: &[u8],
    scale_values: &[f32],
    total_rows: usize,
    cols: usize,
    s_rows: usize,
    s_cols: usize,
    row_start: usize,
    row_count: usize,
    e5m2: bool,
) -> Result<Vec<f32>, WeightError> {
    if s_rows == 0 || s_cols == 0 {
        return Err(conversion_error(
            "FP8 block dequant requires nonzero scale dimensions",
        ));
    }
    let total_elements = total_rows
        .checked_mul(cols)
        .ok_or_else(|| conversion_error("FP8 weight element count overflows"))?;
    if weight_fp8.len() != total_elements {
        return Err(conversion_error(format!(
            "FP8 weight has {} bytes, expected {total_elements} for [{total_rows}, {cols}]",
            weight_fp8.len()
        )));
    }
    if scale_values.len() != s_rows.saturating_mul(s_cols) {
        return Err(conversion_error(format!(
            "FP8 scale has {} values, expected {} for [{s_rows}, {s_cols}]",
            scale_values.len(),
            s_rows * s_cols
        )));
    }
    let row_end = row_start
        .checked_add(row_count)
        .ok_or_else(|| conversion_error("FP8 row range overflows"))?;
    if row_end > total_rows {
        return Err(conversion_error(format!(
            "FP8 row range {row_start}..{row_end} exceeds {total_rows} rows"
        )));
    }
    let bn = infer_fp8_block_size(total_rows, s_rows);
    let bk = infer_fp8_block_size(cols, s_cols);
    let add = row_count
        .checked_mul(cols)
        .ok_or_else(|| conversion_error("FP8 output element count overflows"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(add)
        .map_err(|_| conversion_error("failed to allocate FP8 dequant output"))?;
    for r in row_start..row_end {
        let sr = (r / bn).min(s_rows - 1);
        let row = &weight_fp8[r * cols..(r + 1) * cols];
        for (c, &code) in row.iter().enumerate() {
            let sc_col = (c / bk).min(s_cols - 1);
            let scale = scale_values[sr * s_cols + sc_col];
            let value = if e5m2 {
                fp8_e5m2_to_f32(code)
            } else {
                fp8_e4m3_to_f32(code)
            };
            out.push(value * scale);
        }
    }
    Ok(out)
}

/// Dequantizes a chunk of consecutive rows starting at `row_start` from raw
/// FP8 weight bytes without requiring the full matrix in memory. `scale_values`
/// is the full FP32 `[s_rows, s_cols]` scale tensor.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub fn dequantize_fp8_block_chunk_f32(
    weight_chunk: &[u8],
    scale_values: &[f32],
    total_rows: usize,
    cols: usize,
    s_rows: usize,
    s_cols: usize,
    row_start: usize,
    e5m2: bool,
) -> Result<Vec<f32>, WeightError> {
    if cols == 0 || s_rows == 0 || s_cols == 0 {
        return Err(conversion_error(
            "FP8 block chunk dequant requires positive cols and scale dims",
        ));
    }
    if !weight_chunk.len().is_multiple_of(cols) {
        return Err(conversion_error(format!(
            "FP8 weight chunk length {} is not a multiple of cols {cols}",
            weight_chunk.len()
        )));
    }
    let row_count = weight_chunk.len() / cols;
    let row_end = row_start
        .checked_add(row_count)
        .ok_or_else(|| conversion_error("FP8 chunk row range overflows"))?;
    if row_end > total_rows {
        return Err(conversion_error(format!(
            "FP8 chunk row range {row_start}..{row_end} exceeds {total_rows} rows"
        )));
    }
    if scale_values.len() != s_rows.saturating_mul(s_cols) {
        return Err(conversion_error(format!(
            "FP8 scale has {} values, expected {} for [{s_rows}, {s_cols}]",
            scale_values.len(),
            s_rows * s_cols
        )));
    }
    let bn = infer_fp8_block_size(total_rows, s_rows);
    let bk = infer_fp8_block_size(cols, s_cols);
    let mut out = Vec::new();
    out.try_reserve_exact(weight_chunk.len())
        .map_err(|_| conversion_error("failed to allocate FP8 chunk dequant output"))?;
    for local_row in 0..row_count {
        let row = row_start + local_row;
        let sr = (row / bn).min(s_rows - 1);
        let raw = &weight_chunk[local_row * cols..(local_row + 1) * cols];
        for (col, &code) in raw.iter().enumerate() {
            let sc_col = (col / bk).min(s_cols - 1);
            let scale = scale_values[sr * s_cols + sc_col];
            let value = if e5m2 {
                fp8_e5m2_to_f32(code)
            } else {
                fp8_e4m3_to_f32(code)
            };
            out.push(value * scale);
        }
    }
    Ok(out)
}

/// Streaming-friendly single-element block scale lookup for an FP8 matrix.
#[inline]
pub fn fp8_block_scale(
    scale_values: &[f32],
    s_rows: usize,
    s_cols: usize,
    total_rows: usize,
    cols: usize,
    row: usize,
    col: usize,
) -> f32 {
    let bn = infer_fp8_block_size(total_rows, s_rows);
    let bk = infer_fp8_block_size(cols, s_cols);
    let sr = (row / bn).min(s_rows - 1);
    let sc = (col / bk).min(s_cols - 1);
    scale_values[sr * s_cols + sc]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::f32_to_fp8_e4m3;

    #[test]
    fn block_size_inference_matches_upstream_golden_cases() {
        assert_eq!(infer_fp8_block_size(151_665, 1185), 128);
        assert_eq!(infer_fp8_block_size(192, 2), 128);
        assert_eq!(infer_fp8_block_size(48, 2), 32);
        assert_eq!(infer_fp8_block_size(256, 2), 128);
        assert_eq!(infer_fp8_block_size(128, 4), 32);
        assert_eq!(infer_fp8_block_size(128, 128), 1);
        assert_eq!(infer_fp8_block_size(96, 1), 96);
        assert_eq!(infer_fp8_block_size(0, 3), 1);
    }

    #[test]
    fn partial_tail_rows_use_last_scale_and_match_upstream() {
        let one = f32_to_fp8_e4m3(1.0);
        let weight = vec![one; 192 * 16];
        let scales_le: Vec<u8> = [1.0f32, 2.0f32]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let decoded =
            dequantize_fp8_block_to_f32(&weight, &scales_le, 192, 16, 2, 1, false).expect("decode");
        let row_val = |r: usize| decoded[r * 16];
        assert_eq!(row_val(0), 1.0);
        assert_eq!(row_val(127), 1.0);
        assert_eq!(row_val(128), 2.0);
        assert_eq!(row_val(191), 2.0);
        let scale_values = [1.0f32, 2.0f32];
        let range =
            dequantize_fp8_block_rows_f32(&weight, &scale_values, 192, 16, 2, 1, 128, 64, false)
                .expect("range");
        assert!(range.iter().all(|&value| value == 2.0));
    }

    #[test]
    fn scale_shapes_and_2d_block_decode() {
        assert_eq!(fp8_scale_dims(&[4, 2]), Some((4, 2)));
        assert_eq!(fp8_scale_dims(&[4]), Some((4, 1)));
        assert_eq!(fp8_scale_dims(&[]), Some((1, 1)));
        assert_eq!(fp8_scale_dims(&[1, 2, 3]), None);
        let weight: Vec<u8> = (0..256)
            .map(|index| f32_to_fp8_e4m3(1.0 + ((index % 4) as f32) * 0.5))
            .collect();
        let scales: Vec<f32> = vec![2.0, 4.0, 8.0, 16.0];
        let decoded =
            dequantize_fp8_block_values_f32(&weight, &scales, 16, 16, 2, 2, false).unwrap();
        // 16x16 with s_rows=2 -> bn=16? ceil(16/16)=1 !=2; candidate 16 => ceil(16/16)=1; ... fallback ceil(16/2)=8.
        let bn = infer_fp8_block_size(16, 2);
        assert_eq!(bn, 8);
        assert_eq!(decoded[0], 1.0 * 2.0);
        assert_eq!(decoded[8 * 16], 1.0 * 8.0);
    }
}
