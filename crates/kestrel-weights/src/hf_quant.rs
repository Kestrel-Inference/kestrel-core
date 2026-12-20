// SPDX-License-Identifier: Apache-2.0

//! Shared HuggingFace checkpoint quantization detection and NVFP4 payload
//! transformation helpers (row gather, scale reconciliation, concat) used by
//! the V3 model package loaders.

use crate::WeightError;
use crate::convert::decode_to_f32;
use crate::fp8::rescale_fp8_e4m3_inplace;
use crate::nvfp4::{
    NVFP4_GLOBAL_SCALE_BYTES, nvfp4_effective_global_scale_ct, nvfp4_groups_per_row,
    nvfp4_scales_with_global, split_nvfp4_scales_with_global,
};

/// Detected storage format for one HF linear projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearQuantFormat {
    /// Compressed-Tensors NVFP4: `.weight_packed` codes, `.weight_scale` E4M3,
    /// optional `.weight_global_scale` (effective scale = reciprocal).
    Nvfp4Ct,
    /// ModelOpt NVFP4: `.weight` U8 codes, `.weight_scale` E4M3,
    /// `.weight_scale_2` (effective scale = direct value).
    Nvfp4ModelOpt,
    /// Block-scaled FP8 E4M3/E5M2 + `.weight_scale_inv`/`.weight_scale`.
    Fp8Block,
    /// Plain float/BF16/F16 `.weight`.
    Dense,
}

/// Resolved tensor keys for one linear projection's detected format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearQuantKeys {
    pub format: LinearQuantFormat,
    pub codes_key: String,
    pub scales_key: String,
    pub global_key: Option<String>,
}

impl LinearQuantKeys {
    pub fn is_nvfp4(&self) -> bool {
        matches!(
            self.format,
            LinearQuantFormat::Nvfp4Ct | LinearQuantFormat::Nvfp4ModelOpt
        )
    }
}

fn conv_error(message: impl Into<String>) -> WeightError {
    WeightError::Conversion(message.into())
}

fn is_fp8_dtype(dtype: u32) -> bool {
    dtype == kestrel_backend_abi::KESTREL_DTYPE_FP8_E4M3
        || dtype == kestrel_backend_abi::KESTREL_DTYPE_FP8_E5M2
}

/// Detects the storage format and tensor keys for `prefix` using `has` for
/// tensor presence and `dtype` for stored dtype lookup.
pub fn detect_linear_quant(
    prefix: &str,
    mut has: impl FnMut(&str) -> bool,
    mut dtype: impl FnMut(&str) -> Option<u32>,
) -> Result<Option<LinearQuantKeys>, WeightError> {
    let weight_packed = format!("{prefix}.weight_packed");
    let weight_key = format!("{prefix}.weight");
    let scale_key = format!("{prefix}.weight_scale");
    let scale_inv_key = format!("{prefix}.weight_scale_inv");
    if has(&weight_packed) && has(&scale_key) {
        let global_key = format!("{prefix}.weight_global_scale");
        return Ok(Some(LinearQuantKeys {
            format: LinearQuantFormat::Nvfp4Ct,
            codes_key: weight_packed,
            scales_key: scale_key,
            global_key: has(&global_key).then_some(global_key),
        }));
    }
    let Some(w_dtype) = dtype(&weight_key) else {
        if has(&weight_key) {
            return Err(conv_error(format!(
                "linear '{prefix}' has '{weight_key}' but its dtype is unreadable"
            )));
        }
        return Ok(None);
    };
    let has_scale = has(&scale_key);
    let has_scale_2 = has(&format!("{prefix}.weight_scale_2"));
    if has_scale_2 && has_scale {
        let global_key = format!("{prefix}.weight_scale_2");
        return Ok(Some(LinearQuantKeys {
            format: LinearQuantFormat::Nvfp4ModelOpt,
            codes_key: weight_key,
            scales_key: scale_key,
            global_key: Some(global_key),
        }));
    }
    if has(&scale_inv_key) {
        return Ok(Some(LinearQuantKeys {
            format: LinearQuantFormat::Fp8Block,
            codes_key: weight_key,
            scales_key: scale_inv_key,
            global_key: None,
        }));
    }
    if is_fp8_dtype(w_dtype) {
        if has_scale {
            return Ok(Some(LinearQuantKeys {
                format: LinearQuantFormat::Fp8Block,
                codes_key: weight_key,
                scales_key: scale_key,
                global_key: None,
            }));
        }
        return Err(conv_error(format!(
            "FP8 linear weight '{weight_key}' has neither '.weight_scale_inv' nor '.weight_scale'"
        )));
    }
    if has_scale_2 {
        return Err(conv_error(format!(
            "linear '{prefix}' has '.weight_scale_2' but no '.weight_scale'"
        )));
    }
    Ok(Some(LinearQuantKeys {
        format: LinearQuantFormat::Dense,
        codes_key: weight_key,
        scales_key: String::new(),
        global_key: None,
    }))
}

/// Decodes a scalar/small global-scale tensor (F32/F16/BF16/FP8) to the
/// effective NVFP4 global scale. CT uses reciprocal semantics, ModelOpt direct.
pub fn linear_effective_global_scale(
    raw: &[u8],
    dtype: u32,
    format: LinearQuantFormat,
) -> Result<f32, WeightError> {
    let values = decode_to_f32(raw, dtype)?;
    if values.is_empty() {
        return Ok(1.0);
    }
    let mut best = 0.0f32;
    let mut found = false;
    for value in values {
        if value.is_finite() && (!found || value.abs() > best.abs()) {
            best = value;
            found = true;
        }
    }
    if !found {
        return Ok(1.0);
    }
    let effective = match format {
        LinearQuantFormat::Nvfp4Ct => nvfp4_effective_global_scale_ct(best),
        _ => best,
    };
    if !effective.is_finite() || effective <= 0.0 {
        return Err(conv_error(format!(
            "effective NVFP4 global scale {effective} must be finite and positive"
        )));
    }
    Ok(effective)
}

fn validate_nvfp4_shape(rows: usize, cols: usize) -> Result<(usize, usize), WeightError> {
    if rows == 0 {
        return Err(conv_error("NVFP4 rows must be positive"));
    }
    let groups = nvfp4_groups_per_row(cols)?;
    Ok((cols / 2, groups))
}

/// Copies a raw NVFP4 matrix payload from slices into canonical bytes
/// (scales followed by trailing little-endian F32 effective global scale).
pub fn nvfp4_canonical_from_slices(
    codes: &[u8],
    scales_e4m3: &[u8],
    rows: usize,
    cols: usize,
    effective_global_scale: f32,
) -> Result<(Vec<u8>, Vec<u8>), WeightError> {
    let (code_row, groups) = validate_nvfp4_shape(rows, cols)?;
    let expected_codes = rows
        .checked_mul(code_row)
        .ok_or_else(|| conv_error("NVFP4 code length overflows"))?;
    let expected_scales = rows
        .checked_mul(groups)
        .ok_or_else(|| conv_error("NVFP4 scale length overflows"))?;
    if codes.len() != expected_codes {
        return Err(conv_error(format!(
            "NVFP4 codes have {} bytes, expected {expected_codes} for [{rows}, {cols}]",
            codes.len()
        )));
    }
    if scales_e4m3.len() != expected_scales {
        return Err(conv_error(format!(
            "NVFP4 scales have {} bytes, expected {expected_scales} for [{rows}, {cols}]",
            scales_e4m3.len()
        )));
    }
    let canonical_scales = nvfp4_scales_with_global(scales_e4m3, effective_global_scale)?;
    Ok((codes.to_vec(), canonical_scales))
}

/// Gathers rows `row_indices` from a full `[total_rows, cols]` NVFP4 matrix.
/// `scales_e4m3` has no trailing global scale.
pub fn nvfp4_select_rows(
    codes: &[u8],
    scales_e4m3: &[u8],
    total_rows: usize,
    cols: usize,
    row_indices: &[u64],
    effective_global_scale: f32,
) -> Result<(Vec<u8>, Vec<u8>), WeightError> {
    let (code_row, groups) = validate_nvfp4_shape(total_rows, cols)?;
    let expected_codes = total_rows
        .checked_mul(code_row)
        .ok_or_else(|| conv_error("NVFP4 code length overflows"))?;
    let expected_scales = total_rows
        .checked_mul(groups)
        .ok_or_else(|| conv_error("NVFP4 scale length overflows"))?;
    if codes.len() != expected_codes {
        return Err(conv_error(format!(
            "NVFP4 codes have {} bytes, expected {expected_codes} for [{total_rows}, {cols}]",
            codes.len()
        )));
    }
    if scales_e4m3.len() != expected_scales {
        return Err(conv_error(format!(
            "NVFP4 scales have {} bytes, expected {expected_scales} for [{total_rows}, {cols}]",
            scales_e4m3.len()
        )));
    }
    let mut out_codes = Vec::new();
    out_codes
        .try_reserve_exact(row_indices.len() * code_row)
        .map_err(|_| conv_error("failed to allocate NVFP4 selected codes"))?;
    let mut out_scales = Vec::new();
    out_scales
        .try_reserve_exact(row_indices.len() * groups)
        .map_err(|_| conv_error("failed to allocate NVFP4 selected scales"))?;
    for &row in row_indices {
        let row_usize =
            usize::try_from(row).map_err(|_| conv_error("NVFP4 row index exceeds usize"))?;
        if row_usize >= total_rows {
            return Err(conv_error(format!(
                "NVFP4 row {row} is outside {total_rows} rows"
            )));
        }
        let code_start = row_usize * code_row;
        let scale_start = row_usize * groups;
        out_codes.extend_from_slice(&codes[code_start..code_start + code_row]);
        out_scales.extend_from_slice(&scales_e4m3[scale_start..scale_start + groups]);
    }
    let canonical = nvfp4_scales_with_global(&out_scales, effective_global_scale)?;
    Ok((out_codes, canonical))
}

/// One matrix part for NVFP4 row-concatenation (e.g., gate/up fusion).
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4Part<'a> {
    pub codes: &'a [u8],
    pub scales_e4m3: &'a [u8],
    pub effective_global_scale: f32,
}

/// Concatenates NVFP4 matrices along rows, reconciling differing effective
/// global scales by rescaling the smaller-scale group scales in FP8 E4M3
/// (mirroring upstream `rescale_fp8_e4m3_inplace`).
pub fn nvfp4_concat_rows(
    parts: &[Nvfp4Part<'_>],
    rows_per_part: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>), WeightError> {
    if parts.is_empty() {
        return Err(conv_error("NVFP4 concat requires at least one part"));
    }
    let (code_row, groups) = validate_nvfp4_shape(rows_per_part, cols)?;
    let expected_codes = rows_per_part
        .checked_mul(code_row)
        .ok_or_else(|| conv_error("NVFP4 part code length overflows"))?;
    let expected_scales = rows_per_part
        .checked_mul(groups)
        .ok_or_else(|| conv_error("NVFP4 part scale length overflows"))?;
    let mut common_global = 0.0f32;
    for part in parts {
        if !part.effective_global_scale.is_finite() || part.effective_global_scale <= 0.0 {
            return Err(conv_error(
                "NVFP4 part effective global scale must be finite and positive",
            ));
        }
        common_global = common_global.max(part.effective_global_scale.abs());
        if part.codes.len() != expected_codes {
            return Err(conv_error(format!(
                "NVFP4 concat part codes have {} bytes, expected {expected_codes}",
                part.codes.len()
            )));
        }
        if part.scales_e4m3.len() != expected_scales {
            return Err(conv_error(format!(
                "NVFP4 concat part scales have {} bytes, expected {expected_scales}",
                part.scales_e4m3.len()
            )));
        }
    }
    let total_rows = rows_per_part
        .checked_mul(parts.len())
        .ok_or_else(|| conv_error("NVFP4 concat row count overflows"))?;
    let total_codes = total_rows
        .checked_mul(code_row)
        .ok_or_else(|| conv_error("NVFP4 concat code bytes overflow"))?;
    let total_scales = total_rows
        .checked_mul(groups)
        .ok_or_else(|| conv_error("NVFP4 concat scale bytes overflow"))?;
    let mut out_codes = Vec::new();
    out_codes
        .try_reserve_exact(total_codes)
        .map_err(|_| conv_error("failed to allocate NVFP4 concat codes"))?;
    let mut out_scales = Vec::new();
    out_scales
        .try_reserve_exact(total_scales)
        .map_err(|_| conv_error("failed to allocate NVFP4 concat scales"))?;
    for part in parts {
        out_codes.extend_from_slice(part.codes);
        if (part.effective_global_scale - common_global).abs() > 1e-12 {
            let mut rescaled = part.scales_e4m3.to_vec();
            rescale_fp8_e4m3_inplace(&mut rescaled, part.effective_global_scale / common_global);
            out_scales.extend_from_slice(&rescaled);
        } else {
            out_scales.extend_from_slice(part.scales_e4m3);
        }
    }
    let canonical_scales = nvfp4_scales_with_global(&out_scales, common_global)?;
    Ok((out_codes, canonical_scales))
}

/// Extracts canonical NVFP4 `(codes, scales_with_global)` from a 3D packed
/// tensor slice for one expert. `expert_codes`/`expert_scales` are the
/// contiguous bytes for that expert (`rows * cols / 2` and
/// `rows * cols / 16` respectively, scales without global tail).
pub fn nvfp4_packed_expert(
    expert_codes: &[u8],
    expert_scales_e4m3: &[u8],
    rows: usize,
    cols: usize,
    effective_global_scale: f32,
) -> Result<(Vec<u8>, Vec<u8>), WeightError> {
    nvfp4_canonical_from_slices(
        expert_codes,
        expert_scales_e4m3,
        rows,
        cols,
        effective_global_scale,
    )
}

/// Splits a canonical scales buffer into E4M3 bytes and global scale.
pub fn nvfp4_split_canonical_scales(
    scales_with_global: &[u8],
) -> Result<(&[u8], f32), WeightError> {
    split_nvfp4_scales_with_global(scales_with_global)
}

/// Canonical scales length (E4M3 groups + 4-byte global scale).
pub const fn nvfp4_canonical_scale_overhead() -> usize {
    NVFP4_GLOBAL_SCALE_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvfp4::{dequantize_nvfp4_canonical_f32, quantize_nvfp4_canonical};

    #[test]
    fn detection_handles_ct_modelopt_fp8_and_dense() {
        let ct = detect_linear_quant(
            "m",
            |k| k == "m.weight_packed" || k == "m.weight_scale",
            |_| None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(ct.format, LinearQuantFormat::Nvfp4Ct);
        assert_eq!(ct.codes_key, "m.weight_packed");
        assert!(ct.is_nvfp4());

        let modelopt = detect_linear_quant(
            "m",
            |k| matches!(k, "m.weight" | "m.weight_scale" | "m.weight_scale_2"),
            |_| Some(kestrel_backend_abi::KESTREL_DTYPE_UINT8),
        )
        .unwrap()
        .unwrap();
        assert_eq!(modelopt.format, LinearQuantFormat::Nvfp4ModelOpt);
        assert_eq!(modelopt.global_key.as_deref(), Some("m.weight_scale_2"));

        let fp8 = detect_linear_quant(
            "m",
            |k| matches!(k, "m.weight" | "m.weight_scale_inv"),
            |_| Some(kestrel_backend_abi::KESTREL_DTYPE_FP8_E4M3),
        )
        .unwrap()
        .unwrap();
        assert_eq!(fp8.format, LinearQuantFormat::Fp8Block);
        assert_eq!(fp8.scales_key, "m.weight_scale_inv");

        let dense = detect_linear_quant(
            "m",
            |k| k == "m.weight",
            |_| Some(kestrel_backend_abi::KESTREL_DTYPE_BF16),
        )
        .unwrap()
        .unwrap();
        assert_eq!(dense.format, LinearQuantFormat::Dense);
    }

    #[test]
    fn select_and_concat_nvfp4_reconcile_scales() {
        let source: Vec<f32> = (0..3 * 32).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
        let (codes, scales) = quantize_nvfp4_canonical(&source, 3, 32, 1.0, "sel").unwrap();
        let (s_e4m3, global) = split_nvfp4_scales_with_global(&scales).unwrap();
        let (sel_codes, sel_scales) =
            nvfp4_select_rows(&codes, s_e4m3, 3, 32, &[2, 0], global).unwrap();
        let expected = dequantize_nvfp4_canonical_f32(&sel_codes, &sel_scales, 2, 32).unwrap();
        for row in 0..2 {
            let src_row = if row == 0 { 2 } else { 0 };
            for col in 0..32 {
                let want = source[src_row * 32 + col];
                // decoded fixture is NVFP4 approximation; compare against direct decode
                let full = dequantize_nvfp4_canonical_f32(&codes, &scales, 3, 32).unwrap();
                assert!((expected[row * 32 + col] - full[src_row * 32 + col]).abs() < 1e-6);
                assert!(want.is_finite());
            }
        }

        let (a_codes, a_scales) = quantize_nvfp4_canonical(&source[..32], 1, 32, 0.5, "a").unwrap();
        let (b_codes, b_scales) =
            quantize_nvfp4_canonical(&source[32..64], 1, 32, 0.75, "b").unwrap();
        let (a_s, a_g) = split_nvfp4_scales_with_global(&a_scales).unwrap();
        let (b_s, b_g) = split_nvfp4_scales_with_global(&b_scales).unwrap();
        let (concat_codes, concat_scales) = nvfp4_concat_rows(
            &[
                Nvfp4Part {
                    codes: &a_codes,
                    scales_e4m3: a_s,
                    effective_global_scale: a_g,
                },
                Nvfp4Part {
                    codes: &b_codes,
                    scales_e4m3: b_s,
                    effective_global_scale: b_g,
                },
            ],
            1,
            32,
        )
        .unwrap();
        let decoded = dequantize_nvfp4_canonical_f32(&concat_codes, &concat_scales, 2, 32).unwrap();
        let a_expected = dequantize_nvfp4_canonical_f32(&a_codes, &a_scales, 1, 32).unwrap();
        let b_expected = dequantize_nvfp4_canonical_f32(&b_codes, &b_scales, 1, 32).unwrap();
        for col in 0..32 {
            assert!((decoded[col] - a_expected[col]).abs() < 0.05);
            assert!((decoded[32 + col] - b_expected[col]).abs() < 0.05);
        }
    }
}
