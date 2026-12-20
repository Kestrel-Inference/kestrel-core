// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust host CPU kernels for canonical ABI v1.0 quantized matrices.
//!
//! Supports the two canonical symmetric affine layouts used by the ABI v1.0
//! weight contract:
//!
//! - [`QuantFormat::W4Group32`]: signed 4-bit codes packed two per byte (low
//!   nibble first, two's complement), one little-endian f16 scale per 32
//!   columns.
//! - [`QuantFormat::W8PerChannel`]: signed 8-bit codes, one little-endian f16
//!   scale per row.
//!
//! All dot products decode quantized blocks directly in f32 with no expanded
//! dequantized matrix allocation.

#![forbid(unsafe_code)]

mod kernel;
mod native;

use thiserror::Error;

pub use native::{
    NativeQuantError, NativeQuantFormat, NativeQuantMatrixRef, expert_forward_native,
    expert_forward_native_parallel, expert_forward_native_with_scratch,
};

/// Elements per scale group for [`QuantFormat::W4Group32`].
pub const W4_GROUP_SIZE: usize = 32;

/// Canonical quantized matrix storage formats from ABI v1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    /// Signed 4-bit codes, groups of 32 columns sharing one f16 scale.
    W4Group32,
    /// Signed 8-bit codes, one f16 scale per row.
    W8PerChannel,
}

impl QuantFormat {
    /// Returns `(data_bytes, scales_bytes)` for a canonical matrix of shape
    /// `[rows, cols]`.
    pub fn matrix_bytes(self, rows: usize, cols: usize) -> Result<(usize, usize), QuantError> {
        self.check_shape(rows, cols)?;
        self.bytes_for_shape(rows, cols)
    }

    /// Validates that `[rows, cols]` is a legal shape for this format.
    pub fn validate_shape(self, rows: usize, cols: usize) -> Result<(), QuantError> {
        self.check_shape(rows, cols)?;
        self.bytes_for_shape(rows, cols).map(|_| ())
    }

    fn check_shape(self, rows: usize, cols: usize) -> Result<(), QuantError> {
        let valid = match self {
            QuantFormat::W4Group32 => rows > 0 && cols > 0 && cols.is_multiple_of(W4_GROUP_SIZE),
            QuantFormat::W8PerChannel => rows > 0 && cols > 0,
        };
        if valid {
            Ok(())
        } else {
            Err(QuantError::Shape {
                format: self,
                rows,
                cols,
            })
        }
    }

    fn bytes_for_shape(self, rows: usize, cols: usize) -> Result<(usize, usize), QuantError> {
        let shape_err = || QuantError::Shape {
            format: self,
            rows,
            cols,
        };
        match self {
            QuantFormat::W4Group32 => {
                let numel = rows.checked_mul(cols).ok_or_else(shape_err)?;
                let data_bytes = numel / 2;
                let groups = rows
                    .checked_mul(cols / W4_GROUP_SIZE)
                    .ok_or_else(shape_err)?;
                let scales_bytes = groups.checked_mul(2).ok_or_else(shape_err)?;
                Ok((data_bytes, scales_bytes))
            }
            QuantFormat::W8PerChannel => {
                let data_bytes = rows.checked_mul(cols).ok_or_else(shape_err)?;
                let scales_bytes = rows.checked_mul(2).ok_or_else(shape_err)?;
                Ok((data_bytes, scales_bytes))
            }
        }
    }
}

/// Errors returned by quantized matrix validation and kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum QuantError {
    #[error("invalid {format:?} matrix shape [{rows}, {cols}]")]
    Shape {
        format: QuantFormat,
        rows: usize,
        cols: usize,
    },
    #[error("invalid {format:?} matrix {what} length: got {actual}, expected {expected}")]
    Format {
        format: QuantFormat,
        what: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error("row index {row} out of bounds for {rows} rows")]
    RowOutOfBounds { row: usize, rows: usize },
    #[error("{what} length mismatch: got {actual}, expected {expected}")]
    Dimension {
        what: &'static str,
        actual: usize,
        expected: usize,
    },
}

/// Borrowed canonical quantized matrix storage.
#[derive(Debug, Clone, Copy)]
pub struct QuantMatrixRef<'a> {
    pub format: QuantFormat,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
    pub scales: &'a [u8],
}

impl<'a> QuantMatrixRef<'a> {
    /// Validates shape and exact data/scale byte lengths.
    pub fn validate(&self) -> Result<(), QuantError> {
        let (data_bytes, scales_bytes) = self.format.matrix_bytes(self.rows, self.cols)?;
        if self.data.len() != data_bytes {
            return Err(QuantError::Format {
                format: self.format,
                what: "data",
                actual: self.data.len(),
                expected: data_bytes,
            });
        }
        if self.scales.len() != scales_bytes {
            return Err(QuantError::Format {
                format: self.format,
                what: "scales",
                actual: self.scales.len(),
                expected: scales_bytes,
            });
        }
        Ok(())
    }

    /// Computes the dot product of matrix row `row` with `x` in f32,
    /// decoding quantized codes directly without materializing the row.
    pub fn row_dot(&self, row: usize, x: &[f32]) -> Result<f32, QuantError> {
        self.validate()?;
        if row >= self.rows {
            return Err(QuantError::RowOutOfBounds {
                row,
                rows: self.rows,
            });
        }
        if x.len() != self.cols {
            return Err(QuantError::Dimension {
                what: "x",
                actual: x.len(),
                expected: self.cols,
            });
        }
        Ok(self.dot_row_unchecked(row, x))
    }

    fn dot_row_unchecked(&self, row: usize, x: &[f32]) -> f32 {
        match self.format {
            QuantFormat::W4Group32 => dot_row_w4_group32(self.data, self.scales, self.cols, row, x),
            QuantFormat::W8PerChannel => {
                dot_row_w8_per_channel(self.data, self.scales, self.cols, row, x)
            }
        }
    }
}

/// Computes one expert update:
/// `out[d] += prob * (silu(x @ gate^T) * (x @ up^T)) @ down^T`
///
/// `gate_up` has shape `[2 * I, H]` (gate rows `0..I`, up rows `I..2*I`) and
/// `down` has shape `[H, I]`; `x` and `out` have length `H`. Matrix blocks are
/// decoded directly; no f32 expansion of either matrix is allocated.
pub fn expert_forward(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: QuantMatrixRef<'_>,
    down: QuantMatrixRef<'_>,
) -> Result<(), QuantError> {
    validate_expert_forward(x.len(), out.len(), gate_up, down)?;
    if prob == 0.0 {
        return Ok(());
    }
    let mut mid = vec![0.0f32; down.cols];
    compute_expert_forward(x, out, prob, gate_up, down, &mut mid)
}

/// Calls [`expert_forward`] while reusing `scratch` for the intermediate
/// activation instead of allocating a fresh vector per call.
///
/// `scratch` must hold at least `I` (`down.cols`) elements; extra capacity is
/// ignored.
pub fn expert_forward_with_scratch(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: QuantMatrixRef<'_>,
    down: QuantMatrixRef<'_>,
    scratch: &mut [f32],
) -> Result<(), QuantError> {
    validate_expert_forward(x.len(), out.len(), gate_up, down)?;
    if scratch.len() < down.cols {
        return Err(QuantError::Dimension {
            what: "scratch",
            actual: scratch.len(),
            expected: down.cols,
        });
    }
    if prob == 0.0 {
        return Ok(());
    }
    compute_expert_forward(x, out, prob, gate_up, down, &mut scratch[..down.cols])
}

/// Computes one expert update like [`expert_forward_with_scratch`], but uses
/// Rayon to evaluate independent gate/up intermediate rows and down output rows
/// in parallel when the matrix work exceeds a conservative threshold.
///
/// Each output row keeps its original sequential accumulation order, so the
/// result is bit-for-bit identical to the sequential kernel. `scratch` must
/// hold at least `I` (`down.cols`) elements; extra capacity is ignored.
pub fn expert_forward_parallel(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: QuantMatrixRef<'_>,
    down: QuantMatrixRef<'_>,
    scratch: &mut [f32],
) -> Result<(), QuantError> {
    validate_expert_forward(x.len(), out.len(), gate_up, down)?;
    if scratch.len() < down.cols {
        return Err(QuantError::Dimension {
            what: "scratch",
            actual: scratch.len(),
            expected: down.cols,
        });
    }
    if prob == 0.0 {
        return Ok(());
    }
    let mid = &mut scratch[..down.cols];
    let work = gate_up
        .rows
        .saturating_mul(gate_up.cols)
        .saturating_add(down.rows.saturating_mul(down.cols));
    if work >= kernel::PARALLEL_ROW_WORK_THRESHOLD {
        compute_expert_forward_parallel(x, out, prob, gate_up, down, mid)
    } else {
        compute_expert_forward(x, out, prob, gate_up, down, mid)
    }
}

fn validate_expert_forward(
    x_len: usize,
    out_len: usize,
    gate_up: QuantMatrixRef<'_>,
    down: QuantMatrixRef<'_>,
) -> Result<(), QuantError> {
    gate_up.validate()?;
    down.validate()?;
    if x_len != out_len {
        return Err(QuantError::Dimension {
            what: "out",
            actual: out_len,
            expected: x_len,
        });
    }
    if gate_up.cols != x_len {
        return Err(QuantError::Dimension {
            what: "x",
            actual: x_len,
            expected: gate_up.cols,
        });
    }
    if down.rows != gate_up.cols {
        return Err(QuantError::Dimension {
            what: "down.rows",
            actual: down.rows,
            expected: gate_up.cols,
        });
    }
    let expected_gate_up_rows = down.cols.checked_mul(2).ok_or(QuantError::Shape {
        format: gate_up.format,
        rows: gate_up.rows,
        cols: gate_up.cols,
    })?;
    if gate_up.rows != expected_gate_up_rows {
        return Err(QuantError::Dimension {
            what: "gate_up.rows",
            actual: gate_up.rows,
            expected: expected_gate_up_rows,
        });
    }
    Ok(())
}

#[inline]
fn compute_expert_forward(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: QuantMatrixRef<'_>,
    down: QuantMatrixRef<'_>,
    mid: &mut [f32],
) -> Result<(), QuantError> {
    let gate_up_dot = |row: usize, input: &[f32]| -> Result<f32, QuantError> {
        Ok(gate_up.dot_row_unchecked(row, input))
    };
    let down_dot = |row: usize, input: &[f32]| -> Result<f32, QuantError> {
        Ok(down.dot_row_unchecked(row, input))
    };
    kernel::compute_expert_forward(x, out, prob, down.cols, gate_up_dot, down_dot, mid)
}

/// Parallel variant of [`compute_expert_forward`]: gate/up intermediate rows
/// are computed in parallel into disjoint `mid` chunks, then down rows update
/// disjoint `out` elements in parallel. Per-row dot accumulation is unchanged.
#[inline]
fn compute_expert_forward_parallel(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: QuantMatrixRef<'_>,
    down: QuantMatrixRef<'_>,
    mid: &mut [f32],
) -> Result<(), QuantError> {
    let gate_up_dot = |row: usize, input: &[f32]| -> Result<f32, QuantError> {
        Ok(gate_up.dot_row_unchecked(row, input))
    };
    let down_dot = |row: usize, input: &[f32]| -> Result<f32, QuantError> {
        Ok(down.dot_row_unchecked(row, input))
    };
    kernel::compute_expert_forward_parallel(x, out, prob, down.cols, gate_up_dot, down_dot, mid)
}

/// SiLU activation `x * sigmoid(x)` in f32.
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn dot_row_w4_group32(data: &[u8], scales: &[u8], cols: usize, row: usize, x: &[f32]) -> f32 {
    let groups = cols / W4_GROUP_SIZE;
    let row_bytes = &data[row * (cols / 2)..(row + 1) * (cols / 2)];
    let row_scales = &scales[row * groups * 2..(row + 1) * groups * 2];
    let (groups_data, _) = row_bytes.as_chunks::<{ W4_GROUP_SIZE / 2 }>();
    let (scale_pairs, _) = row_scales.as_chunks::<2>();
    let (x_groups, _) = x.as_chunks::<W4_GROUP_SIZE>();
    let mut acc = 0.0f32;
    for ((group, scale_pair), xs) in groups_data.iter().zip(scale_pairs).zip(x_groups) {
        let scale = f16_bits_to_f32(u16::from_le_bytes(*scale_pair));
        let (x_pairs, _) = xs.as_chunks::<2>();
        for (&byte, x_pair) in group.iter().zip(x_pairs) {
            let lo = f32::from(sign_extend_low_nibble(byte)) * scale;
            let hi = f32::from(sign_extend_high_nibble(byte)) * scale;
            acc += lo * x_pair[0];
            acc += hi * x_pair[1];
        }
    }
    acc
}

fn dot_row_w8_per_channel(data: &[u8], scales: &[u8], cols: usize, row: usize, x: &[f32]) -> f32 {
    let scale_index = row * 2;
    let scale_bits = u16::from_le_bytes([scales[scale_index], scales[scale_index + 1]]);
    let scale = f16_bits_to_f32(scale_bits);
    let row_data = &data[row * cols..(row + 1) * cols];
    let (weight_chunks, weight_tail) = row_data.as_chunks::<4>();
    let (x_chunks, x_tail) = x.as_chunks::<4>();
    let mut acc = 0.0f32;
    for (weight_chunk, x_chunk) in weight_chunks.iter().zip(x_chunks) {
        acc += (f32::from(weight_chunk[0] as i8) * scale) * x_chunk[0];
        acc += (f32::from(weight_chunk[1] as i8) * scale) * x_chunk[1];
        acc += (f32::from(weight_chunk[2] as i8) * scale) * x_chunk[2];
        acc += (f32::from(weight_chunk[3] as i8) * scale) * x_chunk[3];
    }
    for (&weight, &value) in weight_tail.iter().zip(x_tail) {
        acc += (f32::from(weight as i8) * scale) * value;
    }
    acc
}

#[inline]
fn sign_extend_low_nibble(byte: u8) -> i8 {
    ((byte as i8) << 4) >> 4
}

#[inline]
fn sign_extend_high_nibble(byte: u8) -> i8 {
    (byte as i8) >> 4
}

#[cfg(test)]
#[inline]
fn sign_extend_nibble(nibble: u8) -> i8 {
    ((nibble as i8) << 4) >> 4
}

/// Decodes IEEE 754 binary16 bits to f32 (matches `kestrel-weights`).
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let exp = (u32::from(bits) >> 10) & 0x1f;
    let frac = u32::from(bits) & 0x03ff;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut mantissa = frac;
        let mut unbiased_exp = -14i32;
        while mantissa & (1 << 10) == 0 {
            mantissa <<= 1;
            unbiased_exp -= 1;
        }
        let frac32 = (mantissa & 0x03ff) << 13;
        let exp32 = ((unbiased_exp + 127) as u32) << 23;
        return f32::from_bits(sign | exp32 | frac32);
    }
    if exp == 0x1f {
        if frac == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (frac << 13));
    }
    let exp32 = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | exp32 | (frac << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_matches_definition() {
        assert_eq!(silu_f32(0.0), 0.0);
        assert!((silu_f32(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((silu_f32(-1.0) + 0.268_941_4).abs() < 1e-6);
    }

    #[test]
    fn f16_decode_matches_known_values() {
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x8000), -0.0);
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f16_bits_to_f32(0x0400), 2f32.powi(-14));
        assert_eq!(f16_bits_to_f32(0x0200), 2f32.powi(-15));
        assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_bits_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn sign_extends_nibbles() {
        assert_eq!(sign_extend_nibble(0), 0);
        assert_eq!(sign_extend_nibble(7), 7);
        assert_eq!(sign_extend_nibble(8), -8);
        assert_eq!(sign_extend_nibble(15), -1);
        for byte in 0u8..=255 {
            assert_eq!(
                sign_extend_low_nibble(byte),
                sign_extend_nibble(byte & 0x0f)
            );
            assert_eq!(sign_extend_high_nibble(byte), sign_extend_nibble(byte >> 4));
        }
    }

    fn sample_f32(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|index| {
                let x = index as f32 * 0.031 + seed;
                (x.sin() + 0.25 * (x * 1.7).cos()) * 1.5
            })
            .collect()
    }

    fn quantized_pair(
        format: QuantFormat,
        rows: usize,
        cols: usize,
        seed: f32,
    ) -> (Vec<u8>, Vec<u8>) {
        let values = sample_f32(rows * cols, seed);
        let rows_u64 = rows as u64;
        let cols_u64 = cols as u64;
        match format {
            QuantFormat::W4Group32 => {
                let (data, scales) =
                    kestrel_weights::quantize_w4_group32(&values, rows_u64, cols_u64, "test")
                        .expect("w4 quantize");
                (data, scales)
            }
            QuantFormat::W8PerChannel => {
                let (data, scales) =
                    kestrel_weights::quantize_w8_per_channel(&values, rows_u64, cols_u64, "test")
                        .expect("w8 quantize");
                (data, scales)
            }
        }
    }

    fn expert_matrices(
        format: QuantFormat,
        hidden: usize,
        intermediate: usize,
    ) -> (QuantMatrixRef<'static>, QuantMatrixRef<'static>) {
        // Leak the canonical buffers into a test-local static leak so both
        // kernels can borrow the same quantized bytes.
        let (gu_data, gu_scales) = quantized_pair(format, 2 * intermediate, hidden, 0.5);
        let (down_data, down_scales) = quantized_pair(format, hidden, intermediate, 1.25);
        let gu_data: &'static [u8] = Box::leak(gu_data.into_boxed_slice());
        let gu_scales: &'static [u8] = Box::leak(gu_scales.into_boxed_slice());
        let down_data: &'static [u8] = Box::leak(down_data.into_boxed_slice());
        let down_scales: &'static [u8] = Box::leak(down_scales.into_boxed_slice());
        let gate_up = QuantMatrixRef {
            format,
            rows: 2 * intermediate,
            cols: hidden,
            data: gu_data,
            scales: gu_scales,
        };
        let down = QuantMatrixRef {
            format,
            rows: hidden,
            cols: intermediate,
            data: down_data,
            scales: down_scales,
        };
        (gate_up, down)
    }

    fn assert_parallel_matches_sequential(format: QuantFormat, hidden: usize, intermediate: usize) {
        let (gate_up, down) = expert_matrices(format, hidden, intermediate);
        let x = sample_f32(hidden, 0.25);
        let initial: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.001 - 0.5).collect();
        let prob = 0.37f32;

        let mut sequential_out = initial.clone();
        let mut sequential_scratch = vec![0.0f32; intermediate];
        expert_forward_with_scratch(
            &x,
            &mut sequential_out,
            prob,
            gate_up,
            down,
            &mut sequential_scratch,
        )
        .expect("sequential expert forward");

        let mut parallel_out = initial.clone();
        let mut parallel_scratch = vec![0.0f32; intermediate];
        expert_forward_parallel(
            &x,
            &mut parallel_out,
            prob,
            gate_up,
            down,
            &mut parallel_scratch,
        )
        .expect("parallel expert forward");

        assert_eq!(parallel_out.len(), sequential_out.len());
        for (index, (&parallel, &sequential)) in
            parallel_out.iter().zip(sequential_out.iter()).enumerate()
        {
            assert_eq!(
                parallel.to_bits(),
                sequential.to_bits(),
                "{format:?} [{hidden}, {intermediate}] out[{index}] differs: {parallel} vs {sequential}"
            );
        }

        let mut allocated_out = initial.clone();
        expert_forward(&x, &mut allocated_out, prob, gate_up, down)
            .expect("allocating expert forward");
        for (index, (&allocated, &sequential)) in
            allocated_out.iter().zip(sequential_out.iter()).enumerate()
        {
            assert_eq!(
                allocated.to_bits(),
                sequential.to_bits(),
                "{format:?} [{hidden}, {intermediate}] allocated out[{index}] differs"
            );
        }
    }

    #[test]
    fn parallel_expert_forward_matches_sequential_for_w4_and_w8() {
        // Large enough to cross the parallel threshold for both formats.
        assert_parallel_matches_sequential(QuantFormat::W4Group32, 256, 128);
        assert_parallel_matches_sequential(QuantFormat::W8PerChannel, 256, 128);
    }

    #[test]
    fn parallel_expert_forward_matches_sequential_for_edge_shapes() {
        assert_parallel_matches_sequential(QuantFormat::W4Group32, 32, 32);
        assert_parallel_matches_sequential(QuantFormat::W8PerChannel, 1, 1);
        assert_parallel_matches_sequential(QuantFormat::W8PerChannel, 7, 3);
        assert_parallel_matches_sequential(QuantFormat::W8PerChannel, 33, 17);
    }

    #[test]
    fn expert_forward_parallel_edge_cases() {
        let (gate_up, down) = expert_matrices(QuantFormat::W8PerChannel, 5, 3);
        let x = sample_f32(5, 0.1);
        let unchanged = vec![1.5f32, -2.0, 0.25, 3.0, -0.5];
        let mut out = unchanged.clone();
        let mut scratch = vec![0.0f32; 3];
        expert_forward_parallel(&x, &mut out, 0.0, gate_up, down, &mut scratch).expect("zero prob");
        assert_eq!(out, unchanged);

        let mut short_scratch = vec![0.0f32; 2];
        let error = expert_forward_parallel(&x, &mut out, 1.0, gate_up, down, &mut short_scratch)
            .expect_err("short scratch must fail");
        assert!(matches!(
            error,
            QuantError::Dimension {
                what: "scratch",
                expected: 3,
                actual: 2
            }
        ));

        let wrong_x = vec![0.0f32; 4];
        let mut wrong_out = vec![0.0f32; 4];
        let mut valid_scratch = vec![0.0f32; 3];
        assert!(matches!(
            expert_forward_parallel(
                &wrong_x,
                &mut wrong_out,
                1.0,
                gate_up,
                down,
                &mut valid_scratch
            ),
            Err(QuantError::Dimension { what: "x", .. })
        ));
    }
}
