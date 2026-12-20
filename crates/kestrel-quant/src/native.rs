// SPDX-License-Identifier: Apache-2.0

//! Native block quantized matrices (GGUF GGML types and OCP MX formats)
//! decoded directly from raw block bytes without f32 matrix expansion.

use kestrel_weights::{GgufQuantError, GgufQuantType, MxError, MxFormat};
use thiserror::Error;

use crate::kernel;

/// Native block quantization formats accepted by [`NativeQuantMatrixRef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeQuantFormat {
    /// Native GGML block format stored contiguously per row.
    Gguf(GgufQuantType),
    /// OCP MX block format stored contiguously per row.
    Mx(MxFormat),
}

impl NativeQuantFormat {
    pub const fn block_elements(self) -> usize {
        match self {
            Self::Gguf(quant) => quant.block_elements(),
            Self::Mx(format) => format.block_elements(),
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Gguf(quant) => quant.block_bytes(),
            Self::Mx(format) => format.block_bytes(),
        }
    }

    /// Validates that `[rows, cols]` is a legal native block matrix shape.
    pub fn validate_shape(self, rows: usize, cols: usize) -> Result<(), NativeQuantError> {
        self.matrix_bytes(rows, cols).map(|_| ())
    }

    /// Returns the raw block byte length for a `[rows, cols]` native matrix.
    pub fn matrix_bytes(self, rows: usize, cols: usize) -> Result<usize, NativeQuantError> {
        let block_elements = self.block_elements();
        if rows == 0 || cols == 0 || !cols.is_multiple_of(block_elements) {
            return Err(NativeQuantError::Shape {
                format: self,
                rows,
                cols,
            });
        }
        let blocks_per_row = cols / block_elements;
        let blocks_total = rows
            .checked_mul(blocks_per_row)
            .ok_or(NativeQuantError::Shape {
                format: self,
                rows,
                cols,
            })?;
        blocks_total
            .checked_mul(self.block_bytes())
            .ok_or(NativeQuantError::Shape {
                format: self,
                rows,
                cols,
            })
    }
}

/// Errors returned by native block matrix validation and kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum NativeQuantError {
    #[error("invalid {format:?} native matrix shape [{rows}, {cols}]")]
    Shape {
        format: NativeQuantFormat,
        rows: usize,
        cols: usize,
    },
    #[error("invalid {format:?} native matrix data length: got {actual}, expected {expected}")]
    Format {
        format: NativeQuantFormat,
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
    #[error(transparent)]
    Gguf(#[from] GgufQuantError),
    #[error(transparent)]
    Mx(#[from] MxError),
}

/// Borrowed native block quantized matrix storage (`rows` rows of `cols`
/// block-aligned elements, raw native block bytes, no separate scales).
#[derive(Debug, Clone, Copy)]
pub struct NativeQuantMatrixRef<'a> {
    pub format: NativeQuantFormat,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
}

impl<'a> NativeQuantMatrixRef<'a> {
    /// Validates shape and exact raw block byte length.
    pub fn validate(&self) -> Result<(), NativeQuantError> {
        let expected = self.format.matrix_bytes(self.rows, self.cols)?;
        if self.data.len() != expected {
            return Err(NativeQuantError::Format {
                format: self.format,
                actual: self.data.len(),
                expected,
            });
        }
        Ok(())
    }

    /// Computes the dot product of matrix row `row` with `x` in f32, decoding
    /// native blocks directly without materializing the row.
    pub fn row_dot(&self, row: usize, x: &[f32]) -> Result<f32, NativeQuantError> {
        self.validate()?;
        if row >= self.rows {
            return Err(NativeQuantError::RowOutOfBounds {
                row,
                rows: self.rows,
            });
        }
        if x.len() != self.cols {
            return Err(NativeQuantError::Dimension {
                what: "x",
                actual: x.len(),
                expected: self.cols,
            });
        }
        self.dot_row_unchecked(row, x)
    }

    fn dot_row_unchecked(&self, row: usize, x: &[f32]) -> Result<f32, NativeQuantError> {
        let row_bytes = (self.cols / self.format.block_elements()) * self.format.block_bytes();
        let start = row * row_bytes;
        let row_data = &self.data[start..start + row_bytes];
        match self.format {
            NativeQuantFormat::Gguf(quant) => Ok(quant.dot_row(row_data, x)?),
            NativeQuantFormat::Mx(format) => Ok(format.dot_row(row_data, x)?),
        }
    }
}

/// Computes one expert update from native block quantized matrices:
/// `out[d] += prob * (silu(x @ gate^T) * (x @ up^T)) @ down^T`.
pub fn expert_forward_native(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: NativeQuantMatrixRef<'_>,
    down: NativeQuantMatrixRef<'_>,
) -> Result<(), NativeQuantError> {
    validate_native_expert_forward(x.len(), out.len(), gate_up, down)?;
    if prob == 0.0 {
        return Ok(());
    }
    let mut mid = vec![0.0f32; down.cols];
    compute_native_expert_forward(x, out, prob, gate_up, down, &mut mid)
}

/// Calls [`expert_forward_native`] while reusing `scratch` for the intermediate
/// activation instead of allocating a fresh vector per call.
pub fn expert_forward_native_with_scratch(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: NativeQuantMatrixRef<'_>,
    down: NativeQuantMatrixRef<'_>,
    scratch: &mut [f32],
) -> Result<(), NativeQuantError> {
    validate_native_expert_forward(x.len(), out.len(), gate_up, down)?;
    if scratch.len() < down.cols {
        return Err(NativeQuantError::Dimension {
            what: "scratch",
            actual: scratch.len(),
            expected: down.cols,
        });
    }
    if prob == 0.0 {
        return Ok(());
    }
    compute_native_expert_forward(x, out, prob, gate_up, down, &mut scratch[..down.cols])
}

/// Parallel variant of [`expert_forward_native_with_scratch`]: evaluates
/// independent row dots in Rayon chunks while preserving each row's
/// sequential accumulation order, so results are bit-for-bit identical to the
/// sequential kernel.
pub fn expert_forward_native_parallel(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: NativeQuantMatrixRef<'_>,
    down: NativeQuantMatrixRef<'_>,
    scratch: &mut [f32],
) -> Result<(), NativeQuantError> {
    validate_native_expert_forward(x.len(), out.len(), gate_up, down)?;
    if scratch.len() < down.cols {
        return Err(NativeQuantError::Dimension {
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
        compute_native_expert_forward_parallel(x, out, prob, gate_up, down, mid)
    } else {
        compute_native_expert_forward(x, out, prob, gate_up, down, mid)
    }
}

fn validate_native_expert_forward(
    x_len: usize,
    out_len: usize,
    gate_up: NativeQuantMatrixRef<'_>,
    down: NativeQuantMatrixRef<'_>,
) -> Result<(), NativeQuantError> {
    gate_up.validate()?;
    down.validate()?;
    if x_len != out_len {
        return Err(NativeQuantError::Dimension {
            what: "out",
            actual: out_len,
            expected: x_len,
        });
    }
    if gate_up.cols != x_len {
        return Err(NativeQuantError::Dimension {
            what: "x",
            actual: x_len,
            expected: gate_up.cols,
        });
    }
    if down.rows != gate_up.cols {
        return Err(NativeQuantError::Dimension {
            what: "down.rows",
            actual: down.rows,
            expected: gate_up.cols,
        });
    }
    let expected_gate_up_rows = down.cols.checked_mul(2).ok_or(NativeQuantError::Shape {
        format: gate_up.format,
        rows: gate_up.rows,
        cols: gate_up.cols,
    })?;
    if gate_up.rows != expected_gate_up_rows {
        return Err(NativeQuantError::Dimension {
            what: "gate_up.rows",
            actual: gate_up.rows,
            expected: expected_gate_up_rows,
        });
    }
    Ok(())
}

#[inline]
fn compute_native_expert_forward(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: NativeQuantMatrixRef<'_>,
    down: NativeQuantMatrixRef<'_>,
    mid: &mut [f32],
) -> Result<(), NativeQuantError> {
    let intermediate = down.cols;
    let gate_up_dot = |row: usize, input: &[f32]| gate_up.dot_row_unchecked(row, input);
    let down_dot = |row: usize, input: &[f32]| down.dot_row_unchecked(row, input);
    kernel::compute_expert_forward(x, out, prob, intermediate, gate_up_dot, down_dot, mid)
}

#[inline]
fn compute_native_expert_forward_parallel(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: NativeQuantMatrixRef<'_>,
    down: NativeQuantMatrixRef<'_>,
    mid: &mut [f32],
) -> Result<(), NativeQuantError> {
    let intermediate = down.cols;
    let gate_up_dot = |row: usize, input: &[f32]| gate_up.dot_row_unchecked(row, input);
    let down_dot = |row: usize, input: &[f32]| down.dot_row_unchecked(row, input);
    kernel::compute_expert_forward_parallel(x, out, prob, intermediate, gate_up_dot, down_dot, mid)
}
