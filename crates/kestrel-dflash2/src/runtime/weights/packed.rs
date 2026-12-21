// SPDX-License-Identifier: Apache-2.0

//! ModelOpt W4A16 projections. Split FC by columns before upload so each
//! target tap uses its own matrix with the original 16-column scale groups.
use super::{DraftRuntimeError as Error, WeightLoader, weight_error};
use kestrel_backend::{PreparedWeight, WeightView};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_UINT8};
use kestrel_weights::{Nvfp4Part, nvfp4_concat_rows, nvfp4_scales_with_global};

struct Matrix {
    codes: Vec<u8>,
    scales: Vec<u8>,
    global: f32,
}

fn columns(data: &[u8], parts: usize, index: usize, width: usize) -> Vec<u8> {
    let mut result = Vec::with_capacity(data.len() / parts);
    for row in data.chunks_exact(parts * width) {
        result.extend_from_slice(&row[index * width..(index + 1) * width]);
    }
    result
}

impl WeightLoader<'_> {
    fn read_packed(&self, name: &str, rows: u64, cols: u64) -> Result<Matrix, Error> {
        if cols == 0 || !cols.is_multiple_of(16) || rows == 0 {
            return Err(Error::Weights(format!("invalid NVFP4 geometry for {name}")));
        }
        let scales = format!("{name}_scale");
        let global = format!("{name}_scale_2");
        self.require_shape(name, &[rows, cols / 2])?;
        self.require_shape(&scales, &[rows, cols / 16])?;
        if self.reader.dtype(name).map_err(weight_error)? != KESTREL_DTYPE_UINT8
            || !matches!(
                self.reader.dtype(&scales).map_err(weight_error)?,
                KESTREL_DTYPE_UINT8 | KESTREL_DTYPE_FP8_E4M3
            )
            || self.reader.dtype(&global).map_err(weight_error)? != KESTREL_DTYPE_F32
        {
            return Err(Error::Weights(format!(
                "invalid NVFP4 tensor type for {name}"
            )));
        }
        let raw = self.reader.read_f32(&global).map_err(weight_error)?;
        let [value] = raw.as_slice() else {
            return Err(Error::Weights(format!("expected scalar {global}")));
        };
        if !value.is_finite() || *value <= 0.0 {
            return Err(Error::Weights(format!("invalid {global}")));
        }
        Ok(Matrix {
            codes: self.reader.read_raw(name).map_err(weight_error)?,
            scales: self.reader.read_raw(&scales).map_err(weight_error)?,
            global: *value,
        })
    }

    fn upload_packed(
        &self,
        name: &str,
        shape: &[u64],
        codes: &[u8],
        scales: &[u8],
    ) -> Result<PreparedWeight, Error> {
        let view = WeightView::host_nvfp4(shape, codes, scales)
            .map_err(|e| Error::Weights(format!("{name}: {e}")))?;
        self.prepare_or_unsupported(&view, name)
    }

    pub(super) fn packed_projection(
        &self,
        name: &str,
        shape: &[u64],
    ) -> Result<PreparedWeight, Error> {
        let [rows, cols] = shape else {
            return Err(Error::Weights(format!("expected matrix {name}")));
        };
        let w = self.read_packed(name, *rows, *cols)?;
        let scales = nvfp4_scales_with_global(&w.scales, w.global).map_err(weight_error)?;
        self.upload_packed(name, shape, &w.codes, &scales)
    }

    pub(super) fn packed_rows(
        &self,
        label: &str,
        names: &[&str],
        rows: usize,
        cols: usize,
    ) -> Result<PreparedWeight, Error> {
        let matrices = names
            .iter()
            .map(|name| self.read_packed(name, rows as u64, cols as u64))
            .collect::<Result<Vec<_>, _>>()?;
        let parts: Vec<_> = matrices
            .iter()
            .map(|w| Nvfp4Part {
                codes: &w.codes,
                scales_e4m3: &w.scales,
                effective_global_scale: w.global,
            })
            .collect();
        let (codes, scales) = nvfp4_concat_rows(&parts, rows, cols).map_err(weight_error)?;
        self.upload_packed(
            label,
            &[(rows * names.len()) as u64, cols as u64],
            &codes,
            &scales,
        )
    }

    pub(super) fn packed_taps(
        &self,
        hidden: usize,
        taps: usize,
    ) -> Result<Vec<PreparedWeight>, Error> {
        if !hidden.is_multiple_of(16) {
            return Err(Error::Weights("NVFP4 tap splits a scale group".into()));
        }
        let width = hidden
            .checked_mul(taps)
            .ok_or_else(|| Error::Weights("tap width overflows".into()))?;
        let h = hidden as u64;
        let fc = self.read_packed("fc.weight", h, width as u64)?;
        (0..taps)
            .map(|i| {
                let codes = columns(&fc.codes, taps, i, hidden / 2);
                let raw = columns(&fc.scales, taps, i, hidden / 16);
                let scales = nvfp4_scales_with_global(&raw, fc.global).map_err(weight_error)?;
                self.upload_packed("fc.weight", &[h, h], &codes, &scales)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn taps_are_strided_across_output_rows() {
        let data = [1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(super::columns(&data, 2, 0, 2), [1, 2, 5, 6]);
        assert_eq!(super::columns(&data, 2, 1, 2), [3, 4, 7, 8]);
    }
}
