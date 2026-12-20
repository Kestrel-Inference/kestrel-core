// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32,
    KestrelPreparedWeight,
};

use super::{ExpertPoolLayout, HostQuantKind, HostQuantMatrix};
use crate::error::BackendError;
use crate::handles::{Context, PreparedWeight};
use crate::view::TensorView;

pub(super) fn validate_expert_pool_layout(layout: ExpertPoolLayout) -> Result<(), BackendError> {
    for (name, value) in [
        ("gate_up_rows", layout.gate_up_rows),
        ("gate_up_cols", layout.gate_up_cols),
        ("down_rows", layout.down_rows),
        ("down_cols", layout.down_cols),
    ] {
        if value == 0 {
            return Err(BackendError::invalid_argument(format!(
                "expert pool layout {name} must be positive"
            )));
        }
    }
    let divisor = layout.quant_kind.cols_divisor();
    if divisor > 1 {
        for (name, cols) in [
            ("gate_up_cols", layout.gate_up_cols),
            ("down_cols", layout.down_cols),
        ] {
            if !u64::from(cols).is_multiple_of(divisor) {
                let qualifier = if layout.quant_kind == HostQuantKind::W4Group32 {
                    "W4 group-32".to_string()
                } else {
                    format!("{:?}", layout.quant_kind)
                };
                return Err(BackendError::invalid_argument(format!(
                    "{qualifier} expert pool {name} {cols} must be divisible by {divisor}"
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_host_matrix(
    op: &str,
    name: &str,
    matrix: &HostQuantMatrix<'_>,
    rows: u32,
    cols: u32,
    kind: HostQuantKind,
) -> Result<(), BackendError> {
    if matrix.kind != kind {
        return Err(BackendError::invalid_argument(format!(
            "{op} {name} quant kind {:?} does not match pool quant kind {:?}",
            matrix.kind, kind
        )));
    }
    if matrix.rows != rows || matrix.cols != cols {
        return Err(BackendError::invalid_argument(format!(
            "{op} {name} shape [{}x{}] does not match pool layout [{rows}x{cols}]",
            matrix.rows, matrix.cols
        )));
    }
    let (expected_data, expected_scales) = kind.expected_bytes(rows, cols)?;
    let data_bytes = u64::try_from(matrix.data.len())
        .map_err(|_| BackendError::invalid_argument(format!("{op} data length exceeds u64")))?;
    let scale_bytes = u64::try_from(matrix.scales.len())
        .map_err(|_| BackendError::invalid_argument(format!("{op} scales length exceeds u64")))?;
    if data_bytes != expected_data {
        return Err(BackendError::invalid_argument(format!(
            "{op} {name} data has {data_bytes} bytes, expected {expected_data}"
        )));
    }
    if scale_bytes != expected_scales {
        return Err(BackendError::invalid_argument(format!(
            "{op} {name} scales have {scale_bytes} bytes, expected {expected_scales}"
        )));
    }
    if kind == HostQuantKind::Nvfp4 {
        validate_nvfp4_host_scales(matrix.scales)?;
    }
    if !kind.is_native() && (data_bytes == 0 || scale_bytes == 0) {
        return Err(BackendError::invalid_argument(format!(
            "{op} {name} data and scales must be non-empty"
        )));
    }
    if data_bytes == 0 {
        return Err(BackendError::invalid_argument(format!(
            "{op} {name} data must be non-empty"
        )));
    }
    Ok(())
}

/// Validates the trailing little-endian F32 global scale of canonical NVFP4
/// scales bytes (finite and positive).
pub(super) fn validate_nvfp4_host_scales(scales: &[u8]) -> Result<(), BackendError> {
    if scales.len() < 4 {
        return Err(BackendError::invalid_argument(
            "NVFP4 scales are missing the 4-byte global scale tail",
        ));
    }
    let tail = &scales[scales.len() - 4..];
    let global = f32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
    if !global.is_finite() || global <= 0.0 {
        return Err(BackendError::invalid_argument(format!(
            "NVFP4 effective global scale {global} must be finite and positive"
        )));
    }
    Ok(())
}

pub(super) fn validate_pool_matches(
    layout: ExpertPoolLayout,
    moe_intermediate_size: u32,
    hidden_size: u32,
) -> Result<(), BackendError> {
    let expected_gate_up_rows = u64::from(moe_intermediate_size)
        .checked_mul(2)
        .ok_or_else(|| BackendError::invalid_argument("moe_intermediate_size overflows u64"))?;
    let expected = [
        (u64::from(layout.gate_up_rows), expected_gate_up_rows),
        (u64::from(layout.gate_up_cols), u64::from(hidden_size)),
        (u64::from(layout.down_rows), u64::from(hidden_size)),
        (
            u64::from(layout.down_cols),
            u64::from(moe_intermediate_size),
        ),
    ];
    if expected.iter().any(|(actual, want)| actual != want) {
        return Err(BackendError::invalid_argument(format!(
            "moe_forward_cached expert pool layout gate_up [{}x{}], down [{}x{}] does not match moe_intermediate_size {moe_intermediate_size} and hidden_size {hidden_size}",
            layout.gate_up_rows, layout.gate_up_cols, layout.down_rows, layout.down_cols
        )));
    }
    Ok(())
}

pub(super) fn validate_geometry(
    op: &str,
    num_experts: u32,
    top_k: u32,
    hidden_size: u32,
) -> Result<(), BackendError> {
    if num_experts == 0 {
        return Err(BackendError::invalid_argument(format!(
            "{op} num_experts must be positive"
        )));
    }
    if top_k == 0 || top_k > num_experts {
        return Err(BackendError::invalid_argument(format!(
            "{op} top_k {top_k} must be in 1..={num_experts}"
        )));
    }
    if hidden_size == 0 {
        return Err(BackendError::invalid_argument(format!(
            "{op} hidden_size must be positive"
        )));
    }
    Ok(())
}

pub(super) fn validate_selection_views(
    op: &str,
    tokens: u64,
    top_k: u32,
    selected_idx: &TensorView<'_>,
    selected_prob: &TensorView<'_>,
) -> Result<(), BackendError> {
    require_rank(op, "selected_idx", selected_idx, 2)?;
    require_dtype(op, "selected_idx", selected_idx, KESTREL_DTYPE_UINT32)?;
    require_shape(
        op,
        "selected_idx",
        selected_idx,
        &[tokens, u64::from(top_k)],
    )?;
    require_rank(op, "selected_prob", selected_prob, 2)?;
    require_dtype(op, "selected_prob", selected_prob, KESTREL_DTYPE_F32)?;
    require_shape(
        op,
        "selected_prob",
        selected_prob,
        &[tokens, u64::from(top_k)],
    )?;
    Ok(())
}

pub(super) fn validate_compute_dtype(
    op: &str,
    name: &str,
    view: &TensorView<'_>,
) -> Result<(), BackendError> {
    match view.dtype() {
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Ok(()),
        dtype => Err(BackendError::invalid_argument(format!(
            "{op} {name} dtype {dtype} is not a compute dtype"
        ))),
    }
}

pub(super) fn validate_optional_weight(
    context: &Context,
    weight: Option<&PreparedWeight>,
) -> Result<(), BackendError> {
    match weight {
        Some(weight) => context.validate_prepared_weight(weight),
        None => Ok(()),
    }
}

pub(super) fn raw_optional_weight(weight: Option<&PreparedWeight>) -> *mut KestrelPreparedWeight {
    match weight {
        Some(weight) => weight.raw(),
        None => std::ptr::null_mut(),
    }
}

pub(super) fn require_rank(
    op: &str,
    name: &str,
    view: &TensorView<'_>,
    rank: u32,
) -> Result<(), BackendError> {
    if view.rank() != rank {
        return Err(BackendError::invalid_argument(format!(
            "{op} {name} must have rank {rank}, got {}",
            view.rank()
        )));
    }
    Ok(())
}

pub(super) fn require_dtype(
    op: &str,
    name: &str,
    view: &TensorView<'_>,
    dtype: u32,
) -> Result<(), BackendError> {
    if view.dtype() != dtype {
        return Err(BackendError::invalid_argument(format!(
            "{op} {name} dtype {} does not match expected {dtype}",
            view.dtype()
        )));
    }
    Ok(())
}

pub(super) fn require_shape(
    op: &str,
    name: &str,
    view: &TensorView<'_>,
    expected: &[u64],
) -> Result<(), BackendError> {
    if view.shape() != expected {
        return Err(BackendError::invalid_argument(format!(
            "{op} {name} shape {:?} does not match expected {expected:?}",
            view.shape()
        )));
    }
    Ok(())
}
