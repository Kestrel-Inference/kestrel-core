// SPDX-License-Identifier: Apache-2.0

//! Shared backend-op helpers for the generic DFlash2 draft runtime.

use kestrel_backend::{
    BackendError, Buffer, Context, EmbeddingArgs, GemmArgs, KvCacheWriteArgs, PreparedWeight,
    RmsNormArgs, RopeArgs, Stream, TensorView,
};
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_weights::dtype_size_bytes;

use super::DraftRuntimeError;
use super::workspace::RingKv;

pub(crate) fn backend_error(error: BackendError) -> DraftRuntimeError {
    DraftRuntimeError::Backend(error.to_string())
}

pub(crate) fn compute_elem_size(compute_dtype: u32) -> Result<u64, DraftRuntimeError> {
    if !matches!(
        compute_dtype,
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16
    ) {
        return Err(DraftRuntimeError::Unsupported(format!(
            "compute dtype {compute_dtype} is not supported; expected F32, F16, or BF16"
        )));
    }
    let size = dtype_size_bytes(compute_dtype).ok_or_else(|| {
        DraftRuntimeError::Unsupported(format!("compute dtype {compute_dtype} has no element size"))
    })?;
    u64::try_from(size)
        .map_err(|_| DraftRuntimeError::Backend("element size exceeds u64".to_string()))
}

pub(crate) fn to_u64(value: usize, what: &str) -> Result<u64, DraftRuntimeError> {
    u64::try_from(value).map_err(|_| DraftRuntimeError::Backend(format!("{what} exceeds u64")))
}

pub(crate) fn to_u32(value: u64, what: &str) -> Result<u32, DraftRuntimeError> {
    u32::try_from(value)
        .map_err(|_| DraftRuntimeError::InvalidInput(format!("{what} {value} exceeds u32 range")))
}

pub(crate) fn checked_mul(left: u64, right: u64, context: &str) -> Result<u64, DraftRuntimeError> {
    left.checked_mul(right)
        .ok_or_else(|| DraftRuntimeError::Backend(format!("{context} overflows u64")))
}

pub(crate) fn shape_bytes(shape: &[u64], elem_size: u64) -> Result<u64, DraftRuntimeError> {
    let elements = shape.iter().try_fold(1u64, |total, &dim| {
        total.checked_mul(dim).ok_or_else(|| {
            DraftRuntimeError::Backend("tensor element count overflows u64".to_string())
        })
    })?;
    elements
        .checked_mul(elem_size)
        .ok_or_else(|| DraftRuntimeError::Backend("tensor byte size overflows u64".to_string()))
}

pub(crate) fn alloc_shape(
    ctx: &Context,
    shape: &[u64],
    elem_size: u64,
) -> Result<Buffer, DraftRuntimeError> {
    let bytes = shape_bytes(shape, elem_size)?;
    ctx.alloc_buffer(bytes).map_err(backend_error)
}

pub(crate) fn upload_bytes(
    ctx: &Context,
    stream: &Stream,
    bytes: &[u8],
) -> Result<Buffer, DraftRuntimeError> {
    let len = u64::try_from(bytes.len())
        .map_err(|_| DraftRuntimeError::Backend("upload byte length exceeds u64".to_string()))?;
    let buffer = ctx.alloc_buffer(len).map_err(backend_error)?;
    if !bytes.is_empty() {
        ctx.copy_h2d(stream, bytes, &buffer, 0)
            .map_err(backend_error)?;
    }
    Ok(buffer)
}

pub(crate) fn f32s_to_ne_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    bytes
}

pub(crate) fn rotary_cache_values(
    max_context: usize,
    head_dim: usize,
    rope_theta: f64,
) -> Result<Vec<f32>, DraftRuntimeError> {
    if max_context == 0 {
        return Err(DraftRuntimeError::Config(
            "max_context must be positive for rotary cache".to_string(),
        ));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(DraftRuntimeError::Config(format!(
            "head_dim {head_dim} must be a positive even integer"
        )));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(DraftRuntimeError::Config(
            "rope_theta must be finite and positive".to_string(),
        ));
    }
    let half = head_dim / 2;
    let total = max_context
        .checked_mul(head_dim)
        .ok_or_else(|| DraftRuntimeError::Backend("rotary cache size overflows".to_string()))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(total)
        .map_err(|_| DraftRuntimeError::Backend("failed to allocate rotary cache".to_string()))?;
    values.resize(total, 0.0_f32);
    let mut inv_freq = Vec::with_capacity(half);
    for index in 0..half {
        let exponent = -2.0 * index as f64 / head_dim as f64;
        inv_freq.push(rope_theta.powf(exponent));
    }
    for position in 0..max_context {
        let start = position * head_dim;
        let row = &mut values[start..start + head_dim];
        let position_f64 = position as f64;
        for (index, &frequency) in inv_freq.iter().enumerate() {
            let angle = position_f64 * frequency;
            row[index] = angle.cos() as f32;
            row[half + index] = angle.sin() as f32;
        }
    }
    Ok(values)
}

pub(crate) fn view<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
) -> Result<TensorView<'a>, DraftRuntimeError> {
    TensorView::dense(buffer, dtype, shape).map_err(backend_error)
}

pub(crate) fn view_at<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
    byte_offset: u64,
) -> Result<TensorView<'a>, DraftRuntimeError> {
    TensorView::dense_at(buffer, dtype, shape, byte_offset).map_err(backend_error)
}

pub(super) struct DraftPass<'a> {
    pub(super) ctx: &'a Context,
    pub(super) stream: &'a Stream,
    pub(super) draft: &'a super::DraftRuntime,
    pub(super) rows: u64,
    pub(super) ring_offset: u64,
}

impl DraftPass<'_> {
    pub(super) fn embed(&self, weight: &PreparedWeight) -> Result<(), DraftRuntimeError> {
        let ws = &self.draft.workspace;
        let token_ids = ws.token_ids_view(self.rows)?;
        let out = view(
            &ws.hidden_a,
            self.draft.compute_dtype,
            &[self.rows, self.draft.config.hidden_size as u64],
        )?;
        self.ctx
            .embedding_lookup(
                self.stream,
                &EmbeddingArgs {
                    weight,
                    token_ids,
                    out,
                },
            )
            .map_err(backend_error)
    }

    pub(super) fn gemm_view(
        &self,
        input: TensorView<'_>,
        weight: &PreparedWeight,
        out: &Buffer,
        shape: [u64; 2],
        beta: f32,
    ) -> Result<(), DraftRuntimeError> {
        let c = view(out, self.draft.compute_dtype, &shape)?;
        let args = GemmArgs {
            a: input,
            weight,
            c,
            bias: None,
            alpha: 1.0,
            beta,
        };
        self.ctx.gemm(self.stream, &args).map_err(backend_error)
    }

    pub(super) fn gemm(
        &self,
        input: &Buffer,
        weight: &PreparedWeight,
        out: &Buffer,
        input_width: u64,
        output_width: u64,
    ) -> Result<(), DraftRuntimeError> {
        let input = view(input, self.draft.compute_dtype, &[self.rows, input_width])?;
        self.gemm_view(input, weight, out, [self.rows, output_width], 0.0)
    }

    pub(super) fn rms_norm(
        &self,
        input: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        shape: [u64; 2],
    ) -> Result<(), DraftRuntimeError> {
        let dtype = self.draft.compute_dtype;
        let [rows, hidden] = shape;
        let input_view = view(input, dtype, &[rows, hidden])?;
        let weight_view = view(weight, dtype, &[hidden])?;
        let out_view = view(out, dtype, &[rows, hidden])?;
        self.ctx
            .rms_norm(
                self.stream,
                &RmsNormArgs {
                    input: input_view,
                    weight: weight_view,
                    out: out_view,
                    eps: self.draft.config.rms_norm_eps,
                },
            )
            .map_err(backend_error)
    }

    pub(super) fn rotate(&self, q: &Buffer, k: &Buffer) -> Result<(), DraftRuntimeError> {
        let ws = &self.draft.workspace;
        let config = &self.draft.config;
        let dtype = self.draft.compute_dtype;
        let tokens = self.rows;
        let num_q_heads = config.num_attention_heads as u64;
        let num_kv_heads = config.num_key_value_heads as u64;
        let head_dim = config.head_dim as u64;
        let q_view = view(q, dtype, &[tokens, num_q_heads, head_dim])?;
        let k_view = view(k, dtype, &[tokens, num_kv_heads, head_dim])?;
        let rope_args = RopeArgs {
            q: q_view,
            k: Some(k_view),
            positions: ws.positions_view(tokens)?,
            cos_sin_cache: view(
                &ws.rope_cache,
                KESTREL_DTYPE_F32,
                &[self.draft.rope_max_positions as u64, head_dim],
            )?,
            rotary_dim: to_u32(head_dim, "rotary_dim")?,
            interleaved: false,
        };
        self.ctx
            .rope(self.stream, &rope_args)
            .map_err(backend_error)
    }

    pub(super) fn write_ring(
        &self,
        ring: &RingKv,
        k: &Buffer,
        v: &Buffer,
    ) -> Result<(), DraftRuntimeError> {
        let config = &self.draft.config;
        let dtype = self.draft.compute_dtype;
        let tokens = self.rows;
        let kv_heads = config.num_key_value_heads as u64;
        let head_dim = config.head_dim as u64;
        let ring_size = self.draft.ring_size as u64;
        let ring_offset = self.ring_offset;
        let args = KvCacheWriteArgs {
            k_cache: view_at(
                &ring.k,
                dtype,
                &[1, ring_size, kv_heads, head_dim],
                ring_offset,
            )?,
            v_cache: view_at(
                &ring.v,
                dtype,
                &[1, ring_size, kv_heads, head_dim],
                ring_offset,
            )?,
            k: view(k, dtype, &[tokens, kv_heads, head_dim])?,
            v: view(v, dtype, &[tokens, kv_heads, head_dim])?,
            slot_mapping: self.draft.workspace.slot_mapping_view(tokens)?,
        };
        self.ctx
            .kv_cache_write(self.stream, &args)
            .map_err(backend_error)
    }
}
