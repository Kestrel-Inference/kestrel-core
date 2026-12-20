// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_INT4, KESTREL_DTYPE_INT8, KESTREL_DTYPE_INT32,
    KESTREL_DTYPE_INT64, KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_DTYPE_UINT64,
    KESTREL_DTYPE_UNKNOWN, KESTREL_MAX_TENSOR_RANK, KESTREL_QUANT_BLOCK_SCALED,
    KESTREL_QUANT_NVFP4, KESTREL_QUANT_PER_CHANNEL, KESTREL_SOURCE_DEVICE, KESTREL_SOURCE_HOST,
    KESTREL_TENSOR_FLAG_NONE, KestrelDataSource, KestrelQuantSchema, KestrelTensorView,
    KestrelWeightView, empty_data_source, empty_tensor_view, empty_weight_view, quant_schema_plain,
};

use crate::error::BackendError;
use crate::handles::Buffer;
use crate::inner::ContextInner;
use crate::ops::HostQuantKind;

const MAX_RANK: usize = KESTREL_MAX_TENSOR_RANK as usize;
const WEIGHT_RANK: u32 = 2;

struct DenseLayout {
    rank: u32,
    shape: [u64; MAX_RANK],
    strides: [u64; MAX_RANK],
    numel: u64,
}

#[derive(Debug)]
pub struct TensorView<'a> {
    buffer: &'a Buffer,
    dtype: u32,
    quant: KestrelQuantSchema,
    byte_offset: u64,
    rank: u32,
    shape: [u64; MAX_RANK],
    strides: [u64; MAX_RANK],
    flags: u32,
}

impl<'a> TensorView<'a> {
    pub fn dense(buffer: &'a Buffer, dtype: u32, shape: &[u64]) -> Result<Self, BackendError> {
        Self::dense_at(buffer, dtype, shape, 0)
    }

    pub fn dense_at(
        buffer: &'a Buffer,
        dtype: u32,
        shape: &[u64],
        byte_offset: u64,
    ) -> Result<Self, BackendError> {
        let layout = dense_layout(shape)?;
        let element_bytes = dtype_element_bytes(dtype)?;
        check_tensor_extent(byte_offset, layout.numel, element_bytes, buffer.len())?;
        Ok(Self {
            buffer,
            dtype,
            quant: quant_schema_plain(dtype),
            byte_offset,
            rank: layout.rank,
            shape: layout.shape,
            strides: layout.strides,
            flags: KESTREL_TENSOR_FLAG_NONE,
        })
    }

    pub fn with_quant(mut self, quant: KestrelQuantSchema) -> Result<Self, BackendError> {
        validate_quant_schema(&quant)?;
        self.quant = quant;
        Ok(self)
    }

    pub fn dtype(&self) -> u32 {
        self.dtype
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    pub fn shape(&self) -> &[u64] {
        &self.shape[..self.rank as usize]
    }

    pub fn buffer(&self) -> &'a Buffer {
        self.buffer
    }

    pub(crate) fn raw(&self) -> KestrelTensorView {
        KestrelTensorView {
            struct_size: kestrel_backend_abi::abi_size::<KestrelTensorView>(),
            dtype: self.dtype,
            quant: self.quant,
            buffer: self.buffer.raw(),
            byte_offset: self.byte_offset,
            rank: self.rank,
            flags: self.flags,
            shape: self.shape,
            strides: self.strides,
        }
    }

    /// Returns the raw ABI tensor view for this configured view.
    ///
    /// The view embeds the raw buffer handle owned by [`Buffer`]; callers must
    /// only pass it to a plugin operation while this tensor view and its
    /// buffer are alive and belong to the same context as the operation.
    pub fn raw_abi_view(&self) -> KestrelTensorView {
        self.raw()
    }

    /// Returns whether this tensor view's byte span overlaps `other`.
    pub fn overlaps(&self, other: &TensorView<'_>) -> bool {
        if !std::ptr::eq(self.buffer, other.buffer) {
            return false;
        }
        let Some((start, end)) = self.byte_span() else {
            return true;
        };
        let Some((other_start, other_end)) = other.byte_span() else {
            return true;
        };
        if start == end || other_start == other_end {
            return false;
        }
        start < other_end && other_start < end
    }

    fn byte_span(&self) -> Option<(u64, u64)> {
        if self.rank == 0 {
            return None;
        }
        let element_bytes = dtype_element_bytes(self.dtype).ok()?;
        let mut extent: u64 = 0;
        for index in 0..self.rank as usize {
            let dimension = self.shape[index];
            if dimension == 0 {
                return Some((self.byte_offset, self.byte_offset));
            }
            let term = dimension.checked_sub(1)?.checked_mul(self.strides[index])?;
            extent = extent.checked_add(term)?;
        }
        let numel = extent.checked_add(1)?;
        let bytes = numel.checked_mul(element_bytes)?;
        let end = self.byte_offset.checked_add(bytes)?;
        Some((self.byte_offset, end))
    }
}

pub(crate) fn raw_optional(view: Option<&TensorView<'_>>) -> KestrelTensorView {
    match view {
        Some(view) => view.raw(),
        None => empty_tensor_view(),
    }
}

#[derive(Clone, Copy, Debug)]
pub enum WeightDataSource<'a> {
    Host(&'a [u8]),
    Device {
        buffer: &'a Buffer,
        byte_offset: u64,
        byte_length: u64,
    },
}

impl WeightDataSource<'_> {
    fn validate(&self) -> Result<(), BackendError> {
        match *self {
            WeightDataSource::Host(_) => Ok(()),
            WeightDataSource::Device {
                buffer,
                byte_offset,
                byte_length,
            } => {
                let end = byte_offset.checked_add(byte_length).ok_or_else(|| {
                    BackendError::invalid_argument("weight data byte range overflows u64")
                })?;
                if end > buffer.len() {
                    return Err(BackendError::invalid_argument(format!(
                        "weight data byte range {byte_offset}..{end} exceeds buffer length {}",
                        buffer.len()
                    )));
                }
                Ok(())
            }
        }
    }

    fn to_raw(self) -> KestrelDataSource {
        let mut raw = empty_data_source();
        match self {
            WeightDataSource::Host(bytes) => {
                raw.kind = KESTREL_SOURCE_HOST;
                raw.host_data = bytes.as_ptr().cast::<std::ffi::c_void>();
                raw.host_bytes = bytes.len() as u64;
            }
            WeightDataSource::Device {
                buffer,
                byte_offset,
                byte_length,
            } => {
                raw.kind = KESTREL_SOURCE_DEVICE;
                raw.buffer = buffer.raw();
                raw.byte_offset = byte_offset;
                raw.byte_length = byte_length;
            }
        }
        raw
    }

    fn context_inner(&self) -> Option<&Arc<ContextInner>> {
        match self {
            WeightDataSource::Host(_) => None,
            WeightDataSource::Device { buffer, .. } => Some(buffer.context_inner()),
        }
    }

    fn declared_bytes(&self) -> u64 {
        match self {
            WeightDataSource::Host(bytes) => bytes.len() as u64,
            WeightDataSource::Device { byte_length, .. } => *byte_length,
        }
    }
}

#[derive(Debug)]
pub struct WeightView<'a> {
    dtype: u32,
    quant: KestrelQuantSchema,
    flags: u32,
    shape: [u64; MAX_RANK],
    strides: [u64; MAX_RANK],
    data: WeightDataSource<'a>,
    scales: Option<WeightDataSource<'a>>,
    zero_points: Option<WeightDataSource<'a>>,
}

impl<'a> WeightView<'a> {
    pub fn host(dtype: u32, shape: &[u64], data: &'a [u8]) -> Result<Self, BackendError> {
        let (layout, expected_bytes) = weight_layout(dtype, shape)?;
        let data_bytes = usize_to_u64(data.len(), "host weight data")?;
        if data_bytes != expected_bytes {
            return Err(BackendError::invalid_argument(format!(
                "host weight data has {data_bytes} bytes, expected {expected_bytes}"
            )));
        }
        Ok(Self::from_layout(
            dtype,
            layout,
            WeightDataSource::Host(data),
        ))
    }

    pub fn device(
        dtype: u32,
        shape: &[u64],
        buffer: &'a Buffer,
        byte_offset: u64,
        byte_length: u64,
    ) -> Result<Self, BackendError> {
        let (layout, expected_bytes) = weight_layout(dtype, shape)?;
        if byte_length != expected_bytes {
            return Err(BackendError::invalid_argument(format!(
                "device weight byte_length is {byte_length}, expected {expected_bytes}"
            )));
        }
        let data = WeightDataSource::Device {
            buffer,
            byte_offset,
            byte_length,
        };
        data.validate()?;
        Ok(Self::from_layout(dtype, layout, data))
    }

    pub fn with_quant(mut self, quant: KestrelQuantSchema) -> Result<Self, BackendError> {
        validate_quant_schema(&quant)?;
        self.quant = quant;
        Ok(self)
    }

    pub fn with_scales(mut self, data: WeightDataSource<'a>) -> Result<Self, BackendError> {
        data.validate()?;
        self.scales = Some(data);
        Ok(self)
    }

    pub fn with_zero_points(mut self, data: WeightDataSource<'a>) -> Result<Self, BackendError> {
        data.validate()?;
        self.zero_points = Some(data);
        Ok(self)
    }

    /// Builds a canonical v1.0 INT4 group-32 symmetric block-scaled weight.
    pub fn host_block_scaled_int4(
        shape: &[u64],
        data: &'a [u8],
        scales: &'a [u8],
        group_size: u32,
    ) -> Result<Self, BackendError> {
        Self::quantized(
            KESTREL_QUANT_BLOCK_SCALED,
            group_size,
            shape,
            WeightDataSource::Host(data),
            WeightDataSource::Host(scales),
            None,
        )
    }

    /// Builds a canonical v1.0 INT8 symmetric per-channel weight.
    pub fn host_per_channel_int8(
        shape: &[u64],
        data: &'a [u8],
        scales: &'a [u8],
    ) -> Result<Self, BackendError> {
        Self::quantized(
            KESTREL_QUANT_PER_CHANNEL,
            0,
            shape,
            WeightDataSource::Host(data),
            WeightDataSource::Host(scales),
            None,
        )
    }

    /// Builds a canonical NVFP4 E2M1 group-16 weight from host bytes.
    ///
    /// `data` is `rows * cols / 2` raw nibbles (low nibble even column, high
    /// nibble odd column). `scales` is `rows * (cols / 16)` E4M3FN scale bytes
    /// followed by a trailing little-endian F32 effective global scale.
    pub fn host_nvfp4(
        shape: &[u64],
        data: &'a [u8],
        scales: &'a [u8],
    ) -> Result<Self, BackendError> {
        Self::nvfp4(
            shape,
            WeightDataSource::Host(data),
            WeightDataSource::Host(scales),
        )
    }

    /// Builds a canonical NVFP4 weight from host or device sources.
    pub fn nvfp4(
        shape: &[u64],
        data: WeightDataSource<'a>,
        scales: WeightDataSource<'a>,
    ) -> Result<Self, BackendError> {
        Self::quantized(KESTREL_QUANT_NVFP4, 16, shape, data, scales, None)
    }

    /// Builds a native GGUF/OCP MX raw-block weight from host bytes.
    ///
    /// The logical shape is `[rows, cols]`, `cols` must be divisible by the
    /// format block_elements, and `data` must contain exactly the row-major
    /// raw block payload with no separate scales source.
    pub fn host_native_quant(
        kind: HostQuantKind,
        shape: &[u64],
        data: &'a [u8],
    ) -> Result<Self, BackendError> {
        Self::native_quant(kind, shape, WeightDataSource::Host(data))
    }

    /// Builds a native GGUF/OCP MX raw-block weight from a host or device
    /// source. Scales are embedded in the blocks and must not be attached.
    pub fn native_quant(
        kind: HostQuantKind,
        shape: &[u64],
        data: WeightDataSource<'a>,
    ) -> Result<Self, BackendError> {
        if !kind.is_native() {
            return Err(BackendError::invalid_argument(format!(
                "native_quant requires a native GGUF/MX kind, got {kind:?}"
            )));
        }
        if shape.len() != WEIGHT_RANK as usize {
            return Err(BackendError::invalid_argument(format!(
                "native weight rank must be {WEIGHT_RANK}, got {}",
                shape.len()
            )));
        }
        let layout = dense_layout(shape)?;
        let rows = layout.shape[0];
        let cols = layout.shape[1];
        if rows == 0 || cols == 0 {
            return Err(BackendError::invalid_argument(
                "native weight dimensions must be positive",
            ));
        }
        let (expected_data, expected_scales) = kind.expected_bytes_u64(rows, cols)?;
        debug_assert_eq!(expected_scales, 0);
        data.validate()?;
        let data_bytes = data.declared_bytes();
        if data_bytes != expected_data {
            return Err(BackendError::invalid_argument(format!(
                "{kind:?} weight data has {data_bytes} bytes, expected {expected_data}"
            )));
        }
        let quant = KestrelQuantSchema {
            struct_size: kestrel_backend_abi::abi_size::<KestrelQuantSchema>(),
            kind: kind.abi_quant_kind(),
            storage_dtype: KESTREL_DTYPE_UINT8,
            scale_dtype: KESTREL_DTYPE_UNKNOWN,
            zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
            group_size: kind.group_size(),
            flags: 0,
            reserved0: 0,
        };
        Ok(Self {
            dtype: KESTREL_DTYPE_UINT8,
            quant,
            flags: KESTREL_TENSOR_FLAG_NONE,
            shape: layout.shape,
            strides: layout.strides,
            data,
            scales: None,
            zero_points: None,
        })
    }

    /// Builds a canonical v1.0 quantized weight from host or device sources.
    pub fn quantized(
        kind: u32,
        group_size: u32,
        shape: &[u64],
        data: WeightDataSource<'a>,
        scales: WeightDataSource<'a>,
        zero_points: Option<WeightDataSource<'a>>,
    ) -> Result<Self, BackendError> {
        let (storage_dtype, scale_dtype, expected_group) = match kind {
            KESTREL_QUANT_BLOCK_SCALED => (KESTREL_DTYPE_INT4, KESTREL_DTYPE_F16, 32_u32),
            KESTREL_QUANT_PER_CHANNEL => (KESTREL_DTYPE_INT8, KESTREL_DTYPE_F16, 0_u32),
            KESTREL_QUANT_NVFP4 => (KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT8, 16_u32),
            _ => {
                return Err(BackendError::invalid_argument(format!(
                    "unsupported quantized weight kind {kind}"
                )));
            }
        };
        if group_size != expected_group {
            return Err(BackendError::invalid_argument(format!(
                "quant kind {kind} requires group_size {expected_group}, got {group_size}"
            )));
        }
        if zero_points.is_some() {
            return Err(BackendError::invalid_argument(
                "canonical quantized weights are symmetric; zero_points must be absent",
            ));
        }
        if shape.len() != WEIGHT_RANK as usize {
            return Err(BackendError::invalid_argument(format!(
                "quantized weight rank must be {WEIGHT_RANK}, got {}",
                shape.len()
            )));
        }
        let layout = dense_layout(shape)?;
        let rows = layout.shape[0];
        let cols = layout.shape[1];
        if rows == 0 || cols == 0 {
            return Err(BackendError::invalid_argument(
                "quantized weight dimensions must be positive",
            ));
        }
        let (expected_data, expected_scales) = match kind {
            KESTREL_QUANT_BLOCK_SCALED => {
                if cols % u64::from(group_size) != 0 {
                    return Err(BackendError::invalid_argument(format!(
                        "INT4 block-scaled weight columns {cols} are not divisible by group_size {group_size}"
                    )));
                }
                let packed = layout.numel.checked_div(2).ok_or_else(|| {
                    BackendError::invalid_argument("packed weight size overflows")
                })?;
                let groups = cols / u64::from(group_size);
                let scale_count = rows
                    .checked_mul(groups)
                    .ok_or_else(|| BackendError::invalid_argument("scale count overflows"))?;
                let scales = scale_count
                    .checked_mul(2)
                    .ok_or_else(|| BackendError::invalid_argument("scale bytes overflow"))?;
                (packed, scales)
            }
            KESTREL_QUANT_PER_CHANNEL => {
                let scales = rows
                    .checked_mul(2)
                    .ok_or_else(|| BackendError::invalid_argument("scale bytes overflow"))?;
                (layout.numel, scales)
            }
            KESTREL_QUANT_NVFP4 => {
                if cols % 16 != 0 {
                    return Err(BackendError::invalid_argument(format!(
                        "NVFP4 weight columns {cols} are not divisible by 16"
                    )));
                }
                let packed = layout.numel.checked_div(2).ok_or_else(|| {
                    BackendError::invalid_argument("NVFP4 packed weight size overflows")
                })?;
                let groups = cols / 16;
                let scale_count = rows
                    .checked_mul(groups)
                    .ok_or_else(|| BackendError::invalid_argument("NVFP4 scale count overflows"))?;
                let scales = scale_count
                    .checked_add(4)
                    .ok_or_else(|| BackendError::invalid_argument("NVFP4 scale bytes overflow"))?;
                (packed, scales)
            }
            _ => unreachable!("quant kind validated above"),
        };
        data.validate()?;
        scales.validate()?;
        let data_bytes = data.declared_bytes();
        let scale_bytes = scales.declared_bytes();
        if data_bytes != expected_data {
            return Err(BackendError::invalid_argument(format!(
                "quantized weight data has {data_bytes} bytes, expected {expected_data}"
            )));
        }
        if scale_bytes != expected_scales {
            return Err(BackendError::invalid_argument(format!(
                "quantized weight scales have {scale_bytes} bytes, expected {expected_scales}"
            )));
        }
        if kind == KESTREL_QUANT_NVFP4
            && let WeightDataSource::Host(bytes) = scales
        {
            validate_nvfp4_scales_bytes(bytes)?;
        }
        let quant = KestrelQuantSchema {
            struct_size: kestrel_backend_abi::abi_size::<KestrelQuantSchema>(),
            kind,
            storage_dtype,
            scale_dtype,
            zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
            group_size,
            flags: 0,
            reserved0: 0,
        };
        Ok(Self {
            dtype: storage_dtype,
            quant,
            flags: KESTREL_TENSOR_FLAG_NONE,
            shape: layout.shape,
            strides: layout.strides,
            data,
            scales: Some(scales),
            zero_points: None,
        })
    }

    pub(crate) fn raw(&self) -> KestrelWeightView {
        let mut raw = empty_weight_view();
        raw.dtype = self.dtype;
        raw.quant = self.quant;
        raw.rank = WEIGHT_RANK;
        raw.flags = self.flags;
        raw.shape = self.shape;
        raw.strides = self.strides;
        raw.data = self.data.to_raw();
        raw.scales = self
            .scales
            .map(|source| source.to_raw())
            .unwrap_or_else(empty_data_source);
        raw.zero_points = self
            .zero_points
            .map(|source| source.to_raw())
            .unwrap_or_else(empty_data_source);
        raw
    }

    /// Returns the logical `[rows, cols]` weight shape.
    pub fn shape(&self) -> [u64; 2] {
        [self.shape[0], self.shape[1]]
    }

    pub(crate) fn ensure_context(&self, context: &Arc<ContextInner>) -> Result<(), BackendError> {
        let sources = [Some(self.data), self.scales, self.zero_points];
        for source in sources.into_iter().flatten() {
            if let Some(source_context) = source.context_inner()
                && !Arc::ptr_eq(source_context, context)
            {
                return Err(BackendError::invalid_argument(
                    "weight data source belongs to a different backend context",
                ));
            }
        }
        Ok(())
    }

    fn from_layout(dtype: u32, layout: DenseLayout, data: WeightDataSource<'a>) -> Self {
        Self {
            dtype,
            quant: quant_schema_plain(dtype),
            flags: KESTREL_TENSOR_FLAG_NONE,
            shape: layout.shape,
            strides: layout.strides,
            data,
            scales: None,
            zero_points: None,
        }
    }
}

fn dtype_element_bytes(dtype: u32) -> Result<u64, BackendError> {
    match dtype {
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_INT32 | KESTREL_DTYPE_UINT32 => Ok(4),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Ok(2),
        KESTREL_DTYPE_FP8_E4M3
        | KESTREL_DTYPE_FP8_E5M2
        | KESTREL_DTYPE_INT8
        | KESTREL_DTYPE_UINT8 => Ok(1),
        KESTREL_DTYPE_INT64 | KESTREL_DTYPE_UINT64 => Ok(8),
        _ => Err(BackendError::invalid_argument(format!(
            "unsupported dtype {dtype} for tensor views"
        ))),
    }
}

fn dense_layout(shape: &[u64]) -> Result<DenseLayout, BackendError> {
    if shape.is_empty() || shape.len() > MAX_RANK {
        return Err(BackendError::invalid_argument(format!(
            "tensor rank must be between 1 and {MAX_RANK}, got {}",
            shape.len()
        )));
    }
    let rank = shape.len();
    let mut padded_shape = [0u64; MAX_RANK];
    padded_shape[..rank].copy_from_slice(shape);
    let mut strides = [0u64; MAX_RANK];
    let mut stride: u64 = 1;
    for index in (0..rank).rev() {
        strides[index] = stride;
        stride = stride
            .checked_mul(shape[index])
            .ok_or_else(|| BackendError::invalid_argument("tensor shape size overflows u64"))?;
    }
    Ok(DenseLayout {
        rank: u32::try_from(rank)
            .map_err(|_| BackendError::invalid_argument("tensor rank exceeds u32"))?,
        shape: padded_shape,
        strides,
        numel: stride,
    })
}

fn weight_layout(dtype: u32, shape: &[u64]) -> Result<(DenseLayout, u64), BackendError> {
    if shape.len() != WEIGHT_RANK as usize {
        return Err(BackendError::invalid_argument(format!(
            "weight rank must be {WEIGHT_RANK}, got {}",
            shape.len()
        )));
    }
    let layout = dense_layout(shape)?;
    let element_bytes = dtype_element_bytes(dtype)?;
    let expected_bytes = layout
        .numel
        .checked_mul(element_bytes)
        .ok_or_else(|| BackendError::invalid_argument("weight byte size overflows u64"))?;
    Ok((layout, expected_bytes))
}

fn check_tensor_extent(
    byte_offset: u64,
    numel: u64,
    element_bytes: u64,
    buffer_len: u64,
) -> Result<(), BackendError> {
    let span = numel
        .checked_mul(element_bytes)
        .ok_or_else(|| BackendError::invalid_argument("tensor byte span overflows u64"))?;
    let end = byte_offset
        .checked_add(span)
        .ok_or_else(|| BackendError::invalid_argument("tensor byte range overflows u64"))?;
    if end > buffer_len {
        return Err(BackendError::invalid_argument(format!(
            "tensor byte range {byte_offset}..{end} exceeds buffer length {buffer_len}"
        )));
    }
    Ok(())
}

fn validate_quant_schema(quant: &KestrelQuantSchema) -> Result<(), BackendError> {
    let base_size = kestrel_backend_abi::abi_size::<KestrelQuantSchema>();
    if quant.struct_size < base_size {
        return Err(BackendError::invalid_argument(format!(
            "quant schema struct_size {} is smaller than {base_size}",
            quant.struct_size
        )));
    }
    if quant.kind == KESTREL_QUANT_NVFP4
        && (quant.storage_dtype != KESTREL_DTYPE_UINT8
            || quant.scale_dtype != KESTREL_DTYPE_UINT8
            || quant.zero_point_dtype != KESTREL_DTYPE_UNKNOWN
            || quant.group_size != 16
            || quant.flags != 0
            || quant.reserved0 != 0)
    {
        return Err(BackendError::invalid_argument(
            "NVFP4 quant schema requires UINT8 data/scales, group_size 16, flags 0, reserved0 0 and no zero points",
        ));
    }
    Ok(())
}

fn validate_nvfp4_scales_bytes(scales: &[u8]) -> Result<(), BackendError> {
    if scales.len() < 4 {
        return Err(BackendError::invalid_argument(
            "NVFP4 scales buffer is missing the 4-byte global scale tail",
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

fn usize_to_u64(value: usize, what: &str) -> Result<u64, BackendError> {
    u64::try_from(value)
        .map_err(|_| BackendError::invalid_argument(format!("{what} length exceeds u64")))
}

#[cfg(test)]
mod tests;
