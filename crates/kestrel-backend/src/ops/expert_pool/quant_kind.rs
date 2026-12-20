// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{
    KESTREL_QUANT_BLOCK_SCALED, KESTREL_QUANT_GGUF_IQ1_M, KESTREL_QUANT_GGUF_IQ1_S,
    KESTREL_QUANT_GGUF_IQ2_S, KESTREL_QUANT_GGUF_IQ2_XS, KESTREL_QUANT_GGUF_IQ2_XXS,
    KESTREL_QUANT_GGUF_IQ3_S, KESTREL_QUANT_GGUF_IQ3_XXS, KESTREL_QUANT_GGUF_IQ4_NL,
    KESTREL_QUANT_GGUF_IQ4_XS, KESTREL_QUANT_GGUF_Q2_K, KESTREL_QUANT_GGUF_Q3_K,
    KESTREL_QUANT_GGUF_Q4_0, KESTREL_QUANT_GGUF_Q4_1, KESTREL_QUANT_GGUF_Q4_K,
    KESTREL_QUANT_GGUF_Q5_0, KESTREL_QUANT_GGUF_Q5_1, KESTREL_QUANT_GGUF_Q5_K,
    KESTREL_QUANT_GGUF_Q6_K, KESTREL_QUANT_GGUF_Q8_0, KESTREL_QUANT_GGUF_Q8_1,
    KESTREL_QUANT_GGUF_Q8_K, KESTREL_QUANT_MXFP4, KESTREL_QUANT_MXFP8_E4M3,
    KESTREL_QUANT_MXFP8_E5M2, KESTREL_QUANT_NVFP4, KESTREL_QUANT_PER_CHANNEL,
};
use kestrel_weights::{GgufQuantType, MxFormat};

use crate::error::BackendError;

/// Canonical host-side quantized expert layout kind (ABI v1.5) or native
/// GGUF/OCP MX block format stored as raw row-major blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    non_camel_case_types,
    reason = "Keep quantization names aligned with the wire format"
)]
pub enum HostQuantKind {
    /// Signed INT4 group-32 block-scaled canonical layout.
    W4Group32,
    /// Signed INT8 per-channel canonical layout (one F16 scale per row).
    W8PerChannel,
    /// Native GGML Q4_0 blocks (32 elements, 18 bytes per block).
    GgufQ4_0,
    /// Native GGML Q4_1 blocks (32 elements, 20 bytes per block).
    GgufQ4_1,
    /// Native GGML Q5_0 blocks (32 elements, 22 bytes per block).
    GgufQ5_0,
    /// Native GGML Q5_1 blocks (32 elements, 24 bytes per block).
    GgufQ5_1,
    /// Native GGML Q8_0 blocks (32 elements, 34 bytes per block).
    GgufQ8_0,
    /// Native GGML Q8_1 blocks (32 elements, 36 bytes per block).
    GgufQ8_1,
    /// Native GGML Q2_K blocks (256 elements, 84 bytes per block).
    GgufQ2_K,
    /// Native GGML Q3_K blocks (256 elements, 110 bytes per block).
    GgufQ3_K,
    /// Native GGML Q4_K blocks (256 elements, 144 bytes per block).
    GgufQ4_K,
    /// Native GGML Q5_K blocks (256 elements, 176 bytes per block).
    GgufQ5_K,
    /// Native GGML Q6_K blocks (256 elements, 210 bytes per block).
    GgufQ6_K,
    /// Native GGML Q8_K blocks (256 elements, 292 bytes per block).
    GgufQ8_K,
    /// Native GGML IQ4_NL blocks (32 elements, 18 bytes per block).
    GgufIQ4_NL,
    /// Native GGML IQ4_XS blocks (256 elements, 136 bytes per block).
    GgufIQ4_XS,
    /// Native GGML IQ3_XXS blocks (256 elements, 98 bytes per block).
    GgufIQ3_XXS,
    /// Native GGML IQ3_S blocks (256 elements, 110 bytes per block).
    GgufIQ3_S,
    /// Native GGML IQ2_XXS blocks (256 elements, 66 bytes per block).
    GgufIQ2_XXS,
    /// Native GGML IQ2_XS blocks (256 elements, 74 bytes per block).
    GgufIQ2_XS,
    /// Native GGML IQ2_S blocks (256 elements, 82 bytes per block).
    GgufIQ2_S,
    /// Native GGML IQ1_S blocks (256 elements, 66 bytes per block).
    GgufIQ1_S,
    /// Native GGML IQ1_M blocks (256 elements, 56 bytes per block).
    GgufIQ1_M,
    /// Native OCP MXFP4 (E2M1) blocks (32 elements, 17 bytes per block).
    MxFp4E2M1,
    /// Native OCP MXFP8 (E4M3) blocks (32 elements, 33 bytes per block).
    MxFp8E4M3,
    /// Native OCP MXFP8 (E5M2) blocks (32 elements, 33 bytes per block).
    MxFp8E5M2,
    /// NVFP4 E2M1 group-16 layout with E4M3 scales plus trailing F32 global
    /// scale (data = rows*cols/2 bytes, scales = rows*(cols/16)+4 bytes).
    Nvfp4,
}

impl HostQuantKind {
    /// Maps an ABI `KestrelQuantSchema.kind` / `KestrelHostQuantMatrix.quant_kind`
    /// value to its host-side layout kind.
    pub const fn from_abi_quant_kind(kind: u32) -> Option<Self> {
        let value = match kind {
            KESTREL_QUANT_BLOCK_SCALED => Self::W4Group32,
            KESTREL_QUANT_PER_CHANNEL => Self::W8PerChannel,
            KESTREL_QUANT_GGUF_Q4_0 => Self::GgufQ4_0,
            KESTREL_QUANT_GGUF_Q4_1 => Self::GgufQ4_1,
            KESTREL_QUANT_GGUF_Q5_0 => Self::GgufQ5_0,
            KESTREL_QUANT_GGUF_Q5_1 => Self::GgufQ5_1,
            KESTREL_QUANT_GGUF_Q8_0 => Self::GgufQ8_0,
            KESTREL_QUANT_GGUF_Q8_1 => Self::GgufQ8_1,
            KESTREL_QUANT_GGUF_Q2_K => Self::GgufQ2_K,
            KESTREL_QUANT_GGUF_Q3_K => Self::GgufQ3_K,
            KESTREL_QUANT_GGUF_Q4_K => Self::GgufQ4_K,
            KESTREL_QUANT_GGUF_Q5_K => Self::GgufQ5_K,
            KESTREL_QUANT_GGUF_Q6_K => Self::GgufQ6_K,
            KESTREL_QUANT_GGUF_Q8_K => Self::GgufQ8_K,
            KESTREL_QUANT_GGUF_IQ4_NL => Self::GgufIQ4_NL,
            KESTREL_QUANT_GGUF_IQ4_XS => Self::GgufIQ4_XS,
            KESTREL_QUANT_MXFP4 => Self::MxFp4E2M1,
            KESTREL_QUANT_MXFP8_E4M3 => Self::MxFp8E4M3,
            KESTREL_QUANT_MXFP8_E5M2 => Self::MxFp8E5M2,
            KESTREL_QUANT_GGUF_IQ3_XXS => Self::GgufIQ3_XXS,
            KESTREL_QUANT_GGUF_IQ3_S => Self::GgufIQ3_S,
            KESTREL_QUANT_GGUF_IQ2_XXS => Self::GgufIQ2_XXS,
            KESTREL_QUANT_GGUF_IQ2_XS => Self::GgufIQ2_XS,
            KESTREL_QUANT_GGUF_IQ2_S => Self::GgufIQ2_S,
            KESTREL_QUANT_GGUF_IQ1_S => Self::GgufIQ1_S,
            KESTREL_QUANT_GGUF_IQ1_M => Self::GgufIQ1_M,
            KESTREL_QUANT_NVFP4 => Self::Nvfp4,
            _ => return None,
        };
        Some(value)
    }

    /// Returns the ABI quant kind constant for this host quant kind.
    pub const fn abi_quant_kind(self) -> u32 {
        match self {
            Self::W4Group32 => KESTREL_QUANT_BLOCK_SCALED,
            Self::W8PerChannel => KESTREL_QUANT_PER_CHANNEL,
            Self::GgufQ4_0 => KESTREL_QUANT_GGUF_Q4_0,
            Self::GgufQ4_1 => KESTREL_QUANT_GGUF_Q4_1,
            Self::GgufQ5_0 => KESTREL_QUANT_GGUF_Q5_0,
            Self::GgufQ5_1 => KESTREL_QUANT_GGUF_Q5_1,
            Self::GgufQ8_0 => KESTREL_QUANT_GGUF_Q8_0,
            Self::GgufQ8_1 => KESTREL_QUANT_GGUF_Q8_1,
            Self::GgufQ2_K => KESTREL_QUANT_GGUF_Q2_K,
            Self::GgufQ3_K => KESTREL_QUANT_GGUF_Q3_K,
            Self::GgufQ4_K => KESTREL_QUANT_GGUF_Q4_K,
            Self::GgufQ5_K => KESTREL_QUANT_GGUF_Q5_K,
            Self::GgufQ6_K => KESTREL_QUANT_GGUF_Q6_K,
            Self::GgufQ8_K => KESTREL_QUANT_GGUF_Q8_K,
            Self::GgufIQ4_NL => KESTREL_QUANT_GGUF_IQ4_NL,
            Self::GgufIQ4_XS => KESTREL_QUANT_GGUF_IQ4_XS,
            Self::MxFp4E2M1 => KESTREL_QUANT_MXFP4,
            Self::MxFp8E4M3 => KESTREL_QUANT_MXFP8_E4M3,
            Self::MxFp8E5M2 => KESTREL_QUANT_MXFP8_E5M2,
            Self::GgufIQ3_XXS => KESTREL_QUANT_GGUF_IQ3_XXS,
            Self::GgufIQ3_S => KESTREL_QUANT_GGUF_IQ3_S,
            Self::GgufIQ2_XXS => KESTREL_QUANT_GGUF_IQ2_XXS,
            Self::GgufIQ2_XS => KESTREL_QUANT_GGUF_IQ2_XS,
            Self::GgufIQ2_S => KESTREL_QUANT_GGUF_IQ2_S,
            Self::GgufIQ1_S => KESTREL_QUANT_GGUF_IQ1_S,
            Self::GgufIQ1_M => KESTREL_QUANT_GGUF_IQ1_M,
            Self::Nvfp4 => KESTREL_QUANT_NVFP4,
        }
    }

    /// Returns `Some((block_elements, block_bytes))` for native GGUF/MX block
    /// kinds and `None` for canonical W4/W8 kinds.
    pub fn native_block_info(self) -> Option<(u32, u32)> {
        let gguf = match self {
            Self::GgufQ4_0 => Some(GgufQuantType::Q4_0),
            Self::GgufQ4_1 => Some(GgufQuantType::Q4_1),
            Self::GgufQ5_0 => Some(GgufQuantType::Q5_0),
            Self::GgufQ5_1 => Some(GgufQuantType::Q5_1),
            Self::GgufQ8_0 => Some(GgufQuantType::Q8_0),
            Self::GgufQ8_1 => Some(GgufQuantType::Q8_1),
            Self::GgufQ2_K => Some(GgufQuantType::Q2_K),
            Self::GgufQ3_K => Some(GgufQuantType::Q3_K),
            Self::GgufQ4_K => Some(GgufQuantType::Q4_K),
            Self::GgufQ5_K => Some(GgufQuantType::Q5_K),
            Self::GgufQ6_K => Some(GgufQuantType::Q6_K),
            Self::GgufQ8_K => Some(GgufQuantType::Q8_K),
            Self::GgufIQ4_NL => Some(GgufQuantType::IQ4_NL),
            Self::GgufIQ4_XS => Some(GgufQuantType::IQ4_XS),
            Self::GgufIQ3_XXS => Some(GgufQuantType::IQ3_XXS),
            Self::GgufIQ3_S => Some(GgufQuantType::IQ3_S),
            Self::GgufIQ2_XXS => Some(GgufQuantType::IQ2_XXS),
            Self::GgufIQ2_XS => Some(GgufQuantType::IQ2_XS),
            Self::GgufIQ2_S => Some(GgufQuantType::IQ2_S),
            Self::GgufIQ1_S => Some(GgufQuantType::IQ1_S),
            Self::GgufIQ1_M => Some(GgufQuantType::IQ1_M),
            _ => None,
        };
        if let Some(quant) = gguf {
            return Some((
                u32::try_from(quant.block_elements()).ok()?,
                u32::try_from(quant.block_bytes()).ok()?,
            ));
        }
        let mx = match self {
            Self::MxFp4E2M1 => MxFormat::MxFp4E2M1,
            Self::MxFp8E4M3 => MxFormat::MxFp8E4M3,
            Self::MxFp8E5M2 => MxFormat::MxFp8E5M2,
            _ => return None,
        };
        Some((
            u32::try_from(mx.block_elements()).ok()?,
            u32::try_from(mx.block_bytes()).ok()?,
        ))
    }

    /// Returns whether this kind is a native raw-block GGUF or OCP MX format.
    pub fn is_native(self) -> bool {
        self.native_block_info().is_some()
    }

    /// Returns the ABI schema group_size for this kind: 32 for W4, 0 for W8,
    /// 16 for NVFP4, and the block element count for native formats.
    pub fn group_size(self) -> u32 {
        match self {
            Self::W4Group32 => 32,
            Self::W8PerChannel => 0,
            Self::Nvfp4 => 16,
            _ => self.native_block_info().map_or(0, |(elements, _)| elements),
        }
    }

    /// Returns the number of columns divisor required by this kind (1 for W8,
    /// 32 for W4, 16 for NVFP4, block_elements for native formats).
    pub(crate) fn cols_divisor(self) -> u64 {
        match self {
            Self::W8PerChannel => 1,
            Self::W4Group32 => 32,
            Self::Nvfp4 => 16,
            _ => u64::from(self.group_size()),
        }
    }

    pub(crate) fn expected_bytes(self, rows: u32, cols: u32) -> Result<(u64, u64), BackendError> {
        self.expected_bytes_u64(u64::from(rows), u64::from(cols))
    }

    pub(crate) fn expected_bytes_u64(
        self,
        rows: u64,
        cols: u64,
    ) -> Result<(u64, u64), BackendError> {
        if rows == 0 || cols == 0 {
            return Err(BackendError::invalid_argument(format!(
                "{self:?} matrix dimensions must be positive"
            )));
        }
        match self {
            Self::W4Group32 => {
                if !cols.is_multiple_of(u64::from(self.group_size())) {
                    return Err(BackendError::invalid_argument(format!(
                        "W4 group-32 matrix columns {cols} are not divisible by 32"
                    )));
                }
                let data = rows
                    .checked_mul(cols)
                    .and_then(|numel| numel.checked_div(2))
                    .ok_or_else(|| {
                        BackendError::invalid_argument("quantized data byte size overflows u64")
                    })?;
                let scales = rows
                    .checked_mul(cols / 32)
                    .and_then(|groups| groups.checked_mul(2))
                    .ok_or_else(|| {
                        BackendError::invalid_argument("quantized scale byte size overflows u64")
                    })?;
                Ok((data, scales))
            }
            Self::W8PerChannel => {
                let data = rows.checked_mul(cols).ok_or_else(|| {
                    BackendError::invalid_argument("quantized data byte size overflows u64")
                })?;
                let scales = rows.checked_mul(2).ok_or_else(|| {
                    BackendError::invalid_argument("quantized scale byte size overflows u64")
                })?;
                Ok((data, scales))
            }
            Self::Nvfp4 => {
                if !cols.is_multiple_of(16) {
                    return Err(BackendError::invalid_argument(format!(
                        "NVFP4 matrix columns {cols} are not divisible by 16"
                    )));
                }
                let data = rows
                    .checked_mul(cols)
                    .and_then(|numel| numel.checked_div(2))
                    .ok_or_else(|| {
                        BackendError::invalid_argument("NVFP4 data byte size overflows u64")
                    })?;
                let scales = rows
                    .checked_mul(cols / 16)
                    .and_then(|groups| groups.checked_add(4))
                    .ok_or_else(|| {
                        BackendError::invalid_argument("NVFP4 scale byte size overflows u64")
                    })?;
                Ok((data, scales))
            }
            _ => {
                let (block_elements, block_bytes) = self.native_block_info().ok_or_else(|| {
                    BackendError::invalid_argument(format!(
                        "quant kind {self:?} has no native block layout"
                    ))
                })?;
                let block_elements = u64::from(block_elements);
                if !cols.is_multiple_of(block_elements) {
                    return Err(BackendError::invalid_argument(format!(
                        "{self:?} matrix columns {cols} are not divisible by block_elements {block_elements}"
                    )));
                }
                let blocks_per_row = cols / block_elements;
                let blocks = rows.checked_mul(blocks_per_row).ok_or_else(|| {
                    BackendError::invalid_argument("native quant block count overflows u64")
                })?;
                let data = blocks.checked_mul(u64::from(block_bytes)).ok_or_else(|| {
                    BackendError::invalid_argument("native quant data byte size overflows u64")
                })?;
                Ok((data, 0))
            }
        }
    }
}
