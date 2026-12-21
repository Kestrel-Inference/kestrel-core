// SPDX-License-Identifier: Apache-2.0

//! CPU golden fixtures for native GGUF/OCP MX block quantized weights.

use kestrel_backend_abi::*;
use kestrel_weights::{GgufQuantType, MxFormat};

const F16_NEG_SIXTEENTH: u16 = 0xAC00;
const F16_SIXTYFOURTH: u16 = 0x2400;
const F16_TWO_TO_NEG_7: u16 = 0x2000;
const F16_TWO_TO_NEG_8: u16 = 0x1C00;
const F16_TWO_TO_NEG_9: u16 = 0x1800;
const F16_TWO_TO_NEG_10: u16 = 0x1400;
const F16_TWO_TO_NEG_12: u16 = 0x0C00;

/// Representative native formats required by ABI conformance.
pub(crate) const REPRESENTATIVE_KINDS: [u32; 14] = [
    KESTREL_QUANT_GGUF_Q2_K,
    KESTREL_QUANT_GGUF_Q4_K,
    KESTREL_QUANT_GGUF_Q6_K,
    KESTREL_QUANT_GGUF_IQ4_XS,
    KESTREL_QUANT_GGUF_IQ3_XXS,
    KESTREL_QUANT_GGUF_IQ3_S,
    KESTREL_QUANT_GGUF_IQ2_XXS,
    KESTREL_QUANT_GGUF_IQ2_XS,
    KESTREL_QUANT_GGUF_IQ2_S,
    KESTREL_QUANT_GGUF_IQ1_S,
    KESTREL_QUANT_GGUF_IQ1_M,
    KESTREL_QUANT_MXFP4,
    KESTREL_QUANT_MXFP8_E4M3,
    KESTREL_QUANT_MXFP8_E5M2,
];

pub(crate) fn kind_label(kind: u32) -> &'static str {
    match kind {
        KESTREL_QUANT_GGUF_Q4_0 => "Q4_0",
        KESTREL_QUANT_GGUF_Q4_1 => "Q4_1",
        KESTREL_QUANT_GGUF_Q5_0 => "Q5_0",
        KESTREL_QUANT_GGUF_Q5_1 => "Q5_1",
        KESTREL_QUANT_GGUF_Q8_0 => "Q8_0",
        KESTREL_QUANT_GGUF_Q8_1 => "Q8_1",
        KESTREL_QUANT_GGUF_Q2_K => "Q2_K",
        KESTREL_QUANT_GGUF_Q3_K => "Q3_K",
        KESTREL_QUANT_GGUF_Q4_K => "Q4_K",
        KESTREL_QUANT_GGUF_Q5_K => "Q5_K",
        KESTREL_QUANT_GGUF_Q6_K => "Q6_K",
        KESTREL_QUANT_GGUF_Q8_K => "Q8_K",
        KESTREL_QUANT_GGUF_IQ4_NL => "IQ4_NL",
        KESTREL_QUANT_GGUF_IQ4_XS => "IQ4_XS",
        KESTREL_QUANT_GGUF_IQ3_XXS => "IQ3_XXS",
        KESTREL_QUANT_GGUF_IQ3_S => "IQ3_S",
        KESTREL_QUANT_GGUF_IQ2_XXS => "IQ2_XXS",
        KESTREL_QUANT_GGUF_IQ2_XS => "IQ2_XS",
        KESTREL_QUANT_GGUF_IQ2_S => "IQ2_S",
        KESTREL_QUANT_GGUF_IQ1_S => "IQ1_S",
        KESTREL_QUANT_GGUF_IQ1_M => "IQ1_M",
        KESTREL_QUANT_MXFP4 => "MXFP4",
        KESTREL_QUANT_MXFP8_E4M3 => "MXFP8_E4M3",
        KESTREL_QUANT_MXFP8_E5M2 => "MXFP8_E5M2",
        KESTREL_QUANT_NVFP4 => "NVFP4",
        _ => "unknown",
    }
}

#[derive(Clone, Copy)]
enum NativeFormat {
    Gguf(GgufQuantType),
    Mx(MxFormat),
}

impl NativeFormat {
    fn from_kind(kind: u32) -> Result<Self, String> {
        match kind {
            KESTREL_QUANT_GGUF_Q4_0 => Ok(Self::Gguf(GgufQuantType::Q4_0)),
            KESTREL_QUANT_GGUF_Q4_1 => Ok(Self::Gguf(GgufQuantType::Q4_1)),
            KESTREL_QUANT_GGUF_Q5_0 => Ok(Self::Gguf(GgufQuantType::Q5_0)),
            KESTREL_QUANT_GGUF_Q5_1 => Ok(Self::Gguf(GgufQuantType::Q5_1)),
            KESTREL_QUANT_GGUF_Q8_0 => Ok(Self::Gguf(GgufQuantType::Q8_0)),
            KESTREL_QUANT_GGUF_Q8_1 => Ok(Self::Gguf(GgufQuantType::Q8_1)),
            KESTREL_QUANT_GGUF_Q2_K => Ok(Self::Gguf(GgufQuantType::Q2_K)),
            KESTREL_QUANT_GGUF_Q3_K => Ok(Self::Gguf(GgufQuantType::Q3_K)),
            KESTREL_QUANT_GGUF_Q4_K => Ok(Self::Gguf(GgufQuantType::Q4_K)),
            KESTREL_QUANT_GGUF_Q5_K => Ok(Self::Gguf(GgufQuantType::Q5_K)),
            KESTREL_QUANT_GGUF_Q6_K => Ok(Self::Gguf(GgufQuantType::Q6_K)),
            KESTREL_QUANT_GGUF_Q8_K => Ok(Self::Gguf(GgufQuantType::Q8_K)),
            KESTREL_QUANT_GGUF_IQ4_NL => Ok(Self::Gguf(GgufQuantType::IQ4_NL)),
            KESTREL_QUANT_GGUF_IQ4_XS => Ok(Self::Gguf(GgufQuantType::IQ4_XS)),
            KESTREL_QUANT_GGUF_IQ3_XXS => Ok(Self::Gguf(GgufQuantType::IQ3_XXS)),
            KESTREL_QUANT_GGUF_IQ3_S => Ok(Self::Gguf(GgufQuantType::IQ3_S)),
            KESTREL_QUANT_GGUF_IQ2_XXS => Ok(Self::Gguf(GgufQuantType::IQ2_XXS)),
            KESTREL_QUANT_GGUF_IQ2_XS => Ok(Self::Gguf(GgufQuantType::IQ2_XS)),
            KESTREL_QUANT_GGUF_IQ2_S => Ok(Self::Gguf(GgufQuantType::IQ2_S)),
            KESTREL_QUANT_GGUF_IQ1_S => Ok(Self::Gguf(GgufQuantType::IQ1_S)),
            KESTREL_QUANT_GGUF_IQ1_M => Ok(Self::Gguf(GgufQuantType::IQ1_M)),
            KESTREL_QUANT_MXFP4 => Ok(Self::Mx(MxFormat::MxFp4E2M1)),
            KESTREL_QUANT_MXFP8_E4M3 => Ok(Self::Mx(MxFormat::MxFp8E4M3)),
            KESTREL_QUANT_MXFP8_E5M2 => Ok(Self::Mx(MxFormat::MxFp8E5M2)),
            other => Err(format!("unknown native quant kind {other}")),
        }
    }

    fn block_elements(self) -> usize {
        match self {
            Self::Gguf(quant) => quant.block_elements(),
            Self::Mx(format) => format.block_elements(),
        }
    }

    fn block_bytes(self) -> usize {
        match self {
            Self::Gguf(quant) => quant.block_bytes(),
            Self::Mx(format) => format.block_bytes(),
        }
    }
}

pub(crate) fn block_info(kind: u32) -> Result<(usize, usize), String> {
    let format = NativeFormat::from_kind(kind)?;
    Ok((format.block_elements(), format.block_bytes()))
}

pub(crate) struct NativeFixture {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<u8>,
    pub(crate) values: Vec<f32>,
}

fn set_f16(bytes: &mut [u8], offset: usize, bits: u16) {
    bytes[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
}

fn set_f32(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn gguf_block(quant: GgufQuantType, seed: usize) -> Result<Vec<u8>, String> {
    let mut bytes: Vec<u8> = (0..quant.block_bytes())
        .map(|index| u8::try_from((index * 29 + (seed % 251) * 47 + 7) % 251))
        .collect::<Result<_, _>>()
        .map_err(|_| "GGUF fixture byte out of range")?;
    match quant {
        GgufQuantType::Q4_0 => set_f16(&mut bytes, 0, F16_SIXTYFOURTH),
        GgufQuantType::Q4_1 => {
            set_f16(&mut bytes, 0, F16_TWO_TO_NEG_7);
            set_f16(&mut bytes, 2, F16_NEG_SIXTEENTH);
        }
        GgufQuantType::Q5_0 => set_f16(&mut bytes, 0, F16_SIXTYFOURTH),
        GgufQuantType::Q5_1 => {
            set_f16(&mut bytes, 0, F16_TWO_TO_NEG_8);
            set_f16(&mut bytes, 2, F16_NEG_SIXTEENTH);
        }
        GgufQuantType::Q8_0 => set_f16(&mut bytes, 0, F16_TWO_TO_NEG_10),
        GgufQuantType::Q8_1 => set_f16(&mut bytes, 0, F16_TWO_TO_NEG_10),
        GgufQuantType::Q2_K => {
            bytes[..16].fill(0x42);
            set_f16(&mut bytes, 80, F16_TWO_TO_NEG_7);
            set_f16(&mut bytes, 82, F16_TWO_TO_NEG_8);
        }
        GgufQuantType::Q3_K => {
            bytes[96..108].fill(0x22);
            set_f16(&mut bytes, 108, F16_TWO_TO_NEG_7);
        }
        GgufQuantType::Q4_K => {
            set_f16(&mut bytes, 0, F16_TWO_TO_NEG_7);
            set_f16(&mut bytes, 2, F16_TWO_TO_NEG_8);
            bytes[4..16].fill(0x01);
        }
        GgufQuantType::Q5_K => {
            set_f16(&mut bytes, 0, F16_TWO_TO_NEG_8);
            set_f16(&mut bytes, 2, F16_TWO_TO_NEG_9);
            bytes[4..16].fill(0x01);
        }
        GgufQuantType::Q6_K => {
            for (slot, scale) in bytes[192..208].iter_mut().zip((-2i8..=2).cycle()) {
                *slot = scale.cast_unsigned();
            }
            set_f16(&mut bytes, 208, F16_TWO_TO_NEG_10);
        }
        GgufQuantType::Q8_K => set_f32(&mut bytes, 0, 0.0009765625),
        GgufQuantType::IQ4_NL => set_f16(&mut bytes, 0, F16_TWO_TO_NEG_10),
        GgufQuantType::IQ4_XS => {
            set_f16(&mut bytes, 0, F16_TWO_TO_NEG_12);
            bytes[2..4].fill(0xAA);
            bytes[4..8].fill(0x11);
        }
        GgufQuantType::IQ3_XXS => set_f16(&mut bytes, 0, F16_TWO_TO_NEG_10),
        GgufQuantType::IQ3_S => set_f16(&mut bytes, 0, F16_TWO_TO_NEG_10),
        GgufQuantType::IQ2_XXS => set_f16(&mut bytes, 0, F16_TWO_TO_NEG_10),
        GgufQuantType::IQ2_XS => set_f16(&mut bytes, 0, F16_TWO_TO_NEG_10),
        GgufQuantType::IQ2_S => set_f16(&mut bytes, 0, F16_TWO_TO_NEG_10),
        GgufQuantType::IQ1_S => set_f16(&mut bytes, 0, F16_TWO_TO_NEG_10),
        GgufQuantType::IQ1_M => {
            // Assemble binary16 scale 2^-10 (0x1400) from high nibbles of
            // scales[5] (0x40) and scales[7] (0x10).
            bytes[53] = (bytes[53] & 0x0F) | 0x40;
            bytes[55] = (bytes[55] & 0x0F) | 0x10;
        }
    }
    Ok(bytes)
}

/// Builds a deterministic raw native block matrix and its dequantized FP32
/// reference values.
pub(crate) fn fixture(
    kind: u32,
    rows: usize,
    cols: usize,
    seed: usize,
) -> Result<NativeFixture, String> {
    let format = NativeFormat::from_kind(kind)?;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(format.block_elements()) {
        return Err(format!(
            "invalid {} fixture shape [{rows}, {cols}]",
            kind_label(kind)
        ));
    }
    let (data, values) = match format {
        NativeFormat::Gguf(quant) => {
            let block_elements = quant.block_elements();
            let block_bytes = quant.block_bytes();
            let blocks_per_row = cols / block_elements;
            let mut data = Vec::with_capacity(rows * blocks_per_row * block_bytes);
            for row in 0..rows {
                for block in 0..blocks_per_row {
                    data.extend_from_slice(&gguf_block(
                        quant,
                        seed + row * blocks_per_row + block,
                    )?);
                }
            }
            let numel = rows
                .checked_mul(cols)
                .ok_or_else(|| String::from("native fixture element count overflows"))?;
            let bytes = kestrel_weights::dequantize_gguf_quant_f32(
                quant.ggml_type(),
                &data,
                numel as u64,
                "conformance-native",
            )
            .map_err(|error| format!("dequantize {} fixture failed: {error}", kind_label(kind)))?;
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            (data, values)
        }
        NativeFormat::Mx(format) => {
            let count = rows
                .checked_mul(cols)
                .ok_or_else(|| String::from("native fixture element count overflows"))?;
            let source: Vec<f32> = (0..count)
                .map(|index| {
                    let bucket = ((index * 7 + seed * 11) % 37) as f32;
                    bucket * 0.015625 - 0.28125
                })
                .collect();
            let data = format
                .encode(&source)
                .map_err(|error| format!("encode {} fixture failed: {error}", kind_label(kind)))?;
            let values = format
                .decode(&data)
                .map_err(|error| format!("decode {} fixture failed: {error}", kind_label(kind)))?;
            (data, values)
        }
    };
    if values.len() != rows * cols {
        return Err(format!(
            "native fixture {} decoded {} values, expected {}",
            kind_label(kind),
            values.len(),
            rows * cols
        ));
    }
    Ok(NativeFixture {
        rows,
        cols,
        data,
        values,
    })
}

pub(crate) const NVFP4_GROUP_ELEMENTS: usize = 16;

/// Deterministic NVFP4 fixture: raw E2M1 nibble payload, canonical E4M3 group
/// scales plus trailing F32 effective global scale, and expected decoded values
/// (upstream LUT/E4M3 formula via kestrel-weights).
pub(crate) struct Nvfp4Fixture {
    pub(crate) data: Vec<u8>,
    pub(crate) scales: Vec<u8>,
    pub(crate) values: Vec<f32>,
}

pub(crate) fn nvfp4_fixture(rows: usize, cols: usize, seed: usize) -> Result<Nvfp4Fixture, String> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_ELEMENTS) {
        return Err(format!("invalid NVFP4 fixture shape [{rows}, {cols}]"));
    }
    let global_scale = 0.5f32 + (seed % 3) as f32 * 0.25;
    let source: Vec<f32> = (0..rows * cols)
        .map(|index| {
            let bucket = ((index * 7 + seed * 11) % 29) as f32;
            bucket * 0.0625 - 0.875
        })
        .collect();
    let (data, scales) = kestrel_weights::quantize_nvfp4_canonical(
        &source,
        rows,
        cols,
        global_scale,
        "conformance-nvfp4",
    )
    .map_err(|error| format!("encode NVFP4 fixture failed: {error}"))?;
    let values = kestrel_weights::dequantize_nvfp4_canonical_f32(&data, &scales, rows, cols)
        .map_err(|error| format!("decode NVFP4 fixture failed: {error}"))?;
    if values.len() != rows * cols || values.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "NVFP4 fixture shape [{rows}, {cols}] produced {} invalid values",
            values.len()
        ));
    }
    Ok(Nvfp4Fixture {
        data,
        scales,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn representative_fixtures_have_exact_sizes_and_finite_values() {
        for kind in REPRESENTATIVE_KINDS {
            let (elements, bytes) = block_info(kind).expect("block info");
            let fixture = fixture(kind, 2, elements, 3).expect("fixture");
            assert_eq!(fixture.data.len(), 2 * bytes);
            assert_eq!(fixture.values.len(), 2 * elements);
            assert!(
                fixture.values.iter().all(|value| value.is_finite()),
                "{} produced non-finite values",
                kind_label(kind)
            );
        }
        assert!(fixture(KESTREL_QUANT_GGUF_Q4_K, 2, 255, 1).is_err());
        assert!(fixture(99, 1, 32, 1).is_err());
    }

    #[test]
    fn nvfp4_fixtures_have_exact_layout_and_finite_values() {
        let fixture = nvfp4_fixture(4, 48, 3).expect("nvfp4 fixture");
        assert_eq!(fixture.data.len(), 4 * 24);
        assert_eq!(fixture.scales.len(), 4 * 3 + 4);
        assert_eq!(fixture.values.len(), 4 * 48);
        assert!(fixture.values.iter().all(|value| value.is_finite()));
        assert!(nvfp4_fixture(2, 24, 1).is_err());
    }
}
