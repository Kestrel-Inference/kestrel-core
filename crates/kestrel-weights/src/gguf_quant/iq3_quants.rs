// SPDX-License-Identifier: Apache-2.0

//! IQ3_XXS / IQ3_S GGML block decoding (reference llama.cpp `ggml-quants.c`
//! semantics, MIT License, Copyright (c) 2023-2026 The ggml authors).
//!
//! IQ3_XXS: 256 elements, 98 bytes (`d` f16, `qs` 96 x u8; the last 32 bytes
//!          hold four scales/signs words, one per 32-element group).
//! IQ3_S:   256 elements, 110 bytes (`d` f16, `qs` 64 x u8, `qh` 8 x u8,
//!          `signs` 32 x u8, `scales` 4 x u8).

use super::iq_grids::{IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
use super::{IQ3_S_BLOCK_BYTES, IQ3_XXS_BLOCK_BYTES, QK_K_BLOCK_ELEMENTS, f16_at};

const IQ3_GROUPS: usize = 8;
const IQ3_GROUP_ELEMENTS: usize = 32;
const IQ3_SUBBLOCK_ELEMENTS: usize = 8;
const IQ3_XXS_QS_OFFSET: usize = 2;
const IQ3_XXS_SCALES_OFFSET: usize = 66;
const IQ3_S_QS_OFFSET: usize = 2;
const IQ3_S_QH_OFFSET: usize = 66;
const IQ3_S_SIGNS_OFFSET: usize = 74;
const IQ3_S_SCALES_OFFSET: usize = 106;

fn grid_byte(grid: u32, byte_index: usize) -> u8 {
    ((grid >> (8 * byte_index)) & 0xFF) as u8
}

fn signed_value(db: f32, grid_byte: u8, negative: bool) -> f32 {
    let value = db * f32::from(grid_byte);
    if negative { -value } else { value }
}

pub(super) fn decode_iq3_xxs(
    block: &[u8; IQ3_XXS_BLOCK_BYTES],
    out: &mut [f32; QK_K_BLOCK_ELEMENTS],
) {
    let d = f16_at(block[0], block[1]);
    for ib32 in 0..IQ3_GROUPS {
        let scale_offset = IQ3_XXS_SCALES_OFFSET + 4 * ib32;
        let aux = u32::from_le_bytes([
            block[scale_offset],
            block[scale_offset + 1],
            block[scale_offset + 2],
            block[scale_offset + 3],
        ]);
        let db = d * (0.5 + f32::from((aux >> 28) as u16)) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let qs_offset = IQ3_XXS_QS_OFFSET + 8 * ib32 + 2 * l;
            let grid1 = IQ3XXS_GRID[usize::from(block[qs_offset])];
            let grid2 = IQ3XXS_GRID[usize::from(block[qs_offset + 1])];
            let out_base = ib32 * IQ3_GROUP_ELEMENTS + l * IQ3_SUBBLOCK_ELEMENTS;
            for j in 0..4 {
                let neg1 = (signs & (1u8 << j)) != 0;
                out[out_base + j] = signed_value(db, grid_byte(grid1, j), neg1);
                let neg2 = (signs & (1u8 << (j + 4))) != 0;
                out[out_base + j + 4] = signed_value(db, grid_byte(grid2, j), neg2);
            }
        }
    }
}

pub(super) fn decode_iq3_s(block: &[u8; IQ3_S_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    for pair in 0..4 {
        let scale = block[IQ3_S_SCALES_OFFSET + pair];
        let db1 = d * ((1 + 2 * i32::from(scale & 0x0F)) as f32);
        let db2 = d * ((1 + 2 * i32::from(scale >> 4)) as f32);
        for half in 0..2 {
            let db = if half == 0 { db1 } else { db2 };
            let qh = block[IQ3_S_QH_OFFSET + 2 * pair + half];
            let qs_base = IQ3_S_QS_OFFSET + 16 * pair + 8 * half;
            let signs_base = IQ3_S_SIGNS_OFFSET + 8 * pair + 4 * half;
            let out_base = (2 * pair + half) * IQ3_GROUP_ELEMENTS;
            for l in 0..4 {
                let qh = u32::from(qh);
                let high1 = (qh << (8 - 2 * l)) & 0x100;
                let high2 = (qh << (7 - 2 * l)) & 0x100;
                let grid1_index = usize::from(block[qs_base + 2 * l]) | high1 as usize;
                let grid2_index = usize::from(block[qs_base + 2 * l + 1]) | high2 as usize;
                let grid1 = IQ3S_GRID[grid1_index];
                let grid2 = IQ3S_GRID[grid2_index];
                let sign_byte = block[signs_base + l];
                let sub_base = out_base + l * IQ3_SUBBLOCK_ELEMENTS;
                for j in 0..4 {
                    let neg1 = (sign_byte & (1u8 << j)) != 0;
                    out[sub_base + j] = signed_value(db, grid_byte(grid1, j), neg1);
                    let neg2 = (sign_byte & (1u8 << (j + 4))) != 0;
                    out[sub_base + j + 4] = signed_value(db, grid_byte(grid2, j), neg2);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::f32_to_f16_bits;

    fn f16_le(value: f32) -> [u8; 2] {
        f32_to_f16_bits(value).to_le_bytes()
    }

    fn assert_all_close(values: &[f32; QK_K_BLOCK_ELEMENTS], expected: f32) {
        for (index, &value) in values.iter().enumerate() {
            assert!(
                (value - expected).abs() <= 1e-6,
                "index {index}: got {value}, expected {expected}"
            );
        }
    }

    #[test]
    fn iq3_xxs_zero_block_decodes_grid_zero_with_scale() {
        let mut block = [0u8; IQ3_XXS_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq3_xxs(&block, &mut out);
        // grid 0 is 0x04040404 (4 in every lane), db = 0.5*0.5*0.5.
        assert_all_close(&out, 0.5);
    }

    #[test]
    fn iq3_xxs_scale_and_signs_match_reference_formula() {
        let mut block = [0u8; IQ3_XXS_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        // Group 0: scale nibble 1, l=0 signs index 1 => 129 (lanes 0/7 neg).
        let aux: u32 = (1u32 << 28) | 1u32;
        block[IQ3_XXS_SCALES_OFFSET..IQ3_XXS_SCALES_OFFSET + 4].copy_from_slice(&aux.to_le_bytes());
        // grid1 index 0 (0x04040404), grid2 index 1 (0x04040414).
        block[IQ3_XXS_QS_OFFSET] = 0;
        block[IQ3_XXS_QS_OFFSET + 1] = 1;
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq3_xxs(&block, &mut out);
        let db = 0.5 * 1.5 * 0.5;
        assert_eq!(out[0], -db * 4.0);
        assert_eq!(out[1], db * 4.0);
        assert_eq!(out[7], -db * 4.0);
        // grid2 = 0x04040414: bytes are 0x14=20, then 0x04, 0x04, 0x04.
        assert_eq!(out[4], db * 20.0);
        assert_eq!(out[5], db * 4.0);
        // Group 1 keeps scale 0 and grid 0.
        assert_eq!(out[32], 0.125 * 4.0);
    }

    #[test]
    fn iq3_s_scales_high_bits_and_signs_match_reference_formula() {
        let mut block = [0u8; IQ3_S_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        block[IQ3_S_SCALES_OFFSET] = 0x01;
        block[IQ3_S_SIGNS_OFFSET] = 0x01;
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq3_s(&block, &mut out);
        let db1 = 0.5 * 3.0;
        let db2 = 0.5;
        assert_eq!(out[0], -db1 * 1.0);
        for (offset, &value) in out[1..16].iter().enumerate() {
            let j = offset + 1;
            assert_eq!(value, db1 * 1.0, "element {j}");
        }
        // Second 32-element group of the pair uses scale high nibble (0).
        for (offset, &value) in out[32..64].iter().enumerate() {
            let j = offset + 32;
            assert_eq!(value, db2 * 1.0, "element {j}");
        }
        // Pair 1 has scale 0 and qh 0 -> grid 0, scale 1.
        assert_eq!(out[64], 0.5);
    }

    #[test]
    fn iq3_s_qh_high_grid_bit_matches_reference_formula() {
        let mut block = [0u8; IQ3_S_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        // qh[0] bit 0 extends l=0 grid1 index to 0x100; qh[0] bit 1 extends
        // l=0 grid2 index to 0x100.
        block[IQ3_S_QH_OFFSET] = 0x03;
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq3_s(&block, &mut out);
        let grid = IQ3S_GRID[0x100];
        for j in 0..4 {
            assert_eq!(out[j], 0.5 * f32::from(grid_byte(grid, j)));
            assert_eq!(out[j + 4], 0.5 * f32::from(grid_byte(grid, j)));
        }
        // l=1 grid indexes remain 0 (bits 2/3 of qh are clear).
        for &value in &out[8..16] {
            assert_eq!(value, 0.5);
        }
    }
}
