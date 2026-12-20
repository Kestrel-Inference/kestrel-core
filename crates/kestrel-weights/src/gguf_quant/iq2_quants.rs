// SPDX-License-Identifier: Apache-2.0

//! IQ2_XXS / IQ2_XS / IQ2_S GGML block decoding (reference llama.cpp
//! `ggml-quants.c` semantics, MIT License, Copyright (c) 2023-2026 The ggml
//! authors).
//!
//! IQ2_XXS: 256 elements, 66 bytes (`d` f16, `qs` 32 x u16).
//! IQ2_XS:  256 elements, 74 bytes (`d` f16, `qs` 32 x u16, `scales` 8 x u8).
//! IQ2_S:   256 elements, 82 bytes (`d` f16, `qs` 64 x u8, `qh` 8 x u8,
//!          `scales` 8 x u8).

use super::iq_grids::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use super::{
    IQ2_S_BLOCK_BYTES, IQ2_XS_BLOCK_BYTES, IQ2_XXS_BLOCK_BYTES, QK_K_BLOCK_ELEMENTS, f16_at,
};

const IQ2_GROUPS: usize = 8;
const IQ2_GROUP_ELEMENTS: usize = 32;
const IQ2_SUBBLOCK_ELEMENTS: usize = 8;
const IQ2_SIGNS: usize = 4;
const IQ2_XXS_QS_OFFSET: usize = 2;
const IQ2_XS_QS_OFFSET: usize = 2;
const IQ2_XS_SCALES_OFFSET: usize = 66;
const IQ2_S_QS_OFFSET: usize = 2;
const IQ2_S_SIGNS_OFFSET: usize = 34;
const IQ2_S_QH_OFFSET: usize = 66;
const IQ2_S_SCALES_OFFSET: usize = 74;

fn grid_byte(grid: u64, byte_index: usize) -> u8 {
    ((grid >> (8 * byte_index)) & 0xFF) as u8
}

fn signed_value(db: f32, grid_byte: u8, negative: bool) -> f32 {
    let value = db * f32::from(grid_byte);
    if negative { -value } else { value }
}

pub(super) fn decode_iq2_xxs(
    block: &[u8; IQ2_XXS_BLOCK_BYTES],
    out: &mut [f32; QK_K_BLOCK_ELEMENTS],
) {
    let d = f16_at(block[0], block[1]);
    for ib32 in 0..IQ2_GROUPS {
        let base = IQ2_XXS_QS_OFFSET + 8 * ib32;
        let grid_bytes = u32::from_le_bytes([
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ]);
        let signs_and_scale = u32::from_le_bytes([
            block[base + 4],
            block[base + 5],
            block[base + 6],
            block[base + 7],
        ]);
        let db = d * (0.5 + f32::from((signs_and_scale >> 28) as u16)) * 0.25;
        for l in 0..IQ2_SIGNS {
            let grid_index = ((grid_bytes >> (8 * l)) & 0xFF) as usize;
            let signs = KSIGNS_IQ2XS[((signs_and_scale >> (7 * l)) & 127) as usize];
            let grid = IQ2XXS_GRID[grid_index];
            let out_base = ib32 * IQ2_GROUP_ELEMENTS + l * IQ2_SUBBLOCK_ELEMENTS;
            for j in 0..IQ2_SUBBLOCK_ELEMENTS {
                let negative = (signs & (1u8 << j)) != 0;
                out[out_base + j] = signed_value(db, grid_byte(grid, j), negative);
            }
        }
    }
}

pub(super) fn decode_iq2_xs(
    block: &[u8; IQ2_XS_BLOCK_BYTES],
    out: &mut [f32; QK_K_BLOCK_ELEMENTS],
) {
    let d = f16_at(block[0], block[1]);
    for ib32 in 0..IQ2_GROUPS {
        let scale = block[IQ2_XS_SCALES_OFFSET + ib32];
        let db_low = d * (0.5 + f32::from(scale & 0x0F)) * 0.25;
        let db_high = d * (0.5 + f32::from(scale >> 4)) * 0.25;
        for l in 0..IQ2_SIGNS {
            let offset = IQ2_XS_QS_OFFSET + 8 * ib32 + 2 * l;
            let packed = u16::from_le_bytes([block[offset], block[offset + 1]]);
            let grid_index = usize::from(packed & 511);
            let signs = KSIGNS_IQ2XS[usize::from(packed >> 9)];
            let db = if l < 2 { db_low } else { db_high };
            let grid = IQ2XS_GRID[grid_index];
            let out_base = ib32 * IQ2_GROUP_ELEMENTS + l * IQ2_SUBBLOCK_ELEMENTS;
            for j in 0..IQ2_SUBBLOCK_ELEMENTS {
                let negative = (signs & (1u8 << j)) != 0;
                out[out_base + j] = signed_value(db, grid_byte(grid, j), negative);
            }
        }
    }
}

pub(super) fn decode_iq2_s(block: &[u8; IQ2_S_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    let qs = &block[IQ2_S_QS_OFFSET..IQ2_S_QH_OFFSET];
    let qh = &block[IQ2_S_QH_OFFSET..IQ2_S_SCALES_OFFSET];
    let scales = &block[IQ2_S_SCALES_OFFSET..IQ2_S_BLOCK_BYTES];
    let signs = &block[IQ2_S_SIGNS_OFFSET..IQ2_S_QH_OFFSET];
    for ib32 in 0..IQ2_GROUPS {
        let scale = scales[ib32];
        let db_low = d * (0.5 + f32::from(scale & 0x0F)) * 0.25;
        let db_high = d * (0.5 + f32::from(scale >> 4)) * 0.25;
        for l in 0..IQ2_SIGNS {
            let db = if l < 2 { db_low } else { db_high };
            let high_bits = (usize::from(qh[ib32]) << (8 - 2 * l)) & 0x300;
            let grid_index = usize::from(qs[4 * ib32 + l]) | high_bits;
            let sign_byte = signs[4 * ib32 + l];
            let grid = IQ2S_GRID[grid_index];
            let out_base = ib32 * IQ2_GROUP_ELEMENTS + l * IQ2_SUBBLOCK_ELEMENTS;
            for j in 0..IQ2_SUBBLOCK_ELEMENTS {
                let negative = (sign_byte & (1u8 << j)) != 0;
                out[out_base + j] = signed_value(db, grid_byte(grid, j), negative);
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
    fn iq2_xxs_zero_block_decodes_grid_zero_with_scale() {
        let mut block = [0u8; IQ2_XXS_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq2_xxs(&block, &mut out);
        // grid 0 is 0x0808080808080808 (8 in every lane), db = 0.5*0.5*0.25.
        assert_all_close(&out, 0.5);
    }

    #[test]
    fn iq2_xxs_scale_grid_and_sign_bits_match_reference_formula() {
        let mut block = [0u8; IQ2_XXS_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        // Group 0: l=0 uses grid index 1 (0x080808080808082b), scale 1,
        // sign pattern 1 => ksigns_iq2xs[1] = 129 (lanes 0 and 7 negative).
        block[IQ2_XXS_QS_OFFSET] = 1;
        let aux1: u32 = (1u32 << 28) | 1u32;
        block[IQ2_XXS_QS_OFFSET + 4..IQ2_XXS_QS_OFFSET + 8].copy_from_slice(&aux1.to_le_bytes());
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq2_xxs(&block, &mut out);
        let db = 0.5 * 1.5 * 0.25;
        assert_eq!(out[0], -db * 43.0);
        for value in &out[1..7] {
            assert_eq!(*value, db * 8.0);
        }
        assert_eq!(out[7], -db * 8.0);
        // l=1 shares group 0's scale (1) with grid index 0 and sign index 0.
        assert_eq!(out[8], db * 8.0);
        // Remaining groups use grid index 0 / scale 0 / sign 0.
        assert_eq!(out[32], 0.0625 * 8.0);
    }

    #[test]
    fn iq2_xs_nibble_scales_and_packed_indices_match_reference_formula() {
        let mut block = [0u8; IQ2_XS_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        block[IQ2_XS_SCALES_OFFSET] = 0x21;
        // l=0: grid index 1, sign index 0.
        block[IQ2_XS_QS_OFFSET] = 1;
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq2_xs(&block, &mut out);
        let db_low = 0.5 * (0.5 + 1.0) * 0.25;
        let db_high = 0.5 * (0.5 + 2.0) * 0.25;
        assert_eq!(out[0], db_low * 43.0);
        for value in &out[1..8] {
            assert_eq!(*value, db_low * 8.0);
        }
        for value in &out[8..16] {
            assert_eq!(*value, db_low * 8.0);
        }
        for value in &out[16..32] {
            assert_eq!(*value, db_high * 8.0);
        }
    }

    #[test]
    fn iq2_s_high_grid_bits_and_signs_match_reference_formula() {
        let mut block = [0u8; IQ2_S_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        block[IQ2_S_SCALES_OFFSET] = 0x01;
        // Group 0 l=0: low bits 0, qh bit0 = 1 => grid index 0x100.
        block[IQ2_S_QH_OFFSET] = 0x01;
        block[IQ2_S_SIGNS_OFFSET] = 0x01;
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq2_s(&block, &mut out);
        let db_low = 0.5 * (0.5 + 1.0) * 0.25;
        let db_high = 0.5 * (0.5 + 0.0) * 0.25;
        let grid = IQ2S_GRID[0x100];
        assert_eq!(out[0], -db_low * f32::from(grid_byte(grid, 0)));
        for (offset, &value) in out[1..8].iter().enumerate() {
            let j = offset + 1;
            assert_eq!(value, db_low * f32::from(grid_byte(grid, j)), "element {j}");
        }
        // l=2 uses the high nibble of scales[0] (zero), l=0 of group 8.
        assert_eq!(out[16], db_high * 8.0);
        assert_eq!(out[32], db_high * 8.0);
    }
}
