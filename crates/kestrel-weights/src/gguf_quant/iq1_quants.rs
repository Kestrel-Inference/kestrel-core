// SPDX-License-Identifier: Apache-2.0

//! IQ1_S / IQ1_M GGML block decoding (reference llama.cpp `ggml-quants.c`
//! semantics, MIT License, Copyright (c) 2023-2026 The ggml authors).
//!
//! IQ1_S: 256 elements, 66 bytes (`d` f16, `qs` 32 x u8, `qh` 16 x u16).
//! IQ1_M: 256 elements, 56 bytes (`qs` 32 x u8, `qh` 16 x u8, `scales` 8 x u8);
//!        the block scale is a binary16 value assembled from the high nibbles
//!        of scales[1], scales[3], scales[5] and scales[7].

use super::iq_grids::IQ1S_GRID;
use super::{IQ1_M_BLOCK_BYTES, IQ1_S_BLOCK_BYTES, QK_K_BLOCK_ELEMENTS, f16_at};
use crate::convert::f16_bits_to_f32;

const IQ1_GROUPS: usize = 8;
const IQ1_GROUP_ELEMENTS: usize = 32;
const IQ1_SUBBLOCK_ELEMENTS: usize = 8;
const IQ1_DELTA: f32 = 0.125;
const IQ1_S_QS_OFFSET: usize = 2;
const IQ1_S_QH_OFFSET: usize = 34;
const IQ1_M_QH_OFFSET: usize = 32;
const IQ1_M_SCALES_OFFSET: usize = 48;

fn signed_grid_byte(grid: u64, byte_index: usize) -> f32 {
    f32::from(((grid >> (8 * byte_index)) & 0xFF) as u8 as i8)
}

fn delta_for(negative: bool) -> f32 {
    if negative { -IQ1_DELTA } else { IQ1_DELTA }
}

pub(super) fn decode_iq1_s(block: &[u8; IQ1_S_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    for ib in 0..IQ1_GROUPS {
        let qh_offset = IQ1_S_QH_OFFSET + 2 * ib;
        let qh = u16::from_le_bytes([block[qh_offset], block[qh_offset + 1]]);
        let dl = d * f32::from(2 * ((qh >> 12) & 7) + 1);
        let delta = delta_for((qh & 0x8000) != 0);
        for l in 0..4 {
            let grid_index = usize::from(block[IQ1_S_QS_OFFSET + 4 * ib + l])
                | (((usize::from(qh) >> (3 * l)) & 7) << 8);
            let grid = IQ1S_GRID[grid_index];
            let out_base = ib * IQ1_GROUP_ELEMENTS + l * IQ1_SUBBLOCK_ELEMENTS;
            for j in 0..IQ1_SUBBLOCK_ELEMENTS {
                out[out_base + j] = dl * (signed_grid_byte(grid, j) + delta);
            }
        }
    }
}

pub(super) fn decode_iq1_m(block: &[u8; IQ1_M_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let sc = [
        u16::from_le_bytes([block[IQ1_M_SCALES_OFFSET], block[IQ1_M_SCALES_OFFSET + 1]]),
        u16::from_le_bytes([
            block[IQ1_M_SCALES_OFFSET + 2],
            block[IQ1_M_SCALES_OFFSET + 3],
        ]),
        u16::from_le_bytes([
            block[IQ1_M_SCALES_OFFSET + 4],
            block[IQ1_M_SCALES_OFFSET + 5],
        ]),
        u16::from_le_bytes([
            block[IQ1_M_SCALES_OFFSET + 6],
            block[IQ1_M_SCALES_OFFSET + 7],
        ]),
    ];
    let scale_bits =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    let d = f16_bits_to_f32(scale_bits);
    for ib in 0..IQ1_GROUPS {
        let sc_word = sc[ib / 2];
        let shift = 6 * (ib % 2);
        let dl1 = d * f32::from(2 * ((sc_word >> shift) & 7) + 1);
        let dl2 = d * f32::from(2 * ((sc_word >> (shift + 3)) & 7) + 1);
        let qh_offset = IQ1_M_QH_OFFSET + 2 * ib;
        let qh0 = block[qh_offset];
        let qh1 = block[qh_offset + 1];
        let qs_base = 4 * ib;
        let indices = [
            usize::from(block[qs_base]) | ((usize::from(qh0) << 8) & 0x700),
            usize::from(block[qs_base + 1]) | ((usize::from(qh0) << 4) & 0x700),
            usize::from(block[qs_base + 2]) | ((usize::from(qh1) << 8) & 0x700),
            usize::from(block[qs_base + 3]) | ((usize::from(qh1) << 4) & 0x700),
        ];
        let deltas = [
            delta_for((qh0 & 0x08) != 0),
            delta_for((qh0 & 0x80) != 0),
            delta_for((qh1 & 0x08) != 0),
            delta_for((qh1 & 0x80) != 0),
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let grid = IQ1S_GRID[indices[l]];
            let out_base = ib * IQ1_GROUP_ELEMENTS + l * IQ1_SUBBLOCK_ELEMENTS;
            for j in 0..IQ1_SUBBLOCK_ELEMENTS {
                out[out_base + j] = dl * (signed_grid_byte(grid, j) + deltas[l]);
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

    #[test]
    fn iq1_s_zero_block_decodes_grid_zero_with_delta() {
        let mut block = [0u8; IQ1_S_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq1_s(&block, &mut out);
        // grid 0 is 0xffffffffffffffff (-1 in every lane); dl = 0.5*1,
        // delta = +0.125 => 0.5 * (-0.875) = -0.4375.
        for &value in &out {
            assert_eq!(value, -0.4375);
        }
    }

    #[test]
    fn iq1_s_scale_delta_and_grid_bits_match_reference_formula() {
        let mut block = [0u8; IQ1_S_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        // Group 0 qh: scale field = 1 (bits 12..14), negative delta (bit 15).
        let qh: u16 = (1u16 << 12) | 0x8000;
        block[IQ1_S_QH_OFFSET..IQ1_S_QH_OFFSET + 2].copy_from_slice(&qh.to_le_bytes());
        // Grid index 1 via qs byte 0: grid 1 = 0xffffffffffffff01.
        block[IQ1_S_QS_OFFSET] = 1;
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq1_s(&block, &mut out);
        let dl = 0.5 * 3.0;
        assert_eq!(out[0], dl * (1.0 - 0.125));
        for value in &out[1..8] {
            assert_eq!(*value, dl * (-1.0 - 0.125));
        }
        // Group 1 uses qh = 0: dl = 0.5, delta = +0.125, grid 0.
        assert_eq!(out[32], 0.5 * (-1.0 + 0.125));
    }

    #[test]
    fn iq1_m_scale_assembly_delta_and_grid_bits_match_reference_formula() {
        let mut block = [0u8; IQ1_M_BLOCK_BYTES];
        // Select d = 0.5 (f16 bits 0x3800): high nibbles of scales[5] and
        // scales[7] supply bits 8..15; scales[1]/[3] supply bits 0..7 = 0.
        block[IQ1_M_SCALES_OFFSET + 5] = 0x80;
        block[IQ1_M_SCALES_OFFSET + 7] = 0x30;
        // Sub-scale for ib0 l0/l1: sc[0] bits 0..2 = 1 => dl1 = 0.5*3.
        block[IQ1_M_SCALES_OFFSET] = 0x01;
        // qh[0] bit3 sets negative delta for l0; qh[0] low 3 bits add grid
        // high bits; keep low bits zero here and select grid 1 via qs[0].
        block[IQ1_M_QH_OFFSET] = 0x08;
        block[0] = 1;
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq1_m(&block, &mut out);
        let dl1 = 0.5 * 3.0;
        // l0 uses delta = -0.125, grid 1 = ...01: element 0 = +1, others -1.
        assert_eq!(out[0], dl1 * (1.0 - 0.125));
        for value in &out[1..8] {
            assert_eq!(*value, dl1 * (-1.0 - 0.125));
        }
        // l1 uses delta = +0.125 (qh[0] bit7 clear) and grid 0 (-1).
        for value in &out[8..16] {
            assert_eq!(*value, dl1 * (-1.0 + 0.125));
        }
        // l2/l3 use dl2 = 0.5*1 and positive deltas.
        for value in &out[16..32] {
            assert_eq!(*value, 0.5 * (-1.0 + 0.125));
        }
    }

    #[test]
    fn iq1_m_grid_index_high_bits_from_qh() {
        let mut block = [0u8; IQ1_M_BLOCK_BYTES];
        // d = 0.5, all sub-scales 0 => dl = 0.5.
        block[IQ1_M_SCALES_OFFSET + 5] = 0x80;
        block[IQ1_M_SCALES_OFFSET + 7] = 0x30;
        // qh[0] low 3 bits = 1 => idx0 = 0x100; bits 4..6 = 2 => idx1 = 0x200.
        block[IQ1_M_QH_OFFSET] = 0x01 | (2 << 4);
        let mut out = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq1_m(&block, &mut out);
        let grid0 = IQ1S_GRID[0x100];
        let grid1 = IQ1S_GRID[0x200];
        for j in 0..8 {
            assert_eq!(out[j], 0.5 * (signed_grid_byte(grid0, j) + 0.125));
            assert_eq!(out[8 + j], 0.5 * (signed_grid_byte(grid1, j) + 0.125));
        }
    }
}
