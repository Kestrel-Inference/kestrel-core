// SPDX-License-Identifier: Apache-2.0

//! IQ4_NL / IQ4_XS GGML block decoding (reference ggml semantics).
//!
//! IQ4_NL: 32 elements per block stored as 2-byte F16 scale `d` followed by 16
//! packed bytes; byte `j` holds the low nibble for element `j` and the high
//! nibble for element `j + 16`, each indexing `KVALUES_IQ4NL`.
//! IQ4_XS: 256 elements per block stored as F16 `d`, u16 `scales_h`, 4-byte
//! `scales_l`, then 128 packed bytes; each 32-element sub-block has a 6-bit
//! scale `ls` (`dl = d * (ls - 32)`) and uses the same nibble layout within the
//! sub-block.

use super::{
    IQ4_NL_BLOCK_BYTES, IQ4_XS_BLOCK_BYTES, QK_K_BLOCK_ELEMENTS, QK4_BLOCK_ELEMENTS, f16_at,
};

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const NIBBLE_MASK: u8 = 0x0F;
const HIGH_NIBBLE_SHIFT: u32 = 4;
const IQ4_XS_SCALE_OFFSET: i32 = 32;
const IQ4_HALF_ELEMENTS: usize = 16;
const IQ4_XS_SUBBLOCKS: usize = 8;
const IQ4_XS_SUBBLOCK_BYTES: usize = IQ4_HALF_ELEMENTS;
const IQ4_XS_SUBBLOCK_ELEMENTS: usize = 32;

pub(super) fn decode_iq4_nl(block: &[u8; IQ4_NL_BLOCK_BYTES], out: &mut [f32; QK4_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    let qs = &block[2..IQ4_NL_BLOCK_BYTES];
    for (j, &q) in qs.iter().enumerate() {
        out[j] = d * f32::from(KVALUES_IQ4NL[(q & NIBBLE_MASK) as usize]);
        out[j + IQ4_HALF_ELEMENTS] =
            d * f32::from(KVALUES_IQ4NL[(q >> HIGH_NIBBLE_SHIFT) as usize]);
    }
}

pub(super) fn decode_iq4_xs(
    block: &[u8; IQ4_XS_BLOCK_BYTES],
    out: &mut [f32; QK_K_BLOCK_ELEMENTS],
) {
    let d = f16_at(block[0], block[1]);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..IQ4_XS_BLOCK_BYTES];
    for subblock in 0..IQ4_XS_SUBBLOCKS {
        let low = (scales_l[subblock / 2] >> (4 * (subblock % 2))) & NIBBLE_MASK;
        let high = ((scales_h >> (2 * subblock)) & 0x03) as u8;
        let ls = i32::from(low | (high << HIGH_NIBBLE_SHIFT));
        let dl = d * (ls - IQ4_XS_SCALE_OFFSET) as f32;
        let row = &qs[subblock * IQ4_XS_SUBBLOCK_BYTES
            ..subblock * IQ4_XS_SUBBLOCK_BYTES + IQ4_XS_SUBBLOCK_BYTES];
        let out_row = &mut out[subblock * IQ4_XS_SUBBLOCK_ELEMENTS
            ..subblock * IQ4_XS_SUBBLOCK_ELEMENTS + IQ4_XS_SUBBLOCK_ELEMENTS];
        for (j, &q) in row.iter().enumerate() {
            out_row[j] = dl * f32::from(KVALUES_IQ4NL[(q & NIBBLE_MASK) as usize]);
            out_row[j + IQ4_HALF_ELEMENTS] =
                dl * f32::from(KVALUES_IQ4NL[(q >> HIGH_NIBBLE_SHIFT) as usize]);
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
    fn iq4_nl_maps_low_nibble_to_first_half_and_high_to_second_half() {
        let mut block = [0u8; IQ4_NL_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.5));
        block[2 + 3] = 0x8f;
        block[2 + 15] = 0x70;
        let mut values = [0.0f32; QK4_BLOCK_ELEMENTS];
        decode_iq4_nl(&block, &mut values);
        assert_eq!(values[3], 0.5 * 113.0);
        assert_eq!(values[19], 0.5 * 1.0);
        assert_eq!(values[15], 0.5 * -127.0);
        assert_eq!(values[31], 0.5 * -10.0);
        assert_eq!(values[0], 0.5 * -127.0);
        assert_eq!(values[16], 0.5 * -127.0);
    }

    #[test]
    fn iq4_xs_applies_6bit_subblock_scales() {
        let mut block = [0u8; IQ4_XS_BLOCK_BYTES];
        block[..2].copy_from_slice(&f16_le(0.25));
        // Sub-block 0: low nibble 0x0b=11 -> ls=11, dl=0.25*(11-32)=-5.25.
        // Sub-block 1: high nibble 0x0f=15 -> ls=15, dl=0.25*(15-32)=-4.25.
        block[4] = 0xfb;
        // Sub-block 2: scales_l low nibble 3; scales_h contributes 0 high bits.
        block[5] = 0x03;
        block[8] = 0x00; // all -127 * dl for sub-block 0
        block[8 + 16] = 0x70; // sub-block 1 first byte: low 0, high 7(-10)
        block[8 + 32] = 0x0f; // sub-block 2 first byte: low 15(113), high 0(-127)
        let mut values = [0.0f32; QK_K_BLOCK_ELEMENTS];
        decode_iq4_xs(&block, &mut values);
        assert_eq!(values[0], -5.25 * -127.0);
        assert_eq!(values[32], -4.25 * -127.0);
        assert_eq!(values[48], -4.25 * -10.0);
        // ls = 3 -> dl = 0.25 * (3 - 32); byte 0x0f -> low 15 (113), high 0 (-127).
        assert_eq!(values[64], 0.25 * (3 - 32) as f32 * 113.0);
        assert_eq!(values[80], 0.25 * (3 - 32) as f32 * -127.0);
    }
}
