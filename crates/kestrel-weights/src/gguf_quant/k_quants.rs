// SPDX-License-Identifier: Apache-2.0

use super::{
    Q2_K_BLOCK_BYTES, Q3_K_BLOCK_BYTES, Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
    Q8_K_BLOCK_BYTES, QK_K_BLOCK_ELEMENTS, f16_at,
};

const NIBBLE_MASK: u8 = 0x0F;
const HIGH_NIBBLE_SHIFT: u32 = 4;
const TWO_BIT_MASK: u8 = 0x03;
const SCALE_MASK_6BIT: u8 = 63;
const SCALE_TOP_BITS_SHIFT: u32 = 6;
const Q2_SCALE_STRIDE: usize = 2;
const Q3_SCALE_CENTER: i32 = 32;
const Q6_ZERO_POINT: i32 = 32;

pub(super) fn decode_q2_k(block: &[u8; Q2_K_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16_at(block[80], block[81]);
    let dmin = f16_at(block[82], block[83]);
    for half in 0..2 {
        let qs_base = 32 * half;
        let scale_base = 8 * half;
        let out_base = 128 * half;
        for quarter in 0..4 {
            let shift = 2 * quarter;
            let out_slice = &mut out[out_base + 32 * quarter..out_base + 32 * quarter + 32];
            for (l, (slot, &q)) in out_slice
                .iter_mut()
                .zip(&qs[qs_base..qs_base + 32])
                .enumerate()
            {
                let scale_index = scale_base + l / 16 + Q2_SCALE_STRIDE * quarter;
                let scale = scales[scale_index];
                let dl = d * f32::from(scale & NIBBLE_MASK);
                let ml = dmin * f32::from(scale >> HIGH_NIBBLE_SHIFT);
                let value = (q >> shift) & TWO_BIT_MASK;
                *slot = dl * f32::from(value) - ml;
            }
        }
    }
}

fn q3_k_scale(scales: &[u8], index: usize) -> i32 {
    let packed = if index < 4 {
        (scales[index] & NIBBLE_MASK) | ((scales[index + 8] & TWO_BIT_MASK) << HIGH_NIBBLE_SHIFT)
    } else if index < 8 {
        (scales[index] & NIBBLE_MASK)
            | (((scales[index + 4] >> 2) & TWO_BIT_MASK) << HIGH_NIBBLE_SHIFT)
    } else if index < 12 {
        (scales[index - 8] >> HIGH_NIBBLE_SHIFT)
            | (((scales[index] >> HIGH_NIBBLE_SHIFT) & TWO_BIT_MASK) << HIGH_NIBBLE_SHIFT)
    } else {
        (scales[index - 8] >> HIGH_NIBBLE_SHIFT)
            | (((scales[index - 4] >> SCALE_TOP_BITS_SHIFT) & TWO_BIT_MASK) << HIGH_NIBBLE_SHIFT)
    };
    i32::from(packed) - Q3_SCALE_CENTER
}

pub(super) fn decode_q3_k(block: &[u8; Q3_K_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let scales = &block[96..108];
    let d = f16_at(block[108], block[109]);
    for half in 0..2 {
        let qs_base = 32 * half;
        let out_base = 128 * half;
        for group in 0..4 {
            let mask = 1u8 << (4 * half + group);
            let shift = 2 * group;
            let out_slice = &mut out[out_base + 32 * group..out_base + 32 * group + 32];
            for (l, (slot, &q)) in out_slice
                .iter_mut()
                .zip(&qs[qs_base..qs_base + 32])
                .enumerate()
            {
                let scale_index = 8 * half + 2 * group + l / 16;
                let dl = d * q3_k_scale(scales, scale_index) as f32;
                let low_bits = i32::from((q >> shift) & TWO_BIT_MASK);
                let high_bit = if (hmask[l] & mask) != 0 { 0 } else { 4 };
                *slot = dl * (low_bits - high_bit) as f32;
            }
        }
    }
}

fn scale_min_k4(index: usize, scales: &[u8]) -> (u8, u8) {
    if index < 4 {
        (
            scales[index] & SCALE_MASK_6BIT,
            scales[index + 4] & SCALE_MASK_6BIT,
        )
    } else {
        let scale = (scales[index + 4] & NIBBLE_MASK)
            | ((scales[index - 4] >> SCALE_TOP_BITS_SHIFT) << HIGH_NIBBLE_SHIFT);
        let min = (scales[index + 4] >> HIGH_NIBBLE_SHIFT)
            | ((scales[index] >> SCALE_TOP_BITS_SHIFT) << HIGH_NIBBLE_SHIFT);
        (scale, min)
    }
}

pub(super) fn decode_q4_k(block: &[u8; Q4_K_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    let dmin = f16_at(block[2], block[3]);
    let scales = &block[4..16];
    let qs = &block[16..Q4_K_BLOCK_BYTES];
    for group in 0..4 {
        let (scale1, min1) = scale_min_k4(group * 2, scales);
        let (scale2, min2) = scale_min_k4(group * 2 + 1, scales);
        let d1 = d * f32::from(scale1);
        let m1 = dmin * f32::from(min1);
        let d2 = d * f32::from(scale2);
        let m2 = dmin * f32::from(min2);
        let q = &qs[group * 32..group * 32 + 32];
        let out_group = &mut out[group * 64..group * 64 + 64];
        let (low, high) = out_group.split_at_mut(32);
        for (slot, &byte) in low.iter_mut().zip(q) {
            *slot = d1 * f32::from(byte & NIBBLE_MASK) - m1;
        }
        for (slot, &byte) in high.iter_mut().zip(q) {
            *slot = d2 * f32::from(byte >> HIGH_NIBBLE_SHIFT) - m2;
        }
    }
}

pub(super) fn decode_q5_k(block: &[u8; Q5_K_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    let dmin = f16_at(block[2], block[3]);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..Q5_K_BLOCK_BYTES];
    for group in 0..4 {
        let (scale1, min1) = scale_min_k4(group * 2, scales);
        let (scale2, min2) = scale_min_k4(group * 2 + 1, scales);
        let d1 = d * f32::from(scale1);
        let m1 = dmin * f32::from(min1);
        let d2 = d * f32::from(scale2);
        let m2 = dmin * f32::from(min2);
        let high1 = 1u8 << (2 * group);
        let high2 = 1u8 << (2 * group + 1);
        let q = &qs[group * 32..group * 32 + 32];
        let out_group = &mut out[group * 64..group * 64 + 64];
        let (low, high) = out_group.split_at_mut(32);
        for (l, (slot, &byte)) in low.iter_mut().zip(q).enumerate() {
            let extra = if (qh[l] & high1) != 0 { 16 } else { 0 };
            let value = (byte & NIBBLE_MASK) + extra;
            *slot = d1 * f32::from(value) - m1;
        }
        for (l, (slot, &byte)) in high.iter_mut().zip(q).enumerate() {
            let extra = if (qh[l] & high2) != 0 { 16 } else { 0 };
            let value = (byte >> HIGH_NIBBLE_SHIFT) + extra;
            *slot = d2 * f32::from(value) - m2;
        }
    }
}

pub(super) fn decode_q6_k(block: &[u8; Q6_K_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_at(block[208], block[209]);
    for half in 0..2 {
        let ql_base = 64 * half;
        let qh_base = 32 * half;
        let scale_base = 8 * half;
        let out_base = 128 * half;
        for quarter in 0..4 {
            let out_slice = &mut out[out_base + 32 * quarter..out_base + 32 * quarter + 32];
            for (l, slot) in out_slice.iter_mut().enumerate() {
                let qh_byte = qh[qh_base + l];
                let low_bits = ql[ql_base + l + (quarter & 1) * 32];
                let nibble = if quarter < 2 {
                    low_bits & NIBBLE_MASK
                } else {
                    low_bits >> HIGH_NIBBLE_SHIFT
                };
                let high_bits = (qh_byte >> (2 * quarter)) & TWO_BIT_MASK;
                let quant = i32::from(nibble | (high_bits << HIGH_NIBBLE_SHIFT)) - Q6_ZERO_POINT;
                let scale_index = scale_base + l / 16 + 2 * quarter;
                let scale = scales[scale_index] as i8;
                *slot = d * f32::from(scale) * quant as f32;
            }
        }
    }
}

pub(super) fn decode_q8_k(block: &[u8; Q8_K_BLOCK_BYTES], out: &mut [f32; QK_K_BLOCK_ELEMENTS]) {
    let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    for (slot, &byte) in out.iter_mut().zip(&block[4..260]) {
        let value = byte as i8;
        *slot = d * f32::from(value);
    }
}
