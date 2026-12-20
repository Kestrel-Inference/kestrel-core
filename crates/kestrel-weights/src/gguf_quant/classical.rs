// SPDX-License-Identifier: Apache-2.0

use super::{
    Q4_0_BLOCK_BYTES, Q4_1_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q5_1_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
    Q8_1_BLOCK_BYTES, QK4_BLOCK_ELEMENTS, f16_at,
};

const NIBBLE_MASK: u8 = 0x0F;
const HIGH_NIBBLE_SHIFT: u32 = 4;
const Q4_ZERO_POINT: i32 = 8;
const Q5_ZERO_POINT: i32 = 16;

pub(super) fn decode_q4_0(block: &[u8; Q4_0_BLOCK_BYTES], out: &mut [f32; QK4_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    let qs = &block[2..Q4_0_BLOCK_BYTES];
    for (slot, &byte) in out[..16].iter_mut().zip(qs) {
        let value = i32::from(byte & NIBBLE_MASK) - Q4_ZERO_POINT;
        *slot = d * value as f32;
    }
    for (slot, &byte) in out[16..].iter_mut().zip(qs) {
        let value = i32::from(byte >> HIGH_NIBBLE_SHIFT) - Q4_ZERO_POINT;
        *slot = d * value as f32;
    }
}

pub(super) fn decode_q4_1(block: &[u8; Q4_1_BLOCK_BYTES], out: &mut [f32; QK4_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    let m = f16_at(block[2], block[3]);
    let qs = &block[4..Q4_1_BLOCK_BYTES];
    for (slot, &byte) in out[..16].iter_mut().zip(qs) {
        let value = f32::from(byte & NIBBLE_MASK);
        *slot = d * value + m;
    }
    for (slot, &byte) in out[16..].iter_mut().zip(qs) {
        let value = f32::from(byte >> HIGH_NIBBLE_SHIFT);
        *slot = d * value + m;
    }
}

pub(super) fn decode_q5_0(block: &[u8; Q5_0_BLOCK_BYTES], out: &mut [f32; QK4_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..Q5_0_BLOCK_BYTES];
    for (j, (slot, &byte)) in out[..16].iter_mut().zip(qs).enumerate() {
        let high_bit = (((qh >> j) & 1) as u8) << HIGH_NIBBLE_SHIFT;
        let value = i32::from((byte & NIBBLE_MASK) | high_bit) - Q5_ZERO_POINT;
        *slot = d * value as f32;
    }
    for (j, (slot, &byte)) in out[16..].iter_mut().zip(qs).enumerate() {
        let high_bit = (((qh >> (j + 16)) & 1) as u8) << HIGH_NIBBLE_SHIFT;
        let value = i32::from((byte >> HIGH_NIBBLE_SHIFT) | high_bit) - Q5_ZERO_POINT;
        *slot = d * value as f32;
    }
}

pub(super) fn decode_q5_1(block: &[u8; Q5_1_BLOCK_BYTES], out: &mut [f32; QK4_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    let m = f16_at(block[2], block[3]);
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let qs = &block[8..Q5_1_BLOCK_BYTES];
    for (j, (slot, &byte)) in out[..16].iter_mut().zip(qs).enumerate() {
        let high_bit = (((qh >> j) & 1) as u8) << HIGH_NIBBLE_SHIFT;
        let value = f32::from((byte & NIBBLE_MASK) | high_bit);
        *slot = d * value + m;
    }
    for (j, (slot, &byte)) in out[16..].iter_mut().zip(qs).enumerate() {
        let high_bit = (((qh >> (j + 16)) & 1) as u8) << HIGH_NIBBLE_SHIFT;
        let value = f32::from((byte >> HIGH_NIBBLE_SHIFT) | high_bit);
        *slot = d * value + m;
    }
}

pub(super) fn decode_q8_0(block: &[u8; Q8_0_BLOCK_BYTES], out: &mut [f32; QK4_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    for (slot, &byte) in out.iter_mut().zip(&block[2..Q8_0_BLOCK_BYTES]) {
        let value = byte as i8;
        *slot = d * f32::from(value);
    }
}

pub(super) fn decode_q8_1(block: &[u8; Q8_1_BLOCK_BYTES], out: &mut [f32; QK4_BLOCK_ELEMENTS]) {
    let d = f16_at(block[0], block[1]);
    for (slot, &byte) in out.iter_mut().zip(&block[4..Q8_1_BLOCK_BYTES]) {
        let value = byte as i8;
        *slot = d * f32::from(value);
    }
}
