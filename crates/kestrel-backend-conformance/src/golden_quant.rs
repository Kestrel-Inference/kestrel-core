// SPDX-License-Identifier: Apache-2.0

//! Host packing helpers and CPU golden for ABI v1.0 canonical quantized weights.

use crate::harness::fixture_len;
use kestrel_backend_abi::KESTREL_DTYPE_F16;

use crate::dtype::{decode_f32, encode_f32};

pub(crate) const INT4_GROUP_SIZE: u64 = 32;

pub(crate) fn sign_extend_int4(nibble: u8) -> i32 {
    let nibble = nibble & 0x0F;
    if nibble >= 8 {
        i32::from(nibble) - 16
    } else {
        i32::from(nibble)
    }
}

pub(crate) fn f16_scale_bytes(scales: &[f32]) -> Result<Vec<u8>, String> {
    encode_f32(scales, KESTREL_DTYPE_F16)
}

#[cfg(test)]
pub(crate) fn pack_int4_low_first(q: &[i32]) -> Result<Vec<u8>, String> {
    if !q.len().is_multiple_of(2) {
        return Err(format!(
            "pack_int4_low_first: length {} is not a multiple of 2",
            q.len()
        ));
    }
    let mut out = Vec::with_capacity(q.len() / 2);
    for pair in q.as_chunks::<2>().0 {
        for &value in pair {
            if !(-8..=7).contains(&value) {
                return Err(format!(
                    "pack_int4_low_first: value {value} is outside [-8, 7]"
                ));
            }
        }
        let low = (pair[0] & 0x0F) as u8;
        let high = (pair[1] & 0x0F) as u8;
        out.push(low | (high << 4));
    }
    Ok(out)
}

fn decode_scales(scales: &[u8], label: &str) -> Result<Vec<f32>, String> {
    decode_f32(scales, KESTREL_DTYPE_F16).map_err(|error| format!("{label} scales: {error}"))
}

fn shape_usize(shape: &[u64], label: &str) -> Result<(usize, usize), String> {
    if shape.len() != 2 {
        return Err(format!("{label}: shape must have rank 2, got {shape:?}"));
    }
    let rows = usize::try_from(shape[0])
        .map_err(|_| format!("{label}: rows {} exceed usize", shape[0]))?;
    let cols = usize::try_from(shape[1])
        .map_err(|_| format!("{label}: cols {} exceed usize", shape[1]))?;
    if rows == 0 || cols == 0 {
        return Err(format!("{label}: shape {shape:?} must be positive"));
    }
    Ok((rows, cols))
}

pub(crate) fn decode_block_scaled_int4(
    shape: &[u64],
    data: &[u8],
    scales: &[u8],
) -> Result<Vec<f32>, String> {
    let (rows, cols) = shape_usize(shape, "block_scaled_int4")?;
    let group = fixture_len(INT4_GROUP_SIZE);
    if !cols.is_multiple_of(group) {
        return Err(format!(
            "block_scaled_int4: cols {cols} are not divisible by {group}"
        ));
    }
    let expected_data = rows
        .checked_mul(cols)
        .and_then(|numel| numel.checked_div(2))
        .ok_or_else(|| String::from("block_scaled_int4: data size overflows usize"))?;
    if data.len() != expected_data {
        return Err(format!(
            "block_scaled_int4: data length {} != expected {expected_data}",
            data.len()
        ));
    }
    let groups = cols / group;
    let scale_count = rows
        .checked_mul(groups)
        .ok_or_else(|| String::from("block_scaled_int4: scale count overflows usize"))?;
    let expected_scales = scale_count
        .checked_mul(2)
        .ok_or_else(|| String::from("block_scaled_int4: scale bytes overflow usize"))?;
    if scales.len() != expected_scales {
        return Err(format!(
            "block_scaled_int4: scale length {} != expected {expected_scales}",
            scales.len()
        ));
    }
    let scale_values = decode_scales(scales, "block_scaled_int4")?;
    if scale_values.len() != scale_count {
        return Err(format!(
            "block_scaled_int4: decoded {} scales, expected {scale_count}",
            scale_values.len()
        ));
    }
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let byte = data[row * (cols / 2) + col / 2];
            let nibble = if col % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let q = sign_extend_int4(nibble);
            let scale = scale_values[row * groups + col / group];
            values.push(if scale == 0.0 { 0.0 } else { q as f32 * scale });
        }
    }
    Ok(values)
}

pub(crate) fn decode_per_channel_int8(
    shape: &[u64],
    data: &[u8],
    scales: &[u8],
) -> Result<Vec<f32>, String> {
    let (rows, cols) = shape_usize(shape, "per_channel_int8")?;
    let expected_data = rows
        .checked_mul(cols)
        .ok_or_else(|| String::from("per_channel_int8: data size overflows usize"))?;
    if data.len() != expected_data {
        return Err(format!(
            "per_channel_int8: data length {} != expected {expected_data}",
            data.len()
        ));
    }
    let expected_scales = rows
        .checked_mul(2)
        .ok_or_else(|| String::from("per_channel_int8: scale bytes overflow usize"))?;
    if scales.len() != expected_scales {
        return Err(format!(
            "per_channel_int8: scale length {} != expected {expected_scales}",
            scales.len()
        ));
    }
    let scale_values = decode_scales(scales, "per_channel_int8")?;
    if scale_values.len() != rows {
        return Err(format!(
            "per_channel_int8: decoded {} scales, expected {rows}",
            scale_values.len()
        ));
    }
    let mut values = Vec::with_capacity(expected_data);
    for row in 0..rows {
        let scale = scale_values[row];
        for col in 0..cols {
            let q = data[row * cols + col] as i8;
            values.push(if scale == 0.0 {
                0.0
            } else {
                i32::from(q) as f32 * scale
            });
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_extension_and_packing_follow_low_first_nibbles() {
        for nibble in 0..=15u8 {
            let expected = if nibble >= 8 {
                i32::from(nibble) - 16
            } else {
                i32::from(nibble)
            };
            assert_eq!(sign_extend_int4(nibble), expected);
        }
        let packed = pack_int4_low_first(&[-8, 7, -1, 1, 0, -8]).expect("pack");
        assert_eq!(packed, [0x78, 0x1F, 0x80]);
        assert!(pack_int4_low_first(&[1]).is_err());
        assert!(pack_int4_low_first(&[8, 0]).is_err());
    }

    #[test]
    fn dequantize_rejects_shape_length_and_kind_mismatches() {
        let data = [0x11u8; 32];
        let scales = f16_scale_bytes(&[0.5, 0.25]).expect("scales");
        assert!(decode_block_scaled_int4(&[2, 64], &data, &scales).is_err());
        assert!(decode_block_scaled_int4(&[1, 48], &data, &scales).is_err());
        let data = [1u8; 12];
        let scales = f16_scale_bytes(&[0.5, 0.25, 0.0]).expect("scales");
        assert!(decode_per_channel_int8(&[3, 4], &data[..11], &scales).is_err());
        assert!(decode_per_channel_int8(&[3, 4], &data, &scales[..5]).is_err());
    }
}
