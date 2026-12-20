// SPDX-License-Identifier: Apache-2.0

use crate::config::DraftConfig;
use crate::ops::linear;
use crate::weights::ConvWeights;

#[derive(Debug, Clone, Copy)]
pub(crate) struct ConvDims {
    pub hidden: usize,
    pub taps: usize,
    pub group_size: usize,
    pub block_size: usize,
}

impl ConvDims {
    pub(crate) fn from_config(config: &DraftConfig) -> Self {
        Self {
            hidden: config.hidden_size,
            taps: config.conv_kernel_size,
            group_size: config.conv_group_size,
            block_size: config.block_size,
        }
    }

    pub(crate) fn num_groups(&self) -> usize {
        self.hidden / self.group_size
    }

    pub(crate) fn delta_width(&self) -> usize {
        2 * self.taps * self.num_groups()
    }

    fn base_side<'a>(&self, base_kernel: &'a [f32], side: usize) -> &'a [f32] {
        let start = side * self.taps * self.hidden;
        &base_kernel[start..start + self.taps * self.hidden]
    }
}

pub(crate) fn conv_prepare(
    x: &[f32],
    rows: usize,
    dims: ConvDims,
    weights: &ConvWeights,
) -> (Vec<f32>, Vec<f32>) {
    let num_groups = dims.num_groups();
    let delta = linear(
        x,
        rows,
        dims.hidden,
        &weights.kernel_projection,
        dims.delta_width(),
    );
    let side_width = dims.taps * num_groups;
    let mut side0 = vec![0.0; rows * side_width];
    let mut side1 = vec![0.0; rows * side_width];
    for row in 0..rows {
        let delta_row = &delta[row * dims.delta_width()..(row + 1) * dims.delta_width()];
        let side0_row = &mut side0[row * side_width..(row + 1) * side_width];
        let side1_row = &mut side1[row * side_width..(row + 1) * side_width];
        side0_row.copy_from_slice(&delta_row[..side_width]);
        side1_row.copy_from_slice(&delta_row[side_width..]);
    }
    let convolved = grouped_conv_apply(
        x,
        rows,
        &side0,
        dims.base_side(&weights.base_kernel, 0),
        dims,
    );
    (convolved, side1)
}

pub(crate) fn conv_finish(
    y: &[f32],
    side1: &[f32],
    rows: usize,
    dims: ConvDims,
    weights: &ConvWeights,
) -> Vec<f32> {
    grouped_conv_apply(
        y,
        rows,
        side1,
        dims.base_side(&weights.base_kernel, 1),
        dims,
    )
}

pub(crate) fn grouped_conv_apply(
    x: &[f32],
    rows: usize,
    delta_side: &[f32],
    base_kernel_side: &[f32],
    dims: ConvDims,
) -> Vec<f32> {
    let hidden = dims.hidden;
    let num_groups = dims.num_groups();
    let taps = dims.taps;
    let block_size = dims.block_size;
    let mut output = vec![0.0; rows * hidden];
    for row in 0..rows {
        let local_row = row % block_size;
        for tap in 0..taps {
            if tap > local_row {
                continue;
            }
            let source_row = row - tap;
            let x_row = &x[source_row * hidden..(source_row + 1) * hidden];
            let base_row = &base_kernel_side[tap * hidden..(tap + 1) * hidden];
            let delta_row =
                &delta_side[(row * taps + tap) * num_groups..(row * taps + tap + 1) * num_groups];
            let out_row = &mut output[row * hidden..(row + 1) * hidden];
            for channel in 0..hidden {
                let coefficient = base_row[channel] + delta_row[channel / dims.group_size];
                out_row[channel] += coefficient * x_row[channel];
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims() -> ConvDims {
        ConvDims {
            hidden: 32,
            taps: 2,
            group_size: 16,
            block_size: 2,
        }
    }

    #[test]
    fn grouped_conv_resets_at_block_boundary() {
        let dims = dims();
        let hidden = dims.hidden;
        let num_groups = dims.num_groups();
        let rows = 4;
        let mut x = vec![0.0f32; rows * hidden];
        for row in 0..rows {
            for channel in 0..hidden {
                x[row * hidden + channel] = (row * 100 + channel) as f32;
            }
        }
        let mut delta = vec![0.0f32; rows * dims.taps * num_groups];
        for row in 0..rows {
            for tap in 0..dims.taps {
                for group in 0..num_groups {
                    delta[(row * dims.taps + tap) * num_groups + group] =
                        (row * 10 + tap * 2 + group) as f32 * 0.5;
                }
            }
        }
        let mut base = vec![0.0f32; dims.taps * hidden];
        for tap in 0..dims.taps {
            for channel in 0..hidden {
                base[tap * hidden + channel] = 0.25 + tap as f32 * 0.5 + channel as f32 * 0.001;
            }
        }

        let output = grouped_conv_apply(&x, rows, &delta, &base, dims);
        for row in 0..rows {
            let local_row = row % dims.block_size;
            for channel in 0..hidden {
                let group = channel / dims.group_size;
                let base0 = base[channel];
                let dyn0 = delta[(row * dims.taps) * num_groups + group];
                let mut expected = (base0 + dyn0) * x[row * hidden + channel];
                if local_row >= 1 {
                    let base1 = base[hidden + channel];
                    let dyn1 = delta[(row * dims.taps + 1) * num_groups + group];
                    expected += (base1 + dyn1) * x[(row - 1) * hidden + channel];
                }
                assert!(
                    (output[row * hidden + channel] - expected).abs() < 1e-4,
                    "row {row} channel {channel}: got {}, expected {expected}",
                    output[row * hidden + channel]
                );
            }
        }
    }

    #[test]
    fn grouped_conv_second_block_does_not_use_first_block_tail() {
        let dims = dims();
        let hidden = dims.hidden;
        let num_groups = dims.num_groups();
        let rows = 4;
        let mut x = vec![0.0f32; rows * hidden];
        x[..hidden].fill(7.0);
        let delta = vec![0.0f32; rows * dims.taps * num_groups];
        let mut base = vec![0.0f32; dims.taps * hidden];
        base[..hidden].fill(1.0);
        base[hidden..].fill(3.0);
        let output = grouped_conv_apply(&x, rows, &delta, &base, dims);
        for channel in 0..hidden {
            assert!((output[channel] - 7.0).abs() < 1e-6);
            assert!((output[hidden + channel] - 21.0).abs() < 1e-6);
            assert!(output[2 * hidden + channel].abs() < 1e-6);
            assert!(output[3 * hidden + channel].abs() < 1e-6);
        }
    }

    #[test]
    fn conv_prepare_and_finish_use_both_sides_and_dynamic_coefficients() {
        let dims = dims();
        let hidden = dims.hidden;
        let num_groups = dims.num_groups();
        let rows = dims.block_size;
        let delta_width = dims.delta_width();
        let column = |out_index: usize| (out_index * 5) % hidden;
        let mut kernel_projection = vec![0.0f32; delta_width * hidden];
        for out_index in 0..delta_width {
            kernel_projection[out_index * hidden + column(out_index)] = 1.0;
        }
        let mut base_kernel = vec![0.0f32; 2 * dims.taps * hidden];
        for side in 0..2 {
            for tap in 0..dims.taps {
                for channel in 0..hidden {
                    base_kernel[(side * dims.taps + tap) * hidden + channel] =
                        (side + 1) as f32 * (tap + 1) as f32;
                }
            }
        }
        let weights = ConvWeights {
            kernel_projection,
            base_kernel: base_kernel.clone(),
        };
        let x: Vec<f32> = (0..rows * hidden)
            .map(|index| (index % 13) as f32 * 0.1)
            .collect();
        let (x_conv, side1) = conv_prepare(&x, rows, dims, &weights);
        assert_eq!(x_conv.len(), rows * hidden);
        assert_eq!(side1.len(), rows * dims.taps * num_groups);
        for row in 0..rows {
            for tap in 0..dims.taps {
                for group in 0..num_groups {
                    let side1_offset = dims.taps * num_groups + tap * num_groups + group;
                    assert!(
                        (side1[(row * dims.taps + tap) * num_groups + group]
                            - x[row * hidden + column(side1_offset)])
                        .abs()
                            < 1e-6
                    );
                }
            }
        }
        for row in 0..rows {
            let local_row = row % dims.block_size;
            for channel in 0..hidden {
                let group = channel / dims.group_size;
                let dynamic0 = x[row * hidden + column(group)];
                let mut expected = (base_kernel[channel] + dynamic0) * x[row * hidden + channel];
                if local_row >= 1 {
                    let dynamic1 = x[row * hidden + column(num_groups + group)];
                    expected += (base_kernel[hidden + channel] + dynamic1)
                        * x[(row - 1) * hidden + channel];
                }
                assert!(
                    (x_conv[row * hidden + channel] - expected).abs() < 1e-3,
                    "row {row} channel {channel}: got {}, expected {expected}",
                    x_conv[row * hidden + channel]
                );
            }
        }

        let finish_weights = ConvWeights {
            kernel_projection: vec![0.0f32; delta_width * hidden],
            base_kernel: base_kernel.clone(),
        };
        let y: Vec<f32> = (0..rows * hidden)
            .map(|index| index as f32 * 0.01)
            .collect();
        let (_, zero_side1) = conv_prepare(&x, rows, dims, &finish_weights);
        let finished = conv_finish(&y, &zero_side1, rows, dims, &finish_weights);
        assert_eq!(finished.len(), rows * hidden);
        for row in 0..rows {
            let local_row = row % dims.block_size;
            for channel in 0..hidden {
                let mut expected = 2.0 * y[row * hidden + channel];
                if local_row >= 1 {
                    expected += 4.0 * y[(row - 1) * hidden + channel];
                }
                assert!(
                    (finished[row * hidden + channel] - expected).abs() < 1e-4,
                    "row {row} channel {channel}: got {}, expected {expected}",
                    finished[row * hidden + channel]
                );
            }
        }
    }
}
