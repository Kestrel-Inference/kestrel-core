// SPDX-License-Identifier: Apache-2.0

use kestrel_quant::{
    QuantError, QuantFormat, QuantMatrixRef, W4_GROUP_SIZE, expert_forward,
    expert_forward_with_scratch, silu_f32,
};
use kestrel_weights::{
    W4_GROUP_SIZE as WEIGHTS_W4_GROUP_SIZE, dequantize_w4_group32, dequantize_w8_per_channel,
    quantize_w4_group32, quantize_w8_per_channel,
};

struct TestMatrix {
    format: QuantFormat,
    rows: usize,
    cols: usize,
    data: Vec<u8>,
    scales: Vec<u8>,
}

impl TestMatrix {
    fn quantize(format: QuantFormat, rows: usize, cols: usize, values: &[f32]) -> Self {
        assert_eq!(values.len(), rows * cols);
        let (data, scales) = match format {
            QuantFormat::W4Group32 => {
                quantize_w4_group32(values, rows as u64, cols as u64, "kestrel-quant-test")
                    .expect("w4 quantize")
            }
            QuantFormat::W8PerChannel => {
                quantize_w8_per_channel(values, rows as u64, cols as u64, "kestrel-quant-test")
                    .expect("w8 quantize")
            }
        };
        Self {
            format,
            rows,
            cols,
            data,
            scales,
        }
    }

    fn view(&self) -> QuantMatrixRef<'_> {
        QuantMatrixRef {
            format: self.format,
            rows: self.rows,
            cols: self.cols,
            data: self.data.as_slice(),
            scales: self.scales.as_slice(),
        }
    }

    fn dequantized(&self) -> Vec<f32> {
        match self.format {
            QuantFormat::W4Group32 => {
                dequantize_w4_group32(&self.data, &self.scales, self.rows as u64, self.cols as u64)
                    .expect("w4 dequantize")
            }
            QuantFormat::W8PerChannel => dequantize_w8_per_channel(
                &self.data,
                &self.scales,
                self.rows as u64,
                self.cols as u64,
            )
            .expect("w8 dequantize"),
        }
    }
}

fn deterministic_values(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| {
            if index % 11 == 0 {
                0.0
            } else {
                let code = ((index * 37 + seed * 53) % 101) as f32 - 50.0;
                (code / 50.0) * scale
            }
        })
        .collect()
}

fn assert_close(actual: f32, expected: f32, tolerance: f32, context: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{context}: actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

#[test]
fn matrix_bytes_match_kestrel_weights_quantize_lengths() {
    assert_eq!(W4_GROUP_SIZE, 32);
    assert_eq!(W4_GROUP_SIZE as u64, WEIGHTS_W4_GROUP_SIZE);

    for (rows, cols) in [(1usize, 32usize), (3, 32), (2, 64), (5, 96)] {
        let values = deterministic_values(rows * cols, rows + cols, 1.0);
        let matrix = TestMatrix::quantize(QuantFormat::W4Group32, rows, cols, &values);
        assert_eq!(
            QuantFormat::W4Group32.matrix_bytes(rows, cols).unwrap(),
            (matrix.data.len(), matrix.scales.len()),
            "w4 shape [{rows}, {cols}]"
        );
    }
    for (rows, cols) in [(1usize, 1usize), (2, 7), (3, 16), (4, 33)] {
        let values = deterministic_values(rows * cols, rows + cols, 1.0);
        let matrix = TestMatrix::quantize(QuantFormat::W8PerChannel, rows, cols, &values);
        assert_eq!(
            QuantFormat::W8PerChannel.matrix_bytes(rows, cols).unwrap(),
            (matrix.data.len(), matrix.scales.len()),
            "w8 shape [{rows}, {cols}]"
        );
    }
}

#[test]
fn row_dot_matches_dequantized_naive_matvec() {
    let shapes = [
        (QuantFormat::W4Group32, 1usize, 32usize),
        (QuantFormat::W4Group32, 3, 32),
        (QuantFormat::W4Group32, 2, 64),
        (QuantFormat::W8PerChannel, 1, 1),
        (QuantFormat::W8PerChannel, 3, 5),
        (QuantFormat::W8PerChannel, 2, 8),
        (QuantFormat::W8PerChannel, 4, 33),
    ];
    for (format, rows, cols) in shapes {
        let values = deterministic_values(rows * cols, rows * 3 + cols, 1.5);
        let matrix = TestMatrix::quantize(format, rows, cols, &values);
        let matrix_ref = matrix.view();
        matrix_ref.validate().unwrap();
        let decoded = matrix.dequantized();
        let x = deterministic_values(cols, cols * 5 + 1, 0.9);
        for row in 0..rows {
            let mut expected = 0.0f32;
            for col in 0..cols {
                expected += decoded[row * cols + col] * x[col];
            }
            let actual = matrix_ref.row_dot(row, &x).unwrap();
            assert_close(
                actual,
                expected,
                1e-5,
                &format!("{format:?} row {row} shape [{rows}, {cols}]"),
            );
        }
    }
}

#[test]
fn row_dot_handles_zero_matrix_and_rejects_bad_rows_and_lengths() {
    for (format, rows, cols) in [
        (QuantFormat::W4Group32, 2usize, 32usize),
        (QuantFormat::W8PerChannel, 2, 7),
    ] {
        let zeros = vec![0.0f32; rows * cols];
        let matrix = TestMatrix::quantize(format, rows, cols, &zeros);
        let x = vec![1.25f32; cols];
        for row in 0..rows {
            assert_close(
                matrix.view().row_dot(row, &x).unwrap(),
                0.0,
                0.0,
                "zero matrix dot",
            );
        }
        assert!(matches!(
            matrix.view().row_dot(rows, &x),
            Err(QuantError::RowOutOfBounds { .. })
        ));
        let short_x = vec![0.0f32; cols - 1];
        assert!(matrix.view().row_dot(0, &short_x).is_err());
        let long_x = vec![0.0f32; cols + 1];
        assert!(matrix.view().row_dot(0, &long_x).is_err());
    }
    assert_close(silu_f32(0.5), 0.5 / (1.0 + (-0.5f32).exp()), 1e-6, "silu");
}

#[test]
fn shape_and_storage_validation_rejects_invalid_matrices() {
    assert!(QuantFormat::W4Group32.validate_shape(2, 64).is_ok());
    assert!(QuantFormat::W4Group32.validate_shape(2, 48).is_err());
    assert!(QuantFormat::W4Group32.validate_shape(0, 32).is_err());
    assert!(QuantFormat::W4Group32.validate_shape(2, 0).is_err());
    assert!(QuantFormat::W4Group32.matrix_bytes(2, 48).is_err());
    assert!(QuantFormat::W4Group32.matrix_bytes(usize::MAX, 32).is_err());

    assert!(QuantFormat::W8PerChannel.validate_shape(2, 3).is_ok());
    assert!(QuantFormat::W8PerChannel.validate_shape(0, 3).is_err());
    assert!(QuantFormat::W8PerChannel.validate_shape(2, 0).is_err());
    assert_eq!(
        QuantFormat::W8PerChannel.matrix_bytes(2, 3).unwrap(),
        (6, 4)
    );
    assert!(
        QuantFormat::W8PerChannel
            .matrix_bytes(usize::MAX, 2)
            .is_err()
    );

    let values = deterministic_values(32, 1, 1.0);
    let matrix = TestMatrix::quantize(QuantFormat::W4Group32, 1, 32, &values);
    let view = matrix.view();
    assert!(view.validate().is_ok());

    let bad_data_len = QuantMatrixRef {
        data: &matrix.data[..matrix.data.len() - 1],
        ..view
    };
    assert!(matches!(
        bad_data_len.validate(),
        Err(QuantError::Format { what: "data", .. })
    ));
    assert!(bad_data_len.row_dot(0, &[0.0f32; 32]).is_err());

    let bad_scales_len = QuantMatrixRef {
        scales: &matrix.scales[..matrix.scales.len() - 1],
        ..view
    };
    assert!(matches!(
        bad_scales_len.validate(),
        Err(QuantError::Format { what: "scales", .. })
    ));

    let bad_format_shape = QuantMatrixRef {
        format: QuantFormat::W4Group32,
        rows: 1,
        cols: 16,
        data: &[0u8; 8],
        scales: &[0u8; 2],
    };
    assert!(matches!(
        bad_format_shape.validate(),
        Err(QuantError::Shape { .. })
    ));
}

fn naive_expert_forward(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: &TestMatrix,
    down: &TestMatrix,
) {
    let hidden = x.len();
    let inter = down.cols;
    let gate_up_values = gate_up.dequantized();
    let down_values = down.dequantized();
    let mut mid = vec![0.0f32; inter];
    for d in 0..inter {
        let mut gate = 0.0f32;
        let mut up = 0.0f32;
        for h in 0..hidden {
            gate += gate_up_values[d * hidden + h] * x[h];
            up += gate_up_values[(inter + d) * hidden + h] * x[h];
        }
        mid[d] = (gate / (1.0 + (-gate).exp())) * up;
    }
    for h in 0..hidden {
        let mut acc = 0.0f32;
        for d in 0..inter {
            acc += down_values[h * inter + d] * mid[d];
        }
        out[h] += prob * acc;
    }
}

#[test]
fn expert_forward_matches_naive_dequantized_reference() {
    let cases = [
        (
            QuantFormat::W4Group32,
            QuantFormat::W4Group32,
            32usize,
            32usize,
        ),
        (QuantFormat::W4Group32, QuantFormat::W4Group32, 64, 32),
        (QuantFormat::W8PerChannel, QuantFormat::W8PerChannel, 7, 5),
        (QuantFormat::W8PerChannel, QuantFormat::W8PerChannel, 32, 32),
        (QuantFormat::W4Group32, QuantFormat::W8PerChannel, 32, 5),
        (QuantFormat::W8PerChannel, QuantFormat::W4Group32, 7, 32),
    ];
    for (gate_format, down_format, hidden, inter) in cases {
        let gate_up_values = deterministic_values(2 * inter * hidden, hidden + inter, 1.2);
        let down_values = deterministic_values(hidden * inter, hidden * 3 + inter, 1.2);
        let gate_up = TestMatrix::quantize(gate_format, 2 * inter, hidden, &gate_up_values);
        let down = TestMatrix::quantize(down_format, hidden, inter, &down_values);
        let x = deterministic_values(hidden, hidden + 9, 0.8);
        let initial_out: Vec<f32> = (0..hidden)
            .map(|index| (index as f32 - 1.5) * 0.125)
            .collect();
        let prob = 0.75f32;

        let mut actual_out = initial_out.clone();
        let mut expected_out = initial_out;
        expert_forward(&x, &mut actual_out, prob, gate_up.view(), down.view()).unwrap();
        naive_expert_forward(&x, &mut expected_out, prob, &gate_up, &down);

        for h in 0..hidden {
            assert_close(
                actual_out[h],
                expected_out[h],
                1e-5,
                &format!("gate={gate_format:?} down={down_format:?} H={hidden} I={inter} h={h}"),
            );
        }
    }
}

#[test]
fn expert_forward_scales_by_probability_and_zero_prob_is_noop() {
    let hidden = 5usize;
    let inter = 3usize;
    let gate_up = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        2 * inter,
        hidden,
        &deterministic_values(2 * inter * hidden, 3, 1.0),
    );
    let down = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        hidden,
        inter,
        &deterministic_values(hidden * inter, 4, 1.0),
    );
    let x = deterministic_values(hidden, 5, 1.0);

    let mut out_one = vec![0.0f32; hidden];
    expert_forward(&x, &mut out_one, 1.0, gate_up.view(), down.view()).unwrap();

    let initial: Vec<f32> = vec![0.25, -0.5, 1.0, 0.0, 2.5];
    let prob = 2.0f32;
    let mut out_scaled = initial.clone();
    expert_forward(&x, &mut out_scaled, prob, gate_up.view(), down.view()).unwrap();
    for h in 0..hidden {
        assert_close(
            out_scaled[h],
            initial[h] + prob * out_one[h],
            1e-5,
            "probability scaling",
        );
    }

    let mut out_zero = initial.clone();
    expert_forward(&x, &mut out_zero, 0.0, gate_up.view(), down.view()).unwrap();
    assert_eq!(out_zero, initial);
}

#[test]
fn expert_forward_rejects_invalid_shapes_and_lengths() {
    let hidden = 7usize;
    let inter = 5usize;
    let gate_up = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        2 * inter,
        hidden,
        &deterministic_values(2 * inter * hidden, 1, 1.0),
    );
    let down = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        hidden,
        inter,
        &deterministic_values(hidden * inter, 2, 1.0),
    );
    let x = deterministic_values(hidden, 3, 1.0);
    let mut out = vec![0.0f32; hidden];

    let bad_x = deterministic_values(hidden - 1, 3, 1.0);
    assert!(expert_forward(&bad_x, &mut out, 1.0, gate_up.view(), down.view()).is_err());
    let mut short_out = vec![0.0f32; hidden - 1];
    assert!(expert_forward(&x, &mut short_out, 1.0, gate_up.view(), down.view()).is_err());
    let mut long_out = vec![0.0f32; hidden + 1];
    assert!(expert_forward(&x, &mut long_out, 1.0, gate_up.view(), down.view()).is_err());

    let bad_gate_rows = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        2 * inter - 2,
        hidden,
        &deterministic_values((2 * inter - 2) * hidden, 4, 1.0),
    );
    assert!(expert_forward(&x, &mut out, 1.0, bad_gate_rows.view(), down.view()).is_err());

    let bad_down_rows = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        hidden - 1,
        inter,
        &deterministic_values((hidden - 1) * inter, 5, 1.0),
    );
    assert!(expert_forward(&x, &mut out, 1.0, gate_up.view(), bad_down_rows.view()).is_err());

    let bad_gate_cols = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        2 * inter,
        hidden + 1,
        &deterministic_values(2 * inter * (hidden + 1), 6, 1.0),
    );
    assert!(expert_forward(&x, &mut out, 1.0, bad_gate_cols.view(), down.view()).is_err());

    let bad_down_cols = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        hidden,
        inter + 1,
        &deterministic_values(hidden * (inter + 1), 7, 1.0),
    );
    assert!(expert_forward(&x, &mut out, 1.0, gate_up.view(), bad_down_cols.view()).is_err());

    let truncated_gate = QuantMatrixRef {
        data: &gate_up.data[..gate_up.data.len() - 1],
        ..gate_up.view()
    };
    assert!(expert_forward(&x, &mut out, 0.0, truncated_gate, down.view()).is_err());

    let invalid_w4 = QuantMatrixRef {
        format: QuantFormat::W4Group32,
        rows: 1,
        cols: 16,
        data: &[0u8; 8],
        scales: &[0u8; 2],
    };
    assert!(expert_forward(&x, &mut out, 1.0, invalid_w4, down.view()).is_err());
}

#[test]
fn expert_forward_with_scratch_reuses_and_validates_scratch() {
    let hidden = 33usize;
    let inter = 17usize;
    let gate_up = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        2 * inter,
        hidden,
        &deterministic_values(2 * inter * hidden, 11, 1.1),
    );
    let down = TestMatrix::quantize(
        QuantFormat::W8PerChannel,
        hidden,
        inter,
        &deterministic_values(hidden * inter, 12, 1.1),
    );
    let x = deterministic_values(hidden, 13, 0.7);
    let initial = vec![0.25f32; hidden];
    let prob = 0.625f32;

    let mut expected = initial.clone();
    expert_forward(&x, &mut expected, prob, gate_up.view(), down.view()).unwrap();
    let mut actual = initial.clone();
    let mut scratch = vec![7.0f32; inter + 3];
    expert_forward_with_scratch(
        &x,
        &mut actual,
        prob,
        gate_up.view(),
        down.view(),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(&scratch[inter..], &[7.0f32; 3]);

    let mut short_scratch = vec![0.0f32; inter - 1];
    let mut untouched = initial.clone();
    assert!(matches!(
        expert_forward_with_scratch(
            &x,
            &mut untouched,
            prob,
            gate_up.view(),
            down.view(),
            &mut short_scratch,
        ),
        Err(QuantError::Dimension {
            what: "scratch",
            ..
        })
    ));
    assert_eq!(untouched, initial);

    let mut zero_scratch = vec![3.5f32; inter];
    let mut zero_out = initial.clone();
    expert_forward_with_scratch(
        &x,
        &mut zero_out,
        0.0,
        gate_up.view(),
        down.view(),
        &mut zero_scratch,
    )
    .unwrap();
    assert_eq!(zero_out, initial);
    assert_eq!(zero_scratch, vec![3.5f32; inter]);
}

#[test]
fn row_dot_and_expert_forward_cover_edge_shapes_and_formats() {
    let shapes = [
        (QuantFormat::W4Group32, 4usize, 96usize),
        (QuantFormat::W4Group32, 2, 160),
    ];
    for (format, rows, cols) in shapes {
        let values = deterministic_values(rows * cols, rows + cols + 5, 1.3);
        let matrix = TestMatrix::quantize(format, rows, cols, &values);
        let decoded = matrix.dequantized();
        let x = deterministic_values(cols, cols + 17, 0.6);
        for row in 0..rows {
            let expected: f32 = (0..cols)
                .map(|col| decoded[row * cols + col] * x[col])
                .sum();
            let actual = matrix.view().row_dot(row, &x).unwrap();
            assert_close(
                actual,
                expected,
                1e-4,
                &format!("edge {format:?} row {row} [{rows}, {cols}]"),
            );
        }
    }
    let cases = [
        (QuantFormat::W4Group32, QuantFormat::W8PerChannel, 96, 17),
        (QuantFormat::W8PerChannel, QuantFormat::W4Group32, 33, 32),
        (QuantFormat::W8PerChannel, QuantFormat::W8PerChannel, 37, 19),
    ];
    for (gate_format, down_format, hidden, inter) in cases {
        let gate_up = TestMatrix::quantize(
            gate_format,
            2 * inter,
            hidden,
            &deterministic_values(2 * inter * hidden, hidden + 31, 1.15),
        );
        let down = TestMatrix::quantize(
            down_format,
            hidden,
            inter,
            &deterministic_values(hidden * inter, hidden + 47, 1.15),
        );
        let x = deterministic_values(hidden, hidden + 3, 0.85);
        let initial: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.031 - 0.4).collect();
        let mut actual = initial.clone();
        let mut expected = initial;
        expert_forward(&x, &mut actual, 0.5, gate_up.view(), down.view()).unwrap();
        naive_expert_forward(&x, &mut expected, 0.5, &gate_up, &down);
        for h in 0..hidden {
            assert_close(
                actual[h],
                expected[h],
                1e-4,
                &format!(
                    "edge gate={gate_format:?} down={down_format:?} H={hidden} I={inter} h={h}"
                ),
            );
        }
    }
}
