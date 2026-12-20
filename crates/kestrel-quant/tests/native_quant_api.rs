// SPDX-License-Identifier: Apache-2.0

mod native_support;

use kestrel_quant::{
    NativeQuantError, NativeQuantFormat, NativeQuantMatrixRef, expert_forward_native,
    expert_forward_native_parallel, expert_forward_native_with_scratch,
};
use native_support::{
    ALL_GGUF, ALL_MX, GgufFixture, MxFixture, assert_bits_equal, initial_out, row_dot_reference,
    sample_x,
};

fn all_native_formats() -> Vec<NativeQuantFormat> {
    let mut formats: Vec<NativeQuantFormat> = ALL_GGUF
        .iter()
        .map(|&quant| NativeQuantFormat::Gguf(quant))
        .collect();
    formats.extend(ALL_MX.iter().map(|&format| NativeQuantFormat::Mx(format)));
    formats
}

#[test]
fn gguf_native_row_dot_matches_dequantized_reference_bit_for_bit() {
    for quant in ALL_GGUF {
        for blocks_per_row in [1usize, 2] {
            let rows = 3usize;
            let cols = blocks_per_row * quant.block_elements();
            let fixture = GgufFixture::new(quant, rows, cols, 11);
            let view = fixture.view();
            view.validate().expect("valid gguf fixture");
            assert_eq!(
                NativeQuantFormat::Gguf(quant)
                    .matrix_bytes(rows, cols)
                    .expect("matrix bytes"),
                fixture.data.len()
            );
            for row in 0..rows {
                let x = sample_x(cols, row + 4);
                let expected = row_dot_reference(&fixture.values[row * cols..(row + 1) * cols], &x);
                let actual = view
                    .row_dot(row, &x)
                    .unwrap_or_else(|error| panic!("{quant:?} row_dot failed: {error}"));
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{quant:?} row {row} blocks {blocks_per_row} row_dot differs"
                );
                assert_eq!(view.row_dot(row, &x).expect("repeat row_dot"), actual);
            }
        }
    }
}

#[test]
fn mx_native_row_dot_matches_decoded_reference_bit_for_bit() {
    for format in ALL_MX {
        for blocks_per_row in [1usize, 3] {
            let rows = 3usize;
            let cols = blocks_per_row * format.block_elements();
            let fixture = MxFixture::new(format, rows, cols, 17);
            let view = fixture.view();
            view.validate().expect("valid MX fixture");
            assert_eq!(
                NativeQuantFormat::Mx(format)
                    .matrix_bytes(rows, cols)
                    .expect("matrix bytes"),
                fixture.data.len()
            );
            for row in 0..rows {
                let x = sample_x(cols, row + 6);
                let expected = row_dot_reference(&fixture.values[row * cols..(row + 1) * cols], &x);
                let actual = view
                    .row_dot(row, &x)
                    .unwrap_or_else(|error| panic!("{format:?} row_dot failed: {error}"));
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{format:?} row {row} blocks {blocks_per_row} row_dot differs"
                );
            }
        }
    }
}

#[test]
fn native_format_block_sizes_and_shape_validation() {
    for quant in ALL_GGUF {
        let format = NativeQuantFormat::Gguf(quant);
        assert_eq!(format.block_elements(), quant.block_elements());
        assert_eq!(format.block_bytes(), quant.block_bytes());
    }
    for mx in ALL_MX {
        let format = NativeQuantFormat::Mx(mx);
        assert_eq!(format.block_elements(), mx.block_elements());
        assert_eq!(format.block_bytes(), mx.block_bytes());
    }

    for format in all_native_formats() {
        let block_elements = format.block_elements();
        let block_bytes = format.block_bytes();
        assert_eq!(
            format
                .matrix_bytes(2, 2 * block_elements)
                .expect("matrix bytes"),
            2 * 2 * block_bytes
        );
        assert!(format.validate_shape(3, block_elements).is_ok());

        for (rows, cols) in [
            (0usize, block_elements),
            (1, 0),
            (1, block_elements - 1),
            (1, block_elements + 1),
        ] {
            assert_eq!(
                format.validate_shape(rows, cols),
                Err(NativeQuantError::Shape { format, rows, cols }),
                "{format:?} shape [{rows}, {cols}] must be rejected"
            );
        }
        assert_eq!(
            format.matrix_bytes(usize::MAX, block_elements),
            Err(NativeQuantError::Shape {
                format,
                rows: usize::MAX,
                cols: block_elements,
            })
        );
    }
}

#[test]
fn native_matrix_ref_rejects_bad_data_rows_and_vectors() {
    for quant in ALL_GGUF {
        check_native_matrix_errors(GgufFixture::new(quant, 2, quant.block_elements(), 3));
    }
    for format in ALL_MX {
        check_native_matrix_errors(MxFixture::new(format, 2, format.block_elements(), 3));
    }
}

fn check_native_matrix_errors(fixture: impl FixtureView) {
    let view = fixture.view();
    let format = view.format;
    let rows = view.rows;
    let cols = view.cols;
    let data_len = view.data.len();

    assert!(view.validate().is_ok());
    assert_eq!(
        view.row_dot(rows, &vec![0.0f32; cols]),
        Err(NativeQuantError::RowOutOfBounds { row: rows, rows })
    );
    assert_eq!(
        view.row_dot(0, &vec![0.0f32; cols - 1]),
        Err(NativeQuantError::Dimension {
            what: "x",
            actual: cols - 1,
            expected: cols,
        })
    );
    assert_eq!(
        view.row_dot(0, &vec![0.0f32; cols + 1]),
        Err(NativeQuantError::Dimension {
            what: "x",
            actual: cols + 1,
            expected: cols,
        })
    );

    let short = NativeQuantMatrixRef {
        data: &view.data[..data_len - 1],
        ..view
    };
    assert_eq!(
        short.validate(),
        Err(NativeQuantError::Format {
            format,
            actual: data_len - 1,
            expected: data_len,
        })
    );
    assert!(matches!(
        short.row_dot(0, &vec![0.0f32; cols]),
        Err(NativeQuantError::Format { .. })
    ));
    let extra_storage = vec![0u8; data_len + 1];
    let long = NativeQuantMatrixRef {
        data: &extra_storage,
        ..view
    };
    assert_eq!(
        long.validate(),
        Err(NativeQuantError::Format {
            format,
            actual: data_len + 1,
            expected: data_len,
        })
    );

    let bad_shape = NativeQuantMatrixRef {
        format,
        rows: 1,
        cols: cols - 1,
        data: &[],
    };
    assert_eq!(
        bad_shape.validate(),
        Err(NativeQuantError::Shape {
            format,
            rows: 1,
            cols: cols - 1,
        })
    );
}

trait FixtureView {
    fn view(&self) -> NativeQuantMatrixRef<'_>;
}

impl FixtureView for GgufFixture {
    fn view(&self) -> NativeQuantMatrixRef<'_> {
        GgufFixture::view(self)
    }
}

impl FixtureView for MxFixture {
    fn view(&self) -> NativeQuantMatrixRef<'_> {
        MxFixture::view(self)
    }
}

#[test]
fn native_expert_forward_scratch_reuse_and_errors() {
    let hidden = 64usize;
    let intermediate = 32usize;
    let gate_up = MxFixture::new(
        kestrel_weights::MxFormat::MxFp4E2M1,
        2 * intermediate,
        hidden,
        5,
    );
    let down = MxFixture::new(
        kestrel_weights::MxFormat::MxFp4E2M1,
        hidden,
        intermediate,
        9,
    );
    let x = sample_x(hidden, 3);
    let initial = initial_out(hidden);
    let prob = 0.625f32;

    let mut expected = initial.clone();
    expert_forward_native(&x, &mut expected, prob, gate_up.view(), down.view())
        .expect("allocating native expert forward");

    let mut actual = initial.clone();
    let mut scratch = vec![7.0f32; intermediate + 3];
    expert_forward_native_with_scratch(
        &x,
        &mut actual,
        prob,
        gate_up.view(),
        down.view(),
        &mut scratch,
    )
    .expect("scratch native expert forward");
    assert_bits_equal(&actual, &expected, "scratch reuse");
    assert_eq!(&scratch[intermediate..], &[7.0f32; 3]);

    let mut parallel = initial.clone();
    let mut parallel_scratch = vec![0.0f32; intermediate];
    expert_forward_native_parallel(
        &x,
        &mut parallel,
        prob,
        gate_up.view(),
        down.view(),
        &mut parallel_scratch,
    )
    .expect("parallel native expert forward");
    assert_bits_equal(&parallel, &expected, "small parallel parity");

    let mut untouched = initial.clone();
    let mut short_scratch = vec![0.0f32; intermediate - 1];
    assert_eq!(
        expert_forward_native_with_scratch(
            &x,
            &mut untouched,
            prob,
            gate_up.view(),
            down.view(),
            &mut short_scratch,
        ),
        Err(NativeQuantError::Dimension {
            what: "scratch",
            actual: intermediate - 1,
            expected: intermediate,
        })
    );
    assert_eq!(untouched, initial);

    let mut zero_scratch = vec![3.5f32; intermediate];
    let mut zero_out = initial.clone();
    expert_forward_native_with_scratch(
        &x,
        &mut zero_out,
        0.0,
        gate_up.view(),
        down.view(),
        &mut zero_scratch,
    )
    .expect("zero prob");
    assert_eq!(zero_out, initial);
    assert_eq!(zero_scratch, vec![3.5f32; intermediate]);

    let mut wrong_out = vec![0.0f32; hidden - 1];
    assert_eq!(
        expert_forward_native(&x, &mut wrong_out, 1.0, gate_up.view(), down.view()),
        Err(NativeQuantError::Dimension {
            what: "out",
            actual: hidden - 1,
            expected: hidden,
        })
    );
    let short_x = sample_x(hidden - 1, 3);
    let mut short_out = vec![0.0f32; hidden - 1];
    assert_eq!(
        expert_forward_native(&short_x, &mut short_out, 1.0, gate_up.view(), down.view()),
        Err(NativeQuantError::Dimension {
            what: "x",
            actual: hidden - 1,
            expected: hidden,
        })
    );

    let bad_down_rows = MxFixture::new(
        kestrel_weights::MxFormat::MxFp4E2M1,
        hidden - 1,
        intermediate,
        9,
    );
    assert_eq!(
        expert_forward_native(&x, &mut actual, 1.0, gate_up.view(), bad_down_rows.view()),
        Err(NativeQuantError::Dimension {
            what: "down.rows",
            actual: hidden - 1,
            expected: hidden,
        })
    );
    let bad_gate_rows = MxFixture::new(
        kestrel_weights::MxFormat::MxFp4E2M1,
        2 * intermediate - 2,
        hidden,
        5,
    );
    assert_eq!(
        expert_forward_native(&x, &mut actual, 1.0, bad_gate_rows.view(), down.view()),
        Err(NativeQuantError::Dimension {
            what: "gate_up.rows",
            actual: 2 * intermediate - 2,
            expected: 2 * intermediate,
        })
    );
    let bad_gate_cols = MxFixture::new(
        kestrel_weights::MxFormat::MxFp4E2M1,
        2 * intermediate,
        hidden + 32,
        5,
    );
    assert_eq!(
        expert_forward_native(&x, &mut actual, 1.0, bad_gate_cols.view(), down.view()),
        Err(NativeQuantError::Dimension {
            what: "x",
            actual: hidden,
            expected: hidden + 32,
        })
    );

    let truncated_gate = NativeQuantMatrixRef {
        data: &gate_up.data[..gate_up.data.len() - 1],
        ..gate_up.view()
    };
    assert!(matches!(
        expert_forward_native(&x, &mut actual, 0.0, truncated_gate, down.view()),
        Err(NativeQuantError::Format { .. })
    ));
    let invalid_shape = NativeQuantMatrixRef {
        format: NativeQuantFormat::Mx(kestrel_weights::MxFormat::MxFp4E2M1),
        rows: 1,
        cols: 31,
        data: &[0u8; 8],
    };
    assert!(matches!(
        expert_forward_native(&x, &mut actual, 1.0, invalid_shape, down.view()),
        Err(NativeQuantError::Shape { .. })
    ));

    let mut unchanged = initial.clone();
    let mut zero_parallel_scratch = vec![0.0f32; intermediate];
    expert_forward_native_parallel(
        &x,
        &mut unchanged,
        0.0,
        gate_up.view(),
        down.view(),
        &mut zero_parallel_scratch,
    )
    .expect("zero prob parallel");
    assert_eq!(unchanged, initial);
    let mut parallel_short_scratch = vec![0.0f32; intermediate - 1];
    assert!(matches!(
        expert_forward_native_parallel(
            &x,
            &mut actual,
            1.0,
            gate_up.view(),
            down.view(),
            &mut parallel_short_scratch,
        ),
        Err(NativeQuantError::Dimension {
            what: "scratch",
            ..
        })
    ));
}
