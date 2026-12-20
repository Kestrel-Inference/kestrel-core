// SPDX-License-Identifier: Apache-2.0

mod native_support;

use kestrel_quant::{
    NativeQuantMatrixRef, expert_forward_native, expert_forward_native_parallel,
    expert_forward_native_with_scratch,
};
use kestrel_weights::{GgufQuantType, MxFormat};
use native_support::{
    ALL_GGUF, ALL_MX, GgufFixture, MxFixture, assert_bits_equal, assert_close, initial_out,
    naive_expert_forward, sample_x,
};

const HIDDEN: usize = 256;
const PARALLEL_INTERMEDIATE: usize = 128;
const PROB: f32 = 0.75;

fn run_expert_case(
    label: &str,
    gate_up: NativeQuantMatrixRef<'_>,
    down: NativeQuantMatrixRef<'_>,
    gate_up_values: &[f32],
    down_values: &[f32],
    hidden: usize,
    intermediate: usize,
) {
    let x = sample_x(hidden, 7);
    let initial = initial_out(hidden);
    let mut expected = initial.clone();
    naive_expert_forward(
        &x,
        &mut expected,
        PROB,
        gate_up_values,
        down_values,
        intermediate,
    );

    let mut actual = initial.clone();
    expert_forward_native(&x, &mut actual, PROB, gate_up, down)
        .unwrap_or_else(|error| panic!("{label}: native expert forward failed: {error}"));
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert_close(actual, expected, &format!("{label} h={index}"));
    }

    let mut with_scratch = initial.clone();
    let mut scratch = vec![0.0f32; intermediate];
    expert_forward_native_with_scratch(&x, &mut with_scratch, PROB, gate_up, down, &mut scratch)
        .unwrap_or_else(|error| panic!("{label}: scratch expert forward failed: {error}"));
    assert_bits_equal(&with_scratch, &actual, &format!("{label} scratch parity"));

    let mut parallel = initial.clone();
    let mut parallel_scratch = vec![0.0f32; intermediate];
    expert_forward_native_parallel(
        &x,
        &mut parallel,
        PROB,
        gate_up,
        down,
        &mut parallel_scratch,
    )
    .unwrap_or_else(|error| panic!("{label}: parallel expert forward failed: {error}"));
    assert_bits_equal(&parallel, &actual, &format!("{label} parallel parity"));
}

#[test]
fn native_expert_forward_matches_dequantized_reference_for_all_formats() {
    for quant in ALL_GGUF {
        let intermediate = if quant.block_elements() == 256 {
            HIDDEN
        } else {
            PARALLEL_INTERMEDIATE
        };
        let gate_up = GgufFixture::new(quant, 2 * intermediate, HIDDEN, 3);
        let down = GgufFixture::new(quant, HIDDEN, intermediate, 97);
        run_expert_case(
            &format!("{quant:?}"),
            gate_up.view(),
            down.view(),
            &gate_up.values,
            &down.values,
            HIDDEN,
            intermediate,
        );
    }
    for format in ALL_MX {
        let gate_up = MxFixture::new(format, 2 * PARALLEL_INTERMEDIATE, HIDDEN, 3);
        let down = MxFixture::new(format, HIDDEN, PARALLEL_INTERMEDIATE, 97);
        run_expert_case(
            &format!("{format:?}"),
            gate_up.view(),
            down.view(),
            &gate_up.values,
            &down.values,
            HIDDEN,
            PARALLEL_INTERMEDIATE,
        );
    }
}

#[test]
fn native_expert_forward_supports_mixed_gguf_and_mx_formats() {
    let mixed_pairs = [
        (GgufQuantType::Q4_K, MxFormat::MxFp8E4M3),
        (GgufQuantType::Q6_K, MxFormat::MxFp4E2M1),
        (GgufQuantType::IQ4_XS, MxFormat::MxFp8E5M2),
    ];
    for (gguf, mx) in mixed_pairs {
        let gate_up = GgufFixture::new(gguf, 2 * PARALLEL_INTERMEDIATE, HIDDEN, 13);
        let down = MxFixture::new(mx, HIDDEN, PARALLEL_INTERMEDIATE, 29);
        run_expert_case(
            &format!("{gguf:?}+{mx:?}"),
            gate_up.view(),
            down.view(),
            &gate_up.values,
            &down.values,
            HIDDEN,
            PARALLEL_INTERMEDIATE,
        );
    }

    let mx_gate_up = MxFixture::new(MxFormat::MxFp8E4M3, 2 * HIDDEN, HIDDEN, 31);
    let gguf_down = GgufFixture::new(GgufQuantType::Q4_K, HIDDEN, HIDDEN, 43);
    run_expert_case(
        "MxFp8E4M3+Q4_K",
        mx_gate_up.view(),
        gguf_down.view(),
        &mx_gate_up.values,
        &gguf_down.values,
        HIDDEN,
        HIDDEN,
    );

    let gguf_gate_up = GgufFixture::new(GgufQuantType::Q2_K, 2 * HIDDEN, HIDDEN, 47);
    let mx_down = MxFixture::new(MxFormat::MxFp4E2M1, HIDDEN, HIDDEN, 53);
    run_expert_case(
        "Q2_K+MxFp4E2M1",
        gguf_gate_up.view(),
        mx_down.view(),
        &gguf_gate_up.values,
        &mx_down.values,
        HIDDEN,
        HIDDEN,
    );
}
