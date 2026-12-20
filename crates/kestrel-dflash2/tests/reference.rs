// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use kestrel_dflash2::{
    DraftBlockInput, DraftContextInput, DraftModel, SamplingParams, SelectorInput,
};
use kestrel_weights::WeightReader;

const ABS_TOL: f32 = 1.0e-2;
const REL_TOL: f32 = 1.0e-3;
const REFERENCE_UNIFORMS: [f32; 7] = [0.31, 0.72, 0.13, 0.58, 0.94, 0.27, 0.45];

struct ReferencePaths {
    model_dir: PathBuf,
    reference_dir: PathBuf,
}

fn reference_paths(test_name: &str) -> Option<ReferencePaths> {
    let model_dir = std::env::var_os("KESTREL_DFLASH2_MODEL_DIR");
    let reference_dir = std::env::var_os("KESTREL_DFLASH2_REFERENCE_DIR");
    match (model_dir, reference_dir) {
        (Some(model_dir), Some(reference_dir)) => Some(ReferencePaths {
            model_dir: PathBuf::from(model_dir),
            reference_dir: PathBuf::from(reference_dir),
        }),
        _ => {
            eprintln!(
                "skipping {test_name}: set KESTREL_DFLASH2_MODEL_DIR and KESTREL_DFLASH2_REFERENCE_DIR"
            );
            None
        }
    }
}

fn load_shared_model(model_dir: &Path) -> &'static DraftModel {
    static MODEL: OnceLock<DraftModel> = OnceLock::new();
    MODEL.get_or_init(|| {
        let started = std::time::Instant::now();
        let model = DraftModel::load(model_dir).expect("load dflash2 model");
        eprintln!(
            "loaded dflash2 draft checkpoint in {:.2}s",
            started.elapsed().as_secs_f64()
        );
        model
    })
}

fn assert_shape(reader: &WeightReader, name: &str, expected: &[usize]) {
    let actual = reader
        .shape(name)
        .unwrap_or_else(|error| panic!("missing tensor {name}: {error}"));
    let actual: Vec<usize> = actual.iter().map(|&dimension| dimension as usize).collect();
    assert_eq!(actual, expected, "tensor {name} shape");
}

fn read_f32(reader: &WeightReader, name: &str, shape: &[usize]) -> Vec<f32> {
    assert_shape(reader, name, shape);
    let values = reader
        .read_f32(name)
        .unwrap_or_else(|error| panic!("read tensor {name}: {error}"));
    let expected_len = shape.iter().product::<usize>();
    assert_eq!(values.len(), expected_len, "tensor {name} element count");
    values
}

fn read_i64(reader: &WeightReader, name: &str, shape: &[usize]) -> Vec<i64> {
    assert_shape(reader, name, shape);
    let raw = reader
        .read_raw(name)
        .unwrap_or_else(|error| panic!("read tensor {name}: {error}"));
    let expected_len = shape.iter().product::<usize>();
    assert_eq!(raw.len(), expected_len * 8, "tensor {name} byte length");
    raw.as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect()
}

struct MaxError {
    ratio: f32,
    ratio_name: String,
    scale_relative: f32,
    scale_relative_name: String,
    violation: Option<String>,
}

impl MaxError {
    fn new() -> Self {
        Self {
            ratio: 0.0,
            ratio_name: String::new(),
            scale_relative: 0.0,
            scale_relative_name: String::new(),
            violation: None,
        }
    }
}

fn assert_close(
    state: &mut MaxError,
    name: &str,
    actual: &[f32],
    expected: &[f32],
    abs_tol: f32,
    rel_tol: f32,
) {
    assert_eq!(actual.len(), expected.len(), "{name}: length mismatch");
    let scale = expected
        .iter()
        .fold(0.0f32, |maximum, &value| maximum.max(value.abs()));
    let allowed = abs_tol + rel_tol * scale;
    for (index, (&actual_value, &expected_value)) in actual.iter().zip(expected.iter()).enumerate()
    {
        if !actual_value.is_finite() {
            if state.violation.is_none() {
                state.violation = Some(format!(
                    "{name}[{index}] is not finite: {actual_value} (expected {expected_value})"
                ));
            }
            continue;
        }
        let difference = (actual_value - expected_value).abs();
        let ratio = if allowed > 0.0 {
            difference / allowed
        } else if difference == 0.0 {
            0.0
        } else {
            f32::INFINITY
        };
        if ratio > state.ratio {
            state.ratio = ratio;
            state.ratio_name = format!("{name}[{index}]");
        }
        let scale_relative = difference / scale.max(f32::MIN_POSITIVE);
        if scale_relative > state.scale_relative {
            state.scale_relative = scale_relative;
            state.scale_relative_name = format!("{name}[{index}]");
        }
        if difference > allowed && state.violation.is_none() {
            state.violation = Some(format!(
                "{name}[{index}] mismatch: actual {actual_value} expected {expected_value} \
                 abs_diff {difference} > allowed {allowed} (tensor scale {scale}, abs_tol {abs_tol}, rel_tol {rel_tol})"
            ));
        }
    }
}

fn assert_i64_equal(name: &str, actual: &[i64], expected: &[i64]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length mismatch");
    if actual != expected {
        panic!("{name}: actual {actual:?}, expected {expected:?}");
    }
}

fn build_embeddings(
    input_ids: &[i64],
    anchor_embedding: &[f32],
    mask_embedding: &[f32],
    mask_token_id: i64,
    hidden: usize,
) -> Vec<f32> {
    let mut embeddings = vec![0.0f32; input_ids.len() * hidden];
    for (row, &token_id) in input_ids.iter().enumerate() {
        let source = if token_id == mask_token_id {
            mask_embedding
        } else {
            anchor_embedding
        };
        embeddings[row * hidden..(row + 1) * hidden].copy_from_slice(source);
    }
    embeddings
}

struct SelectorCase<'a> {
    outputs: &'a WeightReader,
    hidden: &'a [f32],
    input_ids: &'a [i64],
    topk_ids: &'a [i64],
    topk_unary_logits: &'a [f32],
    uniforms: &'a [f32],
    prefix: &'a str,
}

fn compare_tensor(
    state: &mut MaxError,
    outputs: &WeightReader,
    tensor_name: &str,
    label: &str,
    actual: &[f32],
    shape: &[usize],
) {
    let expected = read_f32(outputs, tensor_name, shape);
    assert_close(state, label, actual, &expected, ABS_TOL, REL_TOL);
}

fn compare_selector(state: &mut MaxError, model: &DraftModel, case: &SelectorCase<'_>) {
    let config = model.config();
    let hidden_size = config.hidden_size;
    let rows = config.block_size - 1;
    let top_k = config.selector_top_k;
    assert_eq!(
        config.output_multiplier, 1.0,
        "selector test expects multiplier 1.0"
    );
    let selector = model
        .select_candidates(
            &SelectorInput {
                hidden_rows: &case.hidden[hidden_size..],
                topk_ids: case.topk_ids,
                topk_logits: case.topk_unary_logits,
                anchor_token_id: case.input_ids[0],
            },
            &SamplingParams {
                temperature: 1.0,
                uniforms: case.uniforms,
            },
        )
        .expect("select candidates");

    let expected_hidden = read_f32(
        case.outputs,
        "selector_hidden_proj",
        &[rows, config.selector_rank],
    );
    assert_close(
        state,
        &format!("{}selector_hidden_proj", case.prefix),
        &selector.hidden_projection,
        &expected_hidden,
        ABS_TOL,
        REL_TOL,
    );
    let expected_lattice = read_f32(case.outputs, "selector_lattice", &[rows, top_k, top_k]);
    assert_close(
        state,
        &format!("{}selector_lattice", case.prefix),
        &selector.lattice,
        &expected_lattice,
        ABS_TOL,
        REL_TOL,
    );
    let expected_greedy = read_i64(case.outputs, "proposals_greedy", &[rows]);
    assert_i64_equal(
        &format!("{}proposals_greedy", case.prefix),
        &selector.proposals_greedy,
        &expected_greedy,
    );
    let expected_sampled = read_i64(case.outputs, "proposals_sampled", &[rows]);
    assert_i64_equal(
        &format!("{}proposals_sampled", case.prefix),
        &selector.proposals_sampled,
        &expected_sampled,
    );
    let expected_q_rows = read_f32(case.outputs, "q_rows_sampled", &[rows, top_k]);
    assert_close(
        state,
        &format!("{}q_rows_sampled", case.prefix),
        &selector.q_rows_sampled,
        &expected_q_rows,
        ABS_TOL,
        REL_TOL,
    );
}

#[test]
#[ignore = "requires KESTREL_DFLASH2_MODEL_DIR and KESTREL_DFLASH2_REFERENCE_DIR"]
fn short_context_matches_reference() {
    let Some(paths) = reference_paths("short_context_matches_reference") else {
        return;
    };
    let model = load_shared_model(&paths.model_dir);
    let config = model.config();
    let hidden_size = config.hidden_size;
    let block_size = config.block_size;
    let num_taps = config.num_taps();

    let inputs = WeightReader::open(&paths.reference_dir.join("inputs_shortctx.safetensors"))
        .expect("open short inputs");
    let context_len = 24usize;
    let context_taps = read_f32(
        &inputs,
        "context_taps",
        &[context_len, num_taps, hidden_size],
    );
    let anchor_embedding = read_f32(&inputs, "anchor_embedding", &[hidden_size]);
    let mask_embedding = read_f32(&inputs, "mask_embedding", &[hidden_size]);
    let input_ids = read_i64(&inputs, "input_ids", &[block_size]);
    let context_positions = read_i64(&inputs, "context_positions", &[context_len]);
    let block_positions = read_i64(&inputs, "positions", &[block_size]);

    let embeddings = build_embeddings(
        &input_ids,
        &anchor_embedding,
        &mask_embedding,
        config.mask_token_id,
        hidden_size,
    );
    let input = DraftBlockInput {
        context: DraftContextInput::Taps(&context_taps),
        context_positions: &context_positions,
        block_embeddings: &embeddings,
        block_positions: &block_positions,
    };
    let started = std::time::Instant::now();
    let (output, trace) = model.forward_traced(&input).expect("forward short context");
    eprintln!(
        "short scenario forward in {:.2}s",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(trace.layers.len(), config.num_hidden_layers);

    let outputs = WeightReader::open(&paths.reference_dir.join("outputs_shortctx.safetensors"))
        .expect("open short outputs");
    let mut state = MaxError::new();

    let expected_context = read_f32(&outputs, "context_projected", &[context_len, hidden_size]);
    assert_close(
        &mut state,
        "context_projected",
        &output.context_projected,
        &expected_context,
        ABS_TOL,
        REL_TOL,
    );
    let expected_prenorm = read_f32(&outputs, "draft_hidden_prenorm", &[block_size, hidden_size]);
    assert_close(
        &mut state,
        "draft_hidden_prenorm",
        &output.hidden_prenorm,
        &expected_prenorm,
        ABS_TOL,
        REL_TOL,
    );
    let expected_hidden = read_f32(&outputs, "draft_hidden", &[block_size, hidden_size]);
    assert_close(
        &mut state,
        "draft_hidden",
        &output.hidden,
        &expected_hidden,
        ABS_TOL,
        REL_TOL,
    );

    for (layer_index, layer) in trace.layers.iter().enumerate() {
        let fields = [
            ("attn_conv_output", &layer.attention_conv_output),
            ("attn_out_before_finish", &layer.attention_before_finish),
            ("attn_out_after_finish", &layer.attention_after_finish),
            ("after_attn", &layer.after_attention),
            ("mlp_conv_output", &layer.mlp_conv_output),
            ("mlp_out_before_finish", &layer.mlp_before_finish),
            ("mlp_out_after_finish", &layer.mlp_after_finish),
            ("hidden", &layer.hidden),
        ];
        for (suffix, actual) in fields {
            let tensor_name = format!("layer{layer_index}_{suffix}");
            compare_tensor(
                &mut state,
                &outputs,
                &tensor_name,
                &tensor_name,
                actual,
                &[block_size, hidden_size],
            );
        }
        if layer_index == 0 {
            compare_tensor(
                &mut state,
                &outputs,
                "layer0_attn_out_o_proj",
                "layer0_attn_out_o_proj",
                &layer.attention_before_finish,
                &[block_size, hidden_size],
            );
        }
    }

    let attention = trace
        .layer0_attention
        .as_ref()
        .expect("layer0 attention trace");
    let num_heads = config.num_attention_heads;
    let kv_heads = config.num_key_value_heads;
    let head_dim = config.head_dim;
    let attention_cases: [(&str, &[f32], Vec<usize>); 6] = [
        (
            "layer0_q_after_rope",
            &attention.q_after_rope,
            vec![block_size, num_heads, head_dim],
        ),
        (
            "layer0_k_ctx_after_rope",
            &attention.k_context_after_rope,
            vec![context_len, kv_heads, head_dim],
        ),
        (
            "layer0_v_ctx",
            &attention.v_context,
            vec![context_len, kv_heads, head_dim],
        ),
        (
            "layer0_k_blk_after_rope",
            &attention.k_block_after_rope,
            vec![block_size, kv_heads, head_dim],
        ),
        (
            "layer0_v_blk",
            &attention.v_block,
            vec![block_size, kv_heads, head_dim],
        ),
        (
            "layer0_attn_weights",
            &attention.weights,
            vec![block_size, num_heads, context_len + block_size],
        ),
    ];
    for (tensor_name, actual, shape) in attention_cases {
        compare_tensor(
            &mut state,
            &outputs,
            tensor_name,
            tensor_name,
            actual,
            &shape,
        );
    }

    let selector_rows = block_size - 1;
    let topk_ids = read_i64(
        &outputs,
        "topk_ids",
        &[selector_rows, config.selector_top_k],
    );
    let topk_unary_logits = read_f32(
        &outputs,
        "topk_unary_logits",
        &[selector_rows, config.selector_top_k],
    );
    let uniforms = read_f32(&outputs, "uniforms", &[selector_rows]);
    assert_eq!(uniforms, REFERENCE_UNIFORMS);

    // draft_logits_rows1to7 uses the synthetic 248320-vocab lm_head and is not
    // recomputed here; selector validation consumes the saved top-16 table.
    compare_selector(
        &mut state,
        model,
        &SelectorCase {
            outputs: &outputs,
            hidden: &output.hidden,
            input_ids: &input_ids,
            topk_ids: &topk_ids,
            topk_unary_logits: &topk_unary_logits,
            uniforms: &uniforms,
            prefix: "short_",
        },
    );

    eprintln!(
        "short scenario worst error ratio vs allowed: {:.3e} ({}), max scale-relative error: {:.3e} ({})",
        state.ratio, state.ratio_name, state.scale_relative, state.scale_relative_name
    );
    assert!(
        state.violation.is_none(),
        "short scenario mismatch: {}",
        state.violation.unwrap_or_default()
    );
}

#[test]
#[ignore = "requires KESTREL_DFLASH2_MODEL_DIR and KESTREL_DFLASH2_REFERENCE_DIR"]
fn long_sparse_context_matches_reference_and_window_boundary() {
    let Some(paths) = reference_paths("long_sparse_context_matches_reference_and_window_boundary")
    else {
        return;
    };
    let model = load_shared_model(&paths.model_dir);
    let config = model.config();
    let hidden_size = config.hidden_size;
    let block_size = config.block_size;
    let num_taps = config.num_taps();

    let inputs = WeightReader::open(
        &paths
            .reference_dir
            .join("inputs_longctx_sparse.safetensors"),
    )
    .expect("open long sparse inputs");
    let sparse_positions = read_i64(&inputs, "sparse_positions", &[5]);
    let sparse_taps = read_f32(&inputs, "sparse_context_taps", &[5, num_taps, hidden_size]);
    let anchor_embedding = read_f32(&inputs, "anchor_embedding", &[hidden_size]);
    let mask_embedding = read_f32(&inputs, "mask_embedding", &[hidden_size]);
    let input_ids = read_i64(&inputs, "input_ids", &[block_size]);
    let context_length = read_i64(&inputs, "context_length", &[1]);
    let block_positions = read_i64(&inputs, "positions", &[block_size]);
    let context_len = usize::try_from(context_length[0]).expect("context length");
    assert_eq!(context_len, 2060);

    let mut context_taps = vec![0.0f32; context_len * num_taps * hidden_size];
    for (index, &position) in sparse_positions.iter().enumerate() {
        let row = position as usize;
        context_taps[row * num_taps * hidden_size..(row + 1) * num_taps * hidden_size]
            .copy_from_slice(
                &sparse_taps[index * num_taps * hidden_size..(index + 1) * num_taps * hidden_size],
            );
    }
    let context_positions: Vec<i64> = (0..context_len as i64).collect();
    let embeddings = build_embeddings(
        &input_ids,
        &anchor_embedding,
        &mask_embedding,
        config.mask_token_id,
        hidden_size,
    );
    let input = DraftBlockInput {
        context: DraftContextInput::Taps(&context_taps),
        context_positions: &context_positions,
        block_embeddings: &embeddings,
        block_positions: &block_positions,
    };
    let started = std::time::Instant::now();
    let (output, trace) = model
        .forward_traced(&input)
        .expect("forward long sparse context");
    eprintln!(
        "long sparse scenario forward in {:.2}s",
        started.elapsed().as_secs_f64()
    );

    let outputs = WeightReader::open(
        &paths
            .reference_dir
            .join("outputs_longctx_sparse.safetensors"),
    )
    .expect("open long sparse outputs");
    let mut state = MaxError::new();

    let expected_context = read_f32(&outputs, "context_projected", &[context_len, hidden_size]);
    for &position in &sparse_positions {
        let row = position as usize;
        assert!(
            expected_context[row * hidden_size..(row + 1) * hidden_size]
                .iter()
                .any(|&value| value != 0.0)
        );
    }
    assert_close(
        &mut state,
        "long_context_projected",
        &output.context_projected,
        &expected_context,
        ABS_TOL,
        REL_TOL,
    );
    let expected_prenorm = read_f32(&outputs, "draft_hidden_prenorm", &[block_size, hidden_size]);
    assert_close(
        &mut state,
        "long_draft_hidden_prenorm",
        &output.hidden_prenorm,
        &expected_prenorm,
        ABS_TOL,
        REL_TOL,
    );
    let expected_hidden = read_f32(&outputs, "draft_hidden", &[block_size, hidden_size]);
    assert_close(
        &mut state,
        "long_draft_hidden",
        &output.hidden,
        &expected_hidden,
        ABS_TOL,
        REL_TOL,
    );

    for (layer_index, layer) in trace.layers.iter().enumerate() {
        let fields = [
            ("attn_conv_output", &layer.attention_conv_output),
            ("mlp_conv_output", &layer.mlp_conv_output),
        ];
        for (suffix, actual) in fields {
            let tensor_name = format!("layer{layer_index}_{suffix}");
            if outputs.has_tensor(&tensor_name) {
                compare_tensor(
                    &mut state,
                    &outputs,
                    &tensor_name,
                    &format!("long_{tensor_name}"),
                    actual,
                    &[block_size, hidden_size],
                );
            }
        }
    }

    let attention = trace
        .layer0_attention
        .as_ref()
        .expect("layer0 attention trace");
    let num_heads = config.num_attention_heads;
    let total_keys = context_len + block_size;
    assert_eq!(attention.weights.len(), block_size * num_heads * total_keys);
    for head in 0..num_heads {
        let row0 = head * total_keys;
        assert_eq!(
            attention.weights[row0 + 12],
            0.0,
            "pos 12 must be excluded at query 2060"
        );
        assert!(
            attention.weights[row0 + 13] > 0.0,
            "pos 13 must be visible at query 2060"
        );
        let row1 = (num_heads + head) * total_keys;
        assert_eq!(
            attention.weights[row1 + 13],
            0.0,
            "pos 13 must be excluded at query 2061"
        );
        assert!(
            attention.weights[row1 + 14] > 0.0,
            "pos 14 must be visible at query 2061"
        );
    }

    let selector_rows = block_size - 1;
    let topk_ids = read_i64(
        &outputs,
        "topk_ids",
        &[selector_rows, config.selector_top_k],
    );
    let topk_unary_logits = read_f32(
        &outputs,
        "topk_unary_logits",
        &[selector_rows, config.selector_top_k],
    );
    compare_selector(
        &mut state,
        model,
        &SelectorCase {
            outputs: &outputs,
            hidden: &output.hidden,
            input_ids: &input_ids,
            topk_ids: &topk_ids,
            topk_unary_logits: &topk_unary_logits,
            uniforms: &REFERENCE_UNIFORMS,
            prefix: "long_",
        },
    );
    eprintln!(
        "long scenario worst error ratio vs allowed: {:.3e} ({}), max scale-relative error: {:.3e} ({})",
        state.ratio, state.ratio_name, state.scale_relative, state.scale_relative_name
    );
    assert!(
        state.violation.is_none(),
        "long scenario mismatch: {}",
        state.violation.unwrap_or_default()
    );

    let mut taps_without_pos12 = context_taps.clone();
    let pos12 = 12usize;
    taps_without_pos12[pos12 * num_taps * hidden_size..(pos12 + 1) * num_taps * hidden_size]
        .fill(0.0);
    let input_without_pos12 = DraftBlockInput {
        context: DraftContextInput::Taps(&taps_without_pos12),
        context_positions: &context_positions,
        block_embeddings: &embeddings,
        block_positions: &block_positions,
    };
    let output_without_pos12 = model
        .forward(&input_without_pos12)
        .expect("forward without pos12");
    let max_diff_pos12 = output_without_pos12
        .hidden
        .iter()
        .zip(&output.hidden)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_pos12 < 1e-6,
        "pos 12 is outside the sliding window and must not affect draft hidden, max diff {max_diff_pos12}"
    );

    let mut taps_perturbed_pos13 = context_taps.clone();
    let pos13 = 13usize;
    for value in &mut taps_perturbed_pos13
        [pos13 * num_taps * hidden_size..(pos13 + 1) * num_taps * hidden_size]
    {
        *value += 0.5;
    }
    let input_perturbed_pos13 = DraftBlockInput {
        context: DraftContextInput::Taps(&taps_perturbed_pos13),
        context_positions: &context_positions,
        block_embeddings: &embeddings,
        block_positions: &block_positions,
    };
    let output_perturbed_pos13 = model
        .forward(&input_perturbed_pos13)
        .expect("forward with perturbed pos13");
    let max_diff_pos13 = output_perturbed_pos13
        .hidden
        .iter()
        .zip(&output.hidden)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_pos13 > 1e-4,
        "pos 13 is inside the sliding window at query 2060 and must affect draft hidden, max diff {max_diff_pos13}"
    );
}
