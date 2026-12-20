// SPDX-License-Identifier: Apache-2.0

mod golden;
mod support;

use std::path::Path;

use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32,
};
use kestrel_engine::{
    Engine, EngineConfig, EngineError, FinishReason, GenerateOutput, GenerateRequest,
    SamplingParams, ThinkingBudget,
};

use golden::GoldenShape;
use support::{
    TempModelDir, assert_greedy_length_outputs, generate_request, requests_for_prompts,
    require_plugin_path, write_dense_fixture,
};

const MAX_CONTEXT: usize = 32;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 8;
const KV_BLOCKS: usize = 32;
const MAX_NEW_TOKENS: usize = 4;

fn engine_config(compute_dtype: Option<u32>) -> EngineConfig {
    EngineConfig {
        post_load_vram_reserve_bytes: 0,
        model_options: Default::default(),
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype,
        kv_blocks_override: Some(KV_BLOCKS),
    }
}

fn run_dtype_generation(
    plugin_path: &Path,
    model_dir: &Path,
    dtype: u32,
    prompts: &[Vec<u32>],
) -> Vec<GenerateOutput> {
    let config = engine_config(Some(dtype));
    let mut engine = Engine::load(plugin_path, model_dir, config.clone())
        .unwrap_or_else(|error| panic!("load dtype {dtype} engine: {error}"));
    assert_eq!(engine.plan().stages.len(), 1);
    assert_eq!(engine.plan().stages[0].compute_dtype, dtype);
    assert_eq!(engine.plan().stages[0].kv_dtype, dtype);
    let requests = requests_for_prompts(prompts, MAX_NEW_TOKENS);
    let first = engine
        .generate_batch(&requests)
        .unwrap_or_else(|error| panic!("generate dtype {dtype}: {error}"));
    assert_greedy_length_outputs(&first, prompts.len(), MAX_NEW_TOKENS, golden::VOCAB_SIZE);
    let second = engine
        .generate_batch(&requests)
        .unwrap_or_else(|error| panic!("repeat generate dtype {dtype}: {error}"));
    assert_eq!(second, first, "dtype {dtype} repeated generation changed");
    let mut fresh = Engine::load(plugin_path, model_dir, config)
        .unwrap_or_else(|error| panic!("reload dtype {dtype} engine: {error}"));
    let fresh_outputs = fresh
        .generate_batch(&requests)
        .unwrap_or_else(|error| panic!("fresh-load generate dtype {dtype}: {error}"));
    assert_eq!(
        fresh_outputs, first,
        "dtype {dtype} fresh-load generation changed"
    );
    first
}

fn tokens_by_prompt(outputs: &[GenerateOutput]) -> Vec<Vec<u32>> {
    outputs.iter().map(|output| output.tokens.clone()).collect()
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn compute_dtype_f32_f16_bf16_generation_is_stable() {
    let plugin_path = require_plugin_path();
    let shape = GoldenShape::TINY;
    let weights = golden::deterministic_weights();
    let temp_dir = TempModelDir::create();
    write_dense_fixture(
        temp_dir.path(),
        &shape,
        &weights,
        "qwen2",
        "Qwen2ForCausalLM",
    );
    let prompts = vec![vec![1u32, 2, 3], vec![4u32, 5]];
    let f32_outputs =
        run_dtype_generation(&plugin_path, temp_dir.path(), KESTREL_DTYPE_F32, &prompts);
    let f16_outputs =
        run_dtype_generation(&plugin_path, temp_dir.path(), KESTREL_DTYPE_F16, &prompts);
    let bf16_outputs =
        run_dtype_generation(&plugin_path, temp_dir.path(), KESTREL_DTYPE_BF16, &prompts);
    let f32_tokens = tokens_by_prompt(&f32_outputs);
    let f16_tokens = tokens_by_prompt(&f16_outputs);
    let bf16_tokens = tokens_by_prompt(&bf16_outputs);
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| golden::generate_greedy(&weights, prompt, MAX_NEW_TOKENS))
        .collect();
    assert_eq!(f32_tokens, expected, "F32 tokens differ from golden");
    assert_eq!(f16_tokens, f32_tokens, "F16 tokens differ from F32");
    assert_eq!(bf16_tokens, f32_tokens, "BF16 tokens differ from F32");
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn compute_dtype_none_selects_supported_and_invalid_dtype_fails() {
    let plugin_path = require_plugin_path();
    let shape = GoldenShape::TINY;
    let weights = golden::deterministic_weights();
    let temp_dir = TempModelDir::create();
    write_dense_fixture(
        temp_dir.path(),
        &shape,
        &weights,
        "qwen2",
        "Qwen2ForCausalLM",
    );
    let mut engine = Engine::load(&plugin_path, temp_dir.path(), engine_config(None))
        .unwrap_or_else(|error| panic!("load default compute dtype: {error}"));
    let selected = engine.plan().stages[0].compute_dtype;
    assert_eq!(selected, KESTREL_DTYPE_F16);
    let requests = requests_for_prompts(&[vec![1u32, 2, 3]], MAX_NEW_TOKENS);
    let outputs = engine
        .generate_batch(&requests)
        .unwrap_or_else(|error| panic!("generate with default compute dtype: {error}"));
    assert_greedy_length_outputs(&outputs, 1, MAX_NEW_TOKENS, shape.vocab_size);
    let error = Engine::load(
        &plugin_path,
        temp_dir.path(),
        engine_config(Some(KESTREL_DTYPE_INT32)),
    )
    .err()
    .expect("non-float compute dtype must fail");
    assert!(matches!(error, EngineError::Plan(_)));
}

#[test]
fn load_rejects_zero_engine_config_before_reading_plugin_or_model() {
    let model_dir = TempModelDir::create();
    let missing_plugin = Path::new("kestrel-missing-plugin-for-test");
    let mutations: [fn(&mut EngineConfig); 4] = [
        |config| config.max_context = 0,
        |config| config.max_sequences = 0,
        |config| config.block_size = 0,
        |config| config.kv_blocks_override = Some(0),
    ];
    for mutate in mutations {
        let mut config = engine_config(Some(KESTREL_DTYPE_F32));
        mutate(&mut config);
        let error = Engine::load(missing_plugin, model_dir.path(), config)
            .err()
            .expect("invalid engine config must fail");
        assert!(matches!(error, EngineError::InvalidArgument(_)));
    }
}

#[test]
fn load_stages_rejects_empty_backends_and_missing_model_config() {
    let model_dir = TempModelDir::create();
    let error = Engine::load_stages(
        &[],
        model_dir.path(),
        engine_config(Some(KESTREL_DTYPE_F32)),
    )
    .err()
    .expect("empty backends must fail");
    assert!(matches!(error, EngineError::InvalidArgument(_)));

    let missing = Engine::load(
        Path::new("kestrel-missing-plugin-for-test"),
        model_dir.path(),
        engine_config(Some(KESTREL_DTYPE_F32)),
    )
    .err()
    .expect("missing model config.json must fail");
    assert!(matches!(missing, EngineError::Model(_)));
}

fn load_edge_engine(plugin_path: &Path, model_dir: &Path) -> Engine {
    let config = EngineConfig {
        post_load_vram_reserve_bytes: 0,
        model_options: Default::default(),
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(8),
    };
    Engine::load(plugin_path, model_dir, config)
        .unwrap_or_else(|error| panic!("load edge-case engine: {error}"))
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn generate_batch_edge_cases_release_state_and_hit_stop_on_first_token() {
    let plugin_path = require_plugin_path();
    let shape = GoldenShape::TINY;
    let weights = golden::deterministic_weights();
    let temp_dir = TempModelDir::create();
    write_dense_fixture(
        temp_dir.path(),
        &shape,
        &weights,
        "qwen2",
        "Qwen2ForCausalLM",
    );
    let mut engine = load_edge_engine(&plugin_path, temp_dir.path());

    let empty = engine.generate_batch(&[]).expect("empty batch");
    assert!(empty.is_empty());
    let mut empty_callback_called = false;
    let empty_streamed = engine
        .generate_batch_streaming(&[], |_, _| empty_callback_called = true)
        .expect("empty streaming batch");
    assert!(empty_streamed.is_empty());
    assert!(!empty_callback_called);

    let zero_request = generate_request(vec![1, 2, 3], 0, vec![1]);
    let zero = engine
        .generate_batch(std::slice::from_ref(&zero_request))
        .expect("zero-token request");
    assert_eq!(zero.len(), 1);
    assert!(zero[0].tokens.is_empty());
    assert_eq!(zero[0].finish_reason, FinishReason::Length);

    for iteration in 0..64usize {
        let prompt = vec![(iteration % shape.vocab_size) as u32];
        let requests = [generate_request(prompt, 0, vec![2])];
        let outputs = engine
            .generate_batch(&requests)
            .unwrap_or_else(|error| panic!("zero-token iteration {iteration}: {error}"));
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].tokens.is_empty());
        assert_eq!(outputs[0].finish_reason, FinishReason::Length);
    }

    let normal_prompt = vec![1u32, 2, 3];
    let expected_normal = golden::generate_greedy(&weights, &normal_prompt, MAX_NEW_TOKENS);
    let normal = engine
        .generate_batch(&requests_for_prompts(
            std::slice::from_ref(&normal_prompt),
            MAX_NEW_TOKENS,
        ))
        .expect("generate after zero-token batches");
    assert_eq!(normal.len(), 1);
    assert_eq!(normal[0].tokens, expected_normal);
    assert_eq!(normal[0].finish_reason, FinishReason::Length);

    let mixed_prompt = vec![4u32, 5];
    let expected_mixed = golden::generate_greedy(&weights, &mixed_prompt, MAX_NEW_TOKENS);
    let mixed_requests = vec![
        generate_request(vec![2, 3], 0, vec![2]),
        generate_request(mixed_prompt, MAX_NEW_TOKENS, Vec::new()),
    ];
    let mixed = engine
        .generate_batch(&mixed_requests)
        .expect("mixed zero-token and normal batch");
    assert_eq!(mixed.len(), 2);
    assert!(mixed[0].tokens.is_empty());
    assert_eq!(mixed[0].finish_reason, FinishReason::Length);
    assert_eq!(mixed[1].tokens, expected_mixed);
    assert_eq!(mixed[1].finish_reason, FinishReason::Length);

    let reversed_requests = vec![
        generate_request(normal_prompt.clone(), MAX_NEW_TOKENS, Vec::new()),
        generate_request(vec![6, 7], 0, Vec::new()),
    ];
    let reversed = engine
        .generate_batch(&reversed_requests)
        .expect("mixed normal and zero-token batch");
    assert_eq!(reversed.len(), 2);
    assert_eq!(reversed[0].tokens, expected_normal);
    assert_eq!(reversed[0].finish_reason, FinishReason::Length);
    assert!(reversed[1].tokens.is_empty());
    assert_eq!(reversed[1].finish_reason, FinishReason::Length);

    let first_token = expected_normal[0];
    let stop_requests = [generate_request(
        normal_prompt.clone(),
        MAX_NEW_TOKENS,
        vec![first_token],
    )];
    let stopped = engine
        .generate_batch(&stop_requests)
        .expect("stop token on first generated token");
    assert_eq!(stopped.len(), 1);
    assert_eq!(stopped[0].tokens, vec![first_token]);
    assert_eq!(stopped[0].finish_reason, FinishReason::StopToken);

    let batch_prompt = vec![4u32, 5];
    let expected_batch = golden::generate_greedy(&weights, &batch_prompt, MAX_NEW_TOKENS);
    let stop_batch = vec![
        generate_request(
            normal_prompt.clone(),
            MAX_NEW_TOKENS,
            vec![expected_normal[0]],
        ),
        generate_request(batch_prompt, MAX_NEW_TOKENS, Vec::new()),
    ];
    let stop_batch_outputs = engine
        .generate_batch(&stop_batch)
        .expect("mixed stop-token batch");
    assert_eq!(stop_batch_outputs.len(), 2);
    assert_eq!(stop_batch_outputs[0].tokens, vec![expected_normal[0]]);
    assert_eq!(stop_batch_outputs[0].finish_reason, FinishReason::StopToken);
    assert_eq!(stop_batch_outputs[1].tokens, expected_batch);
    assert_eq!(stop_batch_outputs[1].finish_reason, FinishReason::Length);

    let after_stop = engine
        .generate_batch(&requests_for_prompts(
            std::slice::from_ref(&normal_prompt),
            MAX_NEW_TOKENS,
        ))
        .expect("generate after stop-token requests");
    assert_eq!(after_stop.len(), 1);
    assert_eq!(after_stop[0].tokens, expected_normal);
    assert_eq!(after_stop[0].finish_reason, FinishReason::Length);
}

fn dense_budget_request(
    prompt: &[u32],
    max_new_tokens: usize,
    max_tokens: usize,
    close_token: u32,
) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: Some(ThinkingBudget {
            max_tokens,
            close_token,
        }),
        prompt: prompt.to_vec(),
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn dense_thinking_budget_forces_close_and_honors_natural_close() {
    let plugin_path = require_plugin_path();
    let shape = GoldenShape::TINY;
    let weights = golden::deterministic_weights();
    let temp_dir = TempModelDir::create();
    write_dense_fixture(
        temp_dir.path(),
        &shape,
        &weights,
        "qwen2",
        "Qwen2ForCausalLM",
    );
    let mut engine = Engine::load(
        &plugin_path,
        temp_dir.path(),
        engine_config(Some(KESTREL_DTYPE_F32)),
    )
    .unwrap_or_else(|error| panic!("load dense engine: {error}"));
    let prompt = vec![1u32, 2, 3];
    let baseline = golden::generate_greedy(&weights, &prompt, MAX_NEW_TOKENS);
    assert_eq!(baseline.len(), MAX_NEW_TOKENS);
    let close = (0..shape.vocab_size as u32)
        .find(|token| !baseline.contains(token))
        .expect("vocab must contain an unused token");

    let budget_request = dense_budget_request(&prompt, MAX_NEW_TOKENS, 2, close);
    let mut trace = Vec::new();
    let mut outputs = engine
        .generate_batch_streaming(std::slice::from_ref(&budget_request), |index, token| {
            assert_eq!(index, 0);
            trace.push(token);
        })
        .expect("dense budget streaming");
    assert_eq!(outputs.len(), 1);
    let output = outputs.remove(0);
    assert_eq!(trace, output.tokens, "streamed callback tokens");
    assert_eq!(output.finish_reason, FinishReason::Length);
    assert_eq!(output.tokens.len(), MAX_NEW_TOKENS);
    assert_eq!(&output.tokens[..2], &baseline[..2]);
    assert_eq!(output.tokens[2], close, "forced close token");
    assert_ne!(baseline[2], close);
    assert!(
        output
            .tokens
            .iter()
            .all(|&token| (token as usize) < shape.vocab_size)
    );

    let natural = engine
        .generate_batch(std::slice::from_ref(&dense_budget_request(
            &prompt,
            MAX_NEW_TOKENS,
            2,
            baseline[0],
        )))
        .expect("dense natural close");
    assert_eq!(
        natural[0].tokens, baseline,
        "natural close must end thinking"
    );
    assert_eq!(natural[0].finish_reason, FinishReason::Length);

    let zero = engine
        .generate_batch(std::slice::from_ref(&dense_budget_request(
            &prompt,
            MAX_NEW_TOKENS,
            0,
            close,
        )))
        .expect("dense zero budget");
    assert_eq!(zero[0].tokens.len(), MAX_NEW_TOKENS);
    assert_eq!(zero[0].tokens[0], close, "zero budget forces first token");
    assert_eq!(zero[0].finish_reason, FinishReason::Length);

    let mixed = engine
        .generate_batch(&[
            dense_budget_request(&prompt, MAX_NEW_TOKENS, 2, close),
            generate_request(prompt.clone(), MAX_NEW_TOKENS, Vec::new()),
        ])
        .expect("dense mixed budget batch");
    assert_eq!(mixed.len(), 2);
    assert_eq!(
        mixed[0].tokens, output.tokens,
        "batched budget sequence matches single request"
    );
    assert_eq!(
        mixed[1].tokens, baseline,
        "unbudgeted batched sequence stays free"
    );
}
