// SPDX-License-Identifier: Apache-2.0

use kestrel_dflash2::{
    AttentionWeights, ConvWeights, DraftBlockInput, DraftConfig, DraftContextInput, DraftError,
    DraftModel, DraftWeights, LayerWeights, MlpWeights, SamplingParams, SelectorInput, TopKResult,
};

fn tiny_config() -> DraftConfig {
    DraftConfig {
        is_causal: true,
        nvfp4: false,
        hidden_size: 16,
        vocab_size: 8,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 8,
        intermediate_size: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        sliding_window: 4,
        block_size: 2,
        target_layer_ids: vec![19],
        mask_token_id: 7,
        conv_kernel_size: 2,
        conv_group_size: 16,
        selector_rank: 4,
        selector_top_k: 3,
        output_multiplier: 1.0,
    }
}

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let raw = ((index * 13 + seed * 7) % 17) as f32 / 17.0;
            (raw - 0.4) * 0.1
        })
        .collect()
}

fn tiny_weights(config: &DraftConfig) -> DraftWeights {
    let hidden = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let intermediate = config.intermediate_size;
    let rank = config.selector_rank;
    let vocab = config.vocab_size;
    let conv_width = 2 * config.conv_kernel_size * config.num_conv_groups();
    let conv_kernel_len = 2 * config.conv_kernel_size * hidden;
    let conv = |seed: usize| ConvWeights {
        kernel_projection: values(conv_width * hidden, seed),
        base_kernel: values(conv_kernel_len, seed + 1),
    };
    let layer = LayerWeights {
        input_layernorm: vec![1.0; hidden],
        post_attention_layernorm: vec![1.0; hidden],
        attention: AttentionWeights {
            q_proj: values(q_dim * hidden, 2),
            k_proj: values(kv_dim * hidden, 3),
            v_proj: values(kv_dim * hidden, 4),
            o_proj: values(hidden * q_dim, 5),
            q_norm: vec![1.0; config.head_dim],
            k_norm: vec![1.0; config.head_dim],
        },
        attention_conv: conv(6),
        mlp: MlpWeights {
            gate_proj: values(intermediate * hidden, 7),
            up_proj: values(intermediate * hidden, 8),
            down_proj: values(hidden * intermediate, 9),
        },
        mlp_conv: conv(10),
    };
    DraftWeights {
        fc: values(hidden * config.num_taps() * hidden, 11),
        hidden_norm: vec![1.0; hidden],
        norm: vec![1.0; hidden],
        selector_hidden_projection: values(rank * hidden, 12),
        predecessor_codebook: values(vocab * rank, 13),
        successor_codebook: values(vocab * rank, 14),
        layers: vec![layer],
    }
}

fn tiny_model() -> DraftModel {
    let config = tiny_config();
    let weights = tiny_weights(&config);
    DraftModel::new(config, weights).expect("tiny model")
}

fn assert_finite(name: &str, values: &[f32]) {
    assert!(
        values.iter().all(|value| value.is_finite()),
        "{name} contains non-finite values"
    );
}

#[test]
fn tiny_forward_matches_context_projection_and_precomputed_context() {
    let model = tiny_model();
    let hidden = model.config().hidden_size;
    let context_positions = [0i64, 1];
    let block_positions = [2i64, 3];
    let mut taps = vec![0.0f32; 2 * hidden];
    for (index, value) in taps[..hidden].iter_mut().enumerate() {
        *value = (index as f32 - 7.0) * 0.02;
    }
    let embeddings = values(2 * hidden, 21);
    let input = DraftBlockInput {
        context: DraftContextInput::Taps(&taps),
        context_positions: &context_positions,
        block_embeddings: &embeddings,
        block_positions: &block_positions,
    };

    let projected = model.context_projected(&taps, 2).expect("project context");
    assert_eq!(projected.len(), 2 * hidden);
    assert_finite("projected", &projected);
    assert!(
        projected[..hidden].iter().any(|&value| value != 0.0),
        "active context row must be projected"
    );
    assert!(
        projected[hidden..].iter().all(|&value| value == 0.0),
        "zero context row must stay exactly zero"
    );

    let output = model.forward(&input).expect("forward");
    assert_eq!(output.context_projected, projected);
    assert_eq!(output.hidden_prenorm.len(), 2 * hidden);
    assert_eq!(output.hidden.len(), 2 * hidden);
    assert_finite("hidden_prenorm", &output.hidden_prenorm);
    assert_finite("hidden", &output.hidden);

    let (traced_output, trace) = model.forward_traced(&input).expect("traced forward");
    assert_eq!(traced_output.hidden, output.hidden);
    assert_eq!(trace.layers.len(), 1);
    assert_eq!(trace.layers[0].attention_conv_output.len(), 2 * hidden);
    assert_eq!(trace.layers[0].mlp_conv_output.len(), 2 * hidden);
    let attention = trace.layer0_attention.expect("layer0 attention");
    let num_heads = model.config().num_attention_heads;
    let total_keys = 2 + 2;
    assert_eq!(attention.weights.len(), 2 * num_heads * total_keys);
    for head in 0..num_heads {
        let row0 = head * total_keys;
        let row0_sum: f32 = attention.weights[row0..row0 + 3].iter().sum();
        assert!((row0_sum - 1.0).abs() < 1e-4);
        assert_eq!(attention.weights[row0 + 3], 0.0);
        let row1 = (num_heads + head) * total_keys;
        let row1_sum: f32 = attention.weights[row1..row1 + total_keys].iter().sum();
        assert!((row1_sum - 1.0).abs() < 1e-4);
    }

    let projected_input = DraftBlockInput {
        context: DraftContextInput::Projected(&output.context_projected),
        context_positions: &context_positions,
        block_embeddings: &embeddings,
        block_positions: &block_positions,
    };
    let projected_output = model.forward(&projected_input).expect("forward projected");
    assert_eq!(projected_output.hidden, output.hidden);
}

#[test]
fn tiny_proposal_paths_agree() {
    let model = tiny_model();
    let hidden = model.config().hidden_size;
    let block_size = model.config().block_size;
    let context_positions = [0i64, 1];
    let block_positions = [2i64, 3];
    let taps = values(2 * hidden, 31);
    let embeddings = values(block_size * hidden, 32);
    let input = DraftBlockInput {
        context: DraftContextInput::Taps(&taps),
        context_positions: &context_positions,
        block_embeddings: &embeddings,
        block_positions: &block_positions,
    };
    let topk = TopKResult {
        ids: vec![0, 1, 2],
        logits: vec![0.5, -0.25, 0.75],
    };
    let sampling = SamplingParams {
        temperature: 1.0,
        uniforms: &[0.4],
    };
    let proposal = model
        .propose_with_topk(&input, 3, &topk, &sampling)
        .expect("propose with topk");
    assert_eq!(proposal.block.hidden.len(), block_size * hidden);
    assert_eq!(proposal.selector.proposals_greedy.len(), block_size - 1);
    assert_eq!(proposal.selector.proposals_sampled.len(), block_size - 1);
    assert!(proposal.selector.proposals_greedy[0] < model.config().vocab_size as i64);
    assert!(proposal.selector.proposals_sampled[0] < model.config().vocab_size as i64);

    let direct = model
        .select_candidates(
            &SelectorInput {
                hidden_rows: &proposal.block.hidden[hidden..],
                topk_ids: &topk.ids,
                topk_logits: &topk.logits,
                anchor_token_id: 3,
            },
            &sampling,
        )
        .expect("select directly");
    assert_eq!(direct, proposal.selector);

    let provider_proposal = model
        .propose(&input, 3, &sampling, |hidden_rows, rows| {
            assert_eq!(rows, 1);
            assert_eq!(hidden_rows.len(), hidden);
            Ok(topk.clone())
        })
        .expect("propose via provider");
    assert_eq!(provider_proposal, proposal);
}

#[test]
fn tiny_empty_context_and_validation_errors() {
    let model = tiny_model();
    let hidden = model.config().hidden_size;
    let context_positions: [i64; 0] = [];
    let block_positions = [0i64];
    let embeddings = values(hidden, 41);
    let block_positions_valid = [0i64, 1];
    let embeddings_valid = values(2 * hidden, 41);

    let empty_input = DraftBlockInput {
        context: DraftContextInput::Projected(&[]),
        context_positions: &context_positions,
        block_embeddings: &embeddings_valid,
        block_positions: &block_positions_valid,
    };
    let output = model.forward(&empty_input).expect("empty context forward");
    assert_eq!(output.context_projected.len(), 0);
    assert_eq!(output.hidden.len(), 2 * hidden);
    assert_finite("empty context hidden", &output.hidden);

    let bad_positions = DraftBlockInput {
        context: DraftContextInput::Projected(&[]),
        context_positions: &context_positions,
        block_embeddings: &embeddings_valid,
        block_positions: &block_positions,
    };
    assert!(matches!(
        model.forward(&bad_positions),
        Err(DraftError::Shape(_))
    ));

    let bad_embeddings = DraftBlockInput {
        context: DraftContextInput::Projected(&[]),
        context_positions: &context_positions,
        block_embeddings: &embeddings,
        block_positions: &block_positions_valid,
    };
    assert!(matches!(
        model.forward(&bad_embeddings),
        Err(DraftError::Shape(_))
    ));

    let bad_context = DraftBlockInput {
        context: DraftContextInput::Taps(&values(hidden + 1, 42)),
        context_positions: &[0],
        block_embeddings: &embeddings_valid,
        block_positions: &block_positions_valid,
    };
    assert!(matches!(
        model.forward(&bad_context),
        Err(DraftError::Shape(_))
    ));

    assert!(matches!(
        model.context_projected(&values(hidden * 2 + 1, 43), 2),
        Err(DraftError::Shape(_))
    ));

    let mut config = tiny_config();
    config.block_size = 1;
    let weights = tiny_weights(&config);
    assert!(matches!(
        DraftModel::new(config, weights),
        Err(DraftError::Config(_))
    ));

    let config = tiny_config();
    let mut weights = tiny_weights(&config);
    weights.norm.pop();
    assert!(matches!(
        DraftModel::new(config, weights),
        Err(DraftError::Shape(_))
    ));
}

#[test]
fn block_attention_sees_later_mask_rows_but_keeps_the_left_window() {
    let mut config = tiny_config();
    config.is_causal = false;
    config.sliding_window = 2;
    let h = config.hidden_size;
    let model = DraftModel::new(config.clone(), tiny_weights(&config)).unwrap();
    let (_, trace) = model
        .forward_traced(&DraftBlockInput {
            context: DraftContextInput::Projected(&values(2 * h, 1)),
            context_positions: &[0, 1],
            block_embeddings: &values(2 * h, 2),
            block_positions: &[2, 3],
        })
        .unwrap();
    let p = trace.layer0_attention.unwrap().weights;
    assert_eq!(p[0], 0.0);
    assert!(p[1] > 0.0 && p[3] > 0.0);
    assert_eq!(p[config.num_attention_heads * 4 + 1], 0.0);
}
