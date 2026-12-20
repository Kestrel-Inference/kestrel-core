// SPDX-License-Identifier: Apache-2.0

mod golden;
mod support;

use std::fs;
use std::path::Path;

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{Engine, EngineConfig};
use kestrel_weights::{WeightReader, decode_to_f32, encode_f32_values};

use golden::{GoldenShape, GoldenWeights, LayerWeights};
use support::{
    TempModelDir, assert_greedy_length_outputs, requests_for_prompts, require_plugin_path,
    write_config,
};

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q6_K: u32 = 14;
const ALIGNMENT: u64 = 32;

const QUANT_SHAPE: GoldenShape = GoldenShape {
    vocab_size: 32,
    hidden_size: 32,
    intermediate_size: 32,
    num_layers: 2,
    num_q_heads: 4,
    num_kv_heads: 2,
    head_dim: 8,
    max_position_embeddings: 64,
};

const KQUANT_SHAPE: GoldenShape = GoldenShape {
    vocab_size: 32,
    hidden_size: 256,
    intermediate_size: 256,
    num_layers: 1,
    num_q_heads: 8,
    num_kv_heads: 2,
    head_dim: 32,
    max_position_embeddings: 64,
};

const MAX_CONTEXT: usize = 32;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 8;
const KV_BLOCKS: usize = 32;
const MAX_NEW_TOKENS: usize = 4;

const Q4_0_BLOCK_VALUES: usize = 32;
const Q4_0_BLOCK_BYTES: usize = 18;
const Q8_0_BLOCK_VALUES: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;
const Q6_K_BLOCK_VALUES: usize = 256;
const Q6_K_BLOCK_BYTES: usize = 210;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantKind {
    Q4_0,
    Q8_0,
    Q6K,
}

impl QuantKind {
    const fn ggml_type(self) -> u32 {
        match self {
            Self::Q4_0 => GGML_TYPE_Q4_0,
            Self::Q8_0 => GGML_TYPE_Q8_0,
            Self::Q6K => GGML_TYPE_Q6_K,
        }
    }
}

fn f16_scale_bytes(value: f32) -> [u8; 2] {
    let bytes = encode_f32_values(&[value], kestrel_backend_abi::KESTREL_DTYPE_F16)
        .expect("encode f16 scale");
    [bytes[0], bytes[1]]
}

fn f16_scale_value(bytes: [u8; 2]) -> f32 {
    decode_to_f32(&bytes, kestrel_backend_abi::KESTREL_DTYPE_F16).expect("decode f16 scale")[0]
}

fn block_max_abs(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0f32, |max, value| max.max(value.abs()))
}

fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
    let (blocks, remainder) = values.as_chunks::<Q8_0_BLOCK_VALUES>();
    assert!(
        remainder.is_empty(),
        "Q8_0 requires multiples of {Q8_0_BLOCK_VALUES} values"
    );
    let mut out = Vec::with_capacity(blocks.len() * Q8_0_BLOCK_BYTES);
    for block in blocks {
        let scale = block_max_abs(block) / 127.0;
        let scale_bytes = f16_scale_bytes(scale);
        let d = f16_scale_value(scale_bytes);
        let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&scale_bytes);
        for &value in block {
            let quantized = (value * inverse).round().clamp(-127.0, 127.0) as i8;
            out.push(quantized as u8);
        }
    }
    out
}

// llama.cpp Q4_0 layout: f16 d then 16 bytes, low nibbles are elements 0..15
// (offset by 8) and high nibbles are elements 16..31.
fn quantize_q4_0(values: &[f32]) -> Vec<u8> {
    let (blocks, remainder) = values.as_chunks::<Q4_0_BLOCK_VALUES>();
    assert!(
        remainder.is_empty(),
        "Q4_0 requires multiples of {Q4_0_BLOCK_VALUES} values"
    );
    let mut out = Vec::with_capacity(blocks.len() * Q4_0_BLOCK_BYTES);
    for block in blocks {
        let scale = block_max_abs(block) / 7.0;
        let scale_bytes = f16_scale_bytes(scale);
        let d = f16_scale_value(scale_bytes);
        let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&scale_bytes);
        let mut nibbles = [0u8; 16];
        for (index, slot) in nibbles.iter_mut().enumerate() {
            let low = (block[index] * inverse).round().clamp(-8.0, 7.0) as i32 + 8;
            let high = (block[index + 16] * inverse).round().clamp(-8.0, 7.0) as i32 + 8;
            *slot = ((low as u8) & 0x0F) | (((high as u8) & 0x0F) << 4);
        }
        out.extend_from_slice(&nibbles);
    }
    out
}

fn dequantize_q8_0(raw: &[u8]) -> Vec<f32> {
    let (blocks, remainder) = raw.as_chunks::<Q8_0_BLOCK_BYTES>();
    assert!(remainder.is_empty(), "Q8_0 block alignment mismatch");
    let mut out = Vec::with_capacity(blocks.len() * Q8_0_BLOCK_VALUES);
    for block in blocks {
        let d = f16_scale_value([block[0], block[1]]);
        for &byte in &block[2..] {
            out.push(d * f32::from(byte as i8));
        }
    }
    out
}

fn dequantize_q4_0(raw: &[u8]) -> Vec<f32> {
    let (blocks, remainder) = raw.as_chunks::<Q4_0_BLOCK_BYTES>();
    assert!(remainder.is_empty(), "Q4_0 block alignment mismatch");
    let mut out = Vec::with_capacity(blocks.len() * Q4_0_BLOCK_VALUES);
    for block in blocks {
        let d = f16_scale_value([block[0], block[1]]);
        for &byte in &block[2..] {
            out.push(d * (f32::from(byte & 0x0F) - 8.0));
        }
        for &byte in &block[2..] {
            out.push(d * (f32::from(byte >> 4) - 8.0));
        }
    }
    out
}

fn quantize_q6_k(values: &[f32]) -> Vec<u8> {
    let (blocks, remainder) = values.as_chunks::<Q6_K_BLOCK_VALUES>();
    assert!(
        remainder.is_empty(),
        "Q6_K requires multiples of {Q6_K_BLOCK_VALUES} values"
    );
    let mut out = Vec::with_capacity(blocks.len() * Q6_K_BLOCK_BYTES);
    for block in blocks {
        let global_amax = block_max_abs(block);
        let scale_bytes = f16_scale_bytes(global_amax / (31.0 * 64.0));
        let d = f16_scale_value(scale_bytes);
        let mut scales = [0u8; 16];
        for (group, scale) in scales.iter_mut().enumerate() {
            let group_amax = block_max_abs(&block[group * 16..(group + 1) * 16]);
            *scale = if d > 0.0 {
                (group_amax / (d * 31.0)).ceil().clamp(1.0, 127.0) as u8
            } else {
                1
            };
        }
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for (index, &value) in block.iter().enumerate() {
            let group = index / 16;
            let denominator = d * f32::from(scales[group]);
            let quantized = if denominator > 0.0 {
                (value / denominator).round().clamp(-32.0, 31.0) as i32
            } else {
                0
            };
            let encoded = (quantized + 32) as u8;
            let half = index / 128;
            let within_half = index % 128;
            let quarter = within_half / 32;
            let l = within_half % 32;
            let ql_base = 64 * half;
            let ql_index = ql_base + l + (quarter & 1) * 32;
            if quarter < 2 {
                ql[ql_index] |= encoded & 0x0F;
            } else {
                ql[ql_index] |= (encoded & 0x0F) << 4;
            }
            let qh_index = 32 * half + l;
            qh[qh_index] |= ((encoded >> 4) & 0x03) << (2 * quarter);
        }
        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        out.extend_from_slice(&scales);
        out.extend_from_slice(&scale_bytes);
    }
    out
}

fn dequantize_q6_k(raw: &[u8]) -> Vec<f32> {
    let (blocks, remainder) = raw.as_chunks::<Q6_K_BLOCK_BYTES>();
    assert!(remainder.is_empty(), "Q6_K block alignment mismatch");
    let mut out = Vec::with_capacity(blocks.len() * Q6_K_BLOCK_VALUES);
    for block in blocks {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let d = f16_scale_value([block[208], block[209]]);
        for half in 0..2 {
            let ql_base = 64 * half;
            let qh_base = 32 * half;
            let scale_base = 8 * half;
            for quarter in 0..4 {
                for l in 0..32 {
                    let qh_byte = qh[qh_base + l];
                    let low_bits = ql[ql_base + l + (quarter & 1) * 32];
                    let nibble = if quarter < 2 {
                        low_bits & 0x0F
                    } else {
                        low_bits >> 4
                    };
                    let high_bits = (qh_byte >> (2 * quarter)) & 0x03;
                    let quant = (nibble | (high_bits << 4)) as i32 - 32;
                    let scale_index = scale_base + l / 16 + 2 * quarter;
                    let scale = scales[scale_index] as i8;
                    out.push(d * f32::from(scale) * quant as f32);
                }
            }
        }
    }
    out
}

fn quantize_values(values: &[f32], kind: QuantKind) -> Vec<u8> {
    match kind {
        QuantKind::Q4_0 => quantize_q4_0(values),
        QuantKind::Q8_0 => quantize_q8_0(values),
        QuantKind::Q6K => quantize_q6_k(values),
    }
}

fn dequantize_values(raw: &[u8], kind: QuantKind) -> Vec<f32> {
    match kind {
        QuantKind::Q4_0 => dequantize_q4_0(raw),
        QuantKind::Q8_0 => dequantize_q8_0(raw),
        QuantKind::Q6K => dequantize_q6_k(raw),
    }
}

fn round_trip(values: &[f32], kind: QuantKind) -> Vec<f32> {
    dequantize_values(&quantize_values(values, kind), kind)
}

fn dequantized_weights(weights: &GoldenWeights, kind: QuantKind) -> GoldenWeights {
    let layers = weights
        .layers
        .iter()
        .map(|layer| LayerWeights {
            input_norm: layer.input_norm.clone(),
            post_attn_norm: layer.post_attn_norm.clone(),
            q_proj: round_trip(&layer.q_proj, kind),
            k_proj: round_trip(&layer.k_proj, kind),
            v_proj: round_trip(&layer.v_proj, kind),
            o_proj: round_trip(&layer.o_proj, kind),
            q_bias: layer.q_bias.clone(),
            k_bias: layer.k_bias.clone(),
            v_bias: layer.v_bias.clone(),
            q_norm: layer.q_norm.clone(),
            k_norm: layer.k_norm.clone(),
            gate_proj: round_trip(&layer.gate_proj, kind),
            up_proj: round_trip(&layer.up_proj, kind),
            down_proj: round_trip(&layer.down_proj, kind),
        })
        .collect();
    GoldenWeights {
        embed: round_trip(&weights.embed, kind),
        final_norm: weights.final_norm.clone(),
        layers,
    }
}

struct RawTensor {
    name: String,
    hf_shape: Vec<u64>,
    values: Vec<f32>,
    is_matrix: bool,
}

fn tensor(name: &str, hf_shape: &[u64], values: &[f32], is_matrix: bool) -> RawTensor {
    let elements: u64 = hf_shape.iter().product();
    assert_eq!(
        elements as usize,
        values.len(),
        "tensor {name} shape mismatch"
    );
    RawTensor {
        name: name.to_string(),
        hf_shape: hf_shape.to_vec(),
        values: values.to_vec(),
        is_matrix,
    }
}

fn golden_tensors(shape: &GoldenShape, weights: &GoldenWeights) -> Vec<RawTensor> {
    let hidden = shape.hidden_size as u64;
    let intermediate = shape.intermediate_size as u64;
    let q_dim = shape.q_dim() as u64;
    let kv_dim = shape.kv_dim() as u64;
    let head_dim = shape.head_dim as u64;
    let vocab = shape.vocab_size as u64;
    let mut tensors = Vec::new();
    tensors.push(tensor(
        "token_embd.weight",
        &[vocab, hidden],
        &weights.embed,
        true,
    ));
    tensors.push(tensor(
        "output_norm.weight",
        &[hidden],
        &weights.final_norm,
        false,
    ));
    for (index, layer) in weights.layers.iter().enumerate() {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        tensors.push(tensor(
            &name("attn_norm.weight"),
            &[hidden],
            &layer.input_norm,
            false,
        ));
        tensors.push(tensor(
            &name("ffn_norm.weight"),
            &[hidden],
            &layer.post_attn_norm,
            false,
        ));
        tensors.push(tensor(
            &name("attn_q.weight"),
            &[q_dim, hidden],
            &layer.q_proj,
            true,
        ));
        tensors.push(tensor(
            &name("attn_k.weight"),
            &[kv_dim, hidden],
            &layer.k_proj,
            true,
        ));
        tensors.push(tensor(
            &name("attn_v.weight"),
            &[kv_dim, hidden],
            &layer.v_proj,
            true,
        ));
        tensors.push(tensor(
            &name("attn_output.weight"),
            &[hidden, q_dim],
            &layer.o_proj,
            true,
        ));
        tensors.push(tensor(&name("attn_q.bias"), &[q_dim], &layer.q_bias, false));
        tensors.push(tensor(
            &name("attn_k.bias"),
            &[kv_dim],
            &layer.k_bias,
            false,
        ));
        tensors.push(tensor(
            &name("attn_v.bias"),
            &[kv_dim],
            &layer.v_bias,
            false,
        ));
        if let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) {
            tensors.push(tensor(
                &name("attn_q_norm.weight"),
                &[head_dim],
                q_norm,
                false,
            ));
            tensors.push(tensor(
                &name("attn_k_norm.weight"),
                &[head_dim],
                k_norm,
                false,
            ));
        }
        tensors.push(tensor(
            &name("ffn_gate.weight"),
            &[intermediate, hidden],
            &layer.gate_proj,
            true,
        ));
        tensors.push(tensor(
            &name("ffn_up.weight"),
            &[intermediate, hidden],
            &layer.up_proj,
            true,
        ));
        tensors.push(tensor(
            &name("ffn_down.weight"),
            &[hidden, intermediate],
            &layer.down_proj,
            true,
        ));
    }
    tensors
}

struct EncodedGgufTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

fn encode_gguf_tensor(tensor: &RawTensor, quant: Option<QuantKind>) -> EncodedGgufTensor {
    let (ggml_type, data) = match quant {
        Some(kind) if tensor.is_matrix => (kind.ggml_type(), quantize_values(&tensor.values, kind)),
        _ => (
            GGML_TYPE_F32,
            encode_f32_values(&tensor.values, KESTREL_DTYPE_F32).expect("encode F32 tensor"),
        ),
    };
    EncodedGgufTensor {
        name: tensor.name.clone(),
        dims: tensor.hf_shape.iter().rev().copied().collect(),
        ggml_type,
        data,
    }
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn align_up(value: u64, alignment: u64) -> u64 {
    (value + alignment - 1) & !(alignment - 1)
}

fn build_gguf(shape: &GoldenShape, weights: &GoldenWeights, quant: Option<QuantKind>) -> Vec<u8> {
    let tensors: Vec<EncodedGgufTensor> = golden_tensors(shape, weights)
        .iter()
        .map(|tensor| encode_gguf_tensor(tensor, quant))
        .collect();
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    write_string(&mut out, "general.alignment");
    out.extend_from_slice(&10u32.to_le_bytes());
    out.extend_from_slice(&ALIGNMENT.to_le_bytes());

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut next_offset = 0u64;
    for tensor in &tensors {
        write_string(&mut out, &tensor.name);
        out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for &dim in &tensor.dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&tensor.ggml_type.to_le_bytes());
        let offset = align_up(next_offset, ALIGNMENT);
        out.extend_from_slice(&offset.to_le_bytes());
        next_offset = offset + tensor.data.len() as u64;
        offsets.push(offset);
    }

    let data_start = align_up(out.len() as u64, ALIGNMENT) as usize;
    out.resize(data_start, 0);
    for (tensor, offset) in tensors.iter().zip(offsets) {
        let start = data_start + offset as usize;
        if out.len() < start {
            out.resize(start, 0);
        }
        out.extend_from_slice(&tensor.data);
    }
    out
}

fn assert_reader_matches_dequantized(dir: &Path, shape: &GoldenShape, dequantized: &GoldenWeights) {
    let reader = WeightReader::open(dir).expect("open quantized GGUF");
    for tensor in golden_tensors(shape, dequantized) {
        let actual = reader
            .read_f32(&tensor.name)
            .unwrap_or_else(|error| panic!("read tensor {}: {error}", tensor.name));
        assert_eq!(
            actual, tensor.values,
            "weight dequantization mismatch for {}",
            tensor.name
        );
    }
}

fn assert_quantized_gguf_matches_f32_fixture(
    label: &str,
    kind: QuantKind,
    shape: GoldenShape,
    include_qk_norm: bool,
    model_type: &str,
    architecture: &str,
) {
    let plugin_path = require_plugin_path();
    let weights = golden::deterministic_weights_for(shape, include_qk_norm);
    let dequantized = dequantized_weights(&weights, kind);
    assert_ne!(
        dequantized.embed, weights.embed,
        "{label} quantization must change weight values"
    );

    let quant_dir = TempModelDir::create();
    write_config(quant_dir.path(), &shape, model_type, architecture);
    fs::write(
        quant_dir.path().join("model.gguf"),
        build_gguf(&shape, &weights, Some(kind)),
    )
    .expect("write quantized model.gguf");
    assert_reader_matches_dequantized(quant_dir.path(), &shape, &dequantized);

    let reference_dir = TempModelDir::create();
    write_config(reference_dir.path(), &shape, model_type, architecture);
    fs::write(
        reference_dir.path().join("model.gguf"),
        build_gguf(&shape, &dequantized, None),
    )
    .expect("write F32 reference model.gguf");

    let engine_config = EngineConfig {
        post_load_vram_reserve_bytes: 0,
        model_options: Default::default(),
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
    };
    let mut quant_engine = Engine::load(&plugin_path, quant_dir.path(), engine_config.clone())
        .unwrap_or_else(|error| panic!("load {label} quantized GGUF: {error}"));
    let mut reference_engine =
        Engine::load(&plugin_path, reference_dir.path(), engine_config.clone())
            .unwrap_or_else(|error| panic!("load {label} F32 reference GGUF: {error}"));
    assert_eq!(quant_engine.plan().stages.len(), 1);
    assert_eq!(
        quant_engine.plan().stages[0].compute_dtype,
        KESTREL_DTYPE_F32
    );

    let prompts = vec![vec![1u32, 2, 3], vec![4u32, 5, 6, 7]];
    let requests = requests_for_prompts(&prompts, MAX_NEW_TOKENS);
    let reference_outputs = reference_engine
        .generate_batch(&requests)
        .unwrap_or_else(|error| panic!("generate {label} F32 reference: {error}"));
    assert_greedy_length_outputs(
        &reference_outputs,
        prompts.len(),
        MAX_NEW_TOKENS,
        shape.vocab_size,
    );

    let quant_outputs = quant_engine
        .generate_batch(&requests)
        .unwrap_or_else(|error| panic!("generate {label} quantized GGUF: {error}"));
    assert_greedy_length_outputs(
        &quant_outputs,
        prompts.len(),
        MAX_NEW_TOKENS,
        shape.vocab_size,
    );
    for ((prompt, output), reference) in prompts.iter().zip(&quant_outputs).zip(&reference_outputs)
    {
        assert_eq!(
            output.tokens, reference.tokens,
            "{label} quantized tokens differ from matching F32 GGUF"
        );
        let golden_tokens =
            golden::generate_greedy_for(&dequantized, shape, prompt, MAX_NEW_TOKENS);
        assert_eq!(
            output.tokens, golden_tokens,
            "{label} quantized tokens differ from golden forward on dequantized weights"
        );
    }

    let repeated = quant_engine
        .generate_batch(&requests)
        .unwrap_or_else(|error| panic!("repeat {label} quantized generation: {error}"));
    assert_eq!(
        repeated, quant_outputs,
        "{label} repeated quantized generation changed"
    );
    let mut second_engine = Engine::load(&plugin_path, quant_dir.path(), engine_config)
        .unwrap_or_else(|error| panic!("reload {label} quantized GGUF: {error}"));
    let second_outputs = second_engine
        .generate_batch(&requests)
        .unwrap_or_else(|error| panic!("regenerate {label} quantized GGUF: {error}"));
    assert_eq!(
        second_outputs, quant_outputs,
        "{label} fresh-load quantized generation changed"
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn q8_0_quantized_gguf_matches_f32_fixture() {
    assert_quantized_gguf_matches_f32_fixture(
        "qwen2-q8_0",
        QuantKind::Q8_0,
        QUANT_SHAPE,
        false,
        "qwen2",
        "Qwen2ForCausalLM",
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn q4_0_quantized_gguf_matches_f32_fixture() {
    assert_quantized_gguf_matches_f32_fixture(
        "qwen2-q4_0",
        QuantKind::Q4_0,
        QUANT_SHAPE,
        false,
        "qwen2",
        "Qwen2ForCausalLM",
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn q8_0_quantized_qwen3_gguf_with_qk_norm_matches_f32_fixture() {
    assert_quantized_gguf_matches_f32_fixture(
        "qwen3-q8_0",
        QuantKind::Q8_0,
        QUANT_SHAPE,
        true,
        "qwen3",
        "Qwen3ForCausalLM",
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib; run with KESTREL_REF_PLUGIN_PATH"]
fn q6_k_quantized_gguf_matches_f32_fixture() {
    assert_quantized_gguf_matches_f32_fixture(
        "qwen2-q6_k",
        QuantKind::Q6K,
        KQUANT_SHAPE,
        false,
        "qwen2",
        "Qwen2ForCausalLM",
    );
}
