// SPDX-License-Identifier: Apache-2.0

use crate::harness::fixture_dim;
use kestrel_backend::{Buffer, Context, MoeForwardArgs, PreparedWeight, Stream, WeightView};
use kestrel_backend_abi::KESTREL_DTYPE_UINT32;
use kestrel_model_qwen4_ext::{HyperConnectionPreArgs, PleEmbeddedArgs, Qwen4Ops};

use crate::dtype::encode_u32;
use crate::golden_quant;
use crate::golden_qwen4::{self, HyperPreGolden, MoeGolden, PleGolden};
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32, representable_values,
    sync, upload_bytes, upload_f32,
};

const PLE_HC: usize = 1;
const PLE_HIDDEN: usize = 2;
const PLE_CHANNEL: usize = PLE_HC * PLE_HIDDEN;
const PLE_EMBED_DIM: usize = 1;
const PLE_KERNEL: usize = 2;
const PLE_DILATION: usize = 1;
const PLE_HISTORY: usize = (PLE_KERNEL - 1) * PLE_DILATION;

pub(crate) fn verify_quantized_qwen4_ops(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    ops: &Qwen4Ops,
) -> Result<(), String> {
    verify_hyper_connection_pre(ops, ctx, stream, dtype)?;
    verify_moe_forward(ctx, stream, dtype)?;
    verify_ple_embedded(ops, ctx, stream, dtype)
}

fn prepare_quantized_per_channel(
    ctx: &Context,
    shape: [u64; 2],
    values: &[f32],
) -> Result<(PreparedWeight, Vec<f32>), String> {
    let rows = usize::try_from(shape[0])
        .map_err(|_| format!("quantized shape rows {} exceed usize", shape[0]))?;
    let cols = usize::try_from(shape[1])
        .map_err(|_| format!("quantized shape cols {} exceed usize", shape[1]))?;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| String::from("quantized shape size overflows usize"))?;
    if values.len() != expected {
        return Err(format!(
            "quantized source has {} values, expected {expected} for {shape:?}",
            values.len()
        ));
    }
    let scale = 0.25f32;
    let mut data = Vec::with_capacity(expected);
    for &value in values {
        let scaled = value / scale;
        if !scaled.is_finite() || scaled.fract() != 0.0 || !(-128.0..=127.0).contains(&scaled) {
            return Err(format!(
                "quantized source value {value} is not an exact INT8 multiple of {scale}"
            ));
        }
        data.push((scaled as i32) as i8 as u8);
    }
    let scales = vec![scale; rows];
    let scale_bytes = golden_quant::f16_scale_bytes(&scales)?;
    let view = WeightView::host_per_channel_int8(&shape, &data, &scale_bytes)
        .map_err(|error| format!("WeightView::host_per_channel_int8({shape:?}) failed: {error}"))?;
    let dequantized = golden_quant::decode_per_channel_int8(&shape, &data, &scale_bytes)?;
    let prepared = ctx
        .prepare_weight(&view)
        .map_err(|error| format!("prepare_weight(quantized {shape:?}) failed: {error}"))?;
    Ok((prepared, dequantized))
}

fn verify_hyper_connection_pre(
    ops: &Qwen4Ops,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let tokens = 2usize;
    let hc = 2usize;
    let hidden = 2usize;
    let lowrank = 1usize;
    let channel = hc * hidden;
    let input_values = representable_values(2, tokens * channel);
    let norm_values = representable_values(3, channel);
    let down_source = representable_values(4, lowrank * channel);
    let up_source = representable_values(5, channel * lowrank);
    let inject_source = representable_values(6, hc * channel);
    let (down, down_values) =
        prepare_quantized_per_channel(ctx, [lowrank as u64, channel as u64], &down_source)?;
    let (up, up_values) =
        prepare_quantized_per_channel(ctx, [channel as u64, lowrank as u64], &up_source)?;
    let (inject, inject_values) =
        prepare_quantized_per_channel(ctx, [hc as u64, channel as u64], &inject_source)?;
    let (expected_mixed, expected_inject) = golden_qwen4::hyper_pre(&HyperPreGolden {
        input: &input_values,
        norm_weight: &norm_values,
        down: &down_values,
        up: &up_values,
        inject: Some(&inject_values),
        tokens,
        hc,
        hidden,
        lowrank,
        eps: 1e-5,
    })?;
    let expected_inject = expected_inject
        .ok_or_else(|| String::from("quantized hyper_pre golden missing inject_out"))?;
    let input_buffer = upload_f32(ctx, stream, &input_values, dtype)?;
    let norm_buffer = upload_f32(ctx, stream, &norm_values, dtype)?;
    let mixed_buffer = allocate(
        ctx,
        allocation_bytes(&[tokens as u64, hidden as u64], dtype)?,
    )?;
    let inject_out_buffer = allocate(ctx, allocation_bytes(&[tokens as u64, hc as u64], dtype)?)?;
    {
        let input_view = dense_view(&input_buffer, dtype, &[tokens as u64, channel as u64])?;
        let norm_view = dense_view(&norm_buffer, dtype, &[channel as u64])?;
        let mixed_view = dense_view(&mixed_buffer, dtype, &[tokens as u64, hidden as u64])?;
        let inject_out_view = dense_view(&inject_out_buffer, dtype, &[tokens as u64, hc as u64])?;
        ops.hyper_connection_pre(
            ctx,
            stream,
            &HyperConnectionPreArgs {
                input: input_view,
                norm_weight: norm_view,
                down_weight: &down,
                up_weight: &up,
                inject_weight: Some(&inject),
                mixed_out: mixed_view,
                inject_out: Some(inject_out_view),
                eps: 1e-5,
                hc_count: fixture_dim(hc),
                hidden_size: fixture_dim(hidden),
                lowrank: fixture_dim(lowrank),
            },
        )
        .map_err(|error| format!("quantized hyper_connection_pre failed: {error}"))?;
    }
    sync(stream)?;
    let actual_mixed = download_f32(ctx, stream, &mixed_buffer, dtype)?;
    compare_close(
        &actual_mixed,
        &expected_mixed,
        dtype,
        "quantized hyper_connection_pre mixed_out",
    )?;
    let actual_inject = download_f32(ctx, stream, &inject_out_buffer, dtype)?;
    compare_close(
        &actual_inject,
        &expected_inject,
        dtype,
        "quantized hyper_connection_pre inject_out",
    )
}

fn verify_moe_forward(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let tokens = 2usize;
    let num_experts = 2usize;
    let top_k = 2usize;
    let intermediate = 1usize;
    let shared_intermediate = 1usize;
    let hidden = 2usize;
    let hidden_values = representable_values(10, tokens * hidden);
    let router_source = representable_values(11, num_experts * hidden);
    let gate_up_sources = [
        representable_values(12, 2 * intermediate * hidden),
        representable_values(13, 2 * intermediate * hidden),
    ];
    let down_sources = [
        representable_values(14, hidden * intermediate),
        representable_values(15, hidden * intermediate),
    ];
    let shared_gate_up_source = representable_values(16, 2 * shared_intermediate * hidden);
    let shared_down_source = representable_values(17, hidden * shared_intermediate);
    let shared_gate_weight_source = representable_values(18, hidden);

    let (router, router_values) =
        prepare_quantized_per_channel(ctx, [num_experts as u64, hidden as u64], &router_source)?;
    let gate_up_shape = [(2 * intermediate) as u64, hidden as u64];
    let (gate_up_0, gate_up_0_values) =
        prepare_quantized_per_channel(ctx, gate_up_shape, &gate_up_sources[0])?;
    let (gate_up_1, gate_up_1_values) =
        prepare_quantized_per_channel(ctx, gate_up_shape, &gate_up_sources[1])?;
    let down_shape = [hidden as u64, intermediate as u64];
    let (down_0, down_0_values) = prepare_quantized_per_channel(ctx, down_shape, &down_sources[0])?;
    let (down_1, down_1_values) = prepare_quantized_per_channel(ctx, down_shape, &down_sources[1])?;
    let (shared_gate_up, shared_gate_up_values) = prepare_quantized_per_channel(
        ctx,
        [(2 * shared_intermediate) as u64, hidden as u64],
        &shared_gate_up_source,
    )?;
    let (shared_down, shared_down_values) = prepare_quantized_per_channel(
        ctx,
        [hidden as u64, shared_intermediate as u64],
        &shared_down_source,
    )?;
    let (shared_gate_weight, shared_gate_weight_values) =
        prepare_quantized_per_channel(ctx, [1, hidden as u64], &shared_gate_weight_source)?;
    let expected = golden_qwen4::moe_forward(&MoeGolden {
        hidden: &hidden_values,
        router: &router_values,
        expert_gate_up: &[gate_up_0_values.as_slice(), gate_up_1_values.as_slice()],
        expert_down: &[down_0_values.as_slice(), down_1_values.as_slice()],
        shared_gate_up: Some(&shared_gate_up_values),
        shared_down: Some(&shared_down_values),
        shared_gate_weight: Some(&shared_gate_weight_values),
        tokens,
        num_experts,
        top_k,
        intermediate,
        shared_intermediate,
        hidden_size: hidden,
        norm_topk: true,
    })?;
    let hidden_buffer = upload_f32(ctx, stream, &hidden_values, dtype)?;
    let out_buffer = allocate(
        ctx,
        allocation_bytes(&[tokens as u64, hidden as u64], dtype)?,
    )?;
    {
        let hidden_view = dense_view(&hidden_buffer, dtype, &[tokens as u64, hidden as u64])?;
        let out_view = dense_view(&out_buffer, dtype, &[tokens as u64, hidden as u64])?;
        let expert_gate_up = [&gate_up_0, &gate_up_1];
        let expert_down = [&down_0, &down_1];
        ctx.moe_forward(
            stream,
            &MoeForwardArgs {
                hidden: hidden_view,
                out: out_view,
                router_weight: &router,
                expert_gate_up: &expert_gate_up,
                expert_down: &expert_down,
                shared_gate_up: Some(&shared_gate_up),
                shared_down: Some(&shared_down),
                shared_gate_weight: Some(&shared_gate_weight),
                num_experts: fixture_dim(num_experts),
                top_k: fixture_dim(top_k),
                moe_intermediate_size: fixture_dim(intermediate),
                shared_intermediate_size: fixture_dim(shared_intermediate),
                hidden_size: fixture_dim(hidden),
                norm_topk_prob: true,
            },
        )
        .map_err(|error| format!("quantized moe_forward failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, "quantized moe_forward out")
}

struct PleEmbeddedCall<'a> {
    ops: &'a Qwen4Ops,
    ctx: &'a Context,
    stream: &'a Stream,
    dtype: u32,
    key_weight: &'a PreparedWeight,
    value_weight: &'a PreparedWeight,
    norm_key: &'a Buffer,
    norm_query: &'a Buffer,
    norm_conv: &'a Buffer,
    conv_weight: &'a Buffer,
    conv_state: &'a Buffer,
    tokens: usize,
    hyper: &'a [f32],
    embeddings: &'a [f32],
    seq_slots: &'a [u32],
    query_lens: &'a [u32],
    in_place: bool,
    label: &'a str,
}

fn run_ple_embedded(call: &PleEmbeddedCall<'_>) -> Result<Vec<f32>, String> {
    let tokens = call.tokens as u64;
    let hyper_buffer = upload_f32(call.ctx, call.stream, call.hyper, call.dtype)?;
    let out_buffer = if call.in_place {
        None
    } else {
        Some(allocate(
            call.ctx,
            allocation_bytes(&[tokens, PLE_CHANNEL as u64], call.dtype)?,
        )?)
    };
    let embeddings_buffer = upload_f32(call.ctx, call.stream, call.embeddings, call.dtype)?;
    let seq_slots_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.seq_slots))?;
    let query_lens_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.query_lens))?;
    {
        let hyper_view = dense_view(&hyper_buffer, call.dtype, &[tokens, PLE_CHANNEL as u64])?;
        let target = out_buffer.as_ref().unwrap_or(&hyper_buffer);
        let out_view = dense_view(target, call.dtype, &[tokens, PLE_CHANNEL as u64])?;
        let embeddings_view = dense_view(
            &embeddings_buffer,
            call.dtype,
            &[tokens, PLE_EMBED_DIM as u64],
        )?;
        let norm_key_view = dense_view(call.norm_key, call.dtype, &[PLE_CHANNEL as u64])?;
        let norm_query_view = dense_view(call.norm_query, call.dtype, &[PLE_CHANNEL as u64])?;
        let norm_conv_view = dense_view(call.norm_conv, call.dtype, &[PLE_CHANNEL as u64])?;
        let conv_weight_view = dense_view(
            call.conv_weight,
            call.dtype,
            &[PLE_CHANNEL as u64, PLE_KERNEL as u64],
        )?;
        let conv_state_view = dense_view(
            call.conv_state,
            call.dtype,
            &[1, PLE_CHANNEL as u64, PLE_HISTORY as u64],
        )?;
        let seq_slots_view = dense_view(
            &seq_slots_buffer,
            KESTREL_DTYPE_UINT32,
            &[call.seq_slots.len() as u64],
        )?;
        let query_lens_view = dense_view(
            &query_lens_buffer,
            KESTREL_DTYPE_UINT32,
            &[call.query_lens.len() as u64],
        )?;
        call.ops
            .ple_forward_embedded(
                call.ctx,
                call.stream,
                &PleEmbeddedArgs {
                    hyper: hyper_view,
                    embeddings: embeddings_view,
                    key_weight: call.key_weight,
                    value_weight: call.value_weight,
                    norm_key: norm_key_view,
                    norm_query: norm_query_view,
                    norm_conv: norm_conv_view,
                    conv_weight: conv_weight_view,
                    out: out_view,
                    conv_state: conv_state_view,
                    seq_slots: seq_slots_view,
                    query_lens: query_lens_view,
                    eps: 1e-5,
                    hc_count: fixture_dim(PLE_HC),
                    hidden_size: fixture_dim(PLE_HIDDEN),
                    ple_embed_dim: fixture_dim(PLE_EMBED_DIM),
                    ple_conv_kernel: fixture_dim(PLE_KERNEL),
                    conv_dilation: fixture_dim(PLE_DILATION),
                },
            )
            .map_err(|error| format!("{} ple_forward_embedded failed: {error}", call.label))?;
    }
    sync(call.stream)?;
    let target = out_buffer.as_ref().unwrap_or(&hyper_buffer);
    download_f32(call.ctx, call.stream, target, call.dtype)
}

fn verify_ple_embedded(
    ops: &Qwen4Ops,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let tokens = 2usize;
    let table_values = [0.5f32, -1.0, 1.5, -0.25];
    let key_source = representable_values(30, PLE_CHANNEL * PLE_EMBED_DIM);
    let value_source = representable_values(31, PLE_HIDDEN * PLE_EMBED_DIM);
    let (key_weight, key_values) = prepare_quantized_per_channel(
        ctx,
        [PLE_CHANNEL as u64, PLE_EMBED_DIM as u64],
        &key_source,
    )?;
    let (value_weight, value_values) = prepare_quantized_per_channel(
        ctx,
        [PLE_HIDDEN as u64, PLE_EMBED_DIM as u64],
        &value_source,
    )?;
    let norm_key_values = representable_values(32, PLE_CHANNEL);
    let norm_query_values = representable_values(33, PLE_CHANNEL);
    let norm_conv_values = representable_values(34, PLE_CHANNEL);
    let conv_weight_values = representable_values(35, PLE_CHANNEL * PLE_KERNEL);
    let norm_key = upload_f32(ctx, stream, &norm_key_values, dtype)?;
    let norm_query = upload_f32(ctx, stream, &norm_query_values, dtype)?;
    let norm_conv = upload_f32(ctx, stream, &norm_conv_values, dtype)?;
    let conv_weight = upload_f32(ctx, stream, &conv_weight_values, dtype)?;
    let conv_state = upload_f32(ctx, stream, &[0.0f32; PLE_CHANNEL * PLE_HISTORY], dtype)?;
    let mut golden_conv: Vec<f64> = vec![0.0; PLE_CHANNEL * PLE_HISTORY];

    let prefill_hyper = representable_values(36, tokens * PLE_CHANNEL);
    let prefill_ngrams = [1u32, 3u32];
    let prefill_embeddings = [table_values[1], table_values[3]];
    let prefill_slots = [0u32];
    let prefill_lens = [2u32];
    let expected_prefill = golden_qwen4::ple_forward(
        &PleGolden {
            hyper: &prefill_hyper,
            ngram_rows: &prefill_ngrams,
            key_weight: &key_values,
            value_weight: &value_values,
            table_weight: &table_values,
            norm_key: &norm_key_values,
            norm_query: &norm_query_values,
            norm_conv: &norm_conv_values,
            conv_weight: &conv_weight_values,
            seq_slots: &prefill_slots,
            query_lens: &prefill_lens,
            num_slots: 1,
            hc: PLE_HC,
            hidden: PLE_HIDDEN,
            ngram_heads: 1,
            head_dim: PLE_EMBED_DIM,
            kernel: PLE_KERNEL,
            dilation: PLE_DILATION,
            eps: 1e-5,
        },
        &mut golden_conv,
    )?;
    let actual_prefill = run_ple_embedded(&PleEmbeddedCall {
        ops,
        ctx,
        stream,
        dtype,
        key_weight: &key_weight,
        value_weight: &value_weight,
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv_weight: &conv_weight,
        conv_state: &conv_state,
        tokens,
        hyper: &prefill_hyper,
        embeddings: &prefill_embeddings,
        seq_slots: &prefill_slots,
        query_lens: &prefill_lens,
        in_place: false,
        label: "quantized ple prefill",
    })?;
    compare_close(
        &actual_prefill,
        &expected_prefill,
        dtype,
        "quantized ple_forward_embedded prefill out",
    )?;
    let actual_conv = download_f32(ctx, stream, &conv_state, dtype)?;
    compare_close(
        &actual_conv,
        &golden_conv,
        dtype,
        "quantized ple_forward_embedded prefill conv_state",
    )?;

    let decode_hyper = representable_values(37, PLE_CHANNEL);
    let decode_ngrams = [0u32];
    let decode_embeddings = [table_values[0]];
    let decode_slots = [0u32];
    let decode_lens = [1u32];
    let expected_decode = golden_qwen4::ple_forward(
        &PleGolden {
            hyper: &decode_hyper,
            ngram_rows: &decode_ngrams,
            key_weight: &key_values,
            value_weight: &value_values,
            table_weight: &table_values,
            norm_key: &norm_key_values,
            norm_query: &norm_query_values,
            norm_conv: &norm_conv_values,
            conv_weight: &conv_weight_values,
            seq_slots: &decode_slots,
            query_lens: &decode_lens,
            num_slots: 1,
            hc: PLE_HC,
            hidden: PLE_HIDDEN,
            ngram_heads: 1,
            head_dim: PLE_EMBED_DIM,
            kernel: PLE_KERNEL,
            dilation: PLE_DILATION,
            eps: 1e-5,
        },
        &mut golden_conv,
    )?;
    let actual_decode = run_ple_embedded(&PleEmbeddedCall {
        ops,
        ctx,
        stream,
        dtype,
        key_weight: &key_weight,
        value_weight: &value_weight,
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv_weight: &conv_weight,
        conv_state: &conv_state,
        tokens: 1,
        hyper: &decode_hyper,
        embeddings: &decode_embeddings,
        seq_slots: &decode_slots,
        query_lens: &decode_lens,
        in_place: true,
        label: "quantized ple decode",
    })?;
    compare_close(
        &actual_decode,
        &expected_decode,
        dtype,
        "quantized ple_forward_embedded decode out",
    )?;
    let actual_conv = download_f32(ctx, stream, &conv_state, dtype)?;
    compare_close(
        &actual_conv,
        &golden_conv,
        dtype,
        "quantized ple_forward_embedded decode conv_state",
    )
}
