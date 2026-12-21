// SPDX-License-Identifier: Apache-2.0

use crate::golden_qwen4;
use crate::harness::fixture_dim;
use crate::harness::{
    SKIP_PREFIX, allocate, allocation_bytes, compare_close, dense_view, download_f32,
    is_unsupported_error, open_session, prepare_host_weight, representable_values, run_for_dtypes,
    skipped_detail, sync, upload_f32,
};
use kestrel_backend::{Context, MoeForwardArgs, Plugin, SigmoidMulArgs, Stream};
use kestrel_model_qwen4_ext::{HyperConnectionPostArgs, HyperConnectionPreArgs, Qwen4Ops};

pub(crate) fn qwen4_ops(plugin: &Plugin, dtypes: &[u32]) -> Result<String, String> {
    let ops = match Qwen4Ops::query(plugin) {
        Ok(ops) => ops,
        Err(error) if is_unsupported_error(&error) => {
            return Ok(skipped_detail(format!(
                "qwen4.ops extension unavailable: {error}"
            )));
        }
        Err(error) => return Err(format!("query qwen4.ops failed: {error}")),
    };
    let (context, stream) = open_session(plugin)?;
    let detail = match run_for_dtypes(dtypes, |dtype| {
        run_qwen4_dtype(&ops, &context, &stream, dtype)
    }) {
        Ok(detail) => detail,
        Err(detail) if detail.contains(SKIP_PREFIX) => {
            let reason = detail
                .split_once(SKIP_PREFIX)
                .map_or(detail.as_str(), |(_, reason)| reason);
            return Ok(skipped_detail(reason));
        }
        Err(detail) => return Err(detail),
    };
    Ok(format!(
        "sigmoid_mul + hc pre/post + moe(shared) + gdn prefill/decode + ple prefill/decode + ple_embedded OK; {detail}"
    ))
}

fn run_qwen4_dtype(
    ops: &Qwen4Ops,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    verify_sigmoid_mul(ctx, stream, dtype)?;
    verify_hyper(ops, ctx, stream, dtype)?;
    verify_moe(ctx, stream, dtype)?;
    super::checks_qwen4_ops::verify_gdn(ops, ctx, stream, dtype)?;
    super::checks_qwen4_ops::verify_ple(ops, ctx, stream, dtype)?;
    Ok(())
}

fn verify_sigmoid_mul(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let shape = [2u64, 3];
    let value = representable_values(1, 6);
    let gate = representable_values(5, 6);
    let expected = golden_qwen4::sigmoid_mul(&value, &gate)?;
    let value_buffer = upload_f32(ctx, stream, &value, dtype)?;
    let gate_buffer = upload_f32(ctx, stream, &gate, dtype)?;
    let out_buffer = allocate(ctx, allocation_bytes(&shape, dtype)?)?;
    {
        let value_view = dense_view(&value_buffer, dtype, &shape)?;
        let gate_view = dense_view(&gate_buffer, dtype, &shape)?;
        let out_view = dense_view(&out_buffer, dtype, &shape)?;
        match ctx.sigmoid_mul(
            stream,
            &SigmoidMulArgs {
                value: value_view,
                gate: gate_view,
                out: out_view,
            },
        ) {
            Ok(()) => {}
            Err(error) if is_unsupported_error(&error) => {
                return Err(format!("{SKIP_PREFIX}sigmoid_mul unavailable: {error}"));
            }
            Err(error) => return Err(format!("sigmoid_mul failed: {error}")),
        }
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, "sigmoid_mul out")?;

    let alias_buffer = upload_f32(ctx, stream, &value, dtype)?;
    {
        let value_view = dense_view(&alias_buffer, dtype, &shape)?;
        let gate_view = dense_view(&gate_buffer, dtype, &shape)?;
        let out_view = dense_view(&alias_buffer, dtype, &shape)?;
        match ctx.sigmoid_mul(
            stream,
            &SigmoidMulArgs {
                value: value_view,
                gate: gate_view,
                out: out_view,
            },
        ) {
            Ok(()) => {}
            Err(error) if is_unsupported_error(&error) => {
                return Err(format!("{SKIP_PREFIX}sigmoid_mul unavailable: {error}"));
            }
            Err(error) => return Err(format!("sigmoid_mul in-place failed: {error}")),
        }
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &alias_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, "sigmoid_mul in-place out")
}

fn verify_hyper(ops: &Qwen4Ops, ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let tokens = 2usize;
    let hc = 2usize;
    let hidden = 2usize;
    let lowrank = 1usize;
    let channel = hc * hidden;
    let input_values = representable_values(2, tokens * channel);
    let norm_values = representable_values(3, channel);
    let down_values = representable_values(4, lowrank * channel);
    let up_values = representable_values(5, channel * lowrank);
    let inject_values = representable_values(6, hc * channel);
    let down_weight =
        prepare_host_weight(ctx, dtype, &[lowrank as u64, channel as u64], &down_values)?;
    let up_weight = prepare_host_weight(ctx, dtype, &[channel as u64, lowrank as u64], &up_values)?;
    let inject_weight =
        prepare_host_weight(ctx, dtype, &[hc as u64, channel as u64], &inject_values)?;
    let input_buffer = upload_f32(ctx, stream, &input_values, dtype)?;
    let norm_buffer = upload_f32(ctx, stream, &norm_values, dtype)?;
    let mixed_buffer = allocate(
        ctx,
        allocation_bytes(&[tokens as u64, hidden as u64], dtype)?,
    )?;
    let inject_out_buffer = allocate(ctx, allocation_bytes(&[tokens as u64, hc as u64], dtype)?)?;
    let golden = golden_qwen4::HyperPreGolden {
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
    };
    let (expected_mixed, expected_inject) = golden_qwen4::hyper_pre(&golden)?;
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
                down_weight: &down_weight,
                up_weight: &up_weight,
                inject_weight: Some(&inject_weight),
                mixed_out: mixed_view,
                inject_out: Some(inject_out_view),
                eps: 1e-5,
                hc_count: fixture_dim(hc),
                hidden_size: fixture_dim(hidden),
                lowrank: fixture_dim(lowrank),
            },
        )
        .map_err(|error| format!("hyper_connection_pre failed: {error}"))?;
    }
    sync(stream)?;
    let actual_mixed = download_f32(ctx, stream, &mixed_buffer, dtype)?;
    compare_close(
        &actual_mixed,
        &expected_mixed,
        dtype,
        "hyper_connection_pre mixed_out",
    )?;
    let expected_inject =
        expected_inject.ok_or_else(|| String::from("hyper_pre golden missing inject_out"))?;
    let actual_inject = download_f32(ctx, stream, &inject_out_buffer, dtype)?;
    compare_close(
        &actual_inject,
        &expected_inject,
        dtype,
        "hyper_connection_pre inject_out",
    )?;

    let mixed_only_buffer = allocate(
        ctx,
        allocation_bytes(&[tokens as u64, hidden as u64], dtype)?,
    )?;
    let (expected_mixed_only, _) = golden_qwen4::hyper_pre(&golden_qwen4::HyperPreGolden {
        inject: None,
        ..golden
    })?;
    {
        let input_view = dense_view(&input_buffer, dtype, &[tokens as u64, channel as u64])?;
        let norm_view = dense_view(&norm_buffer, dtype, &[channel as u64])?;
        let mixed_view = dense_view(&mixed_only_buffer, dtype, &[tokens as u64, hidden as u64])?;
        ops.hyper_connection_pre(
            ctx,
            stream,
            &HyperConnectionPreArgs {
                input: input_view,
                norm_weight: norm_view,
                down_weight: &down_weight,
                up_weight: &up_weight,
                inject_weight: None,
                mixed_out: mixed_view,
                inject_out: None,
                eps: 1e-5,
                hc_count: fixture_dim(hc),
                hidden_size: fixture_dim(hidden),
                lowrank: fixture_dim(lowrank),
            },
        )
        .map_err(|error| format!("hyper_connection_pre absent inject failed: {error}"))?;
    }
    sync(stream)?;
    let actual_mixed_only = download_f32(ctx, stream, &mixed_only_buffer, dtype)?;
    compare_close(
        &actual_mixed_only,
        &expected_mixed_only,
        dtype,
        "hyper_connection_pre absent-inject mixed_out",
    )?;

    verify_hyper_post(ops, ctx, stream, dtype, [tokens, hc, hidden])
}

fn verify_hyper_post(
    ops: &Qwen4Ops,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    [tokens, hc, hidden]: [usize; 3],
) -> Result<(), String> {
    let channel = hc * hidden;
    let residual_values = representable_values(7, tokens * channel);
    let block_values = representable_values(8, tokens * hidden);
    let inject_w_values = representable_values(9, tokens * hc);
    let expected_post = golden_qwen4::hyper_post(
        &residual_values,
        &block_values,
        &inject_w_values,
        tokens,
        hc,
        hidden,
    )?;
    let block_buffer = upload_f32(ctx, stream, &block_values, dtype)?;
    let inject_w_buffer = upload_f32(ctx, stream, &inject_w_values, dtype)?;
    let residual_buffer = upload_f32(ctx, stream, &residual_values, dtype)?;
    let post_out_buffer = allocate(
        ctx,
        allocation_bytes(&[tokens as u64, channel as u64], dtype)?,
    )?;
    {
        let residual_view = dense_view(&residual_buffer, dtype, &[tokens as u64, channel as u64])?;
        let block_view = dense_view(&block_buffer, dtype, &[tokens as u64, hidden as u64])?;
        let inject_view = dense_view(&inject_w_buffer, dtype, &[tokens as u64, hc as u64])?;
        let out_view = dense_view(&post_out_buffer, dtype, &[tokens as u64, channel as u64])?;
        ops.hyper_connection_post(
            ctx,
            stream,
            &HyperConnectionPostArgs {
                residual: residual_view,
                block_out: block_view,
                inject_w: inject_view,
                out: out_view,
                hc_count: fixture_dim(hc),
                hidden_size: fixture_dim(hidden),
            },
        )
        .map_err(|error| format!("hyper_connection_post failed: {error}"))?;
    }
    sync(stream)?;
    let actual_post = download_f32(ctx, stream, &post_out_buffer, dtype)?;
    compare_close(
        &actual_post,
        &expected_post,
        dtype,
        "hyper_connection_post out",
    )?;

    let alias_residual = upload_f32(ctx, stream, &residual_values, dtype)?;
    {
        let residual_view = dense_view(&alias_residual, dtype, &[tokens as u64, channel as u64])?;
        let block_view = dense_view(&block_buffer, dtype, &[tokens as u64, hidden as u64])?;
        let inject_view = dense_view(&inject_w_buffer, dtype, &[tokens as u64, hc as u64])?;
        let out_view = dense_view(&alias_residual, dtype, &[tokens as u64, channel as u64])?;
        ops.hyper_connection_post(
            ctx,
            stream,
            &HyperConnectionPostArgs {
                residual: residual_view,
                block_out: block_view,
                inject_w: inject_view,
                out: out_view,
                hc_count: fixture_dim(hc),
                hidden_size: fixture_dim(hidden),
            },
        )
        .map_err(|error| format!("hyper_connection_post alias failed: {error}"))?;
    }
    sync(stream)?;
    let actual_alias = download_f32(ctx, stream, &alias_residual, dtype)?;
    compare_close(
        &actual_alias,
        &expected_post,
        dtype,
        "hyper_connection_post alias out",
    )
}

fn verify_moe(ctx: &Context, stream: &Stream, dtype: u32) -> Result<(), String> {
    let tokens = 2usize;
    let num_experts = 2usize;
    let top_k = 2usize;
    let intermediate = 1usize;
    let shared_intermediate = 1usize;
    let hidden = 2usize;
    let hidden_values = representable_values(10, tokens * hidden);
    let router_values = representable_values(11, num_experts * hidden);
    let gate_up_values = [
        representable_values(12, 2 * intermediate * hidden),
        representable_values(13, 2 * intermediate * hidden),
    ];
    let down_values = [
        representable_values(14, hidden * intermediate),
        representable_values(15, hidden * intermediate),
    ];
    let shared_gate_up_values = representable_values(16, 2 * shared_intermediate * hidden);
    let shared_down_values = representable_values(17, hidden * shared_intermediate);
    let shared_gate_weight_values = representable_values(18, hidden);

    let router_weight = prepare_host_weight(
        ctx,
        dtype,
        &[num_experts as u64, hidden as u64],
        &router_values,
    )?;
    let gate_up_0 = prepare_host_weight(
        ctx,
        dtype,
        &[(2 * intermediate) as u64, hidden as u64],
        &gate_up_values[0],
    )?;
    let gate_up_1 = prepare_host_weight(
        ctx,
        dtype,
        &[(2 * intermediate) as u64, hidden as u64],
        &gate_up_values[1],
    )?;
    let down_0 = prepare_host_weight(
        ctx,
        dtype,
        &[hidden as u64, intermediate as u64],
        &down_values[0],
    )?;
    let down_1 = prepare_host_weight(
        ctx,
        dtype,
        &[hidden as u64, intermediate as u64],
        &down_values[1],
    )?;
    let shared_gate_up = prepare_host_weight(
        ctx,
        dtype,
        &[(2 * shared_intermediate) as u64, hidden as u64],
        &shared_gate_up_values,
    )?;
    let shared_down = prepare_host_weight(
        ctx,
        dtype,
        &[hidden as u64, shared_intermediate as u64],
        &shared_down_values,
    )?;
    let shared_gate_weight =
        prepare_host_weight(ctx, dtype, &[1, hidden as u64], &shared_gate_weight_values)?;
    let expected = golden_qwen4::moe_forward(&golden_qwen4::MoeGolden {
        hidden: &hidden_values,
        router: &router_values,
        expert_gate_up: &[&gate_up_values[0], &gate_up_values[1]],
        expert_down: &[&down_values[0], &down_values[1]],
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
        match ctx.moe_forward(
            stream,
            &MoeForwardArgs {
                hidden: hidden_view,
                out: out_view,
                router_weight: &router_weight,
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
        ) {
            Ok(()) => {}
            Err(error) if is_unsupported_error(&error) => {
                return Err(format!("{SKIP_PREFIX}moe_forward unavailable: {error}"));
            }
            Err(error) => return Err(format!("moe_forward failed: {error}")),
        }
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    compare_close(&actual, &expected, dtype, "moe_forward out")?;
    Ok(())
}
