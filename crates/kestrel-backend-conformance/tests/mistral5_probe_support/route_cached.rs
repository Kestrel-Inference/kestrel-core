// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    BackendError, Buffer, Context, ExpertPool, ExpertPoolLayout, HostQuantKind, HostQuantMatrix,
    PreparedWeight, Stream, WeightView,
};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32};
use kestrel_model_mistral5_ext::*;
use kestrel_weights::{
    MxFormat, encode_f32_values, quantize_nvfp4_canonical, quantize_w4_group32,
    quantize_w8_per_channel,
};

use super::{
    Backend, F32, assert_close, open_pair, pattern, read_bytes, upload_f32, upload_words, view,
};

const HIDDEN: usize = 4;
const LATENT: usize = 32;
const EXPERT_HIDDEN: usize = 32;
const SHARED_HIDDEN: usize = 32;
const EXPERTS: usize = 3;
const TOP_K: usize = 2;
const TOKENS: usize = 2;

fn dense_weight(ctx: &Context, rows: usize, cols: usize, values: &[f32]) -> PreparedWeight {
    let bytes = encode_f32_values(values, KESTREL_DTYPE_F32).expect("encode weight");
    let shape = [rows as u64, cols as u64];
    let weight = WeightView::host(KESTREL_DTYPE_F32, &shape, &bytes).expect("weight view");
    ctx.prepare_weight(&weight).expect("prepare weight")
}

fn read_u32s(ctx: &Context, stream: &Stream, buffer: &Buffer, count: usize) -> Vec<u32> {
    read_bytes(ctx, stream, buffer, count * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_ne_bytes(*chunk))
        .collect()
}

fn upload_expert(
    b: &Backend,
    pool: &ExpertPool,
    slot: u32,
    kind: u32,
    w1: &[f32],
    w2: &[f32],
) -> Result<(), BackendError> {
    let mut gate_up_values = Vec::with_capacity(2 * EXPERT_HIDDEN * LATENT);
    gate_up_values.extend_from_slice(w1);
    gate_up_values.extend_from_slice(w1);
    let gate_up_rows = (2 * EXPERT_HIDDEN) as u32;
    let latent = LATENT as u32;
    let expert_hidden = EXPERT_HIDDEN as u32;
    let cache_key = u64::from(slot);
    match kind {
        0 => {
            let blocks_up = MxFormat::MxFp4E2M1
                .encode(&gate_up_values)
                .expect("encode mxfp4 up");
            let blocks_down = MxFormat::MxFp4E2M1.encode(w2).expect("encode mxfp4 down");
            let gate = HostQuantMatrix::native(
                HostQuantKind::MxFp4E2M1,
                gate_up_rows,
                latent,
                cache_key,
                &blocks_up,
            )
            .expect("mxfp4 gate_up");
            let down = HostQuantMatrix::native(
                HostQuantKind::MxFp4E2M1,
                latent,
                expert_hidden,
                cache_key,
                &blocks_down,
            )
            .expect("mxfp4 down");
            pool.upload(&b.stream, slot, &gate, &down)
        }
        1 => {
            let (data_up, scales_up) = quantize_w4_group32(
                &gate_up_values,
                u64::from(gate_up_rows),
                u64::from(latent),
                "probe",
            )
            .expect("w4 up");
            let (data_down, scales_down) =
                quantize_w4_group32(w2, u64::from(latent), u64::from(expert_hidden), "probe")
                    .expect("w4 down");
            let gate = HostQuantMatrix {
                kind: HostQuantKind::W4Group32,
                rows: gate_up_rows,
                cols: latent,
                cache_key,
                data: &data_up,
                scales: &scales_up,
            };
            let down = HostQuantMatrix {
                kind: HostQuantKind::W4Group32,
                rows: latent,
                cols: expert_hidden,
                cache_key,
                data: &data_down,
                scales: &scales_down,
            };
            pool.upload(&b.stream, slot, &gate, &down)
        }
        3 => {
            let (data_up, scales_up) = quantize_nvfp4_canonical(
                &gate_up_values,
                gate_up_rows as usize,
                latent as usize,
                0.5,
                "probe",
            )
            .expect("nvfp4 up");
            let (data_down, scales_down) = quantize_nvfp4_canonical(
                w2,
                latent as usize,
                expert_hidden as usize,
                0.75,
                "probe",
            )
            .expect("nvfp4 down");
            let gate =
                HostQuantMatrix::nvfp4(gate_up_rows, latent, cache_key, &data_up, &scales_up)
                    .expect("nvfp4 gate_up");
            let down =
                HostQuantMatrix::nvfp4(latent, expert_hidden, cache_key, &data_down, &scales_down)
                    .expect("nvfp4 down");
            pool.upload(&b.stream, slot, &gate, &down)
        }
        _ => {
            let (data_up, scales_up) = quantize_w8_per_channel(
                &gate_up_values,
                u64::from(gate_up_rows),
                u64::from(latent),
                "probe",
            )
            .expect("w8 up");
            let (data_down, scales_down) =
                quantize_w8_per_channel(w2, u64::from(latent), u64::from(expert_hidden), "probe")
                    .expect("w8 down");
            let gate = HostQuantMatrix {
                kind: HostQuantKind::W8PerChannel,
                rows: gate_up_rows,
                cols: latent,
                cache_key,
                data: &data_up,
                scales: &scales_up,
            };
            let down = HostQuantMatrix {
                kind: HostQuantKind::W8PerChannel,
                rows: latent,
                cols: expert_hidden,
                cache_key,
                data: &data_down,
                scales: &scales_down,
            };
            pool.upload(&b.stream, slot, &gate, &down)
        }
    }
}

fn run_route_case(b: &Backend, bias_on_logits: bool, use_bias: bool) -> (Vec<u32>, Vec<f32>) {
    let (ctx, stream, ops) = (&b.ctx, &b.stream, &b.ops);
    let shortcut = upload_f32(ctx, stream, &pattern(TOKENS * HIDDEN, 501), F32);
    let gate_vals = pattern(EXPERTS * HIDDEN, 502);
    let gate = dense_weight(ctx, EXPERTS, HIDDEN, &gate_vals);
    let bias = use_bias.then(|| upload_f32(ctx, stream, &pattern(EXPERTS, 503), F32));
    let idx = ctx.alloc_buffer((TOKENS * TOP_K * 4) as u64).unwrap();
    let weight = ctx.alloc_buffer((TOKENS * TOP_K * 4) as u64).unwrap();
    ops.latent_moe_route(
        ctx,
        stream,
        &LatentMoeRouteArgs {
            shortcut: view(&shortcut, F32, &[TOKENS as u64, HIDDEN as u64]),
            gate_weight: &gate,
            router_bias: bias.as_ref().map(|buf| view(buf, F32, &[EXPERTS as u64])),
            selected_idx: view(&idx, KESTREL_DTYPE_UINT32, &[TOKENS as u64, TOP_K as u64]),
            selected_weight: view(&weight, F32, &[TOKENS as u64, TOP_K as u64]),
            routed_scale: 2.5,
            num_experts: EXPERTS as u32,
            top_k: TOP_K as u32,
            hidden_size: HIDDEN as u32,
            bias_on_logits,
        },
    )
    .expect("latent_moe_route");
    let actual_idx = read_u32s(ctx, stream, &idx, TOKENS * TOP_K);
    let actual_weight = super::read_f32(ctx, stream, &weight, TOKENS * TOP_K, F32);
    (actual_idx, actual_weight)
}

fn run_cached_case(b: &Backend, kind: u32, missing_slot: bool) -> Vec<f32> {
    let (ctx, stream, ops) = (&b.ctx, &b.stream, &b.ops);
    let ffn_vals = pattern(TOKENS * HIDDEN, 601);
    let shortcut_vals = pattern(TOKENS * HIDDEN, 602);
    let norm_vals = pattern(LATENT, 603);
    let ffn = upload_f32(ctx, stream, &ffn_vals, F32);
    let shortcut = upload_f32(ctx, stream, &shortcut_vals, F32);
    let norm = upload_f32(ctx, stream, &norm_vals, F32);
    let gate = dense_weight(ctx, EXPERTS, HIDDEN, &pattern(EXPERTS * HIDDEN, 604));
    let routed_down_vals = pattern(LATENT * HIDDEN, 605);
    let routed_down = dense_weight(ctx, LATENT, HIDDEN, &routed_down_vals);
    let routed_up_vals = pattern(HIDDEN * LATENT, 606);
    let routed_up = dense_weight(ctx, HIDDEN, LATENT, &routed_up_vals);
    let shared_w1_vals = pattern(SHARED_HIDDEN * HIDDEN, 607);
    let shared_w1 = dense_weight(ctx, SHARED_HIDDEN, HIDDEN, &shared_w1_vals);
    let shared_w2_vals = pattern(HIDDEN * SHARED_HIDDEN, 608);
    let shared_w2 = dense_weight(ctx, HIDDEN, SHARED_HIDDEN, &shared_w2_vals);
    let idx = ctx.alloc_buffer((TOKENS * TOP_K * 4) as u64).unwrap();
    let weight = ctx.alloc_buffer((TOKENS * TOP_K * 4) as u64).unwrap();
    ops.latent_moe_route(
        ctx,
        stream,
        &LatentMoeRouteArgs {
            shortcut: view(&shortcut, F32, &[TOKENS as u64, HIDDEN as u64]),
            gate_weight: &gate,
            router_bias: None,
            selected_idx: view(&idx, KESTREL_DTYPE_UINT32, &[TOKENS as u64, TOP_K as u64]),
            selected_weight: view(&weight, F32, &[TOKENS as u64, TOP_K as u64]),
            routed_scale: 2.5,
            num_experts: EXPERTS as u32,
            top_k: TOP_K as u32,
            hidden_size: HIDDEN as u32,
            bias_on_logits: false,
        },
    )
    .expect("route for cached");
    let quant_kind = match kind {
        0 => HostQuantKind::MxFp4E2M1,
        1 => HostQuantKind::W4Group32,
        3 => HostQuantKind::Nvfp4,
        _ => HostQuantKind::W8PerChannel,
    };
    let pool = ctx
        .create_expert_pool(
            EXPERTS as u32,
            ExpertPoolLayout {
                gate_up_rows: (2 * EXPERT_HIDDEN) as u32,
                gate_up_cols: LATENT as u32,
                down_rows: LATENT as u32,
                down_cols: EXPERT_HIDDEN as u32,
                quant_kind,
            },
        )
        .expect("create pool");
    for slot in 0..EXPERTS {
        let w1 = pattern(EXPERT_HIDDEN * LATENT, 620 + slot);
        let w2 = pattern(LATENT * EXPERT_HIDDEN, 630 + slot);
        upload_expert(b, &pool, slot as u32, kind, &w1, &w2).expect("upload expert");
    }
    let slots: Vec<u32> = if missing_slot {
        vec![0, 1, u32::MAX]
    } else {
        vec![0, 1, 2]
    };
    let slots_buf = upload_words(ctx, stream, &slots);
    let out = ctx.alloc_buffer((TOKENS * HIDDEN * 4) as u64).unwrap();
    ops.latent_moe_cached(
        ctx,
        stream,
        &LatentMoeCachedArgs {
            ffn_input: view(&ffn, F32, &[TOKENS as u64, HIDDEN as u64]),
            shortcut: view(&shortcut, F32, &[TOKENS as u64, HIDDEN as u64]),
            routed_down_weight: &routed_down,
            routed_norm_weight: view(&norm, F32, &[LATENT as u64]),
            routed_up_weight: &routed_up,
            shared_w1: &shared_w1,
            shared_w2: &shared_w2,
            pool: &pool,
            expert_slots: view(&slots_buf, KESTREL_DTYPE_UINT32, &[EXPERTS as u64]),
            selected_idx: view(&idx, KESTREL_DTYPE_UINT32, &[TOKENS as u64, TOP_K as u64]),
            selected_weight: view(&weight, F32, &[TOKENS as u64, TOP_K as u64]),
            out: view(&out, F32, &[TOKENS as u64, HIDDEN as u64]),
            clamp_scale: 16.0,
            eps: 1e-5,
            num_experts: EXPERTS as u32,
            top_k: TOP_K as u32,
            hidden_size: HIDDEN as u32,
            latent_size: LATENT as u32,
            expert_hidden_size: EXPERT_HIDDEN as u32,
            shared_hidden_size: SHARED_HIDDEN as u32,
        },
    )
    .expect("latent_moe_cached");
    super::read_f32(ctx, stream, &out, TOKENS * HIDDEN, F32)
}

#[test]
#[ignore = "requires built plugin cdylib; run conformance with the NVIDIA plugin"]
fn mistral5_route_cached_gpu_probe_matches_reference() {
    let Some((target, reference)) = open_pair() else {
        eprintln!("skipping route/cached GPU probe: plugin not built");
        return;
    };
    for (label, bias_on_logits, use_bias) in [
        ("route score bias", false, true),
        ("route logit bias", true, true),
        ("route no bias", false, false),
        ("route logit no bias", true, false),
    ] {
        let (t_idx, t_weight) = run_route_case(&target, bias_on_logits, use_bias);
        let (r_idx, r_weight) = run_route_case(&reference, bias_on_logits, use_bias);
        assert_eq!(t_idx, r_idx, "{label} selected idx");
        assert_close(&t_weight, &r_weight, 2e-4, label);
    }
    for (kind, label) in [(0u32, "mxfp4"), (1, "w4"), (2, "w8"), (3, "nvfp4")] {
        for missing in [false, true] {
            let t_out = run_cached_case(&target, kind, missing);
            let r_out = run_cached_case(&reference, kind, missing);
            assert_close(
                &t_out,
                &r_out,
                if kind == 0 { 4e-4 } else { 5e-4 },
                &format!("cached {label} missing={missing}"),
            );
        }
    }
}
