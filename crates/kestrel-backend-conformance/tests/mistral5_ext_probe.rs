// SPDX-License-Identifier: Apache-2.0
#![allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
//! GPU probe for `mistral5.ops` vs CPU reference plugin + raw ABI validation.
use kestrel_backend::{
    Buffer, Context, HostQuantKind, Plugin, PreparedWeight, Stream, TensorView, WeightView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32,
    KESTREL_DTYPE_UINT32,
};
use kestrel_model_mistral5_ext::*;
use kestrel_weights::{
    MxFormat, decode_to_f32, encode_f32_values, quantize_w4_group32, quantize_w8_per_channel,
};
use std::env;
use std::path::{Path, PathBuf};
const F32: u32 = KESTREL_DTYPE_F32;
const F16: u32 = KESTREL_DTYPE_F16;
const BF16: u32 = KESTREL_DTYPE_BF16;
fn env_path(keys: &[&str]) -> Option<PathBuf> {
    for key in keys {
        if let Some(value) = env::var_os(key).filter(|v| !v.is_empty()) {
            let path = PathBuf::from(value);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}
fn default_ref_path() -> Option<PathBuf> {
    let target = env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target"));
    let names = [
        "kestrel_backend_cpu.dll",
        "libkestrel_backend_cpu.so",
        "libkestrel_backend_cpu.dylib",
    ];
    for dir in [target.join("debug"), target] {
        for name in names {
            let path = dir.join(name);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}
struct Backend {
    plugin: Plugin,
    ctx: Context,
    stream: Stream,
    ops: Mistral5Ops,
}
fn open_backend(path: &Path) -> Backend {
    let plugin = Plugin::load(path).unwrap_or_else(|e| panic!("load {}: {e}", path.display()));
    let ctx = plugin.open_context(0).expect("open context");
    let stream = ctx.create_stream().expect("create stream");
    let ops = Mistral5Ops::query(&plugin).expect("query mistral5.ops");
    Backend {
        plugin,
        ctx,
        stream,
        ops,
    }
}
fn open_pair() -> Option<(Backend, Backend)> {
    let target = env_path(&["KESTREL_MISTRAL5_PLUGIN_PATH", "KESTREL_REF_PLUGIN_PATH"])
        .or_else(default_ref_path)?;
    let reference = env_path(&[
        "KESTREL_MISTRAL5_REF_PLUGIN_PATH",
        "KESTREL_CPU_REF_PLUGIN_PATH",
    ])
    .or_else(default_ref_path)?;
    Some((open_backend(&target), open_backend(&reference)))
}
fn open_target() -> Option<Backend> {
    let path = env_path(&["KESTREL_MISTRAL5_PLUGIN_PATH", "KESTREL_REF_PLUGIN_PATH"])
        .or_else(default_ref_path)?;
    Some(open_backend(&path))
}
fn pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 7 + seed * 13) % 17) as f32) * 0.125 - 1.0)
        .collect()
}
fn upload(ctx: &Context, stream: &Stream, bytes: &[u8]) -> Buffer {
    let buffer = ctx
        .alloc_buffer(bytes.len() as u64)
        .unwrap_or_else(|e| panic!("alloc {}: {e}", bytes.len()));
    if !bytes.is_empty() {
        ctx.copy_h2d(stream, bytes, &buffer, 0).expect("copy_h2d");
    }
    buffer
}
fn upload_f32(ctx: &Context, stream: &Stream, values: &[f32], dtype: u32) -> Buffer {
    upload(
        ctx,
        stream,
        &encode_f32_values(values, dtype).expect("encode f32"),
    )
}
fn upload_words<T: Copy>(ctx: &Context, stream: &Stream, values: &[T]) -> Buffer {
    let bytes = unsafe {
        core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
    };
    upload(ctx, stream, bytes)
}
fn read_bytes(ctx: &Context, stream: &Stream, buffer: &Buffer, len: usize) -> Vec<u8> {
    stream.sync().expect("sync stream");
    let mut bytes = vec![0u8; len];
    if len > 0 {
        ctx.copy_d2h(stream, buffer, 0, &mut bytes)
            .expect("copy_d2h");
    }
    bytes
}
fn read_f32(ctx: &Context, stream: &Stream, buffer: &Buffer, count: usize, dtype: u32) -> Vec<f32> {
    let elem = if dtype == F32 { 4 } else { 2 };
    decode_to_f32(&read_bytes(ctx, stream, buffer, count * elem), dtype).expect("decode f32")
}
fn read_i32s(ctx: &Context, stream: &Stream, buffer: &Buffer, count: usize) -> Vec<i32> {
    read_bytes(ctx, stream, buffer, count * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_ne_bytes(*c))
        .collect()
}
fn view<'a>(buffer: &'a Buffer, dtype: u32, shape: &[u64]) -> TensorView<'a> {
    TensorView::dense(buffer, dtype, shape).expect("dense view")
}
fn dense_weight(ctx: &Context, shape: [u64; 2], values: &[f32], dtype: u32) -> PreparedWeight {
    let bytes = encode_f32_values(values, dtype).expect("encode weight");
    let weight = WeightView::host(dtype, &shape, &bytes).expect("weight view");
    ctx.prepare_weight(&weight).expect("prepare weight")
}
fn w4_weight(ctx: &Context, rows: usize, cols: usize, values: &[f32]) -> PreparedWeight {
    let (data, scales) =
        quantize_w4_group32(values, rows as u64, cols as u64, "probe").expect("w4");
    let shape = [rows as u64, cols as u64];
    let weight = WeightView::host_block_scaled_int4(&shape, &data, &scales, 32).expect("w4 view");
    ctx.prepare_weight(&weight).expect("prepare w4")
}
fn w8_weight(ctx: &Context, rows: usize, cols: usize, values: &[f32]) -> PreparedWeight {
    let (data, scales) =
        quantize_w8_per_channel(values, rows as u64, cols as u64, "probe").expect("w8");
    let shape = [rows as u64, cols as u64];
    let weight = WeightView::host_per_channel_int8(&shape, &data, &scales).expect("w8 view");
    ctx.prepare_weight(&weight).expect("prepare w8")
}
#[derive(Clone, Copy)]
enum WKind {
    Dense(u32),
    W4,
    W8,
    Mx,
}
fn make_weight(
    ctx: &Context,
    kind: WKind,
    rows: usize,
    cols: usize,
    vals: &[f32],
) -> PreparedWeight {
    match kind {
        WKind::Dense(dt) => dense_weight(ctx, [rows as u64, cols as u64], vals, dt),
        WKind::W4 => w4_weight(ctx, rows, cols, vals),
        WKind::W8 => w8_weight(ctx, rows, cols, vals),
        WKind::Mx => {
            let blocks = MxFormat::MxFp4E2M1.encode(vals).expect("encode mxfp4");
            let shape = [rows as u64, cols as u64];
            let weight = WeightView::host_native_quant(HostQuantKind::MxFp4E2M1, &shape, &blocks)
                .expect("mxfp4 view");
            ctx.prepare_weight(&weight).expect("prepare mxfp4")
        }
    }
}
fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (i, (&l, &r)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (l - r).abs();
        assert!(
            diff <= tolerance,
            "{label} index {i}: target {l} reference {r} diff {diff}"
        );
    }
}
fn run_wide(b: &Backend) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (ctx, stream, ops) = (&b.ctx, &b.stream, &b.ops);
    let (tokens, streams_count, hidden) = (2usize, 3usize, 4usize);
    let streams = pattern(tokens * streams_count * hidden, 1);
    let logits = [0.5f32, -0.25, 1.0];
    let norm = [1.0f32, 0.5, 1.5, 2.0];
    let streams_buf = upload_f32(ctx, stream, &streams, F32);
    let logit_buf = upload_f32(ctx, stream, &logits, F32);
    let norm_buf = upload_f32(ctx, stream, &norm, F32);
    let out_buf = ctx.alloc_buffer((tokens * hidden * 4) as u64).unwrap();
    let shape_s = [tokens as u64, (streams_count * hidden) as u64];
    let shape_h = [tokens as u64, hidden as u64];
    ops.wide_read(
        ctx,
        stream,
        &WideReadArgs {
            streams: view(&streams_buf, F32, &shape_s),
            read_logit: view(&logit_buf, F32, &[streams_count as u64]),
            norm_weight: view(&norm_buf, F32, &[hidden as u64]),
            out: view(&out_buf, F32, &shape_h),
            num_streams: streams_count as u32,
            hidden_size: hidden as u32,
            eps: 1e-5,
        },
    )
    .expect("wide_read");
    let read = read_f32(ctx, stream, &out_buf, tokens * hidden, F32);
    let update_buf = upload_f32(ctx, stream, &pattern(tokens * hidden, 2), F32);
    let extra_buf = upload_f32(ctx, stream, &pattern(tokens * hidden, 3), F32);
    let wl_buf = upload_f32(ctx, stream, &[0.2f32, -0.5, 1.1], F32);
    let rl_buf = upload_f32(ctx, stream, &[-0.3f32, 0.7, 0.1], F32);
    let out_w = ctx
        .alloc_buffer((tokens * streams_count * hidden * 4) as u64)
        .unwrap();
    ops.wide_write(
        ctx,
        stream,
        &WideWriteArgs {
            streams: view(&streams_buf, F32, &shape_s),
            update: view(&update_buf, F32, &shape_h),
            extra_update: Some(view(&extra_buf, F32, &shape_h)),
            write_logit: view(&wl_buf, F32, &[streams_count as u64]),
            retention_logit: view(&rl_buf, F32, &[streams_count as u64]),
            out: view(&out_w, F32, &shape_s),
            num_streams: streams_count as u32,
            hidden_size: hidden as u32,
            max_forget: 0.1,
        },
    )
    .expect("wide_write");
    let write_extra = read_f32(ctx, stream, &out_w, tokens * streams_count * hidden, F32);
    let values = [-3.0f32, -0.5, 0.0, 0.5, 8.0, 20.0];
    let relu_in = upload_f32(ctx, stream, &values, F32);
    let relu_out = ctx.alloc_buffer((values.len() * 4) as u64).unwrap();
    let relu_shape = [2, (values.len() / 2) as u64];
    ops.clamped_relu2(
        ctx,
        stream,
        &ClampedRelu2Args {
            input: view(&relu_in, F32, &relu_shape),
            out: view(&relu_out, F32, &relu_shape),
            clamp_scale: 16.0,
        },
    )
    .expect("clamped_relu2");
    let relu = read_f32(ctx, stream, &relu_out, values.len(), F32);
    (read, write_extra, relu)
}
fn run_gdp(b: &Backend) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (ctx, stream, ops) = (&b.ctx, &b.stream, &b.ops);
    let (heads, nh, kd, vd, kernel, slots) = (2usize, 3usize, 4usize, 2usize, 4usize, 2usize);
    let history = kernel - 1;
    let (q_dim, k_dim, v_dim, out_dim) = (heads * kd, heads * nh * kd, heads * nh * vd, heads * vd);
    let conv_dim = q_dim + k_dim + v_dim;
    let conv_buf = upload_f32(ctx, stream, &pattern(conv_dim * kernel, 18), F32);
    let dt_buf = upload_f32(ctx, stream, &pattern(heads, 19), F32);
    let alog_buf = upload_f32(ctx, stream, &pattern(heads, 20), F32);
    let norm_buf = upload_f32(ctx, stream, &pattern(out_dim, 21), F32);
    let conv_state = upload_f32(ctx, stream, &vec![0.0f32; slots * conv_dim * history], F32);
    let ssm_state = upload_f32(ctx, stream, &vec![0.0f32; slots * heads * vd * kd], F32);
    let run_call = |t: usize, s: usize, sl: &[u32], lens: &[u32], out: &mut Vec<f32>| {
        let q = upload_f32(ctx, stream, &pattern(t * q_dim, s), F32);
        let k = upload_f32(ctx, stream, &pattern(t * k_dim, s + 1), F32);
        let v = upload_f32(ctx, stream, &pattern(t * v_dim, s + 2), F32);
        let gate = upload_f32(ctx, stream, &pattern(t * out_dim, s + 3), F32);
        let decay = upload_f32(ctx, stream, &pattern(t * heads, s + 4), F32);
        let beta = upload_f32(ctx, stream, &pattern(t * heads * nh, s + 5), F32);
        let slots_buf = upload_words(ctx, stream, sl);
        let lens_buf = upload_words(ctx, stream, lens);
        let out_buf = ctx.alloc_buffer((t * out_dim * 4) as u64).unwrap();
        ops.gdp(
            ctx,
            stream,
            &GdpArgs {
                q: view(&q, F32, &[t as u64, q_dim as u64]),
                k: view(&k, F32, &[t as u64, k_dim as u64]),
                v: view(&v, F32, &[t as u64, v_dim as u64]),
                gate: view(&gate, F32, &[t as u64, out_dim as u64]),
                decay: view(&decay, F32, &[t as u64, heads as u64]),
                beta: view(&beta, F32, &[t as u64, (heads * nh) as u64]),
                conv_weight: view(&conv_buf, F32, &[conv_dim as u64, kernel as u64]),
                dt_bias: view(&dt_buf, F32, &[heads as u64]),
                a_log: view(&alog_buf, F32, &[heads as u64]),
                norm_weight: view(&norm_buf, F32, &[out_dim as u64]),
                out: view(&out_buf, F32, &[t as u64, out_dim as u64]),
                conv_state: view(
                    &conv_state,
                    F32,
                    &[slots as u64, conv_dim as u64, history as u64],
                ),
                ssm_state: view(
                    &ssm_state,
                    F32,
                    &[slots as u64, heads as u64, vd as u64, kd as u64],
                ),
                seq_slots: view(&slots_buf, KESTREL_DTYPE_UINT32, &[sl.len() as u64]),
                query_lens: view(&lens_buf, KESTREL_DTYPE_UINT32, &[lens.len() as u64]),
                decay_lower_bound: Some(-1.5),
                rms_eps: 1e-5,
                l2norm_eps: 1e-5,
                num_k_heads: heads as u32,
                num_v_heads: heads as u32,
                num_householder: nh as u32,
                key_head_dim: kd as u32,
                value_head_dim: vd as u32,
                conv_kernel: kernel as u32,
            },
        )
        .expect("gdp");
        *out = read_f32(ctx, stream, &out_buf, t * out_dim, F32);
    };
    let mut out1 = Vec::new();
    run_call(5, 10, &[0, 1], &[3, 2], &mut out1);
    let mut out2 = Vec::new();
    run_call(2, 30, &[1, 0], &[1, 1], &mut out2);
    let conv_final = read_f32(ctx, stream, &conv_state, slots * conv_dim * history, F32);
    let ssm_final = read_f32(ctx, stream, &ssm_state, slots * heads * vd * kd, F32);
    (out1, out2, conv_final, ssm_final)
}
type IdxCase<'a> = (
    (usize, usize, usize, usize, usize),
    (usize, usize),
    &'a [u32],
    &'a [u32],
    &'a [u32],
    bool,
    bool,
    usize,
);
fn run_indexer_case(b: &Backend, case: IdxCase<'_>) -> (Vec<i32>, Vec<f32>) {
    let (
        (hidden_size, heads, idx_dim, topk, tokens),
        (slots, max_context),
        positions,
        seq_slots,
        query_lens,
        fp8,
        zero_weights,
        seed,
    ) = case;
    let (ctx, stream, ops) = (&b.ctx, &b.stream, &b.ops);
    let hidden = upload_f32(ctx, stream, &pattern(tokens * hidden_size, seed), F32);
    let qnw = upload_f32(ctx, stream, &pattern(hidden_size, seed + 1), F32);
    let qnb = upload_f32(ctx, stream, &pattern(hidden_size, seed + 2), F32);
    let knw = upload_f32(ctx, stream, &pattern(idx_dim, seed + 3), F32);
    let knb = upload_f32(ctx, stream, &pattern(idx_dim, seed + 4), F32);
    let wq_vals = if zero_weights {
        vec![0.0f32; heads * idx_dim * hidden_size]
    } else {
        pattern(heads * idx_dim * hidden_size, seed + 5)
    };
    let wk_vals = if zero_weights {
        vec![0.0f32; idx_dim * hidden_size]
    } else {
        pattern(idx_dim * hidden_size, seed + 6)
    };
    let wp_vals = if zero_weights {
        vec![0.0f32; heads * hidden_size]
    } else {
        pattern(heads * hidden_size, seed + 7)
    };
    let wq = dense_weight(
        ctx,
        [(heads * idx_dim) as u64, hidden_size as u64],
        &wq_vals,
        F32,
    );
    let wk = dense_weight(ctx, [idx_dim as u64, hidden_size as u64], &wk_vals, F32);
    let wp = dense_weight(ctx, [heads as u64, hidden_size as u64], &wp_vals, F32);
    let cache = upload_f32(
        ctx,
        stream,
        &vec![0.0f32; slots * max_context * idx_dim],
        F32,
    );
    let pos = upload_words(ctx, stream, positions);
    let slots_buf = upload_words(ctx, stream, seq_slots);
    let lens_buf = upload_words(ctx, stream, query_lens);
    let selected_buf = ctx.alloc_buffer((tokens * topk * 4) as u64).unwrap();
    ops.dsa_indexer(
        ctx,
        stream,
        &DsaIndexerArgs {
            hidden: view(&hidden, F32, &[tokens as u64, hidden_size as u64]),
            q_input_norm_weight: view(&qnw, F32, &[hidden_size as u64]),
            q_input_norm_bias: view(&qnb, F32, &[hidden_size as u64]),
            wq_b_weight: &wq,
            wk_weight: &wk,
            weights_proj_weight: &wp,
            k_norm_weight: view(&knw, F32, &[idx_dim as u64]),
            k_norm_bias: view(&knb, F32, &[idx_dim as u64]),
            k_cache: view(
                &cache,
                F32,
                &[slots as u64, max_context as u64, idx_dim as u64],
            ),
            positions: view(&pos, KESTREL_DTYPE_UINT32, &[tokens as u64]),
            seq_slots: view(&slots_buf, KESTREL_DTYPE_UINT32, &[seq_slots.len() as u64]),
            query_lens: view(&lens_buf, KESTREL_DTYPE_UINT32, &[query_lens.len() as u64]),
            selected_out: view(
                &selected_buf,
                KESTREL_DTYPE_INT32,
                &[tokens as u64, topk as u64],
            ),
            norm_eps: 1e-5,
            q_amax_floor: 1e-10,
            k_amax_floor: 1e-10,
            num_heads: heads as u32,
            index_head_dim: idx_dim as u32,
            topk: topk as u32,
            fp8_indexer: fp8,
        },
    )
    .expect("dsa_indexer");
    let selected = read_i32s(ctx, stream, &selected_buf, tokens * topk);
    let cache_vals = read_f32(ctx, stream, &cache, slots * max_context * idx_dim, F32);
    (selected, cache_vals)
}
fn run_attention_case(
    b: &Backend,
    q_heads: usize,
    head_dim: usize,
    tokens: usize,
    max_context: usize,
    positions: &[u32],
    selected: Option<&[i32]>,
    fp8_kv: bool,
    scale_floor: f32,
    seed: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (ctx, stream, ops) = (&b.ctx, &b.stream, &b.ops);
    let slots = 1usize;
    let q = upload_f32(
        ctx,
        stream,
        &pattern(tokens * q_heads * head_dim, seed),
        F32,
    );
    let k = upload_f32(ctx, stream, &pattern(tokens * head_dim, seed + 1), F32);
    let v = upload_f32(ctx, stream, &pattern(tokens * head_dim, seed + 2), F32);
    let k_cache = upload_f32(
        ctx,
        stream,
        &vec![0.0f32; slots * max_context * head_dim],
        F32,
    );
    let v_cache = upload_f32(
        ctx,
        stream,
        &vec![0.0f32; slots * max_context * head_dim],
        F32,
    );
    let pos = upload_words(ctx, stream, positions);
    let slots_buf = upload_words(ctx, stream, &[0]);
    let lens_buf = upload_words(ctx, stream, &[tokens as u32]);
    let selected_buf = selected.map(|values| upload_words(ctx, stream, values));
    let out = ctx
        .alloc_buffer((tokens * q_heads * head_dim * 4) as u64)
        .unwrap();
    let width = selected.map_or(0, |values| values.len() / tokens) as u64;
    ops.dsa_attention(
        ctx,
        stream,
        &DsaAttentionArgs {
            q: view(&q, F32, &[tokens as u64, q_heads as u64, head_dim as u64]),
            k: view(&k, F32, &[tokens as u64, 1, head_dim as u64]),
            v: view(&v, F32, &[tokens as u64, 1, head_dim as u64]),
            k_cache: view(&k_cache, F32, &[1, max_context as u64, head_dim as u64]),
            v_cache: view(&v_cache, F32, &[1, max_context as u64, head_dim as u64]),
            positions: view(&pos, KESTREL_DTYPE_UINT32, &[tokens as u64]),
            seq_slots: view(&slots_buf, KESTREL_DTYPE_UINT32, &[1]),
            query_lens: view(&lens_buf, KESTREL_DTYPE_UINT32, &[1]),
            selected_indices: selected_buf
                .as_ref()
                .map(|buf| view(buf, KESTREL_DTYPE_INT32, &[tokens as u64, width])),
            out: view(&out, F32, &[tokens as u64, q_heads as u64, head_dim as u64]),
            softmax_scale: (head_dim as f32).powf(-0.5),
            kv_cache_scale_floor: scale_floor,
            num_q_heads: q_heads as u32,
            num_kv_heads: 1,
            head_dim: head_dim as u32,
            fp8_kv_cache: fp8_kv,
        },
    )
    .expect("dsa_attention");
    let out_vals = read_f32(ctx, stream, &out, tokens * q_heads * head_dim, F32);
    let kc = read_f32(ctx, stream, &k_cache, slots * max_context * head_dim, F32);
    let vc = read_f32(ctx, stream, &v_cache, slots * max_context * head_dim, F32);
    (out_vals, kc, vc)
}
fn run_dsa(b: &Backend) -> (Vec<i32>, Vec<f32>) {
    let (s0, c0) = run_indexer_case(
        b,
        (
            (4, 2, 4, 2, 4),
            (2, 2),
            &[0, 1, 0, 1],
            &[1, 0],
            &[2, 2],
            false,
            false,
            40,
        ),
    );
    let (s1, c1) = run_indexer_case(
        b,
        (
            (2, 1, 128, 1, 2),
            (1, 2),
            &[0, 1],
            &[0],
            &[2],
            true,
            false,
            50,
        ),
    );
    let (s2, _) = run_indexer_case(
        b,
        (
            (4, 2, 4, 2, 3),
            (1, 3),
            &[0, 1, 2],
            &[0],
            &[3],
            false,
            true,
            60,
        ),
    );
    let (a0, ak0, av0) = run_attention_case(b, 2, 4, 3, 4, &[0, 1, 2], None, false, 0.0, 70);
    let sparse = [-1i32, -1, 0, 5, 0, 0];
    let (a1, ak1, av1) =
        run_attention_case(b, 2, 4, 3, 4, &[0, 1, 2], Some(&sparse), false, 0.0, 80);
    let (a2, ak2, av2) = run_attention_case(b, 1, 128, 2, 2, &[0, 1], None, true, 0.5, 90);
    let mut selected = s0;
    selected.extend(s1);
    selected.extend(s2);
    let mut floats = c0;
    floats.extend(c1);
    for part in [a0, ak0, av0, a1, ak1, av1, a2, ak2, av2] {
        floats.extend(part);
    }
    (selected, floats)
}
type MoeSpec = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    u32,
    WKind,
    bool,
    bool,
    usize,
);
fn run_moe_case(b: &Backend, spec: MoeSpec) -> Vec<f32> {
    let (ctx, stream, ops) = (&b.ctx, &b.stream, &b.ops);
    let (tokens, h, l, eh, sh, e, top_k, dtype, kind, bias_on_logits, use_bias, seed) = spec;
    let ffn = upload_f32(ctx, stream, &pattern(tokens * h, seed), dtype);
    let shortcut = upload_f32(ctx, stream, &pattern(tokens * h, seed + 1), dtype);
    let norm = upload_f32(ctx, stream, &pattern(l, seed + 2), dtype);
    let gate = make_weight(ctx, kind, e, h, &pattern(e * h, seed + 3));
    let bias_buf = use_bias.then(|| upload_f32(ctx, stream, &pattern(e, seed + 4), F32));
    let down = make_weight(ctx, kind, l, h, &pattern(l * h, seed + 5));
    let up = make_weight(ctx, kind, h, l, &pattern(h * l, seed + 6));
    let shared_w1 = make_weight(ctx, kind, sh, h, &pattern(sh * h, seed + 7));
    let shared_w2 = make_weight(ctx, kind, h, sh, &pattern(h * sh, seed + 8));
    let mut w1s = Vec::new();
    let mut w2s = Vec::new();
    for expert in 0..e {
        w1s.push(make_weight(
            ctx,
            kind,
            eh,
            l,
            &pattern(eh * l, seed + 20 + expert),
        ));
        w2s.push(make_weight(
            ctx,
            kind,
            l,
            eh,
            &pattern(l * eh, seed + 30 + expert),
        ));
    }
    let w1_refs: Vec<&PreparedWeight> = w1s.iter().collect();
    let w2_refs: Vec<&PreparedWeight> = w2s.iter().collect();
    let elem = if dtype == F32 { 4 } else { 2 };
    let out = ctx.alloc_buffer((tokens * h * elem) as u64).unwrap();
    ops.latent_moe(
        ctx,
        stream,
        &LatentMoeArgs {
            ffn_input: view(&ffn, dtype, &[tokens as u64, h as u64]),
            shortcut: view(&shortcut, dtype, &[tokens as u64, h as u64]),
            gate_weight: &gate,
            router_bias: bias_buf.as_ref().map(|buf| view(buf, F32, &[e as u64])),
            routed_down_weight: &down,
            routed_norm_weight: view(&norm, dtype, &[l as u64]),
            routed_up_weight: &up,
            expert_w1: &w1_refs,
            expert_w2: &w2_refs,
            shared_w1: &shared_w1,
            shared_w2: &shared_w2,
            out: view(&out, dtype, &[tokens as u64, h as u64]),
            routed_scale: 2.5,
            clamp_scale: 16.0,
            eps: 1e-5,
            num_experts: e as u32,
            top_k: top_k as u32,
            hidden_size: h as u32,
            latent_size: l as u32,
            expert_hidden_size: eh as u32,
            shared_hidden_size: sh as u32,
            bias_on_logits,
        },
    )
    .expect("latent_moe");
    read_f32(ctx, stream, &out, tokens * h, dtype)
}
#[test]
#[ignore = "requires built plugin cdylib; run conformance with the NVIDIA plugin"]
fn mistral5_extension_gpu_probe_matches_reference() {
    let Some((target, reference)) = open_pair() else {
        eprintln!("skipping mistral5_extension_gpu_probe_matches_reference: plugin not built");
        return;
    };
    let (t, r) = (run_wide(&target), run_wide(&reference));
    assert_close(&t.0, &r.0, 1e-5, "wide_read");
    assert_close(&t.1, &r.1, 1e-5, "wide_write extra");
    assert_close(&t.2, &r.2, 1e-4, "clamped_relu2");
    let (t, r) = (run_gdp(&target), run_gdp(&reference));
    assert_close(&t.0, &r.0, 2e-4, "gdp prefill out");
    assert_close(&t.1, &r.1, 2e-4, "gdp decode out");
    assert_close(&t.2, &r.2, 1e-5, "gdp conv_state");
    assert_close(&t.3, &r.3, 2e-4, "gdp ssm_state");
    let (t, r) = (run_dsa(&target), run_dsa(&reference));
    assert_eq!(t.0, r.0, "indexer/attention selected");
    assert_eq!(&t.0[10..16], &[0, -1, 0, 1, 0, 1], "indexer tie golden");
    assert_close(&t.1, &r.1, 2e-5, "dsa outputs and caches");
    assert!(
        t.1[328..336].iter().all(|v| *v == 0.0),
        "empty selection writes zeros"
    );
    let dense = |dtype, logits, use_bias, seed| -> MoeSpec {
        (
            2,
            4,
            3,
            4,
            3,
            3,
            2,
            dtype,
            WKind::Dense(dtype),
            logits,
            use_bias,
            seed,
        )
    };
    let quant =
        |kind, seed| -> MoeSpec { (1, 32, 32, 32, 32, 2, 2, F32, kind, false, false, seed) };
    let moe_cases = [
        ("moe score bias", dense(F32, false, true, 100), 2e-4),
        ("moe logit bias", dense(F32, true, true, 140), 2e-4),
        ("moe no bias", dense(F32, false, false, 180), 2e-4),
        ("moe f16", dense(F16, false, true, 220), 3e-3),
        ("moe bf16", dense(BF16, false, true, 380), 2e-2),
        ("moe mxfp4", quant(WKind::Mx, 260), 2e-4),
        ("moe w4", quant(WKind::W4, 300), 3e-4),
        ("moe w8", quant(WKind::W8, 340), 3e-4),
    ];
    for (label, spec, tol) in moe_cases {
        assert_close(
            &run_moe_case(&target, spec),
            &run_moe_case(&reference, spec),
            tol,
            label,
        );
    }
}

#[path = "mistral5_probe_support/raw.rs"]
mod raw_probe;

#[path = "mistral5_probe_support/route_cached.rs"]
mod route_cached_probe;
