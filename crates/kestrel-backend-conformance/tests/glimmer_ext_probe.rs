// SPDX-License-Identifier: Apache-2.0
#![allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
//! GPU probe for `glimmer.ops` v1 vs CPU reference plugin + raw ABI validation.
use kestrel_backend::{Buffer, Context, Plugin, Stream, TensorView};
use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32,
    KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32,
};
use kestrel_model_glimmer_ext::*;
use kestrel_weights::{decode_to_f32, encode_f32_values};
use std::env;
use std::path::{Path, PathBuf};

const F32: u32 = KESTREL_DTYPE_F32;
const F16: u32 = KESTREL_DTYPE_F16;
const BF16: u32 = KESTREL_DTYPE_BF16;
const DECODE_SLOTS: &[i32] = &[0, 1, 2];
const PREFILL_SLOTS: &[i32] = &[0, 1, 2, 4, 5];
const RING_SLOTS: &[i32] = &[3, 0];
const DECODE_TABLE: &[i32] = &[0, 1];
const PREFILL_TABLE: &[i32] = &[0, 1, 0, 2, 0, 0];
const RING_TABLE: &[i32] = &[1, 1, 0];
const SEQ_DECODE: &[u32] = &[3];
const SEQ_PREFILL: &[u32] = &[3, 2];
const QUERY_PREFILL: &[u32] = &[3, 2];
const SEQ_RING: &[u32] = &[5];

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
    ops: GlimmerOps,
}

fn open_backend(path: &Path) -> Backend {
    let plugin = Plugin::load(path).unwrap_or_else(|e| panic!("load {}: {e}", path.display()));
    let ctx = plugin.open_context(0).expect("open context");
    let stream = ctx.create_stream().expect("create stream");
    let ops = GlimmerOps::query(&plugin).expect("query glimmer.ops");
    Backend {
        plugin,
        ctx,
        stream,
        ops,
    }
}

fn open_pair() -> Option<(Backend, Backend)> {
    let target = env_path(&["KESTREL_GLIMMER_PLUGIN_PATH", "KESTREL_REF_PLUGIN_PATH"])
        .or_else(default_ref_path)?;
    let reference = env_path(&[
        "KESTREL_GLIMMER_REF_PLUGIN_PATH",
        "KESTREL_CPU_REF_PLUGIN_PATH",
    ])
    .or_else(default_ref_path)?;
    Some((open_backend(&target), open_backend(&reference)))
}

fn open_target() -> Option<Backend> {
    let path = env_path(&["KESTREL_GLIMMER_PLUGIN_PATH", "KESTREL_REF_PLUGIN_PATH"])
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

fn view<'a>(buffer: &'a Buffer, dtype: u32, shape: &[u64]) -> TensorView<'a> {
    TensorView::dense(buffer, dtype, shape).expect("dense view")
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

fn row_bytes(head_dim: usize, quant_kind: u32) -> usize {
    let groups = head_dim / 32;
    let data = if quant_kind == KESTREL_GLIMMER_KV_QUANT_W4 {
        head_dim / 2
    } else {
        head_dim
    };
    groups * 2 + data
}

fn run_softcap(b: &Backend, dtype: u32) -> Vec<f32> {
    let (ctx, stream, ops) = (&b.ctx, &b.stream, &b.ops);
    let (tokens, vocab) = (3usize, 8usize);
    let input = upload_f32(ctx, stream, &pattern(tokens * vocab, 1), dtype);
    let out = ctx
        .alloc_buffer((tokens * vocab * if dtype == F32 { 4 } else { 2 }) as u64)
        .unwrap();
    ops.logit_softcap(
        ctx,
        stream,
        &LogitSoftcapArgs {
            input: view(&input, dtype, &[tokens as u64, vocab as u64]),
            out: view(&out, dtype, &[tokens as u64, vocab as u64]),
            cap: 20.0,
            multiplier: 0.196_116_13,
        },
    )
    .expect("logit_softcap");
    read_f32(ctx, stream, &out, tokens * vocab, dtype)
}

struct AttnSpec {
    dtype: u32,
    quant_kind: u32,
    num_blocks: usize,
    tokens_written: usize,
    slots: &'static [i32],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    max_blocks: usize,
    block_table: &'static [i32],
    seq_lens: &'static [u32],
    query_lens: Option<&'static [u32]>,
    sliding_window: i32,
    seed: usize,
}

fn run_attn_case(b: &Backend, spec: &AttnSpec) -> (Vec<f32>, Vec<u8>, Vec<u8>) {
    let (ctx, stream, ops) = (&b.ctx, &b.stream, &b.ops);
    let rbytes = row_bytes(spec.head_dim, spec.quant_kind);
    let cache_bytes = spec.num_blocks * spec.block_size * spec.num_kv_heads * rbytes;
    let k_cache = ctx.alloc_buffer(cache_bytes as u64).unwrap();
    let v_cache = ctx.alloc_buffer(cache_bytes as u64).unwrap();
    let kv_elems = spec.tokens_written * spec.num_kv_heads * spec.head_dim;
    let k_values = pattern(kv_elems, spec.seed);
    let v_values = pattern(kv_elems, spec.seed + 1);
    let num_tokens = spec.query_lens.map_or(spec.seq_lens.len(), |lens| {
        lens.iter().map(|&v| v as usize).sum()
    });
    let q_values = pattern(num_tokens * spec.num_q_heads * spec.head_dim, spec.seed + 2);
    let k = upload_f32(ctx, stream, &k_values, spec.dtype);
    let v = upload_f32(ctx, stream, &v_values, spec.dtype);
    let slots = upload_words(ctx, stream, spec.slots);
    ops.kv_write_quant(
        ctx,
        stream,
        &KvWriteQuantArgs {
            k: view(
                &k,
                spec.dtype,
                &[
                    spec.tokens_written as u64,
                    spec.num_kv_heads as u64,
                    spec.head_dim as u64,
                ],
            ),
            v: view(
                &v,
                spec.dtype,
                &[
                    spec.tokens_written as u64,
                    spec.num_kv_heads as u64,
                    spec.head_dim as u64,
                ],
            ),
            k_cache: view(&k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]),
            v_cache: view(&v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]),
            slot_mapping: view(&slots, KESTREL_DTYPE_INT32, &[spec.tokens_written as u64]),
            num_tokens: spec.tokens_written as u32,
            num_blocks: spec.num_blocks as u32,
            block_size: spec.block_size as u32,
            num_kv_heads: spec.num_kv_heads as u32,
            head_dim: spec.head_dim as u32,
            quant_kind: spec.quant_kind,
        },
    )
    .expect("kv_write_quant");
    let q = upload_f32(ctx, stream, &q_values, spec.dtype);
    let out_size =
        num_tokens * spec.num_q_heads * spec.head_dim * if spec.dtype == F32 { 4 } else { 2 };
    let out = ctx.alloc_buffer(out_size as u64).unwrap();
    let block_table = upload_words(ctx, stream, spec.block_table);
    let seq_lens = upload_words(ctx, stream, spec.seq_lens);
    let query_lens = spec.query_lens.map(|lens| upload_words(ctx, stream, lens));
    ops.paged_attention_quant(
        ctx,
        stream,
        &PagedAttentionQuantArgs {
            q: view(
                &q,
                spec.dtype,
                &[
                    num_tokens as u64,
                    spec.num_q_heads as u64,
                    spec.head_dim as u64,
                ],
            ),
            k_cache: view(&k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]),
            v_cache: view(&v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]),
            out: view(
                &out,
                spec.dtype,
                &[
                    num_tokens as u64,
                    spec.num_q_heads as u64,
                    spec.head_dim as u64,
                ],
            ),
            block_table: view(
                &block_table,
                KESTREL_DTYPE_INT32,
                &[spec.seq_lens.len() as u64, spec.max_blocks as u64],
            ),
            seq_lens: view(
                &seq_lens,
                KESTREL_DTYPE_UINT32,
                &[spec.seq_lens.len() as u64],
            ),
            query_lens: query_lens
                .as_ref()
                .map(|buf| view(buf, KESTREL_DTYPE_UINT32, &[spec.seq_lens.len() as u64])),
            softmax_scale: 1.0 / (spec.head_dim as f32).sqrt(),
            sliding_window: spec.sliding_window,
            num_q_heads: spec.num_q_heads as u32,
            num_kv_heads: spec.num_kv_heads as u32,
            head_dim: spec.head_dim as u32,
            block_size: spec.block_size as u32,
            num_blocks: spec.num_blocks as u32,
            quant_kind: spec.quant_kind,
        },
    )
    .expect("paged_attention_quant");
    let out_values = read_f32(
        ctx,
        stream,
        &out,
        num_tokens * spec.num_q_heads * spec.head_dim,
        spec.dtype,
    );
    (
        out_values,
        read_bytes(ctx, stream, &k_cache, cache_bytes),
        read_bytes(ctx, stream, &v_cache, cache_bytes),
    )
}

fn dtype_tolerance(dtype: u32) -> f32 {
    match dtype {
        F32 => 2e-5,
        F16 => 1e-3,
        BF16 => 5e-3,
        _ => 2e-5,
    }
}

#[test]
#[ignore = "requires built plugin cdylib; run conformance with the NVIDIA plugin"]
fn glimmer_extension_gpu_probe_matches_reference() {
    let Some((target, reference)) = open_pair() else {
        eprintln!("skipping glimmer_extension_gpu_probe: plugins not built");
        return;
    };
    for dtype in [F32, F16, BF16] {
        let tol = match dtype {
            F32 => 2e-5,
            F16 => 5e-3,
            BF16 => 2e-2,
            _ => 2e-5,
        };
        assert_close(
            &run_softcap(&target, dtype),
            &run_softcap(&reference, dtype),
            tol,
            &format!("softcap dtype {dtype}"),
        );
    }
    for quant_kind in [
        KESTREL_GLIMMER_KV_QUANT_INT8,
        KESTREL_GLIMMER_KV_QUANT_FP8,
        KESTREL_GLIMMER_KV_QUANT_W4,
    ] {
        for dtype in [F32, F16, BF16] {
            let tol = dtype_tolerance(dtype);
            let cases = [
                (
                    "decode gqa sliding",
                    AttnSpec {
                        dtype,
                        quant_kind,
                        num_blocks: 2,
                        tokens_written: 3,
                        slots: DECODE_SLOTS,
                        num_q_heads: 4,
                        num_kv_heads: 2,
                        head_dim: 64,
                        block_size: 2,
                        max_blocks: 2,
                        block_table: DECODE_TABLE,
                        seq_lens: SEQ_DECODE,
                        query_lens: None,
                        sliding_window: 2,
                        seed: 10,
                    },
                ),
                (
                    "prefill multi-seq full",
                    AttnSpec {
                        dtype,
                        quant_kind,
                        num_blocks: 3,
                        tokens_written: 5,
                        slots: PREFILL_SLOTS,
                        num_q_heads: 4,
                        num_kv_heads: 2,
                        head_dim: 64,
                        block_size: 2,
                        max_blocks: 3,
                        block_table: PREFILL_TABLE,
                        seq_lens: SEQ_PREFILL,
                        query_lens: Some(QUERY_PREFILL),
                        sliding_window: 0,
                        seed: 30,
                    },
                ),
                (
                    "ring-virtualized sliding decode",
                    AttnSpec {
                        dtype,
                        quant_kind,
                        num_blocks: 2,
                        tokens_written: 2,
                        slots: RING_SLOTS,
                        num_q_heads: 4,
                        num_kv_heads: 2,
                        head_dim: 64,
                        block_size: 2,
                        max_blocks: 3,
                        block_table: RING_TABLE,
                        seq_lens: SEQ_RING,
                        query_lens: None,
                        sliding_window: 2,
                        seed: 50,
                    },
                ),
            ];
            for (label, spec) in cases {
                let (target_out, target_k, target_v) = run_attn_case(&target, &spec);
                let (ref_out, ref_k, ref_v) = run_attn_case(&reference, &spec);
                assert_eq!(target_k, ref_k, "{label} kv{q} k_cache", q = quant_kind);
                assert_eq!(target_v, ref_v, "{label} kv{q} v_cache", q = quant_kind);
                assert_close(
                    &target_out,
                    &ref_out,
                    tol,
                    &format!("{label} dtype {dtype} kv {quant_kind}"),
                );
            }
        }
    }
}

#[path = "glimmer_probe_support/raw.rs"]
mod raw_probe;
