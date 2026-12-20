// SPDX-License-Identifier: Apache-2.0
#![allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
//! GPU probe for `kestrel.vision.ops` v1 vs CPU reference plugin.

use kestrel_backend::{Buffer, Context, Plugin, Stream, TensorView};
use kestrel_backend_abi::{
    KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT8,
};
use kestrel_vision_ext::*;
use kestrel_weights::{decode_to_f32, encode_f32_values};
use std::env;
use std::path::{Path, PathBuf};

const F32: u32 = KESTREL_DTYPE_F32;
const F16: u32 = KESTREL_DTYPE_F16;
const BF16: u32 = kestrel_backend_abi::KESTREL_DTYPE_BF16;

fn env_path(keys: &[&str]) -> Option<PathBuf> {
    for key in keys {
        if let Some(value) = env::var_os(key).filter(|value| !value.is_empty()) {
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
    for dir in [target.join("debug"), target] {
        for name in [
            "kestrel_backend_cpu.dll",
            "libkestrel_backend_cpu.so",
            "libkestrel_backend_cpu.dylib",
        ] {
            let path = dir.join(name);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

struct Backend {
    _plugin: Plugin,
    ctx: Context,
    stream: Stream,
    ops: VisionOps,
}

fn open_backend(path: &Path) -> Backend {
    let plugin = Plugin::load(path).unwrap_or_else(|error| {
        panic!("load {}: {error}", path.display());
    });
    let ctx = plugin.open_context(0).expect("open context");
    let stream = ctx.create_stream().expect("create stream");
    let ops = VisionOps::query(&plugin).expect("query kestrel.vision.ops");
    Backend {
        _plugin: plugin,
        ctx,
        stream,
        ops,
    }
}

fn open_pair() -> Option<(Backend, Backend)> {
    let reference = env_path(&[
        "KESTREL_VISION_REF_PLUGIN_PATH",
        "KESTREL_CPU_REF_PLUGIN_PATH",
    ])
    .or_else(default_ref_path);
    let target = env_path(&["KESTREL_VISION_PLUGIN_PATH", "KESTREL_REF_PLUGIN_PATH"])
        .or_else(|| reference.clone())?;
    let reference = reference?;
    Some((open_backend(&target), open_backend(&reference)))
}

fn pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let bucket = ((index * 7 + seed * 13) % 15) as f32;
            (bucket - 7.0) * 0.125
        })
        .collect()
}

fn upload(ctx: &Context, stream: &Stream, bytes: &[u8]) -> Buffer {
    let buffer = ctx
        .alloc_buffer(bytes.len() as u64)
        .unwrap_or_else(|error| panic!("alloc {}: {error}", bytes.len()));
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

fn upload_i32(ctx: &Context, stream: &Stream, values: &[i32]) -> Buffer {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    upload(ctx, stream, &bytes)
}

fn upload_u8(ctx: &Context, stream: &Stream, values: &[u8]) -> Buffer {
    upload(ctx, stream, values)
}

fn read_f32(ctx: &Context, stream: &Stream, buffer: &Buffer, count: usize, dtype: u32) -> Vec<f32> {
    stream.sync().expect("sync stream");
    let elem = if dtype == F32 { 4 } else { 2 };
    let mut bytes = vec![0u8; count * elem];
    if !bytes.is_empty() {
        ctx.copy_d2h(stream, buffer, 0, &mut bytes)
            .expect("copy_d2h");
    }
    decode_to_f32(&bytes, dtype).expect("decode f32")
}

fn view<'a>(buffer: &'a Buffer, dtype: u32, shape: &[u64]) -> TensorView<'a> {
    TensorView::dense(buffer, dtype, shape).expect("dense view")
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (left - right).abs();
        assert!(
            diff <= tolerance,
            "{label} index {index}: target {left} reference {right} diff {diff}"
        );
    }
}

fn run_normalize(b: &Backend, dtype: u32, flags: u32) -> Vec<f32> {
    let num_patches = 2usize;
    let patch_size = 2usize;
    let temporal = 2usize;
    let patch_dim = temporal * patch_size * patch_size * 3;
    let bytes: Vec<u8> = (0..num_patches * patch_dim)
        .map(|index| ((index * 37 + 11) % 256) as u8)
        .collect();
    let src = upload_u8(&b.ctx, &b.stream, &bytes);
    let dst = b
        .ctx
        .alloc_buffer((num_patches * patch_dim * 4) as u64)
        .unwrap();
    b.ops
        .normalize_patchify(
            &b.ctx,
            &b.stream,
            &NormalizePatchifyArgs {
                src: view(
                    &src,
                    KESTREL_DTYPE_UINT8,
                    &[num_patches as u64, patch_dim as u64],
                ),
                dst: view(&dst, dtype, &[num_patches as u64, patch_dim as u64]),
                mean: [0.48145466, 0.4578275, 0.40821073],
                std: [0.26862954, 0.261_302_6, 0.275_777_1],
                num_patches: num_patches as u32,
                patch_size: patch_size as u32,
                temporal_patch_size: temporal as u32,
                patch_dim: patch_dim as u32,
                flags,
            },
        )
        .expect("normalize_patchify");
    read_f32(&b.ctx, &b.stream, &dst, num_patches * patch_dim, dtype)
}

fn run_layernorm(b: &Backend, dtype: u32, with_bias: bool) -> Vec<f32> {
    let (rows, cols) = (3usize, 6usize);
    let input_values = pattern(rows * cols, 1);
    let weight_values = pattern(cols, 2);
    let bias_values = pattern(cols, 3);
    let input = upload_f32(&b.ctx, &b.stream, &input_values, dtype);
    let weight = upload_f32(&b.ctx, &b.stream, &weight_values, dtype);
    let bias = upload_f32(&b.ctx, &b.stream, &bias_values, dtype);
    let out = b.ctx.alloc_buffer((rows * cols * 4) as u64).unwrap();
    b.ops
        .layernorm(
            &b.ctx,
            &b.stream,
            &LayernormArgs {
                input: view(&input, dtype, &[rows as u64, cols as u64]),
                weight: view(&weight, dtype, &[cols as u64]),
                bias: if with_bias {
                    Some(view(&bias, dtype, &[cols as u64]))
                } else {
                    None
                },
                out: view(&out, dtype, &[rows as u64, cols as u64]),
                rows: rows as u32,
                cols: cols as u32,
                eps: 1e-5,
            },
        )
        .expect("layernorm");
    read_f32(&b.ctx, &b.stream, &out, rows * cols, dtype)
}

fn run_gelu(b: &Backend, dtype: u32, tanh_approx: bool) -> Vec<f32> {
    let values = pattern(12, 4);
    let input = upload_f32(&b.ctx, &b.stream, &values, dtype);
    let out = b.ctx.alloc_buffer((values.len() * 4) as u64).unwrap();
    b.ops
        .gelu(
            &b.ctx,
            &b.stream,
            &GeluArgs {
                input: view(&input, dtype, &[values.len() as u64]),
                out: view(&out, dtype, &[values.len() as u64]),
                count: values.len() as u32,
                flags: if tanh_approx { 1 } else { 0 },
            },
        )
        .expect("gelu");
    read_f32(&b.ctx, &b.stream, &out, values.len(), dtype)
}

fn run_rope(b: &Backend, dtype: u32, neox: bool) -> (Vec<f32>, Vec<f32>) {
    let (tokens, nq, nkv, head_dim) = (2usize, 2usize, 1usize, 4usize);
    let half = head_dim / 2;
    let q_values = pattern(tokens * nq * head_dim, 5);
    let k_values = pattern(tokens * nkv * head_dim, 6);
    let cos_values: Vec<f32> = (0..tokens * half)
        .map(|index| ((index * 5 + 1) % 13) as f32 * 0.1 - 0.6)
        .collect();
    let sin_values: Vec<f32> = (0..tokens * half)
        .map(|index| ((index * 3 + 2) % 11) as f32 * 0.1 - 0.5)
        .collect();
    let q = upload_f32(&b.ctx, &b.stream, &q_values, dtype);
    let k = upload_f32(&b.ctx, &b.stream, &k_values, dtype);
    let cos = upload_f32(&b.ctx, &b.stream, &cos_values, F32);
    let sin = upload_f32(&b.ctx, &b.stream, &sin_values, F32);
    b.ops
        .rope_2d(
            &b.ctx,
            &b.stream,
            &Rope2dArgs {
                q: view(&q, dtype, &[tokens as u64, (nq * head_dim) as u64]),
                k: view(&k, dtype, &[tokens as u64, (nkv * head_dim) as u64]),
                cos: view(&cos, F32, &[tokens as u64, half as u64]),
                sin: view(&sin, F32, &[tokens as u64, half as u64]),
                tokens: tokens as u32,
                num_q_heads: nq as u32,
                num_kv_heads: nkv as u32,
                head_dim: head_dim as u32,
                flags: if neox { 1 } else { 0 },
            },
        )
        .expect("rope_2d");
    (
        read_f32(&b.ctx, &b.stream, &q, q_values.len(), dtype),
        read_f32(&b.ctx, &b.stream, &k, k_values.len(), dtype),
    )
}

fn run_sdpa(b: &Backend, dtype: u32, causal: bool) -> Vec<f32> {
    let cu = vec![0i32, 3, 3, 5];
    let (total, nq, nkv, head_dim) = (5usize, 4usize, 2usize, 4usize);
    let q_values = pattern(total * nq * head_dim, 7);
    let k_values = pattern(total * nkv * head_dim, 8);
    let v_values = pattern(total * nkv * head_dim, 9);
    let q = upload_f32(&b.ctx, &b.stream, &q_values, dtype);
    let k = upload_f32(&b.ctx, &b.stream, &k_values, dtype);
    let v = upload_f32(&b.ctx, &b.stream, &v_values, dtype);
    let cu_buffer = upload_i32(&b.ctx, &b.stream, &cu);
    let out = b
        .ctx
        .alloc_buffer((total * nq * head_dim * 4) as u64)
        .unwrap();
    b.ops
        .varlen_sdpa(
            &b.ctx,
            &b.stream,
            &VarlenSdpaArgs {
                q: view(&q, dtype, &[total as u64, (nq * head_dim) as u64]),
                k: view(&k, dtype, &[total as u64, (nkv * head_dim) as u64]),
                v: view(&v, dtype, &[total as u64, (nkv * head_dim) as u64]),
                out: view(&out, dtype, &[total as u64, (nq * head_dim) as u64]),
                cu_seqlens: view(&cu_buffer, KESTREL_DTYPE_INT32, &[cu.len() as u64]),
                softmax_scale: 0.5,
                num_seqs: (cu.len() - 1) as u32,
                num_q_heads: nq as u32,
                num_kv_heads: nkv as u32,
                head_dim: head_dim as u32,
                flags: if causal { 1 } else { 0 },
            },
        )
        .expect("varlen_sdpa");
    read_f32(&b.ctx, &b.stream, &out, total * nq * head_dim, dtype)
}

fn run_merge(b: &Backend, dtype: u32, flags: u32) -> Vec<f32> {
    let (num_patches, hidden, merge) = (24usize, 3usize, 2usize);
    let m2 = merge * merge;
    let total_merged = num_patches / m2;
    let input_values = pattern(num_patches * hidden, 10);
    let input = upload_f32(&b.ctx, &b.stream, &input_values, dtype);
    let grid = upload_i32(&b.ctx, &b.stream, &[4, 4, 2, 4]);
    let cu = upload_i32(&b.ctx, &b.stream, &[0, 16, 24]);
    let out = b
        .ctx
        .alloc_buffer((total_merged * hidden * m2 * 4) as u64)
        .unwrap();
    b.ops
        .spatial_merge(
            &b.ctx,
            &b.stream,
            &SpatialMergeArgs {
                input: view(&input, dtype, &[num_patches as u64, hidden as u64]),
                output: view(&out, dtype, &[total_merged as u64, (hidden * m2) as u64]),
                grid_hw: view(&grid, KESTREL_DTYPE_INT32, &[2, 2]),
                cu_seqlens: view(&cu, KESTREL_DTYPE_INT32, &[3]),
                num_images: 2,
                num_patches: num_patches as u32,
                hidden_size: hidden as u32,
                merge_size: merge as u32,
                flags,
            },
        )
        .expect("spatial_merge");
    read_f32(&b.ctx, &b.stream, &out, total_merged * hidden * m2, dtype)
}

fn run_gather(b: &Backend, dtype: u32, flags: u32) -> Vec<f32> {
    let (rows, cols) = (4usize, 3usize);
    let src_values = pattern(rows * cols, 11);
    let indices = if flags == 0 {
        vec![3i32, 0, 2, 1, 0, 3]
    } else {
        vec![1i32, -1, 0, -5]
    };
    let src = upload_f32(&b.ctx, &b.stream, &src_values, dtype);
    let index_buffer = upload_i32(&b.ctx, &b.stream, &indices);
    let dst = b
        .ctx
        .alloc_buffer((indices.len() * cols * 4) as u64)
        .unwrap();
    b.ops
        .row_gather(
            &b.ctx,
            &b.stream,
            &RowGatherArgs {
                src: view(&src, dtype, &[rows as u64, cols as u64]),
                indices: view(&index_buffer, KESTREL_DTYPE_INT32, &[indices.len() as u64]),
                dst: view(&dst, dtype, &[indices.len() as u64, cols as u64]),
                flags,
            },
        )
        .expect("row_gather");
    read_f32(&b.ctx, &b.stream, &dst, indices.len() * cols, dtype)
}

fn run_scatter(b: &Backend, dtype: u32, flags: u32) -> Vec<f32> {
    let (tokens, hidden) = (5usize, 3usize);
    let src_values = pattern(3 * hidden, 12);
    let dst_init = pattern(tokens * hidden, 13);
    let positions = if flags == 0 {
        vec![1i32, -1, 3]
    } else {
        vec![0i32, 2, 0]
    };
    let src = upload_f32(&b.ctx, &b.stream, &src_values, dtype);
    let pos = upload_i32(&b.ctx, &b.stream, &positions);
    let dst = upload_f32(&b.ctx, &b.stream, &dst_init, dtype);
    b.ops
        .scatter_embed(
            &b.ctx,
            &b.stream,
            &ScatterEmbedArgs {
                src: view(&src, dtype, &[3, hidden as u64]),
                positions: view(&pos, KESTREL_DTYPE_INT32, &[3]),
                dst: view(&dst, dtype, &[tokens as u64, hidden as u64]),
                count: 3,
                tokens: tokens as u32,
                hidden_size: hidden as u32,
                flags,
            },
        )
        .expect("scatter_embed");
    read_f32(&b.ctx, &b.stream, &dst, tokens * hidden, dtype)
}

#[test]
#[ignore = "requires built plugin cdylib; run conformance with the NVIDIA plugin"]
fn vision_extension_gpu_probe_matches_reference() {
    let Some((target, reference)) = open_pair() else {
        eprintln!("skipping vision_extension_gpu_probe: plugins not built");
        return;
    };
    for dtype in [F32, F16, BF16] {
        let tolerance = match dtype {
            F32 => 1e-4,
            F16 => 5e-3,
            BF16 => 2e-2,
            _ => 1e-4,
        };
        for flags in [0u32, 1, 2, 3] {
            assert_close(
                &run_normalize(&target, dtype, flags),
                &run_normalize(&reference, dtype, flags),
                tolerance,
                &format!("normalize_patchify dtype {dtype} flags {flags}"),
            );
        }
        for with_bias in [false, true] {
            assert_close(
                &run_layernorm(&target, dtype, with_bias),
                &run_layernorm(&reference, dtype, with_bias),
                tolerance,
                &format!("layernorm dtype {dtype} bias {with_bias}"),
            );
        }
        for tanh_approx in [false, true] {
            assert_close(
                &run_gelu(&target, dtype, tanh_approx),
                &run_gelu(&reference, dtype, tanh_approx),
                tolerance,
                &format!("gelu dtype {dtype} tanh {tanh_approx}"),
            );
        }
        for neox in [false, true] {
            let (target_q, target_k) = run_rope(&target, dtype, neox);
            let (ref_q, ref_k) = run_rope(&reference, dtype, neox);
            assert_close(
                &target_q,
                &ref_q,
                tolerance,
                &format!("rope_2d q dtype {dtype} neox {neox}"),
            );
            assert_close(
                &target_k,
                &ref_k,
                tolerance,
                &format!("rope_2d k dtype {dtype} neox {neox}"),
            );
        }
        for causal in [false, true] {
            assert_close(
                &run_sdpa(&target, dtype, causal),
                &run_sdpa(&reference, dtype, causal),
                tolerance,
                &format!("varlen_sdpa dtype {dtype} causal {causal}"),
            );
        }
        for flags in [0u32, KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE] {
            assert_close(
                &run_merge(&target, dtype, flags),
                &run_merge(&reference, dtype, flags),
                tolerance,
                &format!("spatial_merge dtype {dtype} flags {flags}"),
            );
        }
        for flags in [0u32, KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE] {
            assert_close(
                &run_gather(&target, dtype, flags),
                &run_gather(&reference, dtype, flags),
                tolerance,
                &format!("row_gather dtype {dtype} flags {flags}"),
            );
        }
        for flags in [0u32, KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES] {
            assert_close(
                &run_scatter(&target, dtype, flags),
                &run_scatter(&reference, dtype, flags),
                tolerance,
                &format!("scatter_embed dtype {dtype} flags {flags}"),
            );
        }
    }
}
