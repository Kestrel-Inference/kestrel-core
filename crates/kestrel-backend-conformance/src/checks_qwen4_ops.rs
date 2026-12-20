// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32};
use kestrel_model_qwen4_ext::{GdnCoreArgs, PleEmbeddedArgs, PleForwardArgs, Qwen4Ops};

use crate::dtype::encode_u32;
use crate::golden_qwen4::{self, GdnGolden, PleGolden};
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32, prepare_host_weight,
    representable_values, sync, upload_bytes, upload_f32,
};

struct GdnWeights {
    conv_weight: Buffer,
    dt_bias: Buffer,
    a_log: Buffer,
    norm_weight: Buffer,
}

struct GdnCall<'a> {
    ops: &'a Qwen4Ops,
    ctx: &'a Context,
    stream: &'a Stream,
    dtype: u32,
    weights: &'a GdnWeights,
    conv_state: &'a Buffer,
    ssm_state: &'a Buffer,
    tokens: usize,
    qkv: &'a [f32],
    z: &'a [f32],
    b: &'a [f32],
    a: &'a [f32],
    seq_slots: &'a [u32],
    query_lens: &'a [u32],
    sigmoid_gate: bool,
    label: &'a str,
}

fn run_gdn_call(call: &GdnCall<'_>) -> Result<Vec<f32>, String> {
    let tokens = call.tokens as u64;
    let qkv_buffer = upload_f32(call.ctx, call.stream, call.qkv, call.dtype)?;
    let z_buffer = upload_f32(call.ctx, call.stream, call.z, call.dtype)?;
    let b_buffer = upload_f32(call.ctx, call.stream, call.b, call.dtype)?;
    let a_buffer = upload_f32(call.ctx, call.stream, call.a, call.dtype)?;
    let seq_slots_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.seq_slots))?;
    let query_lens_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.query_lens))?;
    let out_buffer = allocate(call.ctx, allocation_bytes(&[tokens, 4], call.dtype)?)?;
    {
        let qkv_view = dense_view(&qkv_buffer, call.dtype, &[tokens, 8])?;
        let z_view = dense_view(&z_buffer, call.dtype, &[tokens, 4])?;
        let b_view = dense_view(&b_buffer, call.dtype, &[tokens, 2])?;
        let a_view = dense_view(&a_buffer, call.dtype, &[tokens, 2])?;
        let conv_weight_view = dense_view(&call.weights.conv_weight, call.dtype, &[8, 2])?;
        let dt_bias_view = dense_view(&call.weights.dt_bias, KESTREL_DTYPE_F32, &[2])?;
        let a_log_view = dense_view(&call.weights.a_log, KESTREL_DTYPE_F32, &[2])?;
        let norm_weight_view = dense_view(&call.weights.norm_weight, call.dtype, &[2])?;
        let out_view = dense_view(&out_buffer, call.dtype, &[tokens, 4])?;
        let conv_state_view = dense_view(call.conv_state, call.dtype, &[1, 8, 1])?;
        let ssm_state_view = dense_view(call.ssm_state, KESTREL_DTYPE_F32, &[1, 2, 2, 2])?;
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
            .gdn_core(
                call.ctx,
                call.stream,
                &GdnCoreArgs {
                    qkv: qkv_view,
                    z: z_view,
                    b: b_view,
                    a: a_view,
                    conv_weight: conv_weight_view,
                    dt_bias: dt_bias_view,
                    a_log: a_log_view,
                    norm_weight: norm_weight_view,
                    out: out_view,
                    conv_state: conv_state_view,
                    ssm_state: ssm_state_view,
                    seq_slots: seq_slots_view,
                    query_lens: query_lens_view,
                    rms_eps: 1e-5,
                    l2norm_eps: 1e-5,
                    num_k_heads: 1,
                    num_v_heads: 2,
                    key_head_dim: 2,
                    value_head_dim: 2,
                    conv_kernel: 2,
                    sigmoid_gate: call.sigmoid_gate,
                },
            )
            .map_err(|error| format!("{} gdn_core failed: {error}", call.label))?;
    }
    sync(call.stream)?;
    download_f32(call.ctx, call.stream, &out_buffer, call.dtype)
}

pub(crate) fn verify_gdn(
    ops: &Qwen4Ops,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let conv_weight_values = representable_values(28, 16);
    let dt_bias_values = [-0.5f32, 0.25];
    let a_log_values = [0.25f32, -0.25];
    let norm_weight_values = [1.0f32, 1.5];
    let weights = GdnWeights {
        conv_weight: upload_f32(ctx, stream, &conv_weight_values, dtype)?,
        dt_bias: upload_f32(ctx, stream, &dt_bias_values, KESTREL_DTYPE_F32)?,
        a_log: upload_f32(ctx, stream, &a_log_values, KESTREL_DTYPE_F32)?,
        norm_weight: upload_f32(ctx, stream, &norm_weight_values, dtype)?,
    };
    let conv_initial = representable_values(19, 8);
    let ssm_initial = representable_values(20, 8);
    let conv_state_buffer = upload_f32(ctx, stream, &conv_initial, dtype)?;
    let ssm_state_buffer = upload_f32(ctx, stream, &ssm_initial, KESTREL_DTYPE_F32)?;
    let mut golden_conv: Vec<f64> = conv_initial.iter().map(|&value| value as f64).collect();
    let mut golden_ssm: Vec<f64> = ssm_initial.iter().map(|&value| value as f64).collect();

    let prefill_qkv = representable_values(21, 16);
    let prefill_z = representable_values(22, 8);
    let prefill_b = representable_values(23, 4);
    let prefill_a = representable_values(24, 4);
    let prefill_slots = [0u32];
    let prefill_lens = [2u32];
    let expected_prefill = golden_qwen4::gdn_core(
        &GdnGolden {
            qkv: &prefill_qkv,
            z: &prefill_z,
            b: &prefill_b,
            a: &prefill_a,
            conv_weight: &conv_weight_values,
            dt_bias: &dt_bias_values,
            a_log: &a_log_values,
            norm_weight: &norm_weight_values,
            seq_slots: &prefill_slots,
            query_lens: &prefill_lens,
            num_slots: 1,
            num_k_heads: 1,
            num_v_heads: 2,
            key_head_dim: 2,
            value_head_dim: 2,
            conv_kernel: 2,
            rms_eps: 1e-5,
            l2norm_eps: 1e-5,
            sigmoid_gate: true,
        },
        &mut golden_conv,
        &mut golden_ssm,
    )?;
    let actual_prefill = run_gdn_call(&GdnCall {
        ops,
        ctx,
        stream,
        dtype,
        weights: &weights,
        conv_state: &conv_state_buffer,
        ssm_state: &ssm_state_buffer,
        tokens: 2,
        qkv: &prefill_qkv,
        z: &prefill_z,
        b: &prefill_b,
        a: &prefill_a,
        seq_slots: &prefill_slots,
        query_lens: &prefill_lens,
        sigmoid_gate: true,
        label: "prefill",
    })?;
    compare_close(
        &actual_prefill,
        &expected_prefill,
        dtype,
        "gdn_core prefill out",
    )?;
    let actual_conv = download_f32(ctx, stream, &conv_state_buffer, dtype)?;
    compare_close(
        &actual_conv,
        &golden_conv,
        dtype,
        "gdn_core prefill conv_state",
    )?;
    let actual_ssm = download_f32(ctx, stream, &ssm_state_buffer, KESTREL_DTYPE_F32)?;
    compare_close(
        &actual_ssm,
        &golden_ssm,
        KESTREL_DTYPE_F32,
        "gdn_core prefill ssm_state",
    )?;

    let decode_qkv = representable_values(25, 8);
    let decode_z = representable_values(26, 4);
    let decode_b = representable_values(27, 2);
    let decode_a = representable_values(29, 2);
    let decode_slots = [0u32];
    let decode_lens = [1u32];
    let expected_decode = golden_qwen4::gdn_core(
        &GdnGolden {
            qkv: &decode_qkv,
            z: &decode_z,
            b: &decode_b,
            a: &decode_a,
            conv_weight: &conv_weight_values,
            dt_bias: &dt_bias_values,
            a_log: &a_log_values,
            norm_weight: &norm_weight_values,
            seq_slots: &decode_slots,
            query_lens: &decode_lens,
            num_slots: 1,
            num_k_heads: 1,
            num_v_heads: 2,
            key_head_dim: 2,
            value_head_dim: 2,
            conv_kernel: 2,
            rms_eps: 1e-5,
            l2norm_eps: 1e-5,
            sigmoid_gate: false,
        },
        &mut golden_conv,
        &mut golden_ssm,
    )?;
    let actual_decode = run_gdn_call(&GdnCall {
        ops,
        ctx,
        stream,
        dtype,
        weights: &weights,
        conv_state: &conv_state_buffer,
        ssm_state: &ssm_state_buffer,
        tokens: 1,
        qkv: &decode_qkv,
        z: &decode_z,
        b: &decode_b,
        a: &decode_a,
        seq_slots: &decode_slots,
        query_lens: &decode_lens,
        sigmoid_gate: false,
        label: "decode",
    })?;
    compare_close(
        &actual_decode,
        &expected_decode,
        dtype,
        "gdn_core decode out",
    )?;
    let actual_conv = download_f32(ctx, stream, &conv_state_buffer, dtype)?;
    compare_close(
        &actual_conv,
        &golden_conv,
        dtype,
        "gdn_core decode conv_state",
    )?;
    let actual_ssm = download_f32(ctx, stream, &ssm_state_buffer, KESTREL_DTYPE_F32)?;
    compare_close(
        &actual_ssm,
        &golden_ssm,
        KESTREL_DTYPE_F32,
        "gdn_core decode ssm_state",
    )
}

struct PleWeights {
    key: PreparedWeight,
    value: PreparedWeight,
    table: PreparedWeight,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv_weight: Buffer,
}

struct PleCall<'a> {
    ops: &'a Qwen4Ops,
    ctx: &'a Context,
    stream: &'a Stream,
    dtype: u32,
    weights: &'a PleWeights,
    conv_state: &'a Buffer,
    tokens: usize,
    hyper: &'a [f32],
    ngram_rows: &'a [u32],
    seq_slots: &'a [u32],
    query_lens: &'a [u32],
    in_place: bool,
    label: &'a str,
}

fn run_ple_call(call: &PleCall<'_>) -> Result<Vec<f32>, String> {
    let tokens = call.tokens as u64;
    let hyper_buffer = upload_f32(call.ctx, call.stream, call.hyper, call.dtype)?;
    let out_buffer = if call.in_place {
        None
    } else {
        Some(allocate(
            call.ctx,
            allocation_bytes(&[tokens, 2], call.dtype)?,
        )?)
    };
    let ngram_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.ngram_rows))?;
    let seq_slots_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.seq_slots))?;
    let query_lens_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.query_lens))?;
    {
        let hyper_view = dense_view(&hyper_buffer, call.dtype, &[tokens, 2])?;
        let out_target = match out_buffer.as_ref() {
            Some(buffer) => buffer,
            None => &hyper_buffer,
        };
        let out_view = dense_view(out_target, call.dtype, &[tokens, 2])?;
        let ngram_view = dense_view(&ngram_buffer, KESTREL_DTYPE_UINT32, &[tokens, 1])?;
        let norm_key_view = dense_view(&call.weights.norm_key, call.dtype, &[2])?;
        let norm_query_view = dense_view(&call.weights.norm_query, call.dtype, &[2])?;
        let norm_conv_view = dense_view(&call.weights.norm_conv, call.dtype, &[2])?;
        let conv_weight_view = dense_view(&call.weights.conv_weight, call.dtype, &[2, 2])?;
        let conv_state_view = dense_view(call.conv_state, call.dtype, &[1, 2, 1])?;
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
            .ple_forward(
                call.ctx,
                call.stream,
                &PleForwardArgs {
                    hyper: hyper_view,
                    ngram_rows: ngram_view,
                    key_weight: &call.weights.key,
                    value_weight: &call.weights.value,
                    table_weight: &call.weights.table,
                    norm_key: norm_key_view,
                    norm_query: norm_query_view,
                    norm_conv: norm_conv_view,
                    conv_weight: conv_weight_view,
                    out: out_view,
                    conv_state: conv_state_view,
                    seq_slots: seq_slots_view,
                    query_lens: query_lens_view,
                    eps: 1e-5,
                    hc_count: 1,
                    hidden_size: 2,
                    ngram_heads: 1,
                    head_dim_per_ngram: 1,
                    ple_conv_kernel: 2,
                    conv_dilation: 1,
                },
            )
            .map_err(|error| format!("{} ple_forward failed: {error}", call.label))?;
    }
    sync(call.stream)?;
    let target = match out_buffer.as_ref() {
        Some(buffer) => buffer,
        None => &hyper_buffer,
    };
    download_f32(call.ctx, call.stream, target, call.dtype)
}

struct PleEmbeddedCall<'a> {
    ops: &'a Qwen4Ops,
    ctx: &'a Context,
    stream: &'a Stream,
    dtype: u32,
    weights: &'a PleWeights,
    conv_state: &'a Buffer,
    tokens: usize,
    hyper: &'a [f32],
    embeddings: &'a [f32],
    seq_slots: &'a [u32],
    query_lens: &'a [u32],
    in_place: bool,
    label: &'a str,
}

fn run_ple_embedded_call(call: &PleEmbeddedCall<'_>) -> Result<Vec<f32>, String> {
    let tokens = call.tokens as u64;
    let hyper_buffer = upload_f32(call.ctx, call.stream, call.hyper, call.dtype)?;
    let out_buffer = if call.in_place {
        None
    } else {
        Some(allocate(
            call.ctx,
            allocation_bytes(&[tokens, 2], call.dtype)?,
        )?)
    };
    let embeddings_buffer = upload_f32(call.ctx, call.stream, call.embeddings, call.dtype)?;
    let seq_slots_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.seq_slots))?;
    let query_lens_buffer = upload_bytes(call.ctx, call.stream, &encode_u32(call.query_lens))?;
    {
        let hyper_view = dense_view(&hyper_buffer, call.dtype, &[tokens, 2])?;
        let target = out_buffer.as_ref().unwrap_or(&hyper_buffer);
        let out_view = dense_view(target, call.dtype, &[tokens, 2])?;
        let embeddings_view = dense_view(&embeddings_buffer, call.dtype, &[tokens, 1])?;
        let norm_key_view = dense_view(&call.weights.norm_key, call.dtype, &[2])?;
        let norm_query_view = dense_view(&call.weights.norm_query, call.dtype, &[2])?;
        let norm_conv_view = dense_view(&call.weights.norm_conv, call.dtype, &[2])?;
        let conv_weight_view = dense_view(&call.weights.conv_weight, call.dtype, &[2, 2])?;
        let conv_state_view = dense_view(call.conv_state, call.dtype, &[1, 2, 1])?;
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
                    key_weight: &call.weights.key,
                    value_weight: &call.weights.value,
                    norm_key: norm_key_view,
                    norm_query: norm_query_view,
                    norm_conv: norm_conv_view,
                    conv_weight: conv_weight_view,
                    out: out_view,
                    conv_state: conv_state_view,
                    seq_slots: seq_slots_view,
                    query_lens: query_lens_view,
                    eps: 1e-5,
                    hc_count: 1,
                    hidden_size: 2,
                    ple_embed_dim: 1,
                    ple_conv_kernel: 2,
                    conv_dilation: 1,
                },
            )
            .map_err(|error| format!("{} ple_forward_embedded failed: {error}", call.label))?;
    }
    sync(call.stream)?;
    let target = match out_buffer.as_ref() {
        Some(buffer) => buffer,
        None => &hyper_buffer,
    };
    download_f32(call.ctx, call.stream, target, call.dtype)
}

fn gather_table_embeddings(
    table: &[f32],
    ngrams: &[u32],
    embed_dim: usize,
) -> Result<Vec<f32>, String> {
    if embed_dim == 0 {
        return Err(String::from(
            "gather_table_embeddings: embed_dim must be non-zero",
        ));
    }
    let mut out = Vec::with_capacity(ngrams.len() * embed_dim);
    for &row in ngrams {
        let start = usize::try_from(row)
            .map_err(|_| format!("gather_table_embeddings: row {row} exceeds usize"))?
            .checked_mul(embed_dim)
            .ok_or_else(|| String::from("gather_table_embeddings: row offset overflows"))?;
        let end = start
            .checked_add(embed_dim)
            .ok_or_else(|| String::from("gather_table_embeddings: row end overflows"))?;
        out.extend_from_slice(
            table
                .get(start..end)
                .ok_or_else(|| format!("gather_table_embeddings: row {row} out of range"))?,
        );
    }
    Ok(out)
}

pub(crate) fn verify_ple(
    ops: &Qwen4Ops,
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<(), String> {
    let table_values = [0.5f32, -1.0, 1.5, -0.25];
    let key_values = representable_values(30, 2);
    let value_values = representable_values(31, 2);
    let norm_key_values = representable_values(32, 2);
    let norm_query_values = representable_values(33, 2);
    let norm_conv_values = representable_values(34, 2);
    let conv_weight_values = representable_values(35, 4);
    let weights = PleWeights {
        key: prepare_host_weight(ctx, dtype, &[2, 1], &key_values)?,
        value: prepare_host_weight(ctx, dtype, &[2, 1], &value_values)?,
        table: prepare_host_weight(ctx, dtype, &[4, 1], &table_values)?,
        norm_key: upload_f32(ctx, stream, &norm_key_values, dtype)?,
        norm_query: upload_f32(ctx, stream, &norm_query_values, dtype)?,
        norm_conv: upload_f32(ctx, stream, &norm_conv_values, dtype)?,
        conv_weight: upload_f32(ctx, stream, &conv_weight_values, dtype)?,
    };
    let conv_initial = [0.0f32, 0.0];
    let conv_state_buffer = upload_f32(ctx, stream, &conv_initial, dtype)?;
    let mut golden_conv: Vec<f64> = conv_initial.iter().map(|&value| value as f64).collect();

    let prefill_hyper = representable_values(36, 4);
    let prefill_ngrams = [1u32, 3u32];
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
            hc: 1,
            hidden: 2,
            ngram_heads: 1,
            head_dim: 1,
            kernel: 2,
            dilation: 1,
            eps: 1e-5,
        },
        &mut golden_conv,
    )?;
    let expected_prefill_state = golden_conv.clone();
    let actual_prefill = run_ple_call(&PleCall {
        ops,
        ctx,
        stream,
        dtype,
        weights: &weights,
        conv_state: &conv_state_buffer,
        tokens: 2,
        hyper: &prefill_hyper,
        ngram_rows: &prefill_ngrams,
        seq_slots: &prefill_slots,
        query_lens: &prefill_lens,
        in_place: false,
        label: "prefill",
    })?;
    compare_close(
        &actual_prefill,
        &expected_prefill,
        dtype,
        "ple_forward prefill out",
    )?;
    let actual_conv = download_f32(ctx, stream, &conv_state_buffer, dtype)?;
    compare_close(
        &actual_conv,
        &golden_conv,
        dtype,
        "ple_forward prefill conv_state",
    )?;

    let decode_hyper = representable_values(37, 2);
    let decode_ngrams = [0u32];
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
            hc: 1,
            hidden: 2,
            ngram_heads: 1,
            head_dim: 1,
            kernel: 2,
            dilation: 1,
            eps: 1e-5,
        },
        &mut golden_conv,
    )?;
    let expected_decode_state = golden_conv.clone();
    let actual_decode = run_ple_call(&PleCall {
        ops,
        ctx,
        stream,
        dtype,
        weights: &weights,
        conv_state: &conv_state_buffer,
        tokens: 1,
        hyper: &decode_hyper,
        ngram_rows: &decode_ngrams,
        seq_slots: &decode_slots,
        query_lens: &decode_lens,
        in_place: true,
        label: "decode",
    })?;
    compare_close(
        &actual_decode,
        &expected_decode,
        dtype,
        "ple_forward decode out",
    )?;
    let actual_conv = download_f32(ctx, stream, &conv_state_buffer, dtype)?;
    compare_close(
        &actual_conv,
        &golden_conv,
        dtype,
        "ple_forward decode conv_state",
    )?;

    let prefill_embeddings = gather_table_embeddings(&table_values, &prefill_ngrams, 1)?;
    let decode_embeddings = gather_table_embeddings(&table_values, &decode_ngrams, 1)?;
    let embedded_state_buffer = upload_f32(ctx, stream, &conv_initial, dtype)?;
    let embedded_prefill = run_ple_embedded_call(&PleEmbeddedCall {
        ops,
        ctx,
        stream,
        dtype,
        weights: &weights,
        conv_state: &embedded_state_buffer,
        tokens: 2,
        hyper: &prefill_hyper,
        embeddings: &prefill_embeddings,
        seq_slots: &prefill_slots,
        query_lens: &prefill_lens,
        in_place: false,
        label: "prefill",
    })?;
    compare_close(
        &embedded_prefill,
        &expected_prefill,
        dtype,
        "ple_forward_embedded prefill out",
    )?;
    let forward_prefill: Vec<f64> = actual_prefill.iter().map(|&value| value as f64).collect();
    compare_close(
        &embedded_prefill,
        &forward_prefill,
        dtype,
        "ple_forward_embedded vs ple_forward prefill",
    )?;
    let embedded_conv = download_f32(ctx, stream, &embedded_state_buffer, dtype)?;
    compare_close(
        &embedded_conv,
        &expected_prefill_state,
        dtype,
        "ple_forward_embedded prefill conv_state",
    )?;
    let embedded_decode = run_ple_embedded_call(&PleEmbeddedCall {
        ops,
        ctx,
        stream,
        dtype,
        weights: &weights,
        conv_state: &embedded_state_buffer,
        tokens: 1,
        hyper: &decode_hyper,
        embeddings: &decode_embeddings,
        seq_slots: &decode_slots,
        query_lens: &decode_lens,
        in_place: true,
        label: "decode",
    })?;
    compare_close(
        &embedded_decode,
        &expected_decode,
        dtype,
        "ple_forward_embedded decode out",
    )?;
    let forward_decode: Vec<f64> = actual_decode.iter().map(|&value| value as f64).collect();
    compare_close(
        &embedded_decode,
        &forward_decode,
        dtype,
        "ple_forward_embedded vs ple_forward decode",
    )?;
    let embedded_conv = download_f32(ctx, stream, &embedded_state_buffer, dtype)?;
    compare_close(
        &embedded_conv,
        &expected_decode_state,
        dtype,
        "ple_forward_embedded decode conv_state",
    )
}
