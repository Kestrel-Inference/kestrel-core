// SPDX-License-Identifier: Apache-2.0

mod common;

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::*;

use common::Symbols;

const DT: u32 = KESTREL_DTYPE_F32;

macro_rules! bytes_fn {
    ($name:ident, $ty:ty) => {
        fn $name(values: &[$ty]) -> Vec<u8> {
            values.iter().flat_map(|v| v.to_ne_bytes()).collect()
        }
    };
}
bytes_fn!(f32_bytes, f32);
bytes_fn!(u32_bytes, u32);
bytes_fn!(i32_bytes, i32);

macro_rules! args {
    ($ty:ident; $($field:ident = $value:expr);* $(;)?) => {{
        let mut a = $ty::new();
        $(a.$field = $value;)*
        a
    }};
}
macro_rules! scene_struct {
    ($($field:ident),* $(,)?) => { struct Scene { $($field: *mut KestrelBuffer),* } };
}
macro_rules! scene_init {
    ($($field:ident => $value:expr),* $(,)?) => { Scene { $($field: $value),* } };
}
macro_rules! wr {
    ($api:expr, $stream:expr; $($buffer:expr => $bytes:expr),* $(,)?) => {
        $(write($api, $stream, $buffer, &$bytes);)*
    };
}
macro_rules! snaps {
    ($api:expr, $stream:expr; $($name:expr => ($buffer:expr, $len:expr, $float:expr)),* $(,)?) => {{
        vec![$(($name, read_bytes($api, $stream, $buffer, $len), $float)),*]
    }};
}

fn view(buffer: *mut KestrelBuffer, dtype: u32, shape: &[u64]) -> KestrelTensorView {
    let mut out = empty_tensor_view();
    out.dtype = dtype;
    out.quant = quant_schema_plain(dtype);
    out.buffer = buffer;
    out.rank = shape.len() as u32;
    let mut strides = [0u64; KESTREL_MAX_TENSOR_RANK as usize];
    let mut acc = 1u64;
    for index in (0..shape.len()).rev() {
        strides[index] = acc;
        acc *= shape[index];
    }
    out.shape[..shape.len()].copy_from_slice(shape);
    out.strides[..shape.len()].copy_from_slice(&strides[..shape.len()]);
    out
}

fn pattern_f32(seed: u32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let raw = (seed.wrapping_mul(41).wrapping_add(i as u32 * 7)) % 19;
            raw as f32 * 0.125 - 1.0
        })
        .collect()
}

fn alloc(
    api: &KestrelBackendApi,
    context: *mut KestrelContext,
    bytes: u64,
    buffers: &mut Vec<*mut KestrelBuffer>,
) -> *mut KestrelBuffer {
    let mut buffer = ptr::null_mut();
    ok("buffer_alloc", unsafe {
        api.buffer_alloc.expect("buffer_alloc")(context, bytes, &mut buffer)
    });
    buffers.push(buffer);
    buffer
}

fn write(
    api: &KestrelBackendApi,
    stream: *mut KestrelStream,
    buffer: *mut KestrelBuffer,
    bytes: &[u8],
) {
    if bytes.is_empty() {
        return;
    }
    ok("copy_h2d", unsafe {
        api.copy_h2d.expect("copy_h2d")(
            stream,
            bytes.as_ptr().cast(),
            buffer,
            0,
            bytes.len() as u64,
        )
    });
}

fn read_bytes(
    api: &KestrelBackendApi,
    stream: *mut KestrelStream,
    buffer: *mut KestrelBuffer,
    len: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; len];
    ok("copy_d2h", unsafe {
        api.copy_d2h.expect("copy_d2h")(stream, buffer, 0, out.as_mut_ptr().cast(), len as u64)
    });
    out
}

fn prepare_dense(
    api: &KestrelBackendApi,
    context: *mut KestrelContext,
    values: &[f32],
    rows: u64,
    cols: u64,
    weights: &mut Vec<*mut KestrelPreparedWeight>,
) -> *mut KestrelPreparedWeight {
    let mut weight = empty_weight_view();
    weight.dtype = DT;
    weight.quant = quant_schema_plain(DT);
    weight.rank = 2;
    weight.shape[0] = rows;
    weight.shape[1] = cols;
    weight.strides[0] = cols;
    weight.strides[1] = 1;
    let mut source = empty_data_source();
    source.kind = KESTREL_SOURCE_HOST;
    source.host_data = values.as_ptr().cast();
    source.host_bytes = (values.len() * 4) as u64;
    weight.data = source;
    let mut out = ptr::null_mut();
    ok("prepare_weight", unsafe {
        api.prepare_weight.expect("prepare_weight")(context, &weight, &mut out)
    });
    weights.push(out);
    out
}

fn ok(label: &str, status: KestrelStatus) {
    assert_eq!(status, KESTREL_OK, "{label} failed with status {status}");
}

struct Weights {
    emb: *mut KestrelPreparedWeight,
    gemm: *mut KestrelPreparedWeight,
    hc_down: *mut KestrelPreparedWeight,
    hc_up: *mut KestrelPreparedWeight,
    hc_inject: *mut KestrelPreparedWeight,
    ple_key: *mut KestrelPreparedWeight,
    ple_value: *mut KestrelPreparedWeight,
    ple_table: *mut KestrelPreparedWeight,
    moe_router: *mut KestrelPreparedWeight,
    moe_gate_up: [*mut KestrelPreparedWeight; 2],
    moe_down: [*mut KestrelPreparedWeight; 2],
    moe2_router: *mut KestrelPreparedWeight,
    moe2_gate_up: [*mut KestrelPreparedWeight; 2],
    moe2_down: [*mut KestrelPreparedWeight; 2],
}

scene_struct!(
    token_ids,
    positions,
    slot_mapping,
    paged_block_table,
    seq_lens,
    query_lens,
    seq_slots,
    qsa_block_table,
    emb_out,
    rms_out,
    q_buf,
    k_buf,
    v_buf,
    k_cache,
    v_cache,
    attn_out,
    gemm_out,
    add_out,
    silu_in,
    silu_out,
    hc_input,
    hc_mixed,
    hc_inject_out,
    hc_post_out,
    gdn_qkv,
    gdn_z,
    gdn_b,
    gdn_a,
    gdn_out,
    gdn_conv_state,
    gdn_ssm_state,
    ple_hyper,
    ple_embeddings,
    ple_out,
    ple_conv_state,
    ple_ngram_rows,
    ple_table_out,
    ple_table_conv_state,
    qsa_q,
    qsa_k_raw,
    qsa_pooled,
    qsa_tail,
    qsa_tail_pos,
    qsa_selected,
    qsa_k_cache,
    qsa_v_cache,
    qsa_attn_out,
    moe_hidden,
    moe_route_idx,
    moe_route_prob,
    moe_out,
    moe_out2,
    rms_weight,
    hc_norm,
    gdn_conv_weight,
    gdn_dt_bias,
    gdn_a_log,
    gdn_norm_weight,
    ple_norm_key,
    ple_norm_query,
    ple_norm_conv,
    ple_conv_weight,
    rope_cache,
    qsa_cache,
    qsa_k_norm,
);

fn emb_args(s: &Scene, w: &Weights) -> KestrelEmbeddingArgs {
    args!(KestrelEmbeddingArgs; weight = w.emb; token_ids = view(s.token_ids, KESTREL_DTYPE_UINT32, &[1]); out = view(s.emb_out, DT, &[1, 8]))
}
fn rope_args(s: &Scene) -> KestrelRopeArgs {
    args!(KestrelRopeArgs; q = view(s.q_buf, DT, &[1, 2, 4]); k = view(s.k_buf, DT, &[1, 1, 4]); positions = view(s.positions, KESTREL_DTYPE_UINT32, &[1]); cos_sin_cache = view(s.rope_cache, DT, &[16, 4]); rotary_dim = 4)
}
fn kv_args(s: &Scene) -> KestrelKvWriteArgs {
    args!(KestrelKvWriteArgs; k_cache = view(s.k_cache, DT, &[4, 4, 1, 4]); v_cache = view(s.v_cache, DT, &[4, 4, 1, 4]); k = view(s.k_buf, DT, &[1, 1, 4]); v = view(s.v_buf, DT, &[1, 1, 4]); slot_mapping = view(s.slot_mapping, KESTREL_DTYPE_INT32, &[1]))
}
fn attn_args(s: &Scene) -> KestrelAttentionArgs {
    args!(KestrelAttentionArgs; flags = KESTREL_ATTENTION_FLAG_CAUSAL; q = view(s.q_buf, DT, &[1, 2, 4]); k_cache = view(s.k_cache, DT, &[4, 4, 1, 4]); v_cache = view(s.v_cache, DT, &[4, 4, 1, 4]); out = view(s.attn_out, DT, &[1, 2, 4]); block_table = view(s.paged_block_table, KESTREL_DTYPE_INT32, &[1, 2]); seq_lens = view(s.seq_lens, KESTREL_DTYPE_UINT32, &[1]); softmax_scale = 0.5; num_q_heads = 2; num_kv_heads = 1; head_dim = 4; block_size = 4)
}
fn gdn_args(s: &Scene) -> KestrelGdnCoreArgs {
    args!(KestrelGdnCoreArgs; flags = KESTREL_GDN_FLAG_SIGMOID_GATE; qkv = view(s.gdn_qkv, DT, &[1, 8]); z = view(s.gdn_z, DT, &[1, 4]); b = view(s.gdn_b, DT, &[1, 2]); a = view(s.gdn_a, DT, &[1, 2]); conv_weight = view(s.gdn_conv_weight, DT, &[8, 2]); dt_bias = view(s.gdn_dt_bias, DT, &[2]); a_log = view(s.gdn_a_log, DT, &[2]); norm_weight = view(s.gdn_norm_weight, DT, &[2]); out = view(s.gdn_out, DT, &[1, 4]); conv_state = view(s.gdn_conv_state, DT, &[2, 8, 1]); ssm_state = view(s.gdn_ssm_state, DT, &[2, 2, 2, 2]); seq_slots = view(s.seq_slots, KESTREL_DTYPE_UINT32, &[1]); query_lens = view(s.query_lens, KESTREL_DTYPE_UINT32, &[1]); rms_eps = 1e-5; l2norm_eps = 1e-5; num_k_heads = 1; num_v_heads = 2; key_head_dim = 2; value_head_dim = 2; conv_kernel = 2)
}
fn ple_emb_args(s: &Scene, w: &Weights) -> KestrelPleEmbeddedArgs {
    args!(KestrelPleEmbeddedArgs; hyper = view(s.ple_hyper, DT, &[1, 2]); embeddings = view(s.ple_embeddings, DT, &[1, 1]); key_weight = w.ple_key; value_weight = w.ple_value; norm_key = view(s.ple_norm_key, DT, &[2]); norm_query = view(s.ple_norm_query, DT, &[2]); norm_conv = view(s.ple_norm_conv, DT, &[2]); conv_weight = view(s.ple_conv_weight, DT, &[2, 2]); out = view(s.ple_out, DT, &[1, 2]); conv_state = view(s.ple_conv_state, DT, &[2, 2, 1]); seq_slots = view(s.seq_slots, KESTREL_DTYPE_UINT32, &[1]); query_lens = view(s.query_lens, KESTREL_DTYPE_UINT32, &[1]); eps = 1e-5; hc_count = 1; hidden_size = 2; ple_embed_dim = 1; ple_conv_kernel = 2; conv_dilation = 1)
}

impl Scene {
    fn reset_and_write(&self, api: &KestrelBackendApi, stream: *mut KestrelStream, case: usize) {
        let tokens = [3u32, 11, 5][case];
        let pos = [2u32, 7, 1][case];
        let slot = [5i32, 9, 12][case];
        let seq_len = [3u32, 6, 4][case];
        let seq_slot = [0u32, 1, 0][case];
        let paged_bt = [[2i32, 1], [0, 3], [3, 2]][case];
        let qsa_bt = [[1i32, 0, 2], [0, 3, 1], [2, 1, 0]][case];
        wr!(api, stream;
            self.token_ids => u32_bytes(&[tokens]), self.positions => u32_bytes(&[pos]),
            self.slot_mapping => i32_bytes(&[slot]), self.paged_block_table => i32_bytes(&paged_bt),
            self.seq_lens => u32_bytes(&[seq_len]), self.query_lens => u32_bytes(&[1]),
            self.seq_slots => u32_bytes(&[seq_slot]), self.qsa_block_table => i32_bytes(&qsa_bt));
        let c = case as u32;
        wr!(api, stream;
            self.q_buf => f32_bytes(&pattern_f32(10 + c, 8)), self.k_buf => f32_bytes(&pattern_f32(20 + c, 4)),
            self.v_buf => f32_bytes(&pattern_f32(30 + c, 4)), self.k_cache => f32_bytes(&pattern_f32(40 + c, 64)),
            self.v_cache => f32_bytes(&pattern_f32(50 + c, 64)), self.silu_in => f32_bytes(&pattern_f32(60 + c, 16)),
            self.hc_input => f32_bytes(&pattern_f32(70 + c, 4)), self.gdn_qkv => f32_bytes(&pattern_f32(80 + c, 8)),
            self.gdn_z => f32_bytes(&pattern_f32(90 + c, 4)), self.gdn_b => f32_bytes(&pattern_f32(100 + c, 2)),
            self.gdn_a => f32_bytes(&pattern_f32(110 + c, 2)), self.gdn_conv_state => f32_bytes(&pattern_f32(120 + c, 16)),
            self.gdn_ssm_state => f32_bytes(&pattern_f32(130 + c, 16)), self.ple_hyper => f32_bytes(&pattern_f32(140 + c, 2)),
            self.ple_embeddings => f32_bytes(&pattern_f32(150 + c, 1)), self.ple_conv_state => f32_bytes(&pattern_f32(160 + c, 4)),
            self.ple_ngram_rows => u32_bytes(&[c % 4]), self.ple_table_conv_state => f32_bytes(&pattern_f32(170 + c, 4)),
            self.qsa_q => f32_bytes(&pattern_f32(180 + c, 4)), self.qsa_k_raw => f32_bytes(&pattern_f32(190 + c, 2)),
            self.qsa_pooled => f32_bytes(&pattern_f32(200 + c, 16)), self.qsa_tail => f32_bytes(&pattern_f32(210 + c, 8)),
            self.qsa_tail_pos => u32_bytes(&[0, 0]), self.qsa_k_cache => f32_bytes(&pattern_f32(220 + c, 24)),
            self.qsa_v_cache => f32_bytes(&pattern_f32(230 + c, 24)), self.moe_hidden => f32_bytes(&pattern_f32(240 + c, 4)));
        let zf = |len: usize| f32_bytes(&vec![0.0f32; len]);
        let zi = |len: usize| i32_bytes(&vec![0i32; len]);
        let zu = |len: usize| u32_bytes(&vec![0u32; len]);
        wr!(api, stream;
            self.emb_out => zf(8), self.rms_out => zf(8), self.gemm_out => zf(8), self.add_out => zf(8),
            self.silu_out => zf(8), self.attn_out => zf(8), self.hc_mixed => zf(2), self.hc_inject_out => zf(2),
            self.hc_post_out => zf(4), self.gdn_out => zf(4), self.ple_out => zf(2), self.ple_table_out => zf(2),
            self.qsa_selected => zi(5), self.qsa_attn_out => zf(4), self.moe_route_idx => zu(1),
            self.moe_route_prob => zf(1), self.moe_out => zf(4), self.moe_out2 => zf(4));
    }

    fn write_constants(&self, api: &KestrelBackendApi, stream: *mut KestrelStream) {
        wr!(api, stream;
            self.rms_weight => f32_bytes(&pattern_f32(1, 8)), self.hc_norm => f32_bytes(&pattern_f32(2, 4)),
            self.gdn_conv_weight => f32_bytes(&pattern_f32(3, 16)), self.gdn_dt_bias => f32_bytes(&[-0.5, 0.25]),
            self.gdn_a_log => f32_bytes(&[0.25, -0.25]), self.gdn_norm_weight => f32_bytes(&[1.0, 1.5]),
            self.ple_norm_key => f32_bytes(&pattern_f32(4, 2)), self.ple_norm_query => f32_bytes(&pattern_f32(5, 2)),
            self.ple_norm_conv => f32_bytes(&pattern_f32(6, 2)), self.ple_conv_weight => f32_bytes(&pattern_f32(7, 4)),
            self.qsa_k_norm => f32_bytes(&[1.25, 0.75]));
        let mut rope = vec![0.0f32; 64];
        for pos in 0..16 {
            let angle = (pos + 1) as f32 * 0.25;
            rope[pos * 4] = angle.cos();
            rope[pos * 4 + 1] = (angle * 0.5).cos();
            rope[pos * 4 + 2] = angle.sin();
            rope[pos * 4 + 3] = (angle * 0.5).sin();
        }
        let mut qsa = vec![0.0f32; 16];
        for pos in 0..8 {
            let angle = (pos + 1) as f32 * 0.2;
            qsa[pos * 2] = angle.cos();
            qsa[pos * 2 + 1] = angle.sin();
        }
        wr!(api, stream; self.rope_cache => f32_bytes(&rope), self.qsa_cache => f32_bytes(&qsa));
    }

    fn snapshot(
        &self,
        api: &KestrelBackendApi,
        stream: *mut KestrelStream,
    ) -> Vec<(&'static str, Vec<u8>, bool)> {
        snaps!(api, stream;
            "emb_out" => (self.emb_out, 32, true), "rms_out" => (self.rms_out, 32, true),
            "rope_q" => (self.q_buf, 32, true), "rope_k" => (self.k_buf, 16, true),
            "gemm_out" => (self.gemm_out, 32, true), "add_out" => (self.add_out, 32, true),
            "silu_out" => (self.silu_out, 32, true), "k_cache" => (self.k_cache, 256, true),
            "v_cache" => (self.v_cache, 256, true), "attn_out" => (self.attn_out, 32, true),
            "hc_mixed" => (self.hc_mixed, 8, true), "hc_inject_out" => (self.hc_inject_out, 8, true),
            "hc_post_out" => (self.hc_post_out, 16, true), "gdn_out" => (self.gdn_out, 16, true),
            "gdn_conv_state" => (self.gdn_conv_state, 64, true), "gdn_ssm_state" => (self.gdn_ssm_state, 64, true),
            "ple_out" => (self.ple_out, 8, true), "ple_conv_state" => (self.ple_conv_state, 16, true),
            "ple_table_out" => (self.ple_table_out, 8, true), "ple_table_conv_state" => (self.ple_table_conv_state, 16, true),
            "qsa_selected" => (self.qsa_selected, 20, false), "qsa_pooled" => (self.qsa_pooled, 64, true),
            "qsa_tail" => (self.qsa_tail, 32, true), "qsa_tail_pos" => (self.qsa_tail_pos, 8, false),
            "qsa_attn_out" => (self.qsa_attn_out, 16, true), "moe_route_idx" => (self.moe_route_idx, 4, false),
            "moe_route_prob" => (self.moe_route_prob, 4, true), "moe_out" => (self.moe_out, 16, true),
            "moe_out2" => (self.moe_out2, 16, true))
    }
}

fn run_scene(
    api: &KestrelBackendApi,
    ops: &KestrelQwen4OpsExtensionV1,
    qsa: &KestrelQwen4QsaExtensionV1,
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    w: &Weights,
    s: &Scene,
) {
    let emb = emb_args(s, w);
    ok("embedding_lookup", unsafe {
        api.embedding_lookup.expect("embedding_lookup")(context, stream, &emb)
    });
    let rms = args!(KestrelRmsNormArgs; input = view(s.emb_out, DT, &[1, 8]); weight = view(s.rms_weight, DT, &[8]); out = view(s.rms_out, DT, &[1, 8]); eps = 1e-5);
    ok("rms_norm", unsafe {
        api.rms_norm.expect("rms_norm")(context, stream, &rms)
    });
    let rope = rope_args(s);
    ok("rope", unsafe {
        api.rope.expect("rope")(context, stream, &rope)
    });
    let gemm = args!(KestrelGemmArgs; a = view(s.rms_out, DT, &[1, 8]); weight = w.gemm; c = view(s.gemm_out, DT, &[1, 8]); alpha = 1.0; beta = 0.0);
    ok("gemm", unsafe {
        api.gemm.expect("gemm")(context, stream, &gemm)
    });
    let add = args!(KestrelAddArgs; a = view(s.gemm_out, DT, &[1, 8]); b = view(s.rms_out, DT, &[1, 8]); out = view(s.add_out, DT, &[1, 8]));
    ok("add", unsafe {
        api.add.expect("add")(context, stream, &add)
    });
    let silu = args!(KestrelSiluMulArgs; input = view(s.silu_in, DT, &[1, 16]); out = view(s.silu_out, DT, &[1, 8]));
    ok("silu_and_mul", unsafe {
        api.silu_and_mul.expect("silu_and_mul")(context, stream, &silu)
    });
    let kvw = kv_args(s);
    ok("kv_cache_write", unsafe {
        api.kv_cache_write.expect("kv_cache_write")(context, stream, &kvw)
    });
    let attn = attn_args(s);
    ok("paged_attention_decode", unsafe {
        api.paged_attention_decode.expect("paged_attention_decode")(context, stream, &attn)
    });
    let hc_pre = args!(KestrelHyperConnectionPreArgs; input = view(s.hc_input, DT, &[1, 4]); norm_weight = view(s.hc_norm, DT, &[4]); down_weight = w.hc_down; up_weight = w.hc_up; inject_weight = w.hc_inject; mixed_out = view(s.hc_mixed, DT, &[1, 2]); inject_out = view(s.hc_inject_out, DT, &[1, 2]); eps = 1e-5; hc_count = 2; hidden_size = 2; lowrank = 1);
    ok("hyper_connection_pre", unsafe {
        ops.hyper_connection_pre.expect("hyper_connection_pre")(context, stream, &hc_pre)
    });
    let hc_post = args!(KestrelHyperConnectionPostArgs; residual = view(s.hc_input, DT, &[1, 4]); block_out = view(s.hc_mixed, DT, &[1, 2]); inject_w = view(s.hc_inject_out, DT, &[1, 2]); out = view(s.hc_post_out, DT, &[1, 4]); hc_count = 2; hidden_size = 2);
    ok("hyper_connection_post", unsafe {
        ops.hyper_connection_post.expect("hyper_connection_post")(context, stream, &hc_post)
    });
    let gdn = gdn_args(s);
    ok("gdn_core", unsafe {
        ops.gdn_core.expect("gdn_core")(context, stream, &gdn)
    });
    let ple_emb = ple_emb_args(s, w);
    ok("ple_forward_embedded", unsafe {
        ops.ple_forward_embedded.expect("ple_forward_embedded")(context, stream, &ple_emb)
    });
    let ple = args!(KestrelPleForwardArgs; hyper = view(s.ple_hyper, DT, &[1, 2]); ngram_rows = view(s.ple_ngram_rows, KESTREL_DTYPE_UINT32, &[1, 1]); key_weight = w.ple_key; value_weight = w.ple_value; table_weight = w.ple_table; norm_key = view(s.ple_norm_key, DT, &[2]); norm_query = view(s.ple_norm_query, DT, &[2]); norm_conv = view(s.ple_norm_conv, DT, &[2]); conv_weight = view(s.ple_conv_weight, DT, &[2, 2]); out = view(s.ple_table_out, DT, &[1, 2]); conv_state = view(s.ple_table_conv_state, DT, &[2, 2, 1]); seq_slots = view(s.seq_slots, KESTREL_DTYPE_UINT32, &[1]); query_lens = view(s.query_lens, KESTREL_DTYPE_UINT32, &[1]); eps = 1e-5; hc_count = 1; hidden_size = 2; ngram_heads = 1; head_dim_per_ngram = 1; ple_conv_kernel = 2; conv_dilation = 1);
    ok("ple_forward", unsafe {
        ops.ple_forward.expect("ple_forward")(context, stream, &ple)
    });
    let indexer = args!(KestrelQsaIndexerArgs; q = view(s.qsa_q, DT, &[1, 2, 2]); k_raw = view(s.qsa_k_raw, DT, &[1, 1, 2]); k_norm = view(s.qsa_k_norm, DT, &[2]); positions = view(s.positions, KESTREL_DTYPE_UINT32, &[1]); cos_sin_cache = view(s.qsa_cache, DT, &[8, 2]); seq_slots = view(s.seq_slots, KESTREL_DTYPE_UINT32, &[1]); seq_lens = view(s.seq_lens, KESTREL_DTYPE_UINT32, &[1]); query_lens = view(s.query_lens, KESTREL_DTYPE_UINT32, &[1]); pooled_keys = view(s.qsa_pooled, DT, &[2, 4, 1, 2]); tail_keys = view(s.qsa_tail, DT, &[2, 2, 1, 2]); tail_group_start_pos = view(s.qsa_tail_pos, KESTREL_DTYPE_UINT32, &[2]); selected_out = view(s.qsa_selected, KESTREL_DTYPE_INT32, &[1, 5]); eps = 1e-5; rotary_dim = 2; num_heads = 2; kv_heads = 1; head_dim = 2; compress_ratio = 2; budget = 4);
    ok("qsa_indexer", unsafe {
        qsa.qsa_indexer.expect("qsa_indexer")(context, stream, &indexer)
    });
    let qsa_attn = args!(KestrelQsaAttentionArgs; q = view(s.qsa_q, DT, &[1, 2, 2]); k_cache = view(s.qsa_k_cache, DT, &[6, 2, 1, 2]); v_cache = view(s.qsa_v_cache, DT, &[6, 2, 1, 2]); out = view(s.qsa_attn_out, DT, &[1, 2, 2]); block_table = view(s.qsa_block_table, KESTREL_DTYPE_INT32, &[1, 3]); seq_lens = view(s.seq_lens, KESTREL_DTYPE_UINT32, &[1]); query_lens = view(s.query_lens, KESTREL_DTYPE_UINT32, &[1]); selected_indices = view(s.qsa_selected, KESTREL_DTYPE_INT32, &[1, 5]); softmax_scale = 0.5; num_q_heads = 2; num_kv_heads = 1; head_dim = 2; block_size = 2);
    ok("qsa_attention", unsafe {
        qsa.qsa_attention.expect("qsa_attention")(context, stream, &qsa_attn)
    });
    let route = args!(KestrelMoeRouteArgs; flags = KESTREL_MOE_FLAG_NORM_TOPK_PROB; hidden = view(s.moe_hidden, DT, &[1, 4]); router_weight = w.moe_router; selected_idx = view(s.moe_route_idx, KESTREL_DTYPE_UINT32, &[1, 1]); selected_prob = view(s.moe_route_prob, DT, &[1, 1]); num_experts = 2; top_k = 1; hidden_size = 4);
    ok("moe_route", unsafe {
        api.moe_route.expect("moe_route")(context, stream, &route)
    });
    let moe = args!(KestrelMoeForwardArgs; flags = KESTREL_MOE_FLAG_NORM_TOPK_PROB; hidden = view(s.moe_hidden, DT, &[1, 4]); out = view(s.moe_out, DT, &[1, 4]); router_weight = w.moe_router; expert_gate_up = w.moe_gate_up.as_ptr(); expert_down = w.moe_down.as_ptr(); num_experts = 2; top_k = 1; moe_intermediate_size = 2; hidden_size = 4);
    ok("moe_forward", unsafe {
        api.moe_forward.expect("moe_forward")(context, stream, &moe)
    });
    let moe2 = args!(KestrelMoeForwardArgs; flags = KESTREL_MOE_FLAG_NORM_TOPK_PROB; hidden = view(s.moe_hidden, DT, &[1, 4]); out = view(s.moe_out2, DT, &[1, 4]); router_weight = w.moe2_router; expert_gate_up = w.moe2_gate_up.as_ptr(); expert_down = w.moe2_down.as_ptr(); num_experts = 2; top_k = 1; moe_intermediate_size = 2; hidden_size = 4);
    ok("moe_forward_layer2", unsafe {
        api.moe_forward.expect("moe_forward")(context, stream, &moe2)
    });
}

#[test]
#[ignore = "requires built plugin cdylib with graph capture support"]
fn graph_ops_probe() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    let (plugin, api) = symbols.open_plugin(&info);
    assert_eq!(api.struct_size, KESTREL_BACKEND_API_SIZE);
    let (begin, end) = (
        api.stream_begin_capture.expect("begin"),
        api.stream_end_capture.expect("end"),
    );
    let (launch, destroy) = (
        api.graph_launch.expect("launch"),
        api.graph_destroy.expect("destroy"),
    );
    let ops_info = common::query_extension_info(
        &api,
        plugin,
        KESTREL_QWEN4_OPS_EXT_NAME,
        KESTREL_QWEN4_OPS_EXT_VERSION,
    )
    .expect("qwen4.ops");
    let qsa_info = common::query_extension_info(
        &api,
        plugin,
        KESTREL_QWEN4_QSA_EXT_NAME,
        KESTREL_QWEN4_QSA_EXT_VERSION,
    )
    .expect("qsa.ops");
    assert_eq!(ops_info.vtable_size, KESTREL_QWEN4_OPS_EXT_V1_SIZE);
    assert_eq!(qsa_info.vtable_size, KESTREL_QWEN4_QSA_EXT_V1_SIZE);
    assert_eq!(size_of::<KestrelQwen4OpsExtensionV1>() as u32, 48);
    assert_eq!(size_of::<KestrelQwen4QsaExtensionV1>() as u32, 24);
    let ops = unsafe { &*ops_info.vtable.cast::<KestrelQwen4OpsExtensionV1>() };
    let qsa = unsafe { &*qsa_info.vtable.cast::<KestrelQwen4QsaExtensionV1>() };
    let mut context = ptr::null_mut();
    ok("context_create", unsafe {
        api.context_create.expect("context_create")(plugin, 0, &mut context)
    });
    let mut stream = ptr::null_mut();
    let mut aux_stream = ptr::null_mut();
    ok("stream_create", unsafe {
        api.stream_create.expect("stream_create")(context, &mut stream)
    });
    ok("aux_stream_create", unsafe {
        api.stream_create.expect("stream_create")(context, &mut aux_stream)
    });

    let mut weights_list: Vec<*mut KestrelPreparedWeight> = Vec::new();
    let mut prep = |values: Vec<f32>, rows: u64, cols: u64| {
        prepare_dense(&api, context, &values, rows, cols, &mut weights_list)
    };
    let w = Weights {
        emb: prep(pattern_f32(300, 128), 16, 8),
        gemm: prep(pattern_f32(301, 64), 8, 8),
        hc_down: prep(pattern_f32(302, 4), 1, 4),
        hc_up: prep(pattern_f32(303, 4), 4, 1),
        hc_inject: prep(pattern_f32(304, 8), 2, 4),
        ple_key: prep(pattern_f32(305, 2), 2, 1),
        ple_value: prep(pattern_f32(306, 2), 2, 1),
        ple_table: prep(pattern_f32(307, 4), 4, 1),
        moe_router: prep(pattern_f32(308, 8), 2, 4),
        moe_gate_up: [
            prep(pattern_f32(309, 16), 4, 4),
            prep(pattern_f32(310, 16), 4, 4),
        ],
        moe_down: [
            prep(pattern_f32(311, 8), 4, 2),
            prep(pattern_f32(312, 8), 4, 2),
        ],
        moe2_router: prep(pattern_f32(313, 8), 2, 4),
        moe2_gate_up: [
            prep(pattern_f32(314, 16), 4, 4),
            prep(pattern_f32(315, 16), 4, 4),
        ],
        moe2_down: [
            prep(pattern_f32(316, 8), 4, 2),
            prep(pattern_f32(317, 8), 4, 2),
        ],
    };
    drop(prep);

    let mut buffers: Vec<*mut KestrelBuffer> = Vec::new();
    let mut b = |bytes: u64| alloc(&api, context, bytes, &mut buffers);
    let s = scene_init!(
        token_ids => b(4), positions => b(4), slot_mapping => b(4), paged_block_table => b(8),
        seq_lens => b(4), query_lens => b(4), seq_slots => b(4), qsa_block_table => b(12),
        emb_out => b(32), rms_out => b(32), q_buf => b(32), k_buf => b(16), v_buf => b(16),
        k_cache => b(256), v_cache => b(256), attn_out => b(32), gemm_out => b(32), add_out => b(32),
        silu_in => b(64), silu_out => b(32), hc_input => b(16), hc_mixed => b(8), hc_inject_out => b(8),
        hc_post_out => b(16), gdn_qkv => b(32), gdn_z => b(16), gdn_b => b(8), gdn_a => b(8),
        gdn_out => b(16), gdn_conv_state => b(64), gdn_ssm_state => b(64), ple_hyper => b(8),
        ple_embeddings => b(4), ple_out => b(8), ple_conv_state => b(16), ple_ngram_rows => b(4),
        ple_table_out => b(8), ple_table_conv_state => b(16), qsa_q => b(16), qsa_k_raw => b(8),
        qsa_pooled => b(64), qsa_tail => b(32), qsa_tail_pos => b(8), qsa_selected => b(20),
        qsa_k_cache => b(96), qsa_v_cache => b(96), qsa_attn_out => b(16), moe_hidden => b(16),
        moe_route_idx => b(4), moe_route_prob => b(4), moe_out => b(16), moe_out2 => b(16),
        rms_weight => b(32), hc_norm => b(16), gdn_conv_weight => b(64), gdn_dt_bias => b(8),
        gdn_a_log => b(8), gdn_norm_weight => b(8), ple_norm_key => b(8), ple_norm_query => b(8),
        ple_norm_conv => b(8), ple_conv_weight => b(16), rope_cache => b(256), qsa_cache => b(64),
        qsa_k_norm => b(8));
    drop(b);
    s.write_constants(&api, stream);
    let sync = || {
        ok("stream_sync", unsafe {
            api.stream_sync.expect("stream_sync")(stream)
        })
    };

    s.reset_and_write(&api, stream, 0);
    sync();
    run_scene(&api, ops, qsa, context, stream, &w, &s);
    sync();
    ok("begin_capture", unsafe { begin(context, stream) });
    run_scene(&api, ops, qsa, context, stream, &w, &s);
    let mut graph = ptr::null_mut();
    ok("end_capture", unsafe { end(context, stream, &mut graph) });
    assert!(!graph.is_null(), "end_capture returned null graph");
    println!(
        "captured ops: embedding_lookup rms_norm rope gemm add silu_and_mul kv_cache_write paged_attention_decode hyper_connection_pre hyper_connection_post gdn_core ple_forward_embedded ple_forward qsa_indexer qsa_attention moe_route moe_forward(x2)"
    );

    for case in 0..3 {
        s.reset_and_write(&api, stream, case);
        sync();
        run_scene(&api, ops, qsa, context, stream, &w, &s);
        sync();
        let reference = s.snapshot(&api, stream);
        s.reset_and_write(&api, stream, case);
        sync();
        ok("graph_launch", unsafe { launch(context, stream, graph) });
        sync();
        let actual = s.snapshot(&api, stream);
        assert_eq!(reference.len(), actual.len());
        for ((name, ref_bytes, is_float), (_, act_bytes, _)) in reference.iter().zip(actual.iter())
        {
            if *is_float {
                let decode = |bytes: &[u8]| -> Vec<f32> {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_ne_bytes(*c))
                        .collect()
                };
                let (refs, acts) = (decode(ref_bytes), decode(act_bytes));
                assert_eq!(refs.len(), acts.len());
                for (index, (&expected, &got)) in refs.iter().zip(acts.iter()).enumerate() {
                    let tolerance = 1e-4 + 1e-4 * expected.abs();
                    assert!(
                        (expected - got).abs() <= tolerance,
                        "case {case} {name}[{index}]: graph={got} reference={expected}"
                    );
                }
            } else {
                assert_eq!(act_bytes, ref_bytes, "case {case} {name} mismatch");
            }
        }
        println!("case {case}: graph replay matches non-graph reference across 29 buffers");
    }
    ok("destroy_main_graph", unsafe { destroy(graph) });

    let add = args!(KestrelAddArgs; a = view(s.gemm_out, DT, &[1, 8]); b = view(s.rms_out, DT, &[1, 8]); out = view(s.add_out, DT, &[1, 8]));
    let mut graph_a = ptr::null_mut();
    ok("begin_capture_reject", unsafe { begin(context, stream) });
    ok("capture_add", unsafe {
        api.add.expect("add")(context, stream, &add)
    });
    let host_copy = [0u8; 4];
    assert_eq!(
        unsafe {
            api.copy_h2d.expect("copy_h2d")(stream, host_copy.as_ptr().cast(), s.hc_input, 0, 4)
        },
        KESTREL_ERR_UNSUPPORTED,
        "copy_h2d during capture"
    );
    let temps = [1.0f32];
    let top_p = [1.0f32];
    let top_k = [4u32];
    let seeds = [7u64];
    let min_p = [0.0f32];
    let sample = args!(KestrelSampleArgs; logits = view(s.hc_input, DT, &[1, 4]); out_tokens = view(s.seq_slots, KESTREL_DTYPE_UINT32, &[1]); temperatures = temps.as_ptr(); top_p = top_p.as_ptr(); top_k = top_k.as_ptr(); seeds = seeds.as_ptr(); min_p = min_p.as_ptr(); num_rows = 1);
    assert_eq!(
        unsafe { api.sample.expect("sample")(context, stream, &sample) },
        KESTREL_ERR_UNSUPPORTED,
        "sample during capture"
    );
    ok("end_capture_reject", unsafe {
        end(context, stream, &mut graph_a)
    });
    assert!(!graph_a.is_null());
    ok("destroy_reject_graph", unsafe { destroy(graph_a) });

    s.reset_and_write(&api, stream, 0);
    let mut graph_b = ptr::null_mut();
    ok("begin_capture_ws", unsafe { begin(context, aux_stream) });
    ok("aux_add", unsafe {
        api.add.expect("add")(context, aux_stream, &add)
    });
    let attn = attn_args(&s);
    assert_eq!(
        unsafe {
            api.paged_attention_decode.expect("paged_attention_decode")(context, aux_stream, &attn)
        },
        KESTREL_ERR_UNSUPPORTED,
        "workspace grow during capture"
    );
    ok("end_capture_ws", unsafe {
        end(context, aux_stream, &mut graph_b)
    });
    assert!(!graph_b.is_null());
    ok("destroy_ws_graph", unsafe { destroy(graph_b) });

    wr!(&api, stream; s.token_ids => u32_bytes(&[16]), s.positions => u32_bytes(&[16]), s.slot_mapping => i32_bytes(&[16]), s.seq_slots => u32_bytes(&[2]));
    let emb = emb_args(&s, &w);
    assert_eq!(
        unsafe { api.embedding_lookup.expect("embedding_lookup")(context, stream, &emb) },
        KESTREL_ERR_INVALID_ARG,
        "token range"
    );
    let rope = rope_args(&s);
    assert_eq!(
        unsafe { api.rope.expect("rope")(context, stream, &rope) },
        KESTREL_ERR_INVALID_ARG,
        "position range"
    );
    let kvw = kv_args(&s);
    assert_eq!(
        unsafe { api.kv_cache_write.expect("kv_cache_write")(context, stream, &kvw) },
        KESTREL_ERR_INVALID_ARG,
        "slot range"
    );
    let gdn = gdn_args(&s);
    assert_eq!(
        unsafe { ops.gdn_core.expect("gdn_core")(context, stream, &gdn) },
        KESTREL_ERR_INVALID_ARG,
        "gdn slot range"
    );
    let ple = ple_emb_args(&s, &w);
    assert_eq!(
        unsafe { ops.ple_forward_embedded.expect("ple_forward_embedded")(context, stream, &ple) },
        KESTREL_ERR_INVALID_ARG,
        "ple slot range"
    );
    println!("normal-path validation errors preserved; probe passed");

    sync();
    for weight in weights_list {
        ok("prepared_weight_destroy", unsafe {
            api.prepared_weight_destroy
                .expect("prepared_weight_destroy")(weight)
        });
    }
    for buffer in buffers {
        ok("buffer_free", unsafe {
            api.buffer_free.expect("buffer_free")(buffer)
        });
    }
    ok("aux_stream_destroy", unsafe {
        api.stream_destroy.expect("stream_destroy")(aux_stream)
    });
    ok("stream_destroy", unsafe {
        api.stream_destroy.expect("stream_destroy")(stream)
    });
    ok("context_destroy", unsafe {
        api.context_destroy.expect("context_destroy")(context)
    });
    ok("plugin_release", unsafe {
        api.plugin_release.expect("plugin_release")(plugin)
    });
}
