// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::BackendError;
use kestrel_backend_abi::*;
use kestrel_model_glimmer_ext::*;

use super::{
    F32, open_target, pattern, read_bytes, row_bytes, upload, upload_f32, upload_words, view,
};

fn raw_table(plugin: &kestrel_backend::Plugin) -> KestrelGlimmerExtensionV1 {
    let table = plugin
        .query_extension("glimmer.ops", KESTREL_GLIMMER_EXT_VERSION)
        .expect("query glimmer.ops");
    assert_eq!(table.version(), KESTREL_GLIMMER_EXT_VERSION);
    assert_eq!(table.vtable_size(), KESTREL_GLIMMER_EXT_V1_SIZE);
    // SAFETY: version/vtable_size validated; table is plugin-owned for plugin lifetime.
    let raw = unsafe {
        table
            .raw_vtable_ptr()
            .cast::<KestrelGlimmerExtensionV1>()
            .read_unaligned()
    };
    assert_eq!(raw.struct_size, 32);
    assert_eq!(raw.version, 1);
    assert!(raw.logit_softcap.is_some());
    assert!(raw.kv_write_quant.is_some());
    assert!(raw.paged_attention_quant.is_some());
    raw
}

#[test]
#[ignore = "requires built plugin cdylib; run conformance with the NVIDIA plugin"]
fn glimmer_extension_raw_validation_paths() {
    let Some(backend) = open_target() else {
        eprintln!("skipping glimmer_extension_raw_validation_paths: plugin not built");
        return;
    };
    let wrong = backend.plugin.query_extension("glimmer.ops", 2);
    let unsupported =
        matches!(wrong, Err(BackendError::Status { code, .. }) if code == KESTREL_ERR_UNSUPPORTED);
    assert!(unsupported);
    let raw = raw_table(&backend.plugin);
    let (ctx, stream) = (backend.ctx.raw_handle(), backend.stream.raw_handle());
    let inv = KESTREL_ERR_INVALID_ARG;
    macro_rules! call {
        ($f:expr, $args:expr) => {
            unsafe { $f.unwrap()(ctx, stream, $args) }
        };
    }
    // Empty args / null args / short struct headers fail closed.
    macro_rules! empty_checks {
        ($fn:ident, $ty:ident, $flags:expr) => {{
            assert_eq!(call!(raw.$fn, &$ty::new()), inv);
            let mut flags = $ty::new();
            flags.flags = $flags;
            assert_eq!(call!(raw.$fn, &flags), inv);
            assert_eq!(call!(raw.$fn, core::ptr::null()), inv);
            let mut short = $ty::new();
            short.struct_size -= 4;
            assert_eq!(call!(raw.$fn, &short), inv);
        }};
    }
    empty_checks!(logit_softcap, KestrelGlimmerLogitSoftcapArgs, 1);
    empty_checks!(kv_write_quant, KestrelGlimmerKvWriteQuantArgs, 1);
    empty_checks!(
        paged_attention_quant,
        KestrelGlimmerPagedAttentionQuantArgs,
        2
    );

    let (c, s) = (&backend.ctx, &backend.stream);
    // Softcap raw validation.
    let input = upload_f32(c, s, &pattern(4, 1), F32);
    let out = c.alloc_buffer(16).unwrap();
    let mut softcap = KestrelGlimmerLogitSoftcapArgs::new();
    softcap.input = view(&input, F32, &[2, 2]).raw_abi_view();
    softcap.out = view(&out, F32, &[2, 2]).raw_abi_view();
    softcap.cap = 20.0;
    softcap.multiplier = 0.5;
    assert_eq!(call!(raw.logit_softcap, &softcap), KESTREL_OK);
    let mut bad = softcap;
    bad.out = view(&input, F32, &[2, 2]).raw_abi_view();
    assert_eq!(call!(raw.logit_softcap, &bad), inv);
    let mut bad = softcap;
    bad.cap = 0.0;
    assert_eq!(call!(raw.logit_softcap, &bad), inv);
    let mut bad = softcap;
    bad.flags = 1;
    assert_eq!(call!(raw.logit_softcap, &bad), inv);
    let int_buf = c.alloc_buffer(16).unwrap();
    let mut bad = softcap;
    bad.input = view(&int_buf, KESTREL_DTYPE_INT32, &[2, 2]).raw_abi_view();
    assert_eq!(call!(raw.logit_softcap, &bad), KESTREL_ERR_UNSUPPORTED);

    // KV write raw validation.
    let (head_dim, blocks, block_size, tokens) = (32usize, 2usize, 2usize, 1usize);
    let rbytes = row_bytes(head_dim, KESTREL_GLIMMER_KV_QUANT_INT8);
    let cache_bytes = blocks * block_size * rbytes;
    let k = upload_f32(c, s, &pattern(head_dim, 2), F32);
    let v = upload_f32(c, s, &pattern(head_dim, 3), F32);
    let k_cache = c.alloc_buffer(cache_bytes as u64).unwrap();
    let v_cache = c.alloc_buffer(cache_bytes as u64).unwrap();
    let slots = upload_words(c, s, &[0i32]);
    let mut kv = KestrelGlimmerKvWriteQuantArgs::new();
    kv.k = view(&k, F32, &[tokens as u64, 1, head_dim as u64]).raw_abi_view();
    kv.v = view(&v, F32, &[tokens as u64, 1, head_dim as u64]).raw_abi_view();
    kv.k_cache = view(&k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]).raw_abi_view();
    kv.v_cache = view(&v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]).raw_abi_view();
    kv.slot_mapping = view(&slots, KESTREL_DTYPE_INT32, &[tokens as u64]).raw_abi_view();
    kv.num_tokens = tokens as u32;
    kv.num_blocks = blocks as u32;
    kv.block_size = block_size as u32;
    kv.num_kv_heads = 1;
    kv.head_dim = head_dim as u32;
    kv.quant_kind = KESTREL_GLIMMER_KV_QUANT_INT8;
    assert_eq!(call!(raw.kv_write_quant, &kv), KESTREL_OK);
    let raw_cache = read_bytes(c, s, &k_cache, cache_bytes);
    assert_eq!(raw_cache.len(), cache_bytes);
    let mut bad = kv;
    bad.flags = 1;
    assert_eq!(call!(raw.kv_write_quant, &bad), inv);
    let mut bad = kv;
    bad.quant_kind = 0;
    assert_eq!(call!(raw.kv_write_quant, &bad), inv);
    let mut bad = kv;
    bad.quant_kind = 9;
    assert_eq!(call!(raw.kv_write_quant, &bad), inv);
    let mut bad = kv;
    bad.head_dim = 16;
    assert_eq!(call!(raw.kv_write_quant, &bad), inv);
    let mut bad = kv;
    bad.k_cache = view(&k_cache, KESTREL_DTYPE_UINT8, &[(cache_bytes - 1) as u64]).raw_abi_view();
    assert_eq!(call!(raw.kv_write_quant, &bad), inv);
    let mut bad = kv;
    bad.k_cache = view(&k_cache, KESTREL_DTYPE_F32, &[(cache_bytes / 4) as u64]).raw_abi_view();
    assert_eq!(call!(raw.kv_write_quant, &bad), inv);
    let mut bad = kv;
    bad.v_cache = bad.k_cache;
    assert_eq!(call!(raw.kv_write_quant, &bad), inv);
    let bad_slots = upload_words(c, s, &[4i32]);
    let mut bad = kv;
    bad.slot_mapping = view(&bad_slots, KESTREL_DTYPE_INT32, &[1]).raw_abi_view();
    assert_eq!(call!(raw.kv_write_quant, &bad), inv);
    let negative_slots = upload_words(c, s, &[-1i32]);
    bad.slot_mapping = view(&negative_slots, KESTREL_DTYPE_INT32, &[1]).raw_abi_view();
    assert_eq!(call!(raw.kv_write_quant, &bad), inv);
    let empty = upload(c, s, &[]);
    let zero_k_cache = c.alloc_buffer(cache_bytes as u64).unwrap();
    let zero_v_cache = c.alloc_buffer(cache_bytes as u64).unwrap();
    let mut zero_kv = kv;
    zero_kv.k = view(&empty, F32, &[0, 1, head_dim as u64]).raw_abi_view();
    zero_kv.v = view(&empty, F32, &[0, 1, head_dim as u64]).raw_abi_view();
    zero_kv.slot_mapping = view(&empty, KESTREL_DTYPE_INT32, &[0]).raw_abi_view();
    zero_kv.k_cache =
        view(&zero_k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]).raw_abi_view();
    zero_kv.v_cache =
        view(&zero_v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]).raw_abi_view();
    zero_kv.num_tokens = 0;
    assert_eq!(call!(raw.kv_write_quant, &zero_kv), KESTREL_OK);

    // Attention raw validation.
    let q = upload_f32(c, s, &pattern(head_dim, 4), F32);
    let out = c.alloc_buffer((head_dim * 4) as u64).unwrap();
    let table = upload_words(c, s, &[0i32, 1]);
    let seq_lens = upload_words(c, s, &[2u32]);
    let mut attn = KestrelGlimmerPagedAttentionQuantArgs::new();
    attn.flags = KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL;
    attn.q = view(&q, F32, &[1, 1, head_dim as u64]).raw_abi_view();
    attn.k_cache = view(&k_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]).raw_abi_view();
    attn.v_cache = view(&v_cache, KESTREL_DTYPE_UINT8, &[cache_bytes as u64]).raw_abi_view();
    attn.out = view(&out, F32, &[1, 1, head_dim as u64]).raw_abi_view();
    attn.block_table = view(&table, KESTREL_DTYPE_INT32, &[1, 2]).raw_abi_view();
    attn.seq_lens = view(&seq_lens, KESTREL_DTYPE_UINT32, &[1]).raw_abi_view();
    attn.softmax_scale = 0.25;
    attn.num_q_heads = 1;
    attn.num_kv_heads = 1;
    attn.head_dim = head_dim as u32;
    attn.block_size = 2;
    attn.num_blocks = 2;
    attn.quant_kind = KESTREL_GLIMMER_KV_QUANT_INT8;
    assert_eq!(call!(raw.paged_attention_quant, &attn), KESTREL_OK);
    let mut bad = attn;
    bad.flags = 0;
    assert_eq!(call!(raw.paged_attention_quant, &bad), inv);
    let mut bad = attn;
    bad.flags = KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL | 2;
    assert_eq!(call!(raw.paged_attention_quant, &bad), inv);
    let mut bad = attn;
    bad.quant_kind = 0;
    assert_eq!(call!(raw.paged_attention_quant, &bad), inv);
    let mut bad = attn;
    bad.head_dim = 8;
    assert_eq!(call!(raw.paged_attention_quant, &bad), inv);
    let mut bad = attn;
    bad.softmax_scale = f32::NAN;
    assert_eq!(call!(raw.paged_attention_quant, &bad), inv);
    let mut bad = attn;
    bad.out = view(&q, F32, &[1, 1, head_dim as u64]).raw_abi_view();
    assert_eq!(call!(raw.paged_attention_quant, &bad), inv);
    let bad_table = upload_words(c, s, &[0i32, 4]);
    let seq_len_3 = upload_words(c, s, &[3u32]);
    let mut bad = attn;
    bad.block_table = view(&bad_table, KESTREL_DTYPE_INT32, &[1, 2]).raw_abi_view();
    bad.seq_lens = view(&seq_len_3, KESTREL_DTYPE_UINT32, &[1]).raw_abi_view();
    assert_eq!(call!(raw.paged_attention_quant, &bad), inv);
    let mut bad = attn;
    bad.v_cache = bad.k_cache;
    assert_eq!(call!(raw.paged_attention_quant, &bad), inv);
    let mut bad = attn;
    bad.q = view(&q, KESTREL_DTYPE_F16, &[1, 1, head_dim as u64]).raw_abi_view();
    assert_eq!(call!(raw.paged_attention_quant, &bad), inv);
    let empty_out = c.alloc_buffer(0).unwrap();
    let empty_table = upload(c, s, &[]);
    let mut zero_attn = attn;
    zero_attn.q = view(&empty, F32, &[0, 1, head_dim as u64]).raw_abi_view();
    zero_attn.out = view(&empty_out, F32, &[0, 1, head_dim as u64]).raw_abi_view();
    zero_attn.block_table = view(&empty_table, KESTREL_DTYPE_INT32, &[0, 2]).raw_abi_view();
    zero_attn.seq_lens = view(&empty, KESTREL_DTYPE_UINT32, &[0]).raw_abi_view();
    assert_eq!(call!(raw.paged_attention_quant, &zero_attn), KESTREL_OK);
}
