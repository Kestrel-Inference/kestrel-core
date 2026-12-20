// SPDX-License-Identifier: Apache-2.0

mod common;

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use common::{Symbols, check_vtable_complete, copy_vtable_base};

#[test]
#[ignore = "requires built plugin cdylib; run tools/v3/check_p0.sh"]
fn open_vtable_and_null_pointer_protocol() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    let open = symbols.open;
    let mut plugin = ptr::null_mut();
    let mut api_ptr: *const KestrelBackendApi = ptr::null();

    assert_eq!(
        unsafe {
            open(
                0,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut plugin,
                &mut api_ptr,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR + 1,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut plugin,
                &mut api_ptr,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                1,
                &info,
                &mut plugin,
                &mut api_ptr,
            )
        },
        KESTREL_ERR_UNSUPPORTED,
        "v1.0 open rejects minor 1"
    );
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                2,
                &info,
                &mut plugin,
                &mut api_ptr,
            )
        },
        KESTREL_ERR_UNSUPPORTED,
        "v1.0 open rejects minor 2"
    );
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR + 3,
                &info,
                &mut plugin,
                &mut api_ptr,
            )
        },
        KESTREL_ERR_UNSUPPORTED,
        "v1.0 open rejects minor 3"
    );
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                ptr::null(),
                &mut plugin,
                &mut api_ptr,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                ptr::null_mut(),
                &mut api_ptr,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut plugin,
                ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    let mut wrong_major = info;
    wrong_major.abi_major = KESTREL_BACKEND_ABI_MAJOR + 1;
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &wrong_major,
                &mut plugin,
                &mut api_ptr,
            )
        },
        KESTREL_ERR_UNSUPPORTED
    );
    for wrong_minor in [1, 2, 3, KESTREL_BACKEND_ABI_MINOR + 1] {
        let mut wrong_info_minor = info;
        wrong_info_minor.abi_minor = wrong_minor;
        assert_eq!(
            unsafe {
                open(
                    KESTREL_BACKEND_ABI_MAJOR,
                    KESTREL_BACKEND_ABI_MINOR,
                    &wrong_info_minor,
                    &mut plugin,
                    &mut api_ptr,
                )
            },
            KESTREL_ERR_UNSUPPORTED,
            "open rejects info abi_minor {wrong_minor}"
        );
    }
    let mut short_info = info;
    short_info.struct_size = (size_of::<KestrelPluginInfo>() - 4) as u32;
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &short_info,
                &mut plugin,
                &mut api_ptr,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    let mut zero_info = info;
    zero_info.struct_size = 0;
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &zero_info,
                &mut plugin,
                &mut api_ptr,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );

    let mut accepted_plugin = ptr::null_mut();
    let mut accepted_api: *const KestrelBackendApi = ptr::null();
    for rejected_minor in [1u32, 2u32, 3u32, info.abi_minor.saturating_add(3)] {
        assert_eq!(
            unsafe {
                open(
                    KESTREL_BACKEND_ABI_MAJOR,
                    rejected_minor,
                    &info,
                    &mut accepted_plugin,
                    &mut accepted_api,
                )
            },
            KESTREL_ERR_UNSUPPORTED,
            "open rejects minor {rejected_minor}"
        );
    }
    assert!(accepted_plugin.is_null());
    assert!(accepted_api.is_null());
    assert_eq!(
        unsafe {
            open(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut accepted_plugin,
                &mut accepted_api,
            )
        },
        KESTREL_OK
    );
    assert!(!accepted_plugin.is_null());
    assert!(!accepted_api.is_null());
    let accepted_api = copy_vtable_base(accepted_api);
    assert_eq!(
        unsafe { (accepted_api.plugin_release.expect("plugin_release"))(accepted_plugin) },
        KESTREL_OK
    );

    let (plugin, api) = symbols.open_plugin(&info);
    check_vtable_complete(&api);
    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let buffer_alloc = api.buffer_alloc.expect("buffer_alloc");
    let buffer_free = api.buffer_free.expect("buffer_free");
    let stream_create = api.stream_create.expect("stream_create");
    let stream_destroy = api.stream_destroy.expect("stream_destroy");
    let stream_sync = api.stream_sync.expect("stream_sync");
    let pinned_host_alloc = api.pinned_host_alloc.expect("pinned_host_alloc");
    let pinned_host_free = api.pinned_host_free.expect("pinned_host_free");
    let event_create = api.event_create.expect("event_create");
    let event_destroy = api.event_destroy.expect("event_destroy");
    let event_record = api.event_record.expect("event_record");
    let stream_wait_event = api.stream_wait_event.expect("stream_wait_event");
    let event_elapsed_ns = api.event_elapsed_ns.expect("event_elapsed_ns");
    let copy_h2d = api.copy_h2d.expect("copy_h2d");
    let copy_d2h = api.copy_d2h.expect("copy_d2h");
    let copy_d2d = api.copy_d2d.expect("copy_d2d");
    let memset_bytes = api.memset_bytes.expect("memset_bytes");
    let prepare_weight = api.prepare_weight.expect("prepare_weight");
    let prepared_weight_destroy = api
        .prepared_weight_destroy
        .expect("prepared_weight_destroy");
    let release = api.plugin_release.expect("plugin_release");

    let mut null_context_out: *mut KestrelContext = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(ptr::null_mut(), 0, &mut null_context_out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { context_create(plugin, 0, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { context_destroy(ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut context = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(plugin, 0, &mut context) },
        KESTREL_OK
    );
    assert!(!context.is_null());
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { stream_create(context, &mut stream) }, KESTREL_OK);
    assert!(!stream.is_null());
    assert_eq!(
        unsafe { stream_sync(ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { stream_destroy(ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut buffer = ptr::null_mut();
    assert_eq!(
        unsafe { buffer_alloc(context, 16, &mut buffer) },
        KESTREL_OK
    );
    assert!(!buffer.is_null());
    assert_eq!(
        unsafe { buffer_alloc(context, 16, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { buffer_alloc(ptr::null_mut(), 16, &mut buffer) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { buffer_free(ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pinned_host_free(ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut host = ptr::null_mut();
    let mut host_ptr = ptr::null_mut();
    assert_eq!(
        unsafe { pinned_host_alloc(ptr::null_mut(), 8, &mut host, &mut host_ptr) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pinned_host_alloc(context, 8, ptr::null_mut(), &mut host_ptr) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pinned_host_alloc(context, 8, &mut host, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut event_a = ptr::null_mut();
    let mut event_b = ptr::null_mut();
    assert_eq!(unsafe { event_create(context, &mut event_a) }, KESTREL_OK);
    assert_eq!(unsafe { event_create(context, &mut event_b) }, KESTREL_OK);
    assert_eq!(
        unsafe { event_create(context, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { event_create(ptr::null_mut(), &mut event_a) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { event_record(ptr::null_mut(), stream) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { event_record(event_a, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { stream_wait_event(ptr::null_mut(), event_a) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { stream_wait_event(stream, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut elapsed = 0u64;
    assert_eq!(
        unsafe { event_elapsed_ns(event_a, event_b, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { event_elapsed_ns(ptr::null_mut(), event_b, &mut elapsed) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { event_elapsed_ns(event_a, ptr::null_mut(), &mut elapsed) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { event_destroy(ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let host_src = [1u8, 2, 3, 4];
    let mut host_dst = [0u8; 4];
    assert_eq!(
        unsafe { copy_h2d(stream, ptr::null(), buffer, 0, 1) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_h2d(ptr::null_mut(), host_src.as_ptr().cast(), buffer, 0, 1) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_h2d(stream, host_src.as_ptr().cast(), ptr::null_mut(), 0, 1,) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_d2h(stream, buffer, 0, ptr::null_mut(), 1) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_d2h(ptr::null_mut(), buffer, 0, host_dst.as_mut_ptr().cast(), 1,) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { copy_d2d(stream, buffer, 0, buffer, 0, 0) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { copy_d2d(ptr::null_mut(), buffer, 0, buffer, 0, 0) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { memset_bytes(ptr::null_mut(), buffer, 0, 0, 0) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { memset_bytes(stream, ptr::null_mut(), 0, 0, 0) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut prepared = ptr::null_mut();
    assert_eq!(
        unsafe { prepare_weight(ptr::null_mut(), ptr::null(), &mut prepared) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { prepare_weight(context, ptr::null(), &mut prepared) },
        KESTREL_ERR_INVALID_ARG
    );
    let empty_weight = empty_weight_view();
    assert_eq!(
        unsafe { prepare_weight(context, &empty_weight, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { prepare_weight(context, &empty_weight, &mut prepared) },
        KESTREL_ERR_UNSUPPORTED
    );
    assert_eq!(
        unsafe { prepared_weight_destroy(ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    let embedding = api.embedding_lookup.expect("embedding_lookup");
    let rms_norm = api.rms_norm.expect("rms_norm");
    let add = api.add.expect("add");
    let silu_and_mul = api.silu_and_mul.expect("silu_and_mul");
    let rope = api.rope.expect("rope");
    let kv_cache_write = api.kv_cache_write.expect("kv_cache_write");
    let attention_prefill = api
        .paged_attention_prefill
        .expect("paged_attention_prefill");
    let attention_decode = api.paged_attention_decode.expect("paged_attention_decode");
    let gemm = api.gemm.expect("gemm");
    let argmax = api.argmax.expect("argmax");
    let sample = api.sample.expect("sample");

    macro_rules! assert_null_pointer_args_invalid {
        ($($function:ident),+ $(,)?) => {
            $(
                assert_eq!(
                    unsafe { $function(context, stream, ptr::null()) },
                    KESTREL_ERR_INVALID_ARG,
                    concat!(stringify!($function), " null args")
                );
            )+
        };
    }
    assert_null_pointer_args_invalid!(
        embedding,
        rms_norm,
        add,
        silu_and_mul,
        rope,
        kv_cache_write,
        attention_prefill,
        attention_decode,
        gemm,
        argmax,
        sample,
    );

    let embedding_args = KestrelEmbeddingArgs::new();
    let rms_args = KestrelRmsNormArgs::new();
    let add_args = KestrelAddArgs::new();
    let silu_args = KestrelSiluMulArgs::new();
    let rope_args = KestrelRopeArgs::new();
    let kv_args = KestrelKvWriteArgs::new();
    let attention_args = KestrelAttentionArgs::new();
    let gemm_args = KestrelGemmArgs::new();
    let argmax_args = KestrelArgmaxArgs::new();
    let sample_args = KestrelSampleArgs::new();

    assert_eq!(
        unsafe { embedding(context, stream, &embedding_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { rms_norm(context, stream, &rms_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { add(context, stream, &add_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { add(ptr::null_mut(), stream, &add_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { add(context, ptr::null_mut(), &add_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { silu_and_mul(context, stream, &silu_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { rope(context, stream, &rope_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { kv_cache_write(context, stream, &kv_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { attention_prefill(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { attention_decode(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { gemm(context, stream, &gemm_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { argmax(context, stream, &argmax_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { sample(context, stream, &sample_args) },
        KESTREL_ERR_INVALID_ARG
    );

    // Generic entries and extension query null handling.
    let query_extension = api.query_extension.expect("query_extension");
    let mut ext = empty_extension_info();
    ext.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    assert_eq!(
        unsafe { query_extension(ptr::null_mut(), c"qwen4.ops".as_ptr(), 1, &mut ext) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { query_extension(plugin, ptr::null(), 1, &mut ext) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { query_extension(plugin, c"qwen4.ops".as_ptr(), 1, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    let sigmoid_mul = api.sigmoid_mul.expect("sigmoid_mul");
    let topk = api.topk.expect("topk");
    let moe_forward = api.moe_forward.expect("moe_forward");
    let moe_route = api.moe_route.expect("moe_route");
    let moe_forward_cached = api.moe_forward_cached.expect("moe_forward_cached");
    let expert_pool_create = api.expert_pool_create.expect("expert_pool_create");
    let expert_pool_destroy = api.expert_pool_destroy.expect("expert_pool_destroy");
    let expert_pool_upload = api.expert_pool_upload.expect("expert_pool_upload");
    let expert_pool_upload_batch = api
        .expert_pool_upload_batch
        .expect("expert_pool_upload_batch");

    assert_null_pointer_args_invalid!(
        sigmoid_mul,
        topk,
        moe_forward,
        moe_route,
        moe_forward_cached,
    );
    let sigmoid_args = KestrelSigmoidMulArgs::new();
    let topk_args = KestrelTopkArgs::new();
    let moe_forward_args = KestrelMoeForwardArgs::new();
    let moe_route_args = KestrelMoeRouteArgs::new();
    let moe_cached_args = KestrelMoeForwardCachedArgs::new();
    assert_eq!(
        unsafe { sigmoid_mul(context, stream, &sigmoid_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { topk(context, stream, &topk_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { moe_forward(context, stream, &moe_forward_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { moe_route(context, stream, &moe_route_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { moe_forward_cached(context, stream, &moe_cached_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            expert_pool_create(
                ptr::null_mut(),
                0,
                4,
                4,
                4,
                2,
                KESTREL_QUANT_PER_CHANNEL,
                0,
                ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            expert_pool_create(
                context,
                0,
                4,
                4,
                4,
                2,
                KESTREL_QUANT_PER_CHANNEL,
                0,
                ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    let mut pool = ptr::null_mut();
    assert_eq!(
        unsafe {
            expert_pool_create(
                ptr::null_mut(),
                0,
                4,
                4,
                4,
                2,
                KESTREL_QUANT_PER_CHANNEL,
                0,
                &mut pool,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { expert_pool_destroy(ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            expert_pool_upload(
                context,
                stream,
                ptr::null_mut(),
                0,
                ptr::null(),
                ptr::null(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );

    assert_eq!(
        unsafe { expert_pool_upload_batch(context, stream, ptr::null_mut(), ptr::null(), 0,) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            expert_pool_upload_batch(ptr::null_mut(), stream, ptr::null_mut(), ptr::null(), 0)
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(unsafe { event_destroy(event_a) }, KESTREL_OK);
    assert_eq!(unsafe { event_destroy(event_b) }, KESTREL_OK);
    assert_eq!(unsafe { buffer_free(buffer) }, KESTREL_OK);
    assert_eq!(unsafe { stream_destroy(stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}
