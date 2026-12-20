// SPDX-License-Identifier: Apache-2.0

mod abi_protocol_expert_pool_support;
mod common;

use core::mem::{offset_of, size_of};
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::{KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_VERSION};

use common::Symbols;

fn make_tensor_view(buffer: *mut KestrelBuffer, dtype: u32, shape: &[u64]) -> KestrelTensorView {
    let mut view = empty_tensor_view();
    view.dtype = dtype;
    view.quant = quant_schema_plain(dtype);
    view.buffer = buffer;
    view.rank = shape.len() as u32;
    let mut strides = [0u64; KESTREL_MAX_TENSOR_RANK as usize];
    let mut accumulated = 1u64;
    for index in (0..shape.len()).rev() {
        strides[index] = accumulated;
        accumulated *= shape[index];
    }
    view.shape[..shape.len()].copy_from_slice(shape);
    view.strides[..shape.len()].copy_from_slice(&strides[..shape.len()]);
    view
}

fn host_source(data: *const u8, bytes: u64) -> KestrelDataSource {
    let mut source = empty_data_source();
    source.kind = KESTREL_SOURCE_HOST;
    source.host_data = data.cast();
    source.host_bytes = bytes;
    source
}

fn dense_f32_weight_view(data: &[f32], rows: u64, cols: u64) -> KestrelWeightView {
    let mut view = empty_weight_view();
    view.dtype = KESTREL_DTYPE_F32;
    view.quant = quant_schema_plain(KESTREL_DTYPE_F32);
    view.rank = 2;
    view.shape[0] = rows;
    view.shape[1] = cols;
    view.strides[0] = cols;
    view.strides[1] = 1;
    view.data = host_source(data.as_ptr().cast(), (data.len() * 4) as u64);
    view
}

fn host_quant_matrix(
    kind: u32,
    rows: u32,
    cols: u32,
    group_size: u32,
    data: &[u8],
    scales: &[u8],
) -> KestrelHostQuantMatrix {
    let mut matrix = KestrelHostQuantMatrix::new();
    matrix.quant_kind = kind;
    matrix.rows = rows;
    matrix.cols = cols;
    matrix.group_size = group_size;
    matrix.cache_key = 7;
    matrix.data = if data.is_empty() {
        ptr::null()
    } else {
        data.as_ptr().cast()
    };
    matrix.scales = if scales.is_empty() {
        ptr::null()
    } else {
        scales.as_ptr().cast()
    };
    matrix.data_bytes = data.len() as u64;
    matrix.scales_bytes = scales.len() as u64;
    matrix
}

fn assert_invalid_or_unsupported(status: KestrelStatus, label: &str) {
    assert!(
        status == KESTREL_ERR_INVALID_ARG || status == KESTREL_ERR_UNSUPPORTED,
        "{label}: expected INVALID_ARG or UNSUPPORTED, got {status}"
    );
}

#[test]
#[ignore = "requires built plugin cdylib; run conformance with the NVIDIA plugin"]
fn tiered_expert_ops_protocol() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    assert_eq!(info.abi_minor, 0);
    assert_eq!(info.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    assert_eq!(KESTREL_BACKEND_API_SIZE, 400);
    let (plugin, api) = symbols.open_plugin(&info);
    assert_eq!(api.struct_size as usize, 400);
    assert_eq!(api.struct_size, KESTREL_BACKEND_API_SIZE);
    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let stream_create = api.stream_create.expect("stream_create");
    let stream_destroy = api.stream_destroy.expect("stream_destroy");
    let buffer_alloc = api.buffer_alloc.expect("buffer_alloc");
    let buffer_free = api.buffer_free.expect("buffer_free");
    let copy_h2d = api.copy_h2d.expect("copy_h2d");
    let prepare_weight = api.prepare_weight.expect("prepare_weight");
    let prepared_weight_destroy = api
        .prepared_weight_destroy
        .expect("prepared_weight_destroy");
    let release = api.plugin_release.expect("plugin_release");
    let pool_create = api
        .expert_pool_create
        .expect("v1.5 expert_pool_create entry");
    let pool_destroy = api
        .expert_pool_destroy
        .expect("v1.5 expert_pool_destroy entry");
    let pool_upload = api
        .expert_pool_upload
        .expect("v1.5 expert_pool_upload entry");
    let moe_route = api.moe_route.expect("v1.5 moe_route entry");
    let moe_cached = api
        .moe_forward_cached
        .expect("v1.5 moe_forward_cached entry");

    // New v1.5 POD layouts and appended vtable entries.
    assert_eq!(size_of::<KestrelHostQuantMatrix>(), 64);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, struct_size), 0);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, quant_kind), 4);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, rows), 8);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, cols), 12);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, group_size), 16);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, reserved0), 20);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, cache_key), 24);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, data), 32);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, scales), 40);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, data_bytes), 48);
    assert_eq!(offset_of!(KestrelHostQuantMatrix, scales_bytes), 56);
    assert_eq!(size_of::<KestrelMoeRouteArgs>(), 416);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, hidden), 8);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, router_weight), 136);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, selected_idx), 144);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, selected_prob), 272);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, num_experts), 400);
    assert_eq!(offset_of!(KestrelMoeRouteArgs, reserved0), 412);
    assert_eq!(size_of::<KestrelMoeForwardCachedArgs>(), 704);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, hidden), 8);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, out), 136);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, selected_idx), 264);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, selected_prob), 392);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, expert_slots), 520);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, shared_gate_up), 648);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, shared_down), 656);
    assert_eq!(
        offset_of!(KestrelMoeForwardCachedArgs, shared_gate_weight),
        664
    );
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, pool), 672);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, num_experts), 680);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, hidden_size), 696);
    assert_eq!(offset_of!(KestrelMoeForwardCachedArgs, reserved0), 700);
    assert_eq!(offset_of!(KestrelBackendApi, plugin_release), 16);
    assert_eq!(offset_of!(KestrelBackendApi, sample), 280);
    assert_eq!(offset_of!(KestrelBackendApi, query_extension), 288);
    assert_eq!(offset_of!(KestrelBackendApi, sigmoid_mul), 296);
    assert_eq!(offset_of!(KestrelBackendApi, topk), 304);
    assert_eq!(offset_of!(KestrelBackendApi, moe_forward), 312);
    assert_eq!(offset_of!(KestrelBackendApi, moe_route), 320);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_create), 328);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_destroy), 336);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_upload), 344);
    assert_eq!(offset_of!(KestrelBackendApi, moe_forward_cached), 352);

    // Extension query is available from the core vtable.
    let query_extension = api.query_extension.expect("query_extension");
    let mut extension = empty_extension_info();
    extension.struct_size = KESTREL_EXTENSION_INFO_SIZE;
    assert_eq!(
        unsafe {
            query_extension(
                plugin,
                KESTREL_DFLASH2_EXT_NAME.as_ptr(),
                KESTREL_DFLASH2_EXT_VERSION,
                &mut extension,
            )
        },
        KESTREL_OK
    );
    assert_eq!(extension.struct_size, KESTREL_EXTENSION_INFO_SIZE);
    assert_eq!(extension.version, KESTREL_DFLASH2_EXT_VERSION);
    assert_eq!(extension.vtable_size, 32);
    assert_eq!(extension.reserved0, 0);
    assert!(!extension.vtable.is_null());
    let mut missing = empty_extension_info();
    missing.struct_size = KESTREL_EXTENSION_INFO_SIZE;
    assert_eq!(
        unsafe { query_extension(plugin, c"missing.ext".as_ptr(), 1, &mut missing) },
        KESTREL_ERR_UNSUPPORTED
    );

    // v1.0 requires exact minor 0; other minors are rejected.
    for rejected_minor in [1_u32, 2_u32, 3_u32, 4_u32, 5_u32] {
        let mut also_plugin = ptr::null_mut();
        let mut also_api: *const KestrelBackendApi = ptr::null();
        assert_eq!(
            unsafe {
                (symbols.open)(
                    KESTREL_BACKEND_ABI_MAJOR,
                    rejected_minor,
                    &info,
                    &mut also_plugin,
                    &mut also_api,
                )
            },
            KESTREL_ERR_UNSUPPORTED,
            "open rejects minor {rejected_minor}"
        );
        assert!(also_plugin.is_null());
        assert!(also_api.is_null());
    }
    {
        let mut also_plugin = ptr::null_mut();
        let mut also_api: *const KestrelBackendApi = ptr::null();
        assert_eq!(
            unsafe {
                (symbols.open)(
                    KESTREL_BACKEND_ABI_MAJOR,
                    KESTREL_BACKEND_ABI_MINOR,
                    &info,
                    &mut also_plugin,
                    &mut also_api,
                )
            },
            KESTREL_OK,
            "v1.0 open minor 0"
        );
        assert_eq!(
            unsafe { ptr::read_unaligned(also_api.cast::<u32>()) },
            KESTREL_BACKEND_API_SIZE
        );
        let also_vtable = common::copy_vtable_base(also_api);
        assert!(also_vtable.query_extension.is_some());
        assert!(also_vtable.expert_pool_create.is_some());
        assert!(also_vtable.moe_route.is_some());
        assert!(also_vtable.moe_forward_cached.is_some());
        assert_eq!(
            unsafe { release(also_plugin) },
            KESTREL_OK,
            "release v1.0 plugin"
        );
    }

    let mut context = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(plugin, 0, &mut context) },
        KESTREL_OK
    );
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { stream_create(context, &mut stream) }, KESTREL_OK);
    let mut foreign_context = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(plugin, 0, &mut foreign_context) },
        KESTREL_OK
    );
    let mut foreign_stream = ptr::null_mut();
    assert_eq!(
        unsafe { stream_create(foreign_context, &mut foreign_stream) },
        KESTREL_OK
    );

    abi_protocol_expert_pool_support::check_pool_lifecycle(
        &api,
        context,
        stream,
        foreign_context,
        foreign_stream,
    );

    // ---- moe_route validation ----
    let mut buffers: Vec<*mut KestrelBuffer> = Vec::new();
    let mut alloc_upload = |bytes: &[u8]| -> *mut KestrelBuffer {
        let mut buffer = ptr::null_mut();
        assert_eq!(
            unsafe { buffer_alloc(context, bytes.len() as u64, &mut buffer) },
            KESTREL_OK
        );
        if !bytes.is_empty() {
            assert_eq!(
                unsafe { copy_h2d(stream, bytes.as_ptr().cast(), buffer, 0, bytes.len() as u64,) },
                KESTREL_OK
            );
        }
        buffers.push(buffer);
        buffer
    };
    let hidden_bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 0.0]
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let hidden_buffer = alloc_upload(&hidden_bytes);
    let idx_bytes: Vec<u8> = [0u32, 1]
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let idx_buffer = alloc_upload(&idx_bytes);
    let prob_bytes: Vec<u8> = [0.5f32, 0.5]
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let prob_buffer = alloc_upload(&prob_bytes);
    let router_values = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    let router_view = dense_f32_weight_view(&router_values, 3, 4);
    let mut router = ptr::null_mut();
    assert_eq!(
        unsafe { prepare_weight(context, &router_view, &mut router) },
        KESTREL_OK
    );
    let short_router_values = [0.0f32; 8];
    let short_router_view = dense_f32_weight_view(&short_router_values, 2, 4);
    let mut short_router = ptr::null_mut();
    assert_eq!(
        unsafe { prepare_weight(context, &short_router_view, &mut short_router) },
        KESTREL_OK
    );

    let mut route_args = KestrelMoeRouteArgs::new();
    route_args.hidden = make_tensor_view(hidden_buffer, KESTREL_DTYPE_F32, &[1, 4]);
    route_args.router_weight = router;
    route_args.selected_idx = make_tensor_view(idx_buffer, KESTREL_DTYPE_UINT32, &[1, 2]);
    route_args.selected_prob = make_tensor_view(prob_buffer, KESTREL_DTYPE_F32, &[1, 2]);
    route_args.num_experts = 3;
    route_args.top_k = 2;
    route_args.hidden_size = 4;
    assert_eq!(
        unsafe { moe_route(context, stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = route_args;
    bad.struct_size = (size_of::<KestrelMoeRouteArgs>() - 4) as u32;
    assert_eq!(
        unsafe { moe_route(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = route_args;
    bad.flags = 2;
    assert_eq!(
        unsafe { moe_route(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    for mutate in [
        (|value: &mut KestrelMoeRouteArgs| value.num_experts = 0) as fn(&mut KestrelMoeRouteArgs),
        |value| value.top_k = 0,
        |value| value.top_k = 4,
        |value| value.hidden_size = 0,
    ] {
        let mut bad = route_args;
        mutate(&mut bad);
        assert_eq!(
            unsafe { moe_route(context, stream, &bad) },
            KESTREL_ERR_INVALID_ARG
        );
    }
    let mut bad = route_args;
    bad.hidden = make_tensor_view(hidden_buffer, KESTREL_DTYPE_F32, &[1, 3]);
    assert_eq!(
        unsafe { moe_route(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = route_args;
    bad.hidden = make_tensor_view(hidden_buffer, KESTREL_DTYPE_UINT32, &[1, 4]);
    assert_invalid_or_unsupported(
        unsafe { moe_route(context, stream, &bad) },
        "moe_route non-float hidden",
    );
    let mut bad = route_args;
    bad.selected_idx = make_tensor_view(idx_buffer, KESTREL_DTYPE_F32, &[1, 2]);
    assert_eq!(
        unsafe { moe_route(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = route_args;
    bad.selected_prob = make_tensor_view(prob_buffer, KESTREL_DTYPE_F16, &[1, 2]);
    assert_eq!(
        unsafe { moe_route(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = route_args;
    bad.selected_idx = make_tensor_view(idx_buffer, KESTREL_DTYPE_UINT32, &[1, 1]);
    assert_eq!(
        unsafe { moe_route(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = route_args;
    bad.router_weight = ptr::null_mut();
    assert_eq!(
        unsafe { moe_route(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = route_args;
    bad.router_weight = short_router;
    assert_eq!(
        unsafe { moe_route(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = route_args;
    bad.hidden = empty_tensor_view();
    assert_eq!(
        unsafe { moe_route(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { moe_route(context, foreign_stream, &route_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { moe_route(foreign_context, foreign_stream, &route_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { moe_route(context, stream, &route_args) },
        KESTREL_OK
    );
    let mut norm_args = route_args;
    norm_args.flags = KESTREL_MOE_FLAG_NORM_TOPK_PROB;
    assert_eq!(
        unsafe { moe_route(context, stream, &norm_args) },
        KESTREL_OK,
        "norm flag accepted"
    );
    let mut zero_args = route_args;
    zero_args.hidden = make_tensor_view(hidden_buffer, KESTREL_DTYPE_F32, &[0, 4]);
    zero_args.selected_idx = make_tensor_view(idx_buffer, KESTREL_DTYPE_UINT32, &[0, 2]);
    zero_args.selected_prob = make_tensor_view(prob_buffer, KESTREL_DTYPE_F32, &[0, 2]);
    assert_eq!(
        unsafe { moe_route(context, stream, &zero_args) },
        KESTREL_OK,
        "zero token route"
    );

    // ---- moe_forward_cached validation ----
    let cached_gate_data: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8];
    let cached_down_data: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let cached_scales = [0u8, 0x38, 0u8, 0x38, 0u8, 0x38, 0u8, 0x38];
    let cached_gate = host_quant_matrix(
        KESTREL_QUANT_PER_CHANNEL,
        4,
        4,
        0,
        &cached_gate_data,
        &cached_scales,
    );
    let cached_down = host_quant_matrix(
        KESTREL_QUANT_PER_CHANNEL,
        4,
        2,
        0,
        &cached_down_data,
        &cached_scales,
    );
    let mut cached_pool = ptr::null_mut();
    assert_eq!(
        unsafe {
            pool_create(
                context,
                1,
                4,
                4,
                4,
                2,
                KESTREL_QUANT_PER_CHANNEL,
                0,
                &mut cached_pool,
            )
        },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { pool_upload(context, stream, cached_pool, 0, &cached_gate, &cached_down) },
        KESTREL_OK
    );
    let mut foreign_pool = ptr::null_mut();
    assert_eq!(
        unsafe {
            pool_create(
                foreign_context,
                1,
                4,
                4,
                4,
                2,
                KESTREL_QUANT_PER_CHANNEL,
                0,
                &mut foreign_pool,
            )
        },
        KESTREL_OK
    );
    let mut mismatch_pool = ptr::null_mut();
    assert_eq!(
        unsafe {
            pool_create(
                context,
                1,
                2,
                4,
                4,
                1,
                KESTREL_QUANT_PER_CHANNEL,
                0,
                &mut mismatch_pool,
            )
        },
        KESTREL_OK
    );
    let out_buffer = alloc_upload(&[0u8; 16]);
    let slots_bytes: Vec<u8> = [0u32, u32::MAX, u32::MAX]
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let slots_buffer = alloc_upload(&slots_bytes);
    let zero_idx_bytes: Vec<u8> = [0u32, 0]
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let zero_idx_buffer = alloc_upload(&zero_idx_bytes);
    let zero_prob_bytes: Vec<u8> = [1.0f32, 0.0]
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let zero_prob_buffer = alloc_upload(&zero_prob_bytes);
    let shared_up_values = [0.25f32; 16];
    let shared_up_view = dense_f32_weight_view(&shared_up_values, 4, 4);
    let mut shared_up = ptr::null_mut();
    assert_eq!(
        unsafe { prepare_weight(context, &shared_up_view, &mut shared_up) },
        KESTREL_OK
    );
    let shared_down_values = [0.25f32; 8];
    let shared_down_view = dense_f32_weight_view(&shared_down_values, 4, 2);
    let mut shared_down = ptr::null_mut();
    assert_eq!(
        unsafe { prepare_weight(context, &shared_down_view, &mut shared_down) },
        KESTREL_OK
    );
    let shared_gate_values = [0.25f32; 4];
    let shared_gate_view = dense_f32_weight_view(&shared_gate_values, 1, 4);
    let mut shared_gate = ptr::null_mut();
    assert_eq!(
        unsafe { prepare_weight(context, &shared_gate_view, &mut shared_gate) },
        KESTREL_OK
    );
    let bad_shared_up_values = [0.25f32; 8];
    let bad_shared_up_view = dense_f32_weight_view(&bad_shared_up_values, 2, 4);
    let mut bad_shared_up = ptr::null_mut();
    assert_eq!(
        unsafe { prepare_weight(context, &bad_shared_up_view, &mut bad_shared_up) },
        KESTREL_OK
    );

    let mut cached_args = KestrelMoeForwardCachedArgs::new();
    cached_args.hidden = make_tensor_view(hidden_buffer, KESTREL_DTYPE_F32, &[1, 4]);
    cached_args.out = make_tensor_view(out_buffer, KESTREL_DTYPE_F32, &[1, 4]);
    cached_args.selected_idx = make_tensor_view(zero_idx_buffer, KESTREL_DTYPE_UINT32, &[1, 2]);
    cached_args.selected_prob = make_tensor_view(zero_prob_buffer, KESTREL_DTYPE_F32, &[1, 2]);
    cached_args.expert_slots = make_tensor_view(slots_buffer, KESTREL_DTYPE_UINT32, &[3]);
    cached_args.pool = cached_pool;
    cached_args.num_experts = 3;
    cached_args.top_k = 2;
    cached_args.moe_intermediate_size = 2;
    cached_args.shared_intermediate_size = 0;
    cached_args.hidden_size = 4;

    assert_eq!(
        unsafe { moe_cached(context, stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.struct_size = (size_of::<KestrelMoeForwardCachedArgs>() - 4) as u32;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.flags = 1;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.reserved0 = 1;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    for mutate in [
        (|value: &mut KestrelMoeForwardCachedArgs| value.num_experts = 0)
            as fn(&mut KestrelMoeForwardCachedArgs),
        |value| value.top_k = 0,
        |value| value.top_k = 4,
        |value| value.moe_intermediate_size = 0,
        |value| value.hidden_size = 0,
    ] {
        let mut bad = cached_args;
        mutate(&mut bad);
        assert_eq!(
            unsafe { moe_cached(context, stream, &bad) },
            KESTREL_ERR_INVALID_ARG
        );
    }
    let mut bad = cached_args;
    bad.hidden = empty_tensor_view();
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.out = make_tensor_view(hidden_buffer, KESTREL_DTYPE_F32, &[1, 4]);
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "out aliases hidden"
    );
    let mut bad = cached_args;
    bad.out = make_tensor_view(out_buffer, KESTREL_DTYPE_F16, &[1, 4]);
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.selected_idx = make_tensor_view(zero_idx_buffer, KESTREL_DTYPE_UINT32, &[1, 1]);
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.selected_prob = make_tensor_view(zero_prob_buffer, KESTREL_DTYPE_F16, &[1, 2]);
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.expert_slots = make_tensor_view(slots_buffer, KESTREL_DTYPE_UINT32, &[2]);
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.expert_slots = make_tensor_view(slots_buffer, KESTREL_DTYPE_F32, &[3]);
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.pool = ptr::null_mut();
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.pool = foreign_pool;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "foreign-context pool ownership"
    );
    let mut bad = cached_args;
    bad.pool = mismatch_pool;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "pool layout mismatch"
    );
    let mut bad = cached_args;
    bad.shared_gate_up = shared_up;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "unpaired shared_gate_up"
    );
    let mut bad = cached_args;
    bad.shared_down = shared_down;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "unpaired shared_down"
    );
    let mut bad = cached_args;
    bad.shared_gate_weight = shared_gate;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG,
        "shared_gate_weight without shared weights"
    );
    let mut bad = cached_args;
    bad.shared_gate_up = shared_up;
    bad.shared_down = shared_down;
    bad.shared_intermediate_size = 0;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = cached_args;
    bad.shared_gate_up = bad_shared_up;
    bad.shared_down = shared_down;
    bad.shared_intermediate_size = 2;
    assert_eq!(
        unsafe { moe_cached(context, stream, &bad) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { moe_cached(foreign_context, foreign_stream, &cached_args) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { moe_cached(context, foreign_stream, &cached_args) },
        KESTREL_ERR_INVALID_ARG
    );

    // Shared expert present + gate scale, valid cached forward.
    let mut good_shared = cached_args;
    good_shared.shared_gate_up = shared_up;
    good_shared.shared_down = shared_down;
    good_shared.shared_gate_weight = shared_gate;
    good_shared.shared_intermediate_size = 2;
    assert_eq!(
        unsafe { moe_cached(context, stream, &good_shared) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { moe_cached(context, stream, &cached_args) },
        KESTREL_OK
    );
    let mut zero_args = cached_args;
    zero_args.hidden = make_tensor_view(hidden_buffer, KESTREL_DTYPE_F32, &[0, 4]);
    zero_args.out = make_tensor_view(out_buffer, KESTREL_DTYPE_F32, &[0, 4]);
    zero_args.selected_idx = make_tensor_view(zero_idx_buffer, KESTREL_DTYPE_UINT32, &[0, 2]);
    zero_args.selected_prob = make_tensor_view(zero_prob_buffer, KESTREL_DTYPE_F32, &[0, 2]);
    assert_eq!(
        unsafe { moe_cached(context, stream, &zero_args) },
        KESTREL_OK,
        "zero token cached forward"
    );

    for buffer in buffers {
        assert_eq!(unsafe { buffer_free(buffer) }, KESTREL_OK);
    }
    assert_eq!(unsafe { prepared_weight_destroy(short_router) }, KESTREL_OK);
    assert_eq!(unsafe { prepared_weight_destroy(router) }, KESTREL_OK);
    assert_eq!(unsafe { prepared_weight_destroy(shared_up) }, KESTREL_OK);
    assert_eq!(unsafe { prepared_weight_destroy(shared_down) }, KESTREL_OK);
    assert_eq!(unsafe { prepared_weight_destroy(shared_gate) }, KESTREL_OK);
    assert_eq!(
        unsafe { prepared_weight_destroy(bad_shared_up) },
        KESTREL_OK
    );
    assert_eq!(unsafe { pool_destroy(mismatch_pool) }, KESTREL_OK);
    assert_eq!(unsafe { pool_destroy(foreign_pool) }, KESTREL_OK);
    assert_eq!(unsafe { pool_destroy(cached_pool) }, KESTREL_OK);
    assert_eq!(unsafe { stream_destroy(foreign_stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(foreign_context) }, KESTREL_OK);
    assert_eq!(unsafe { stream_destroy(stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}
