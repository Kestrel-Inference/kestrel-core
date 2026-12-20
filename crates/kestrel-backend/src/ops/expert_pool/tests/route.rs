// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of;
use std::ptr::NonNull;
use std::sync::Mutex;

use kestrel_backend_abi::{
    KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32, KESTREL_MOE_FLAG_NORM_TOPK_PROB,
    KESTREL_OK, KestrelBackendApi, KestrelContext, KestrelMoeRouteArgs, KestrelPreparedWeight,
    KestrelStatus, KestrelStream, KestrelWeightView,
};

use super::*;
use crate::view::WeightView;

#[test]
fn moe_route_validates_shapes_dtypes_context_and_router_weight() {
    let fixture = Fixture::new();
    let context = fixture.context();
    let stream = fixture.stream();
    let buffers: [Buffer; 3] = std::array::from_fn(|_| fixture.buffer());
    let router = fixture.weight();

    let args = route_args(&buffers, &router, true);
    assert_unsupported(context.moe_route(&stream, &args), "moe_route");

    let foreign = Fixture::new();
    assert_invalid(
        context.moe_route(&foreign.stream(), &args),
        "stream belongs to a different backend context",
    );
    let foreign_weight = foreign.weight();
    let mut foreign_args = route_args(&buffers, &foreign_weight, true);
    assert_invalid(
        context.moe_route(&stream, &foreign_args),
        "prepared weight belongs to a different backend context",
    );
    foreign_args.router_weight = &router;
    let bad_hidden_buffer = foreign.buffer();
    foreign_args.hidden = view(&bad_hidden_buffer, KESTREL_DTYPE_F32, &[1, HIDDEN as u64]);
    assert_invalid(
        context.moe_route(&stream, &foreign_args),
        "tensor view belongs to a different backend context",
    );

    let mut bad_dtype = route_args(&buffers, &router, true);
    bad_dtype.hidden = view(&buffers[0], KESTREL_DTYPE_INT32, &[1, HIDDEN as u64]);
    assert_invalid(context.moe_route(&stream, &bad_dtype), "hidden dtype");
    let mut bad_dtype = route_args(&buffers, &router, true);
    bad_dtype.selected_idx = view(&buffers[1], KESTREL_DTYPE_F32, &[1, TOP_K as u64]);
    assert_invalid(context.moe_route(&stream, &bad_dtype), "selected_idx dtype");
    let mut bad_dtype = route_args(&buffers, &router, true);
    bad_dtype.selected_prob = view(&buffers[2], KESTREL_DTYPE_UINT32, &[1, TOP_K as u64]);
    assert_invalid(
        context.moe_route(&stream, &bad_dtype),
        "selected_prob dtype",
    );
    let mut bad_shape = route_args(&buffers, &router, true);
    bad_shape.selected_idx = view(&buffers[1], KESTREL_DTYPE_UINT32, &[1, 1]);
    assert_invalid(context.moe_route(&stream, &bad_shape), "selected_idx shape");
    let mut bad_shape = route_args(&buffers, &router, true);
    bad_shape.hidden = view(&buffers[0], KESTREL_DTYPE_F32, &[1, HIDDEN as u64 - 1]);
    assert_invalid(context.moe_route(&stream, &bad_shape), "hidden shape");
    let mut bad_geometry = route_args(&buffers, &router, true);
    bad_geometry.top_k = 0;
    assert_invalid(context.moe_route(&stream, &bad_geometry), "top_k");
    let mut bad_geometry = route_args(&buffers, &router, true);
    bad_geometry.top_k = EXPERTS + 1;
    assert_invalid(context.moe_route(&stream, &bad_geometry), "top_k");
    let mut bad_geometry = route_args(&buffers, &router, true);
    bad_geometry.num_experts = 0;
    assert_invalid(context.moe_route(&stream, &bad_geometry), "num_experts");
    let mut bad_geometry = route_args(&buffers, &router, true);
    bad_geometry.hidden_size = 0;
    assert_invalid(context.moe_route(&stream, &bad_geometry), "hidden_size");

    unsafe extern "C" fn fake_prepare(
        _context: *mut KestrelContext,
        _weight: *const KestrelWeightView,
        out: *mut *mut KestrelPreparedWeight,
    ) -> KestrelStatus {
        // SAFETY: test passes a valid out pointer.
        unsafe { *out = NonNull::<KestrelPreparedWeight>::dangling().as_ptr() };
        KESTREL_OK
    }
    let mut api = KestrelBackendApi::new();
    api.prepare_weight = Some(fake_prepare);
    let fixture = Fixture::with_api(api);
    let context = fixture.context();
    let stream = fixture.stream();
    let buffers: [Buffer; 3] = std::array::from_fn(|_| fixture.buffer());
    let data = vec![0u8; 3 * HIDDEN as usize * 4];
    let weight_view =
        WeightView::host(KESTREL_DTYPE_F32, &[3, HIDDEN as u64], &data).expect("valid weight view");
    let wrong_router = context
        .prepare_weight(&weight_view)
        .expect("prepared wrong router");
    let args = route_args(&buffers, &wrong_router, true);
    assert_invalid(context.moe_route(&stream, &args), "router_weight");

    let zero_weight = fixture.weight();
    let mut zero_args = route_args(&buffers, &zero_weight, false);
    zero_args.hidden = view(&buffers[0], KESTREL_DTYPE_F32, &[0, HIDDEN as u64]);
    zero_args.selected_idx = view(&buffers[1], KESTREL_DTYPE_UINT32, &[0, TOP_K as u64]);
    zero_args.selected_prob = view(&buffers[2], KESTREL_DTYPE_F32, &[0, TOP_K as u64]);
    assert_unsupported(context.moe_route(&stream, &zero_args), "moe_route");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RouteCapture {
    struct_size: u32,
    flags: u32,
    hidden: usize,
    router_weight: usize,
    selected_idx: usize,
    selected_prob: usize,
    num_experts: u32,
    top_k: u32,
    hidden_size: u32,
}

static ROUTE_CAPTURE: Mutex<Option<RouteCapture>> = Mutex::new(None);

unsafe extern "C" fn capture_route(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    args: *const KestrelMoeRouteArgs,
) -> KestrelStatus {
    // SAFETY: test passes a pointer to a live KestrelMoeRouteArgs.
    let args = unsafe { *args };
    *ROUTE_CAPTURE.lock().expect("route capture lock") = Some(RouteCapture {
        struct_size: args.struct_size,
        flags: args.flags,
        hidden: args.hidden.buffer as usize,
        router_weight: args.router_weight as usize,
        selected_idx: args.selected_idx.buffer as usize,
        selected_prob: args.selected_prob.buffer as usize,
        num_experts: args.num_experts,
        top_k: args.top_k,
        hidden_size: args.hidden_size,
    });
    KESTREL_OK
}

#[test]
fn moe_route_forwards_fields_and_norm_flag() {
    let mut api = KestrelBackendApi::new();
    api.moe_route = Some(capture_route);
    let fixture = Fixture::with_api(api);
    let context = fixture.context();
    let stream = fixture.stream();
    let buffers: [Buffer; 3] = std::array::from_fn(|_| fixture.buffer());
    let router = fixture.weight_at(0x4000 as *mut KestrelPreparedWeight);
    let args = route_args(&buffers, &router, true);
    context.moe_route(&stream, &args).expect("route forwarded");
    let captured = ROUTE_CAPTURE
        .lock()
        .expect("route capture lock")
        .take()
        .expect("route captured");
    assert_eq!(
        captured.struct_size,
        size_of::<KestrelMoeRouteArgs>() as u32
    );
    assert_eq!(captured.flags, KESTREL_MOE_FLAG_NORM_TOPK_PROB);
    assert_eq!(captured.hidden, args.hidden.buffer().raw() as usize);
    assert_eq!(captured.router_weight, 0x4000);
    assert_eq!(
        captured.selected_idx,
        args.selected_idx.buffer().raw() as usize
    );
    assert_eq!(
        captured.selected_prob,
        args.selected_prob.buffer().raw() as usize
    );
    assert_eq!(captured.num_experts, EXPERTS);
    assert_eq!(captured.top_k, TOP_K);
    assert_eq!(captured.hidden_size, HIDDEN);

    let args = route_args(&buffers, &router, false);
    context
        .moe_route(&stream, &args)
        .expect("route forwarded without norm");
    let captured = ROUTE_CAPTURE
        .lock()
        .expect("route capture lock")
        .take()
        .expect("route captured");
    assert_eq!(captured.flags, 0);
}
