// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of;
use std::sync::Mutex;

use kestrel_backend_abi::{
    KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32, KESTREL_OK, KestrelBackendApi,
    KestrelContext, KestrelMoeForwardCachedArgs, KestrelStatus, KestrelStream,
};

use super::*;

#[test]
fn moe_forward_cached_validates_pairing_shapes_pool_and_alias() {
    let fixture = Fixture::new();
    let context = fixture.context();
    let stream = fixture.stream();
    let layout = w4_layout();
    let pool = fixture.pool(layout, 4);
    let buffers: [Buffer; 5] = std::array::from_fn(|_| fixture.buffer());
    let shared_up = fixture.weight();
    let shared_down = fixture.weight();
    let shared_gate = fixture.weight();

    let args = cached_args(&buffers, &pool, Some(&shared_up), None, None);
    assert_invalid(
        context.moe_forward_cached(&stream, &args),
        "shared_gate_up and shared_down must both be present or both absent",
    );
    let args = cached_args(&buffers, &pool, None, None, Some(&shared_gate));
    assert_invalid(
        context.moe_forward_cached(&stream, &args),
        "shared_gate_weight requires shared_gate_up and shared_down",
    );
    let foreign = Fixture::new();
    let bad_weight = foreign.weight();
    let args = cached_args(&buffers, &pool, Some(&shared_up), Some(&bad_weight), None);
    assert_invalid(
        context.moe_forward_cached(&stream, &args),
        "prepared weight belongs to a different backend context",
    );
    let foreign_pool = foreign.pool(layout, 4);
    let args = cached_args(&buffers, &foreign_pool, None, None, None);
    assert_invalid(
        context.moe_forward_cached(&stream, &args),
        "expert pool belongs to a different backend context",
    );

    let args = cached_args(&buffers, &pool, None, None, None);
    assert_unsupported(
        context.moe_forward_cached(&stream, &args),
        "moe_forward_cached",
    );
    assert_invalid(
        context.moe_forward_cached(&foreign.stream(), &args),
        "stream belongs to a different backend context",
    );

    let bad_view = foreign.buffer();
    let mut bad_args = cached_args(&buffers, &pool, None, None, None);
    bad_args.out = view(&bad_view, KESTREL_DTYPE_F32, &[1, HIDDEN as u64]);
    assert_invalid(
        context.moe_forward_cached(&stream, &bad_args),
        "tensor view belongs to a different backend context",
    );
    let mut bad_args = cached_args(&buffers, &pool, None, None, None);
    bad_args.out = view(&buffers[1], KESTREL_DTYPE_F16, &[1, HIDDEN as u64]);
    assert_invalid(context.moe_forward_cached(&stream, &bad_args), "same dtype");
    let mut bad_args = cached_args(&buffers, &pool, None, None, None);
    bad_args.out = view(&buffers[0], KESTREL_DTYPE_F32, &[1, HIDDEN as u64]);
    assert_invalid(
        context.moe_forward_cached(&stream, &bad_args),
        "alias hidden",
    );
    let mut bad_args = cached_args(&buffers, &pool, None, None, None);
    bad_args.selected_idx = view(&buffers[2], KESTREL_DTYPE_F32, &[1, TOP_K as u64]);
    assert_invalid(
        context.moe_forward_cached(&stream, &bad_args),
        "selected_idx dtype",
    );
    let mut bad_args = cached_args(&buffers, &pool, None, None, None);
    bad_args.selected_prob = view(&buffers[3], KESTREL_DTYPE_F16, &[1, TOP_K as u64]);
    assert_invalid(
        context.moe_forward_cached(&stream, &bad_args),
        "selected_prob dtype",
    );
    let mut bad_args = cached_args(&buffers, &pool, None, None, None);
    bad_args.expert_slots = view(&buffers[4], KESTREL_DTYPE_F32, &[EXPERTS as u64]);
    assert_invalid(
        context.moe_forward_cached(&stream, &bad_args),
        "expert_slots dtype",
    );
    let mut bad_args = cached_args(&buffers, &pool, None, None, None);
    bad_args.expert_slots = view(&buffers[4], KESTREL_DTYPE_UINT32, &[EXPERTS as u64 + 1]);
    assert_invalid(
        context.moe_forward_cached(&stream, &bad_args),
        "expert_slots shape",
    );
    let mut bad_args = cached_args(&buffers, &pool, None, None, None);
    bad_args.moe_intermediate_size = 0;
    assert_invalid(
        context.moe_forward_cached(&stream, &bad_args),
        "moe_intermediate_size",
    );
    let mut bad_args = cached_args(&buffers, &pool, None, None, None);
    bad_args.shared_intermediate_size = 0;
    bad_args.shared_gate_up = Some(&shared_up);
    bad_args.shared_down = Some(&shared_down);
    assert_invalid(
        context.moe_forward_cached(&stream, &bad_args),
        "shared_intermediate_size",
    );

    let wrong_layout = ExpertPoolLayout {
        gate_up_cols: HIDDEN + 32,
        ..layout
    };
    let wrong_pool = fixture.pool(wrong_layout, 4);
    let args = cached_args(&buffers, &wrong_pool, None, None, None);
    assert_invalid(
        context.moe_forward_cached(&stream, &args),
        "does not match moe_intermediate_size",
    );

    let mut zero_args = cached_args(&buffers, &pool, None, None, None);
    zero_args.hidden = view(&buffers[0], KESTREL_DTYPE_F32, &[0, HIDDEN as u64]);
    zero_args.out = view(&buffers[1], KESTREL_DTYPE_F32, &[0, HIDDEN as u64]);
    zero_args.selected_idx = view(&buffers[2], KESTREL_DTYPE_UINT32, &[0, TOP_K as u64]);
    zero_args.selected_prob = view(&buffers[3], KESTREL_DTYPE_F32, &[0, TOP_K as u64]);
    assert_unsupported(
        context.moe_forward_cached(&stream, &zero_args),
        "moe_forward_cached",
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CachedCapture {
    struct_size: u32,
    flags: u32,
    hidden: usize,
    out: usize,
    selected_idx: usize,
    selected_prob: usize,
    expert_slots: usize,
    shared_gate_up: usize,
    shared_down: usize,
    shared_gate_weight: usize,
    pool: usize,
    num_experts: u32,
    top_k: u32,
    moe_intermediate_size: u32,
    shared_intermediate_size: u32,
    hidden_size: u32,
}

static CACHED_CAPTURE: Mutex<Option<CachedCapture>> = Mutex::new(None);

unsafe extern "C" fn capture_cached(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    args: *const KestrelMoeForwardCachedArgs,
) -> KestrelStatus {
    // SAFETY: test passes a pointer to a live KestrelMoeForwardCachedArgs.
    let args = unsafe { *args };
    *CACHED_CAPTURE.lock().expect("cached capture lock") = Some(CachedCapture {
        struct_size: args.struct_size,
        flags: args.flags,
        hidden: args.hidden.buffer as usize,
        out: args.out.buffer as usize,
        selected_idx: args.selected_idx.buffer as usize,
        selected_prob: args.selected_prob.buffer as usize,
        expert_slots: args.expert_slots.buffer as usize,
        shared_gate_up: args.shared_gate_up as usize,
        shared_down: args.shared_down as usize,
        shared_gate_weight: args.shared_gate_weight as usize,
        pool: args.pool as usize,
        num_experts: args.num_experts,
        top_k: args.top_k,
        moe_intermediate_size: args.moe_intermediate_size,
        shared_intermediate_size: args.shared_intermediate_size,
        hidden_size: args.hidden_size,
    });
    KESTREL_OK
}

#[test]
fn moe_forward_cached_forwards_fields_and_optional_weights() {
    let mut api = KestrelBackendApi::new();
    api.moe_forward_cached = Some(capture_cached);
    let fixture = Fixture::with_api(api);
    let context = fixture.context();
    let stream = fixture.stream();
    let layout = w4_layout();
    let pool = fixture.pool_at(0x5000 as *mut KestrelExpertPool, layout, 4);
    let buffers: [Buffer; 5] = std::array::from_fn(|_| fixture.buffer());
    let shared_up = fixture.weight_at(0x6000 as *mut KestrelPreparedWeight);
    let shared_down = fixture.weight_at(0x6100 as *mut KestrelPreparedWeight);
    let shared_gate = fixture.weight_at(0x6200 as *mut KestrelPreparedWeight);

    let args = cached_args(
        &buffers,
        &pool,
        Some(&shared_up),
        Some(&shared_down),
        Some(&shared_gate),
    );
    context
        .moe_forward_cached(&stream, &args)
        .expect("cached forwarded");
    let captured = CACHED_CAPTURE
        .lock()
        .expect("cached capture lock")
        .take()
        .expect("cached captured");
    assert_eq!(
        captured.struct_size,
        size_of::<KestrelMoeForwardCachedArgs>() as u32
    );
    assert_eq!(captured.flags, 0);
    assert_eq!(captured.hidden, args.hidden.buffer().raw() as usize);
    assert_eq!(captured.out, args.out.buffer().raw() as usize);
    assert_eq!(
        captured.selected_idx,
        args.selected_idx.buffer().raw() as usize
    );
    assert_eq!(
        captured.selected_prob,
        args.selected_prob.buffer().raw() as usize
    );
    assert_eq!(
        captured.expert_slots,
        args.expert_slots.buffer().raw() as usize
    );
    assert_eq!(captured.shared_gate_up, 0x6000);
    assert_eq!(captured.shared_down, 0x6100);
    assert_eq!(captured.shared_gate_weight, 0x6200);
    assert_eq!(captured.pool, 0x5000);
    assert_eq!(captured.num_experts, EXPERTS);
    assert_eq!(captured.top_k, TOP_K);
    assert_eq!(captured.moe_intermediate_size, INTERMEDIATE);
    assert_eq!(captured.shared_intermediate_size, INTERMEDIATE);
    assert_eq!(captured.hidden_size, HIDDEN);

    let args = cached_args(&buffers, &pool, None, None, None);
    context
        .moe_forward_cached(&stream, &args)
        .expect("cached forwarded without shared");
    let captured = CACHED_CAPTURE
        .lock()
        .expect("cached capture lock")
        .take()
        .expect("cached captured");
    assert_eq!(captured.shared_gate_up, 0);
    assert_eq!(captured.shared_down, 0);
    assert_eq!(captured.shared_gate_weight, 0);
}
