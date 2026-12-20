// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

use kestrel_backend_abi::{
    KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32, KESTREL_ERR_UNSUPPORTED,
    KESTREL_MOE_FLAG_NORM_TOPK_PROB, KESTREL_OK, KestrelBackendApi, KestrelBuffer, KestrelContext,
    KestrelMoeForwardArgs, KestrelPreparedWeight, KestrelSampleArgs, KestrelStatus, KestrelStream,
};

use super::{MoeForwardArgs, SampleArgs, SigmoidMulArgs, TopkArgs};
use crate::error::BackendError;
use crate::handles::{Buffer, Context, PreparedWeight, Stream};
use crate::inner::ContextInner;
use crate::view::TensorView;

struct Fixture {
    inner: Arc<ContextInner>,
}

impl Fixture {
    fn new() -> Self {
        Self {
            inner: ContextInner::for_test(),
        }
    }

    fn with_api(api: KestrelBackendApi) -> Self {
        Self {
            inner: ContextInner::for_test_with_api(api),
        }
    }

    fn context(&self) -> Context {
        Context {
            inner: Arc::clone(&self.inner),
        }
    }

    fn stream(&self) -> Stream {
        Stream::new(Arc::clone(&self.inner), null_mut())
    }

    fn buffer(&self) -> Buffer {
        let raw = std::ptr::NonNull::<KestrelBuffer>::dangling().as_ptr();
        Buffer::new(Arc::clone(&self.inner), raw, 64)
    }

    fn weight(&self) -> PreparedWeight {
        let raw = std::ptr::NonNull::<KestrelPreparedWeight>::dangling().as_ptr();
        PreparedWeight::new(Arc::clone(&self.inner), raw)
    }
}

fn f32_view(buffer: &Buffer) -> TensorView<'_> {
    TensorView::dense(buffer, KESTREL_DTYPE_F32, &[1]).expect("valid test view")
}

fn assert_unsupported(result: Result<(), BackendError>, expected_operation: &'static str) {
    let error = result.expect_err("missing optional vtable entry should be unsupported");
    match error {
        BackendError::Status {
            operation,
            code,
            name,
        } => {
            assert_eq!(operation, expected_operation);
            assert_eq!(code, KESTREL_ERR_UNSUPPORTED);
            assert_eq!(name, "KESTREL_ERR_UNSUPPORTED");
        }
        other => panic!("expected Status UNSUPPORTED, got {other:?}"),
    }
}

fn build_sigmoid_mul_args(buffers: &[Buffer; 3]) -> SigmoidMulArgs<'_> {
    SigmoidMulArgs {
        value: f32_view(&buffers[0]),
        gate: f32_view(&buffers[1]),
        out: f32_view(&buffers[2]),
    }
}

fn build_moe_args<'a>(
    buffers: &'a [Buffer; 2],
    router: &'a PreparedWeight,
    gate_up: &'a [&'a PreparedWeight],
    down: &'a [&'a PreparedWeight],
    shared_gate_up: Option<&'a PreparedWeight>,
    shared_down: Option<&'a PreparedWeight>,
    shared_gate_weight: Option<&'a PreparedWeight>,
) -> MoeForwardArgs<'a> {
    MoeForwardArgs {
        hidden: f32_view(&buffers[0]),
        out: f32_view(&buffers[1]),
        router_weight: router,
        expert_gate_up: gate_up,
        expert_down: down,
        shared_gate_up,
        shared_down,
        shared_gate_weight,
        num_experts: 2,
        top_k: 1,
        moe_intermediate_size: 4,
        shared_intermediate_size: 4,
        hidden_size: 8,
        norm_topk_prob: true,
    }
}

static SAMPLE_CAPTURE: Mutex<Option<(usize, u32)>> = Mutex::new(None);

unsafe extern "C" fn capturing_sample(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    args: *const KestrelSampleArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_UNSUPPORTED;
    }
    // SAFETY: host passes a valid KestrelSampleArgs for the call duration.
    let args = unsafe { &*args };
    *SAMPLE_CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) =
        Some((args.min_p as usize, args.num_rows));
    KESTREL_OK
}

#[test]
fn sample_forwards_min_p_pointer_and_validates_length() {
    let mut api = KestrelBackendApi::new();
    api.sample = Some(capturing_sample);
    let fixture = Fixture::with_api(api);
    let context = fixture.context();
    let stream = fixture.stream();
    let logits_buffer = fixture.buffer();
    let out_buffer = fixture.buffer();
    let temperatures = [0.5f32];
    let top_p = [1.0f32];
    let top_k = [0u32];
    let seeds = [7u64];
    let min_p = [0.25f32];
    let args = SampleArgs {
        logits: TensorView::dense(&logits_buffer, KESTREL_DTYPE_F32, &[1, 2]).expect("logits view"),
        out_tokens: TensorView::dense(&out_buffer, KESTREL_DTYPE_UINT32, &[1]).expect("out view"),
        temperatures: &temperatures,
        top_p: &top_p,
        top_k: &top_k,
        seeds: &seeds,
        min_p: &min_p,
    };
    context.sample(&stream, &args).expect("sample forwards");
    assert_eq!(
        *SAMPLE_CAPTURE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        Some((min_p.as_ptr() as usize, 1))
    );

    let empty: [f32; 0] = [];
    let bad = SampleArgs {
        logits: TensorView::dense(&logits_buffer, KESTREL_DTYPE_F32, &[1, 2]).expect("logits view"),
        out_tokens: TensorView::dense(&out_buffer, KESTREL_DTYPE_UINT32, &[1]).expect("out view"),
        temperatures: &temperatures,
        top_p: &top_p,
        top_k: &top_k,
        seeds: &seeds,
        min_p: &empty,
    };
    assert!(matches!(
        context.sample(&stream, &bad),
        Err(BackendError::InvalidArgument { .. })
    ));
}

#[test]
fn sigmoid_mul_validates_view_context_and_missing_entry() {
    let fixture = Fixture::new();
    let context = fixture.context();
    let stream = fixture.stream();
    let buffers: [Buffer; 3] = std::array::from_fn(|_| fixture.buffer());

    let args = build_sigmoid_mul_args(&buffers);
    assert_unsupported(context.sigmoid_mul(&stream, &args), "sigmoid_mul");

    let foreign = Fixture::new();
    let mut mixed: [Buffer; 3] = std::array::from_fn(|_| fixture.buffer());
    mixed[2] = foreign.buffer();
    let args = build_sigmoid_mul_args(&mixed);
    let error = context
        .sigmoid_mul(&stream, &args)
        .expect_err("foreign tensor view");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
    assert!(
        error
            .to_string()
            .contains("tensor view belongs to a different backend context")
    );
}

#[test]
fn moe_forward_validates_expert_lengths_shared_pairing_and_context() {
    let fixture = Fixture::new();
    let context = fixture.context();
    let stream = fixture.stream();
    let buffers: [Buffer; 2] = std::array::from_fn(|_| fixture.buffer());
    let router = fixture.weight();
    let gate_up_weights: Vec<PreparedWeight> = (0..2).map(|_| fixture.weight()).collect();
    let down_weights: Vec<PreparedWeight> = (0..2).map(|_| fixture.weight()).collect();
    let gate_up: Vec<&PreparedWeight> = gate_up_weights.iter().collect();
    let down: Vec<&PreparedWeight> = down_weights.iter().collect();

    let args = build_moe_args(&buffers, &router, &gate_up[..1], &down, None, None, None);
    let error = context
        .moe_forward(&stream, &args)
        .expect_err("short expert_gate_up");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
    assert!(error.to_string().contains("expert_gate_up"));

    let args = build_moe_args(&buffers, &router, &gate_up, &down[..1], None, None, None);
    let error = context
        .moe_forward(&stream, &args)
        .expect_err("short expert_down");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
    assert!(error.to_string().contains("expert_down"));

    let shared = fixture.weight();
    let args = build_moe_args(
        &buffers,
        &router,
        &gate_up,
        &down,
        Some(&shared),
        None,
        None,
    );
    let error = context
        .moe_forward(&stream, &args)
        .expect_err("unpaired shared weights");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
    assert!(error.to_string().contains("shared_gate_up and shared_down"));

    let args = build_moe_args(
        &buffers,
        &router,
        &gate_up,
        &down,
        None,
        None,
        Some(&shared),
    );
    let error = context
        .moe_forward(&stream, &args)
        .expect_err("shared gate without shared weights");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
    assert!(
        error
            .to_string()
            .contains("shared_gate_weight requires shared_gate_up and shared_down")
    );

    let foreign = Fixture::new();
    let bad_weight = foreign.weight();
    let mixed_gate_up = [&gate_up_weights[0], &bad_weight];
    let args = build_moe_args(&buffers, &router, &mixed_gate_up, &down, None, None, None);
    let error = context
        .moe_forward(&stream, &args)
        .expect_err("foreign expert weight");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
    assert!(
        error
            .to_string()
            .contains("prepared weight belongs to a different backend context")
    );

    let args = build_moe_args(&buffers, &router, &gate_up, &down, None, None, None);
    assert_unsupported(context.moe_forward(&stream, &args), "moe_forward");
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MoeCapture {
    struct_size: u32,
    flags: u32,
    num_experts: u32,
    top_k: u32,
    hidden_buffer: usize,
    out_buffer: usize,
    shared_gate_up: usize,
    shared_down: usize,
    shared_gate_weight: usize,
    expert_gate_up: Vec<usize>,
    expert_down: Vec<usize>,
}

static MOE_CAPTURE: Mutex<Option<MoeCapture>> = Mutex::new(None);

unsafe extern "C" fn capture_moe(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    args: *const KestrelMoeForwardArgs,
) -> KestrelStatus {
    // SAFETY: the test passes a pointer to a live KestrelMoeForwardArgs and valid arrays.
    let args = unsafe { *args };
    let gate_up = if args.expert_gate_up.is_null() || args.num_experts == 0 {
        Vec::new()
    } else {
        // SAFETY: host guarantees num_experts entries in the expert pointer array.
        let entries =
            unsafe { std::slice::from_raw_parts(args.expert_gate_up, args.num_experts as usize) };
        entries
            .iter()
            .map(|&entry| entry as usize)
            .collect::<Vec<_>>()
    };
    let down = if args.expert_down.is_null() || args.num_experts == 0 {
        Vec::new()
    } else {
        // SAFETY: host guarantees num_experts entries in the expert pointer array.
        let entries =
            unsafe { std::slice::from_raw_parts(args.expert_down, args.num_experts as usize) };
        entries
            .iter()
            .map(|&entry| entry as usize)
            .collect::<Vec<_>>()
    };
    *MOE_CAPTURE.lock().expect("moe capture lock") = Some(MoeCapture {
        struct_size: args.struct_size,
        flags: args.flags,
        num_experts: args.num_experts,
        top_k: args.top_k,
        hidden_buffer: args.hidden.buffer as usize,
        out_buffer: args.out.buffer as usize,
        shared_gate_up: args.shared_gate_up as usize,
        shared_down: args.shared_down as usize,
        shared_gate_weight: args.shared_gate_weight as usize,
        expert_gate_up: gate_up,
        expert_down: down,
    });
    KESTREL_OK
}

#[test]
fn moe_forward_passes_struct_size_flags_and_weight_pointers_to_plugin() {
    let mut api = KestrelBackendApi::new();
    api.moe_forward = Some(capture_moe);
    let fixture = Fixture::with_api(api);
    let context = fixture.context();
    let stream = fixture.stream();
    let buffers: [Buffer; 2] = std::array::from_fn(|_| fixture.buffer());
    let router = fixture.weight();
    let gate_up_weights: Vec<PreparedWeight> = (0..2).map(|_| fixture.weight()).collect();
    let down_weights: Vec<PreparedWeight> = (0..2).map(|_| fixture.weight()).collect();
    let gate_up: Vec<&PreparedWeight> = gate_up_weights.iter().collect();
    let down: Vec<&PreparedWeight> = down_weights.iter().collect();
    let shared_gate_up = fixture.weight();
    let shared_down = fixture.weight();
    let shared_gate_weight = fixture.weight();
    let mut args = build_moe_args(
        &buffers,
        &router,
        &gate_up,
        &down,
        Some(&shared_gate_up),
        Some(&shared_down),
        Some(&shared_gate_weight),
    );
    args.norm_topk_prob = true;
    context
        .moe_forward(&stream, &args)
        .expect("captured moe_forward succeeds");

    let captured = MOE_CAPTURE
        .lock()
        .expect("moe capture lock")
        .take()
        .expect("moe captured args");
    assert_eq!(
        captured.struct_size,
        size_of::<KestrelMoeForwardArgs>() as u32
    );
    assert_eq!(captured.flags, KESTREL_MOE_FLAG_NORM_TOPK_PROB);
    assert_eq!(captured.num_experts, 2);
    assert_eq!(captured.top_k, 1);
    assert_eq!(captured.hidden_buffer, args.hidden.buffer().raw() as usize);
    assert_eq!(captured.out_buffer, args.out.buffer().raw() as usize);
    assert_eq!(captured.shared_gate_up, shared_gate_up.raw() as usize);
    assert_eq!(captured.shared_down, shared_down.raw() as usize);
    assert_eq!(
        captured.shared_gate_weight,
        shared_gate_weight.raw() as usize
    );
    assert_eq!(
        captured.expert_gate_up,
        vec![
            gate_up_weights[0].raw() as usize,
            gate_up_weights[1].raw() as usize,
        ]
    );
    assert_eq!(
        captured.expert_down,
        vec![
            down_weights[0].raw() as usize,
            down_weights[1].raw() as usize
        ]
    );

    args.norm_topk_prob = false;
    context
        .moe_forward(&stream, &args)
        .expect("captured moe_forward succeeds");
    let captured = MOE_CAPTURE
        .lock()
        .expect("moe capture lock")
        .take()
        .expect("moe captured args");
    assert_eq!(captured.flags, 0);
}

#[test]
fn topk_missing_entry_maps_to_unsupported() {
    let fixture = Fixture::new();
    let context = fixture.context();
    let stream = fixture.stream();
    let buffers: [Buffer; 2] = std::array::from_fn(|_| fixture.buffer());
    let args = TopkArgs {
        logits: TensorView::dense(&buffers[0], KESTREL_DTYPE_F32, &[1, 4]).expect("logits"),
        out_indices: TensorView::dense(
            &buffers[1],
            kestrel_backend_abi::KESTREL_DTYPE_UINT32,
            &[1, 1],
        )
        .expect("indices"),
        out_values: None,
        rows: 1,
        vocab: 4,
        k: 1,
    };
    assert_unsupported(context.topk(&stream, &args), "topk");
}
