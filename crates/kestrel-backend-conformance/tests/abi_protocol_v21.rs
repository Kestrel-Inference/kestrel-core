// SPDX-License-Identifier: Apache-2.0

mod common;

use core::mem::{offset_of, size_of};
use core::ptr;

use kestrel_backend_abi::*;

use common::Symbols;

const ROWS: u64 = 2;
const WIDTH: u64 = 3;
const ADD_LEN: usize = (ROWS * WIDTH * 2) as usize;
const OUT_LEN: usize = (ROWS * WIDTH) as usize;

const INPUT_A0: [f32; ADD_LEN] = [
    0.5, -1.0, 1.5, 0.25, -0.75, 1.0, 2.0, -1.25, 0.75, -0.5, 1.25, -1.5,
];
const INPUT_B0: [f32; ADD_LEN] = [
    -0.25, 0.75, -1.0, 0.5, 1.25, -0.5, -1.5, 0.25, 1.0, -0.75, 1.5, 0.5,
];
const INPUT_A1: [f32; ADD_LEN] = [
    1.0, 0.5, -0.25, 1.5, -1.0, 0.75, -0.5, 1.25, -1.5, 2.0, 0.25, -0.75,
];
const INPUT_B1: [f32; ADD_LEN] = [
    0.25, -0.5, 0.75, -1.25, 1.0, -1.5, 1.5, -0.75, 0.5, -1.0, 0.25, 1.0,
];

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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn expected_output(a: &[f32], b: &[f32]) -> Vec<f64> {
    let mut mid = Vec::with_capacity(a.len());
    for (&left, &right) in a.iter().zip(b.iter()) {
        mid.push(left as f64 + right as f64);
    }
    let mut out = Vec::with_capacity(OUT_LEN);
    let width = WIDTH as usize;
    for row in 0..ROWS as usize {
        let base = row * width * 2;
        for col in 0..width {
            let gate = mid[base + col];
            let up = mid[base + width + col];
            out.push(gate / (1.0 + (-gate).exp()) * up);
        }
    }
    out
}

fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&actual_value, &expected_value)) in actual.iter().zip(expected.iter()).enumerate()
    {
        let difference = (actual_value as f64 - expected_value).abs();
        let tolerance = 2e-4 + 2e-4 * expected_value.abs();
        assert!(
            difference <= tolerance,
            "{label}[{index}]: actual={actual_value} expected={expected_value}"
        );
    }
}

fn upload_bytes(
    api: &KestrelBackendApi,
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    bytes: &[u8],
) -> *mut KestrelBuffer {
    let alloc = api.buffer_alloc.expect("buffer_alloc");
    let copy = api.copy_h2d.expect("copy_h2d");
    let sync = api.stream_sync.expect("stream_sync");
    let mut buffer = ptr::null_mut();
    assert_eq!(
        unsafe { alloc(context, bytes.len() as u64, &mut buffer) },
        KESTREL_OK
    );
    assert!(!buffer.is_null());
    assert_eq!(
        unsafe { copy(stream, bytes.as_ptr().cast(), buffer, 0, bytes.len() as u64) },
        KESTREL_OK
    );
    assert_eq!(unsafe { sync(stream) }, KESTREL_OK);
    buffer
}

fn add_args(
    a: *mut KestrelBuffer,
    b: *mut KestrelBuffer,
    out: *mut KestrelBuffer,
) -> KestrelAddArgs {
    let mut args = KestrelAddArgs::new();
    let shape = [ROWS, WIDTH * 2];
    args.a = make_tensor_view(a, KESTREL_DTYPE_F32, &shape);
    args.b = make_tensor_view(b, KESTREL_DTYPE_F32, &shape);
    args.out = make_tensor_view(out, KESTREL_DTYPE_F32, &shape);
    args
}

fn silu_args(input: *mut KestrelBuffer, out: *mut KestrelBuffer) -> KestrelSiluMulArgs {
    let mut args = KestrelSiluMulArgs::new();
    args.input = make_tensor_view(input, KESTREL_DTYPE_F32, &[ROWS, WIDTH * 2]);
    args.out = make_tensor_view(out, KESTREL_DTYPE_F32, &[ROWS, WIDTH]);
    args
}

#[test]
#[ignore = "requires built plugin cdylib; run tools/v3/check_p0.sh"]
fn graph_capture_replay_v21_protocol() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    assert_eq!(info.abi_major, 1);
    assert_eq!(info.abi_minor, 0);
    assert_eq!(info.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    assert_eq!(KESTREL_BACKEND_ABI_MAJOR, 1);
    assert_eq!(KESTREL_BACKEND_ABI_MINOR, 0);
    assert_eq!(KESTREL_BACKEND_API_SIZE, 400);
    assert_eq!(size_of::<KestrelBackendApi>(), 400);
    assert_eq!(offset_of!(KestrelBackendApi, query_extension), 288);
    assert_eq!(offset_of!(KestrelBackendApi, moe_forward_cached), 352);
    assert_eq!(offset_of!(KestrelBackendApi, stream_begin_capture), 360);
    assert_eq!(offset_of!(KestrelBackendApi, stream_end_capture), 368);
    assert_eq!(offset_of!(KestrelBackendApi, graph_launch), 376);
    assert_eq!(offset_of!(KestrelBackendApi, graph_destroy), 384);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_upload_batch), 392);

    // Version matching is exact: only query/open with minor 0 succeeds.
    let mut rejected_info = empty_plugin_info();
    for want_minor in [1u32, 2u32, 3u32, KESTREL_BACKEND_ABI_MINOR + 1] {
        assert_eq!(
            unsafe { (symbols.query)(KESTREL_BACKEND_ABI_MAJOR, want_minor, &mut rejected_info,) },
            KESTREL_ERR_UNSUPPORTED,
            "query with minor {want_minor}"
        );
    }
    let mut rejected_plugin = ptr::null_mut();
    let mut rejected_api: *const KestrelBackendApi = ptr::null();
    for open_minor in [1u32, 2u32, 3u32, KESTREL_BACKEND_ABI_MINOR + 1] {
        assert_eq!(
            unsafe {
                (symbols.open)(
                    KESTREL_BACKEND_ABI_MAJOR,
                    open_minor,
                    &info,
                    &mut rejected_plugin,
                    &mut rejected_api,
                )
            },
            KESTREL_ERR_UNSUPPORTED,
            "open with minor {open_minor}"
        );
        assert!(rejected_plugin.is_null());
        assert!(rejected_api.is_null());
    }

    let (plugin, api) = symbols.open_plugin(&info);
    assert_eq!(api.struct_size as usize, size_of::<KestrelBackendApi>());
    assert_eq!(api.struct_size, KESTREL_BACKEND_API_SIZE);
    assert!(api.struct_size >= KESTREL_BACKEND_API_SIZE);

    let begin = api.stream_begin_capture;
    let end = api.stream_end_capture;
    let launch = api.graph_launch;
    let destroy = api.graph_destroy;
    let present = [
        begin.is_some(),
        end.is_some(),
        launch.is_some(),
        destroy.is_some(),
    ]
    .into_iter()
    .filter(|&present| present)
    .count();
    if present == 0 {
        println!(
            "skipped: plugin vtable exposes no graph entries (optional graph capture unsupported)"
        );
        assert_eq!(
            unsafe { (api.plugin_release.expect("plugin_release"))(plugin) },
            KESTREL_OK
        );
        return;
    }
    assert_eq!(
        present, 4,
        "graph entries must be provided as a complete optional set"
    );
    let begin = begin.expect("stream_begin_capture");
    let end = end.expect("stream_end_capture");
    let launch = launch.expect("graph_launch");
    let destroy = destroy.expect("graph_destroy");

    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let stream_create = api.stream_create.expect("stream_create");
    let stream_destroy = api.stream_destroy.expect("stream_destroy");
    let stream_sync = api.stream_sync.expect("stream_sync");
    let buffer_free = api.buffer_free.expect("buffer_free");
    let copy_h2d = api.copy_h2d.expect("copy_h2d");
    let copy_d2h = api.copy_d2h.expect("copy_d2h");
    let memset = api.memset_bytes.expect("memset_bytes");
    let add = api.add.expect("add");
    let silu = api.silu_and_mul.expect("silu_and_mul");
    let release = api.plugin_release.expect("plugin_release");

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

    let mut buffers: Vec<*mut KestrelBuffer> = Vec::new();
    let mut alloc_upload = |context: *mut KestrelContext,
                            stream: *mut KestrelStream,
                            bytes: &[u8]|
     -> *mut KestrelBuffer {
        let buffer = upload_bytes(&api, context, stream, bytes);
        buffers.push(buffer);
        buffer
    };

    let a_buffer = alloc_upload(context, stream, &f32_bytes(&INPUT_A0));
    let b_buffer = alloc_upload(context, stream, &f32_bytes(&INPUT_B0));
    let mid_buffer = alloc_upload(context, stream, &[0u8; ADD_LEN * 4]);
    let out_buffer = alloc_upload(context, stream, &[0u8; OUT_LEN * 4]);
    let add_op = add_args(a_buffer, b_buffer, mid_buffer);
    let silu_op = silu_args(mid_buffer, out_buffer);

    assert_eq!(unsafe { begin(context, stream) }, KESTREL_OK);
    assert_eq!(unsafe { add(context, stream, &add_op) }, KESTREL_OK);
    assert_eq!(unsafe { silu(context, stream, &silu_op) }, KESTREL_OK);
    let mut graph = ptr::null_mut();
    assert_eq!(unsafe { end(context, stream, &mut graph) }, KESTREL_OK);
    assert!(!graph.is_null(), "end_capture returned null graph");

    let cases = [
        (&INPUT_A0, &INPUT_B0),
        (&INPUT_A1, &INPUT_B1),
        (&INPUT_A0, &INPUT_B0),
    ];
    for (case_index, (input_a, input_b)) in cases.into_iter().enumerate() {
        let a_bytes = f32_bytes(input_a);
        let b_bytes = f32_bytes(input_b);
        assert_eq!(
            unsafe {
                copy_h2d(
                    stream,
                    a_bytes.as_ptr().cast(),
                    a_buffer,
                    0,
                    a_bytes.len() as u64,
                )
            },
            KESTREL_OK
        );
        assert_eq!(
            unsafe {
                copy_h2d(
                    stream,
                    b_bytes.as_ptr().cast(),
                    b_buffer,
                    0,
                    b_bytes.len() as u64,
                )
            },
            KESTREL_OK
        );
        assert_eq!(
            unsafe { memset(stream, out_buffer, 0, 0, (OUT_LEN * 4) as u64) },
            KESTREL_OK
        );
        assert_eq!(unsafe { stream_sync(stream) }, KESTREL_OK);
        assert_eq!(
            unsafe { launch(context, stream, graph) },
            KESTREL_OK,
            "graph launch case {case_index}"
        );
        assert_eq!(unsafe { stream_sync(stream) }, KESTREL_OK);
        let mut out_bytes = [0u8; OUT_LEN * 4];
        assert_eq!(
            unsafe {
                copy_d2h(
                    stream,
                    out_buffer,
                    0,
                    out_bytes.as_mut_ptr().cast(),
                    out_bytes.len() as u64,
                )
            },
            KESTREL_OK
        );
        let actual = decode_f32(&out_bytes);
        let expected = expected_output(input_a, input_b);
        assert_close(
            &actual,
            &expected,
            &format!("graph replay case {case_index}"),
        );
    }

    // end_capture without an active capture is invalid and clears out.
    let mut stray_graph = ptr::null_mut();
    assert_eq!(
        unsafe { end(context, stream, &mut stray_graph) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(stray_graph.is_null());

    // Double begin is invalid and leaves the active capture intact; launch is
    // rejected while the stream is capturing.
    assert_eq!(unsafe { begin(context, stream) }, KESTREL_OK);
    assert_eq!(unsafe { begin(context, stream) }, KESTREL_ERR_INVALID_ARG);
    assert_eq!(
        unsafe { launch(context, stream, graph) },
        KESTREL_ERR_INVALID_ARG,
        "graph launch on a capturing stream"
    );
    assert_eq!(unsafe { add(context, stream, &add_op) }, KESTREL_OK);
    let mut extra_graph = ptr::null_mut();
    assert_eq!(
        unsafe { end(context, stream, &mut extra_graph) },
        KESTREL_OK
    );
    assert!(!extra_graph.is_null());
    assert_eq!(unsafe { destroy(extra_graph) }, KESTREL_OK);

    // Foreign object and null validation.
    assert_eq!(
        unsafe { begin(ptr::null_mut(), stream) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { begin(context, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { begin(context, foreign_stream) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { begin(foreign_context, stream) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { launch(ptr::null_mut(), stream, graph) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { launch(context, ptr::null_mut(), graph) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { launch(context, stream, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(unsafe { destroy(ptr::null_mut()) }, KESTREL_ERR_INVALID_ARG);
    let mut bogus = 0u64;
    assert_eq!(
        unsafe { destroy((&mut bogus as *mut u64).cast::<KestrelGraph>()) },
        KESTREL_ERR_INVALID_ARG
    );

    let foreign_a = alloc_upload(foreign_context, foreign_stream, &f32_bytes(&INPUT_A0));
    let foreign_b = alloc_upload(foreign_context, foreign_stream, &f32_bytes(&INPUT_B0));
    let foreign_out = alloc_upload(foreign_context, foreign_stream, &[0u8; ADD_LEN * 4]);
    let foreign_add = add_args(foreign_a, foreign_b, foreign_out);
    assert_eq!(
        unsafe { begin(foreign_context, foreign_stream) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { add(foreign_context, foreign_stream, &foreign_add) },
        KESTREL_OK
    );
    let mut foreign_graph = ptr::null_mut();
    assert_eq!(
        unsafe { end(foreign_context, foreign_stream, &mut foreign_graph) },
        KESTREL_OK
    );
    assert!(!foreign_graph.is_null());
    assert_eq!(
        unsafe { launch(context, stream, foreign_graph) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { launch(foreign_context, foreign_stream, graph) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(unsafe { destroy(foreign_graph) }, KESTREL_OK);

    // Capture failure leaves the stream usable and clears the out handle.
    assert_eq!(unsafe { begin(context, stream) }, KESTREL_OK);
    assert_eq!(unsafe { add(context, stream, &add_op) }, KESTREL_OK);
    assert_ne!(
        unsafe { stream_sync(stream) },
        KESTREL_OK,
        "synchronizing a capturing stream must fail"
    );
    let mut failed_out = 0u64;
    let mut failed_graph = (&mut failed_out as *mut u64).cast::<KestrelGraph>();
    assert_ne!(
        unsafe { end(context, stream, &mut failed_graph) },
        KESTREL_OK,
        "invalidated capture must fail at end_capture"
    );
    assert!(failed_graph.is_null(), "failed end_capture must clear out");
    assert_eq!(unsafe { stream_sync(stream) }, KESTREL_OK);
    assert_eq!(
        unsafe { memset(stream, out_buffer, 0, 0, (OUT_LEN * 4) as u64) },
        KESTREL_OK
    );
    assert_eq!(unsafe { stream_sync(stream) }, KESTREL_OK);
    let mut zeroed = [0u8; OUT_LEN * 4];
    assert_eq!(
        unsafe {
            copy_d2h(
                stream,
                out_buffer,
                0,
                zeroed.as_mut_ptr().cast(),
                zeroed.len() as u64,
            )
        },
        KESTREL_OK
    );
    assert!(zeroed.iter().all(|&byte| byte == 0));

    assert_eq!(unsafe { destroy(graph) }, KESTREL_OK);
    for buffer in buffers {
        assert_eq!(unsafe { buffer_free(buffer) }, KESTREL_OK);
    }
    assert_eq!(unsafe { stream_destroy(foreign_stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(foreign_context) }, KESTREL_OK);
    assert_eq!(unsafe { stream_destroy(stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}
