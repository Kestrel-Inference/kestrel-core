// SPDX-License-Identifier: Apache-2.0

mod common;

use core::mem::{align_of, offset_of, size_of};
use core::ptr;

use kestrel_backend_abi::*;

use common::Symbols;

const HIDDEN: u32 = 4;
const INTERMEDIATE: u32 = 2;
const EXPERTS: u32 = 2;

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
    matrix.data = data.as_ptr().cast();
    matrix.scales = scales.as_ptr().cast();
    matrix.data_bytes = data.len() as u64;
    matrix.scales_bytes = scales.len() as u64;
    matrix
}

fn upload_entry(
    slot: u32,
    gate_up: KestrelHostQuantMatrix,
    down: KestrelHostQuantMatrix,
) -> KestrelExpertUpload {
    KestrelExpertUpload {
        struct_size: size_of::<KestrelExpertUpload>() as u32,
        slot,
        gate_up,
        down,
    }
}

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

unsafe fn upload_bytes(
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
    if !bytes.is_empty() {
        assert_eq!(
            unsafe { copy(stream, bytes.as_ptr().cast(), buffer, 0, bytes.len() as u64,) },
            KESTREL_OK
        );
        assert_eq!(unsafe { sync(stream) }, KESTREL_OK);
    }
    buffer
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

unsafe fn read_bytes(
    api: &KestrelBackendApi,
    _context: *mut KestrelContext,
    stream: *mut KestrelStream,
    buffer: *mut KestrelBuffer,
    len: usize,
) -> Vec<u8> {
    let copy = api.copy_d2h.expect("copy_d2h");
    let sync = api.stream_sync.expect("stream_sync");
    let mut bytes = vec![0u8; len];
    assert_eq!(
        unsafe { copy(stream, buffer, 0, bytes.as_mut_ptr().cast(), len as u64,) },
        KESTREL_OK
    );
    assert_eq!(unsafe { sync(stream) }, KESTREL_OK);
    bytes
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
unsafe fn run_cached(
    api: &KestrelBackendApi,
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    pool: *mut KestrelExpertPool,
    hidden: *mut KestrelBuffer,
    out: *mut KestrelBuffer,
    idx: *mut KestrelBuffer,
    prob: *mut KestrelBuffer,
    slots: *mut KestrelBuffer,
) {
    let cached = api.moe_forward_cached.expect("moe_forward_cached entry");
    let mut args = KestrelMoeForwardCachedArgs::new();
    args.hidden = make_tensor_view(hidden, KESTREL_DTYPE_F32, &[2, HIDDEN as u64]);
    args.out = make_tensor_view(out, KESTREL_DTYPE_F32, &[2, HIDDEN as u64]);
    args.selected_idx = make_tensor_view(idx, KESTREL_DTYPE_UINT32, &[2, 1]);
    args.selected_prob = make_tensor_view(prob, KESTREL_DTYPE_F32, &[2, 1]);
    args.expert_slots = make_tensor_view(slots, KESTREL_DTYPE_UINT32, &[EXPERTS as u64]);
    args.pool = pool;
    args.num_experts = EXPERTS;
    args.top_k = 1;
    args.moe_intermediate_size = INTERMEDIATE;
    args.shared_intermediate_size = 0;
    args.hidden_size = HIDDEN;
    assert_eq!(
        unsafe { cached(context, stream, &args) },
        KESTREL_OK,
        "cached forward"
    );
}

#[test]
#[ignore = "requires built plugin cdylib; run kestrel conformance"]
fn expert_pool_upload_batch_protocol() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    assert_eq!(info.abi_major, 1);
    assert_eq!(info.abi_minor, 0);
    assert_eq!(info.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    assert_eq!(KESTREL_BACKEND_ABI_MAJOR, 1);
    assert_eq!(KESTREL_BACKEND_ABI_MINOR, 0);
    assert_eq!(KESTREL_BACKEND_API_SIZE, 400);
    assert_eq!(size_of::<KestrelExpertUpload>(), 136);
    assert_eq!(align_of::<KestrelExpertUpload>(), 8);
    assert_eq!(offset_of!(KestrelExpertUpload, struct_size), 0);
    assert_eq!(offset_of!(KestrelExpertUpload, slot), 4);
    assert_eq!(offset_of!(KestrelExpertUpload, gate_up), 8);
    assert_eq!(offset_of!(KestrelExpertUpload, down), 72);
    assert_eq!(size_of::<KestrelBackendApi>(), 400);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_upload), 344);
    assert_eq!(offset_of!(KestrelBackendApi, moe_forward_cached), 352);
    assert_eq!(offset_of!(KestrelBackendApi, graph_destroy), 384);
    assert_eq!(offset_of!(KestrelBackendApi, expert_pool_upload_batch), 392);

    // Exact minor only: minors other than 0 are rejected by query and open.
    let mut rejected_info = empty_plugin_info();
    for want_minor in [1u32, 2u32, 3u32, 4u32] {
        assert_eq!(
            unsafe { (symbols.query)(KESTREL_BACKEND_ABI_MAJOR, want_minor, &mut rejected_info) },
            KESTREL_ERR_UNSUPPORTED,
            "query rejects minor {want_minor}"
        );
    }
    for open_minor in [1u32, 2u32, 3u32, 4u32] {
        let mut plugin = ptr::null_mut();
        let mut api: *const KestrelBackendApi = ptr::null();
        assert_eq!(
            unsafe {
                (symbols.open)(
                    KESTREL_BACKEND_ABI_MAJOR,
                    open_minor,
                    &info,
                    &mut plugin,
                    &mut api,
                )
            },
            KESTREL_ERR_UNSUPPORTED,
            "open rejects minor {open_minor}"
        );
        assert!(plugin.is_null());
        assert!(api.is_null());
    }
    let mut wrong_info = info;
    wrong_info.abi_minor = 1;
    let mut plugin = ptr::null_mut();
    let mut api: *const KestrelBackendApi = ptr::null();
    assert_eq!(
        unsafe {
            (symbols.open)(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &wrong_info,
                &mut plugin,
                &mut api,
            )
        },
        KESTREL_ERR_UNSUPPORTED,
        "open rejects info minor 1"
    );

    let (plugin, api) = symbols.open_plugin(&info);
    assert_eq!(api.struct_size as usize, 400);
    assert_eq!(api.struct_size, KESTREL_BACKEND_API_SIZE);
    assert!(api.struct_size >= KESTREL_BACKEND_API_SIZE);
    assert_eq!(api.abi_major, 1);
    assert_eq!(api.abi_minor, 0);

    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let stream_create = api.stream_create.expect("stream_create");
    let stream_destroy = api.stream_destroy.expect("stream_destroy");
    let buffer_free = api.buffer_free.expect("buffer_free");
    let pool_create = api.expert_pool_create.expect("expert_pool_create entry");
    let pool_destroy = api.expert_pool_destroy.expect("expert_pool_destroy entry");
    let pool_upload = api.expert_pool_upload.expect("expert_pool_upload entry");
    let pool_upload_batch = api
        .expert_pool_upload_batch
        .expect("expert_pool_upload_batch entry");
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

    let mut single_pool = ptr::null_mut();
    let mut batch_pool = ptr::null_mut();
    for out in [&mut single_pool, &mut batch_pool] {
        assert_eq!(
            unsafe {
                pool_create(
                    context,
                    2,
                    2 * INTERMEDIATE,
                    HIDDEN,
                    HIDDEN,
                    INTERMEDIATE,
                    KESTREL_QUANT_PER_CHANNEL,
                    0,
                    out,
                )
            },
            KESTREL_OK
        );
    }

    let gate0_data: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8];
    let down0_data: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let gate1_data: [u8; 16] = [9, 10, 11, 12, 13, 14, 15, 16, 9, 10, 11, 12, 13, 14, 15, 16];
    let down1_data: [u8; 8] = [9, 10, 11, 12, 13, 14, 15, 16];
    let scales = [0u8, 0x38, 0u8, 0x38, 0u8, 0x38, 0u8, 0x38];
    let gate0 = host_quant_matrix(
        KESTREL_QUANT_PER_CHANNEL,
        2 * INTERMEDIATE,
        HIDDEN,
        0,
        &gate0_data,
        &scales,
    );
    let down0 = host_quant_matrix(
        KESTREL_QUANT_PER_CHANNEL,
        HIDDEN,
        INTERMEDIATE,
        0,
        &down0_data,
        &scales,
    );
    let gate1 = host_quant_matrix(
        KESTREL_QUANT_PER_CHANNEL,
        2 * INTERMEDIATE,
        HIDDEN,
        0,
        &gate1_data,
        &scales,
    );
    let down1 = host_quant_matrix(
        KESTREL_QUANT_PER_CHANNEL,
        HIDDEN,
        INTERMEDIATE,
        0,
        &down1_data,
        &scales,
    );
    assert_eq!(
        unsafe { pool_upload(context, stream, single_pool, 0, &gate0, &down0) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { pool_upload(context, stream, single_pool, 1, &gate1, &down1) },
        KESTREL_OK
    );
    let entries = [upload_entry(1, gate1, down1), upload_entry(0, gate0, down0)];
    assert_eq!(
        unsafe { pool_upload_batch(context, stream, batch_pool, entries.as_ptr(), 2) },
        KESTREL_OK
    );

    // Zero count is a no-op after handle validation; null handles still fail.
    assert_eq!(
        unsafe { pool_upload_batch(context, stream, batch_pool, ptr::null(), 0) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { pool_upload_batch(context, stream, batch_pool, entries.as_ptr(), 0) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { pool_upload_batch(ptr::null_mut(), stream, batch_pool, ptr::null(), 0) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload_batch(context, ptr::null_mut(), batch_pool, ptr::null(), 0) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload_batch(context, stream, ptr::null_mut(), ptr::null(), 0) },
        KESTREL_ERR_INVALID_ARG
    );

    // Validation failures are all-or-nothing and reject duplicate slots.
    let duplicate = [upload_entry(0, gate1, down1), upload_entry(0, gate0, down0)];
    assert_eq!(
        unsafe { pool_upload_batch(context, stream, batch_pool, duplicate.as_ptr(), 2) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_kind = gate0;
    bad_kind.quant_kind = KESTREL_QUANT_BLOCK_SCALED;
    bad_kind.group_size = 32;
    let bad_kind_entries = [
        upload_entry(0, gate1, down1),
        upload_entry(1, bad_kind, down0),
    ];
    assert_eq!(
        unsafe { pool_upload_batch(context, stream, batch_pool, bad_kind_entries.as_ptr(), 2) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_struct = upload_entry(0, gate1, down1);
    bad_struct.struct_size = (size_of::<KestrelExpertUpload>() - 4) as u32;
    let bad_struct_entries = [upload_entry(1, gate1, down1), bad_struct];
    assert_eq!(
        unsafe { pool_upload_batch(context, stream, batch_pool, bad_struct_entries.as_ptr(), 2) },
        KESTREL_ERR_INVALID_ARG
    );
    let out_of_range = [upload_entry(0, gate1, down1), upload_entry(2, gate0, down0)];
    assert_eq!(
        unsafe { pool_upload_batch(context, stream, batch_pool, out_of_range.as_ptr(), 2) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload_batch(context, stream, batch_pool, ptr::null(), 1) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            pool_upload_batch(
                foreign_context,
                foreign_stream,
                batch_pool,
                entries.as_ptr(),
                2,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload_batch(context, foreign_stream, batch_pool, entries.as_ptr(), 2,) },
        KESTREL_ERR_INVALID_ARG
    );

    // Cached forward results match single uploads and honor missing slots.
    let hidden_values = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let (hidden, idx, prob, slots_full, slots_missing) = unsafe {
        (
            upload_bytes(&api, context, stream, &f32_bytes(&hidden_values)),
            upload_bytes(&api, context, stream, &u32_bytes(&[0, 1])),
            upload_bytes(&api, context, stream, &f32_bytes(&[1.0, 0.5])),
            upload_bytes(&api, context, stream, &u32_bytes(&[0, 1])),
            upload_bytes(&api, context, stream, &u32_bytes(&[0, u32::MAX])),
        )
    };
    let mut buffers = vec![hidden, idx, prob, slots_full, slots_missing];
    let mut outputs = Vec::new();
    for slot_buffer in [slots_full, slots_missing] {
        for pool in [single_pool, batch_pool] {
            let out = unsafe { upload_bytes(&api, context, stream, &[0u8; 32]) };
            buffers.push(out);
            unsafe {
                run_cached(
                    &api,
                    context,
                    stream,
                    pool,
                    hidden,
                    out,
                    idx,
                    prob,
                    slot_buffer,
                );
            }
            let bytes = unsafe { read_bytes(&api, context, stream, out, 32) };
            outputs.push(bytes);
        }
    }
    assert_eq!(outputs[0], outputs[1], "full-slot batch vs single");
    assert_eq!(outputs[2], outputs[3], "missing-slot batch vs single");
    assert_ne!(
        outputs[0], outputs[2],
        "missing slot changes cached forward output"
    );
    assert!(
        outputs[2][16..32].iter().all(|&byte| byte == 0),
        "missing slot second token output must be zero"
    );

    for buffer in buffers {
        assert_eq!(unsafe { buffer_free(buffer) }, KESTREL_OK);
    }
    assert_eq!(unsafe { pool_destroy(single_pool) }, KESTREL_OK);
    assert_eq!(unsafe { pool_destroy(batch_pool) }, KESTREL_OK);
    assert_eq!(unsafe { stream_destroy(foreign_stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(foreign_context) }, KESTREL_OK);
    assert_eq!(unsafe { stream_destroy(stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}
