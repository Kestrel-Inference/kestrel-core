// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use kestrel_backend_abi::{
    KESTREL_OK, KESTREL_QUANT_BLOCK_SCALED, KESTREL_QUANT_GGUF_Q4_K, KESTREL_QUANT_PER_CHANNEL,
    KestrelBackendApi, KestrelContext, KestrelExpertPool, KestrelExpertUpload,
    KestrelHostQuantMatrix, KestrelStatus, KestrelStream,
};

use super::*;

#[derive(Debug)]
struct UploadCapture {
    stream: usize,
    pool: usize,
    slot: u32,
    gate_up: MatrixCapture,
    down: MatrixCapture,
}

#[derive(Debug, Clone, Copy)]
struct MatrixCapture {
    struct_size: u32,
    quant_kind: u32,
    rows: u32,
    cols: u32,
    group_size: u32,
    reserved0: u32,
    cache_key: u64,
    data: usize,
    scales: usize,
    data_bytes: u64,
    scales_bytes: u64,
}

fn capture_matrix(matrix: KestrelHostQuantMatrix) -> MatrixCapture {
    MatrixCapture {
        struct_size: matrix.struct_size,
        quant_kind: matrix.quant_kind,
        rows: matrix.rows,
        cols: matrix.cols,
        group_size: matrix.group_size,
        reserved0: matrix.reserved0,
        cache_key: matrix.cache_key,
        data: matrix.data as usize,
        scales: matrix.scales as usize,
        data_bytes: matrix.data_bytes,
        scales_bytes: matrix.scales_bytes,
    }
}

static UPLOAD_CAPTURES: Mutex<Vec<UploadCapture>> = Mutex::new(Vec::new());

unsafe extern "C" fn capture_upload(
    _context: *mut KestrelContext,
    stream: *mut KestrelStream,
    pool: *mut KestrelExpertPool,
    slot: u32,
    gate_up: *const KestrelHostQuantMatrix,
    down: *const KestrelHostQuantMatrix,
) -> KestrelStatus {
    // SAFETY: test passes valid descriptor pointers.
    let (gate_up, down) = unsafe { (*gate_up, *down) };
    UPLOAD_CAPTURES
        .lock()
        .expect("upload capture lock")
        .push(UploadCapture {
            stream: stream as usize,
            pool: pool as usize,
            slot,
            gate_up: capture_matrix(gate_up),
            down: capture_matrix(down),
        });
    KESTREL_OK
}

#[test]
fn expert_pool_upload_validates_slot_layout_bytes_and_context() {
    let fixture = Fixture::new();
    let stream = fixture.stream();
    let layout = upload_layout(HostQuantKind::W4Group32);
    let pool = fixture.pool(layout, 2);
    let (gate_data, gate_scales) = upload_data(HostQuantKind::W4Group32, 8, 32);
    let (down_data, down_scales) = upload_data(HostQuantKind::W4Group32, 4, 32);
    let gate = matrix(HostQuantKind::W4Group32, 8, 32, &gate_data, &gate_scales);
    let down = matrix(HostQuantKind::W4Group32, 4, 32, &down_data, &down_scales);

    assert_invalid(pool.upload(&stream, 2, &gate, &down), "slot 2");
    assert_unsupported(pool.upload(&stream, 1, &gate, &down), "expert_pool_upload");

    let wrong_kind = matrix(HostQuantKind::W8PerChannel, 8, 32, &gate_data, &gate_scales);
    assert_invalid(pool.upload(&stream, 0, &wrong_kind, &down), "quant kind");
    let wrong_shape = matrix(HostQuantKind::W4Group32, 7, 32, &gate_data, &gate_scales);
    assert_invalid(pool.upload(&stream, 0, &wrong_shape, &down), "shape");
    let wrong_data = matrix(
        HostQuantKind::W4Group32,
        8,
        32,
        &gate_data[..127],
        &gate_scales,
    );
    assert_invalid(pool.upload(&stream, 0, &wrong_data, &down), "data has");
    let wrong_scales = matrix(
        HostQuantKind::W4Group32,
        4,
        32,
        &down_data,
        &down_scales[..7],
    );
    assert_invalid(pool.upload(&stream, 0, &gate, &wrong_scales), "scales have");
    let empty = HostQuantMatrix {
        kind: HostQuantKind::W4Group32,
        rows: 8,
        cols: 32,
        cache_key: 0,
        data: &[],
        scales: &[],
    };
    assert_invalid(pool.upload(&stream, 0, &empty, &down), "data has");

    let foreign = Fixture::new();
    assert_invalid(
        pool.upload(&foreign.stream(), 0, &gate, &down),
        "stream belongs to a different backend context",
    );
    let empty_pool = fixture.pool(layout, 0);
    assert_invalid(empty_pool.upload(&stream, 0, &gate, &down), "slot 0");
}

#[test]
fn expert_pool_upload_validates_native_bytes_and_empty_scales() {
    let fixture = Fixture::new();
    let stream = fixture.stream();
    let kind = HostQuantKind::GgufQ4_K;
    let layout = ExpertPoolLayout {
        gate_up_rows: 8,
        gate_up_cols: 256,
        down_rows: 4,
        down_cols: 256,
        quant_kind: kind,
    };
    let pool = fixture.pool(layout, 2);
    let (gate_data, _) = upload_data(kind, 8, 256);
    let (down_data, _) = upload_data(kind, 4, 256);
    let gate = HostQuantMatrix::native(kind, 8, 256, 7, &gate_data).expect("native gate");
    let down = HostQuantMatrix::native(kind, 4, 256, 8, &down_data).expect("native down");
    assert!(gate.scales.is_empty());
    assert!(down.scales.is_empty());
    assert_eq!(gate_data.len(), 8 * 144);
    assert_eq!(down_data.len(), 4 * 144);

    let wrong_data = HostQuantMatrix {
        data: &gate_data[..gate_data.len() - 1],
        ..gate
    };
    assert_invalid(pool.upload(&stream, 0, &wrong_data, &down), "data has");
    let wrong_scales = HostQuantMatrix {
        scales: &[0u8],
        ..gate
    };
    assert_invalid(pool.upload(&stream, 0, &wrong_scales, &down), "scales have");
    let wrong_kind = HostQuantMatrix {
        kind: HostQuantKind::W4Group32,
        ..gate
    };
    assert_invalid(pool.upload(&stream, 0, &wrong_kind, &down), "quant kind");
    let wrong_shape = HostQuantMatrix { rows: 9, ..gate };
    assert_invalid(pool.upload(&stream, 0, &wrong_shape, &down), "shape");
    assert_invalid(pool.upload(&stream, 2, &gate, &down), "slot 2");

    assert_invalid(
        HostQuantMatrix::native(kind, 8, 255, 0, &gate_data).map(|_| ()),
        "divisible by block_elements",
    );
    assert_invalid(
        HostQuantMatrix::native(kind, 0, 256, 0, &gate_data).map(|_| ()),
        "positive",
    );
    assert_invalid(
        HostQuantMatrix::native(kind, 8, 256, 0, &gate_data[..gate_data.len() - 1]).map(|_| ()),
        "data has",
    );
    assert_invalid(
        HostQuantMatrix::native(HostQuantKind::W8PerChannel, 8, 256, 0, &gate_data).map(|_| ()),
        "native GGUF/MX kind",
    );
}

#[test]
fn expert_pool_upload_forwards_w4_and_w8_descriptors() {
    let mut api = KestrelBackendApi::new();
    api.expert_pool_upload = Some(capture_upload);
    let fixture = Fixture::with_api(api);
    let stream = fixture.stream();

    let layout = upload_layout(HostQuantKind::W4Group32);
    let pool = fixture.pool_at(0x2000 as *mut KestrelExpertPool, layout, 4);
    let (gate_data, gate_scales) = upload_data(HostQuantKind::W4Group32, 8, 32);
    let (down_data, down_scales) = upload_data(HostQuantKind::W4Group32, 4, 32);
    let gate = matrix(HostQuantKind::W4Group32, 8, 32, &gate_data, &gate_scales);
    let down = matrix(HostQuantKind::W4Group32, 4, 32, &down_data, &down_scales);
    pool.upload(&stream, 1, &gate, &down)
        .expect("w4 upload forwarded");
    drop(pool);

    let layout = upload_layout(HostQuantKind::W8PerChannel);
    let pool = fixture.pool_at(0x2100 as *mut KestrelExpertPool, layout, 4);
    let (gate_data8, gate_scales8) = upload_data(HostQuantKind::W8PerChannel, 8, 32);
    let (down_data8, down_scales8) = upload_data(HostQuantKind::W8PerChannel, 4, 32);
    let gate8 = matrix(
        HostQuantKind::W8PerChannel,
        8,
        32,
        &gate_data8,
        &gate_scales8,
    );
    let down8 = matrix(
        HostQuantKind::W8PerChannel,
        4,
        32,
        &down_data8,
        &down_scales8,
    );
    pool.upload(&stream, 2, &gate8, &down8)
        .expect("w8 upload forwarded");
    drop(pool);

    let native_kind = HostQuantKind::GgufQ4_K;
    let native_layout = ExpertPoolLayout {
        gate_up_rows: 8,
        gate_up_cols: 256,
        down_rows: 4,
        down_cols: 256,
        quant_kind: native_kind,
    };
    let native_pool = fixture.pool_at(0x2200 as *mut KestrelExpertPool, native_layout, 4);
    let (native_gate_data, _) = upload_data(native_kind, 8, 256);
    let (native_down_data, _) = upload_data(native_kind, 4, 256);
    let native_gate =
        HostQuantMatrix::native(native_kind, 8, 256, 0x77, &native_gate_data).expect("native gate");
    let native_down =
        HostQuantMatrix::native(native_kind, 4, 256, 0x78, &native_down_data).expect("native down");
    native_pool
        .upload(&stream, 0, &native_gate, &native_down)
        .expect("native upload forwarded");
    drop(native_pool);

    let captures = UPLOAD_CAPTURES.lock().expect("upload capture lock");
    assert_eq!(captures.len(), 3);
    let w4 = &captures[0];
    assert_eq!(w4.stream, stream.raw() as usize);
    assert_eq!(w4.pool, 0x2000);
    assert_eq!(w4.slot, 1);
    assert_eq!(
        w4.gate_up.struct_size,
        size_of::<KestrelHostQuantMatrix>() as u32
    );
    assert_eq!(w4.gate_up.quant_kind, KESTREL_QUANT_BLOCK_SCALED);
    assert_eq!(w4.gate_up.rows, 8);
    assert_eq!(w4.gate_up.cols, 32);
    assert_eq!(w4.gate_up.group_size, 32);
    assert_eq!(w4.gate_up.reserved0, 0);
    assert_eq!(w4.gate_up.cache_key, 0x55);
    assert_eq!(w4.gate_up.data_bytes, 128);
    assert_eq!(w4.gate_up.scales_bytes, 16);
    assert_eq!(w4.gate_up.data, gate_data.as_ptr() as usize);
    assert_eq!(w4.gate_up.scales, gate_scales.as_ptr() as usize);
    assert_eq!(w4.down.rows, 4);
    assert_eq!(w4.down.data_bytes, 64);
    assert_eq!(w4.down.scales_bytes, 8);

    let w8 = &captures[1];
    assert_eq!(w8.slot, 2);
    assert_eq!(w8.gate_up.quant_kind, KESTREL_QUANT_PER_CHANNEL);
    assert_eq!(w8.gate_up.group_size, 0);
    assert_eq!(w8.gate_up.data_bytes, 256);
    assert_eq!(w8.gate_up.scales_bytes, 16);
    assert_eq!(w8.down.data_bytes, 128);
    assert_eq!(w8.down.scales_bytes, 8);
    assert_eq!(w8.gate_up.data, gate_data8.as_ptr() as usize);
    assert_eq!(w8.down.scales, down_scales8.as_ptr() as usize);

    let native = &captures[2];
    assert_eq!(native.slot, 0);
    assert_eq!(native.gate_up.quant_kind, KESTREL_QUANT_GGUF_Q4_K);
    assert_eq!(native.gate_up.group_size, 256);
    assert_eq!(native.gate_up.rows, 8);
    assert_eq!(native.gate_up.cols, 256);
    assert_eq!(native.gate_up.data_bytes, 8 * 144);
    assert_eq!(native.gate_up.scales_bytes, 0);
    assert_eq!(native.gate_up.scales, 0);
    assert_eq!(native.gate_up.data, native_gate_data.as_ptr() as usize);
    assert_eq!(native.gate_up.cache_key, 0x77);
    assert_eq!(native.down.quant_kind, KESTREL_QUANT_GGUF_Q4_K);
    assert_eq!(native.down.group_size, 256);
    assert_eq!(native.down.data_bytes, 4 * 144);
    assert_eq!(native.down.scales_bytes, 0);
    assert_eq!(native.down.scales, 0);
}

static DESTROYED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

unsafe extern "C" fn capture_destroy(pool: *mut KestrelExpertPool) -> KestrelStatus {
    DESTROYED
        .lock()
        .expect("destroy capture lock")
        .push(pool as usize);
    KESTREL_OK
}

#[derive(Debug)]
struct BatchCallCapture {
    stream: usize,
    pool: usize,
    count: u64,
    entries: Vec<BatchEntryCapture>,
}

#[derive(Debug)]
struct BatchEntryCapture {
    struct_size: u32,
    slot: u32,
    gate_up: MatrixCapture,
    down: MatrixCapture,
}

static BATCH_CALLS: Mutex<Vec<BatchCallCapture>> = Mutex::new(Vec::new());

unsafe extern "C" fn capture_upload_batch(
    _context: *mut KestrelContext,
    stream: *mut KestrelStream,
    pool: *mut KestrelExpertPool,
    uploads: *const KestrelExpertUpload,
    count: u64,
) -> KestrelStatus {
    let mut entries = Vec::new();
    if !uploads.is_null() && count > 0 {
        // SAFETY: test passes a valid array of `count` entries.
        let raw_entries = unsafe { std::slice::from_raw_parts(uploads, count as usize) };
        entries = raw_entries
            .iter()
            .map(|entry| BatchEntryCapture {
                struct_size: entry.struct_size,
                slot: entry.slot,
                gate_up: capture_matrix(entry.gate_up),
                down: capture_matrix(entry.down),
            })
            .collect();
    }
    BATCH_CALLS
        .lock()
        .expect("batch capture lock")
        .push(BatchCallCapture {
            stream: stream as usize,
            pool: pool as usize,
            count,
            entries,
        });
    KESTREL_OK
}

static VALIDATION_BATCH_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn count_upload_batch(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _pool: *mut KestrelExpertPool,
    _uploads: *const KestrelExpertUpload,
    _count: u64,
) -> KestrelStatus {
    VALIDATION_BATCH_CALLS.fetch_add(1, Ordering::Relaxed);
    KESTREL_OK
}

#[test]
fn expert_pool_upload_batch_validates_empty_duplicate_slot_and_missing_entry() {
    VALIDATION_BATCH_CALLS.store(0, Ordering::Relaxed);
    let fixture = Fixture::new();
    let stream = fixture.stream();
    let layout = upload_layout(HostQuantKind::W4Group32);
    let pool = fixture.pool(layout, 2);
    let (gate_data, gate_scales) = upload_data(HostQuantKind::W4Group32, 8, 32);
    let (down_data, down_scales) = upload_data(HostQuantKind::W4Group32, 4, 32);
    let gate = matrix(HostQuantKind::W4Group32, 8, 32, &gate_data, &gate_scales);
    let down = matrix(HostQuantKind::W4Group32, 4, 32, &down_data, &down_scales);
    let upload = ExpertUpload {
        slot: 0,
        gate_up: gate,
        down,
    };

    pool.upload_batch(&stream, &[])
        .expect("empty batch succeeds without plugin entry");
    assert_unsupported(
        pool.upload_batch(&stream, &[upload]),
        "expert_pool_upload_batch",
    );

    let mut api = KestrelBackendApi::new();
    api.expert_pool_upload_batch = Some(count_upload_batch);
    let fixture = Fixture::with_api(api);
    let stream = fixture.stream();
    let pool = fixture.pool(layout, 2);

    assert_invalid(
        pool.upload_batch(&stream, &[ExpertUpload { slot: 2, ..upload }]),
        "slot 2",
    );
    assert_invalid(
        pool.upload_batch(&stream, &[upload, ExpertUpload { slot: 0, ..upload }]),
        "duplicate slot 0",
    );
    let wrong_kind = matrix(HostQuantKind::W8PerChannel, 8, 32, &gate_data, &gate_scales);
    let bad_kind_upload = ExpertUpload {
        slot: 1,
        gate_up: wrong_kind,
        down,
    };
    assert_invalid(
        pool.upload_batch(&stream, &[upload, bad_kind_upload]),
        "quant kind",
    );
    let wrong_data = matrix(
        HostQuantKind::W4Group32,
        4,
        32,
        &down_data[..63],
        &down_scales,
    );
    let bad_data_upload = ExpertUpload {
        slot: 1,
        gate_up: gate,
        down: wrong_data,
    };
    assert_invalid(
        pool.upload_batch(&stream, &[upload, bad_data_upload]),
        "data has",
    );
    let foreign = Fixture::new();
    assert_invalid(
        pool.upload_batch(&foreign.stream(), &[upload]),
        "stream belongs to a different backend context",
    );
    let empty_pool = fixture.pool(layout, 0);
    assert_invalid(empty_pool.upload_batch(&stream, &[upload]), "slot 0");
    assert_eq!(
        VALIDATION_BATCH_CALLS.load(Ordering::Relaxed),
        0,
        "validation failures must not invoke expert_pool_upload_batch"
    );
    let native_kind = HostQuantKind::GgufQ4_K;
    let native_layout = ExpertPoolLayout {
        gate_up_rows: 8,
        gate_up_cols: 256,
        down_rows: 4,
        down_cols: 256,
        quant_kind: native_kind,
    };
    let native_pool = fixture.pool(native_layout, 1);
    let (native_gate_data, _) = upload_data(native_kind, 8, 256);
    let (native_down_data, _) = upload_data(native_kind, 4, 256);
    let native_gate =
        HostQuantMatrix::native(native_kind, 8, 256, 7, &native_gate_data).expect("native gate");
    let native_down =
        HostQuantMatrix::native(native_kind, 4, 256, 8, &native_down_data).expect("native down");
    native_pool
        .upload_batch(
            &stream,
            &[ExpertUpload {
                slot: 0,
                gate_up: native_gate,
                down: native_down,
            }],
        )
        .expect("valid native batch forwarded");
    assert_eq!(VALIDATION_BATCH_CALLS.load(Ordering::Relaxed), 1);
}

#[test]
fn expert_pool_upload_batch_forwards_packed_descriptors_once() {
    let mut api = KestrelBackendApi::new();
    api.expert_pool_upload_batch = Some(capture_upload_batch);
    let fixture = Fixture::with_api(api);
    let stream = fixture.stream();
    BATCH_CALLS.lock().expect("batch capture lock").clear();

    let layout = upload_layout(HostQuantKind::W4Group32);
    let pool = fixture.pool_at(0x2000 as *mut KestrelExpertPool, layout, 4);
    let (gate_data, gate_scales) = upload_data(HostQuantKind::W4Group32, 8, 32);
    let (down_data, down_scales) = upload_data(HostQuantKind::W4Group32, 4, 32);
    let gate0 = matrix(HostQuantKind::W4Group32, 8, 32, &gate_data, &gate_scales);
    let down0 = matrix(HostQuantKind::W4Group32, 4, 32, &down_data, &down_scales);
    let (gate_data2, gate_scales2) = upload_data(HostQuantKind::W4Group32, 8, 32);
    let gate1 = matrix(HostQuantKind::W4Group32, 8, 32, &gate_data2, &gate_scales2);
    pool.upload_batch(
        &stream,
        &[
            ExpertUpload {
                slot: 2,
                gate_up: gate0,
                down: down0,
            },
            ExpertUpload {
                slot: 0,
                gate_up: gate1,
                down: down0,
            },
        ],
    )
    .expect("w4 batch forwarded");
    drop(pool);

    let layout8 = upload_layout(HostQuantKind::W8PerChannel);
    let pool8 = fixture.pool_at(0x2100 as *mut KestrelExpertPool, layout8, 4);
    let (gate_data8, gate_scales8) = upload_data(HostQuantKind::W8PerChannel, 8, 32);
    let (down_data8, down_scales8) = upload_data(HostQuantKind::W8PerChannel, 4, 32);
    let gate8 = matrix(
        HostQuantKind::W8PerChannel,
        8,
        32,
        &gate_data8,
        &gate_scales8,
    );
    let down8 = matrix(
        HostQuantKind::W8PerChannel,
        4,
        32,
        &down_data8,
        &down_scales8,
    );
    pool8
        .upload_batch(
            &stream,
            &[ExpertUpload {
                slot: 1,
                gate_up: gate8,
                down: down8,
            }],
        )
        .expect("w8 batch forwarded");
    drop(pool8);

    let native_kind = HostQuantKind::GgufQ4_K;
    let native_layout = ExpertPoolLayout {
        gate_up_rows: 8,
        gate_up_cols: 256,
        down_rows: 4,
        down_cols: 256,
        quant_kind: native_kind,
    };
    let native_pool = fixture.pool_at(0x2200 as *mut KestrelExpertPool, native_layout, 4);
    let (native_gate_data, _) = upload_data(native_kind, 8, 256);
    let (native_down_data, _) = upload_data(native_kind, 4, 256);
    let native_gate =
        HostQuantMatrix::native(native_kind, 8, 256, 0x77, &native_gate_data).expect("native gate");
    let native_down =
        HostQuantMatrix::native(native_kind, 4, 256, 0x78, &native_down_data).expect("native down");
    native_pool
        .upload_batch(
            &stream,
            &[ExpertUpload {
                slot: 3,
                gate_up: native_gate,
                down: native_down,
            }],
        )
        .expect("native batch forwarded");
    drop(native_pool);

    let calls = BATCH_CALLS.lock().expect("batch capture lock");
    assert_eq!(calls.len(), 3, "one plugin call per batch");
    let w4 = &calls[0];
    assert_eq!(w4.stream, stream.raw() as usize);
    assert_eq!(w4.pool, 0x2000);
    assert_eq!(w4.count, 2);
    assert_eq!(w4.entries.len(), 2);
    assert_eq!(
        w4.entries[0].struct_size,
        size_of::<KestrelExpertUpload>() as u32
    );
    assert_eq!(w4.entries[0].slot, 2);
    assert_eq!(w4.entries[0].gate_up.quant_kind, KESTREL_QUANT_BLOCK_SCALED);
    assert_eq!(w4.entries[0].gate_up.rows, 8);
    assert_eq!(w4.entries[0].gate_up.cols, 32);
    assert_eq!(w4.entries[0].gate_up.group_size, 32);
    assert_eq!(w4.entries[0].gate_up.data, gate_data.as_ptr() as usize);
    assert_eq!(w4.entries[0].gate_up.scales, gate_scales.as_ptr() as usize);
    assert_eq!(w4.entries[0].down.rows, 4);
    assert_eq!(w4.entries[0].down.data, down_data.as_ptr() as usize);
    assert_eq!(w4.entries[1].slot, 0);
    assert_eq!(w4.entries[1].gate_up.data, gate_data2.as_ptr() as usize);
    assert_eq!(w4.entries[1].gate_up.scales, gate_scales2.as_ptr() as usize);

    let w8 = &calls[1];
    assert_eq!(w8.pool, 0x2100);
    assert_eq!(w8.count, 1);
    assert_eq!(w8.entries[0].slot, 1);
    assert_eq!(w8.entries[0].gate_up.quant_kind, KESTREL_QUANT_PER_CHANNEL);
    assert_eq!(w8.entries[0].gate_up.group_size, 0);

    let native = &calls[2];
    assert_eq!(native.pool, 0x2200);
    assert_eq!(native.count, 1);
    assert_eq!(native.entries[0].slot, 3);
    assert_eq!(
        native.entries[0].gate_up.quant_kind,
        KESTREL_QUANT_GGUF_Q4_K
    );
    assert_eq!(native.entries[0].gate_up.group_size, 256);
    assert_eq!(native.entries[0].gate_up.data_bytes, 8 * 144);
    assert_eq!(native.entries[0].gate_up.scales_bytes, 0);
    assert_eq!(native.entries[0].gate_up.scales, 0);
    assert_eq!(native.entries[0].down.scales_bytes, 0);
}

#[test]
fn expert_pool_drop_calls_destroy_once() {
    let mut api = KestrelBackendApi::new();
    api.expert_pool_destroy = Some(capture_destroy);
    let fixture = Fixture::with_api(api);
    let pool = fixture.pool_at(0x3000 as *mut KestrelExpertPool, w4_layout(), 1);
    assert_eq!(pool.layout(), w4_layout());
    assert_eq!(pool.max_slots(), 1);
    drop(pool);
    assert_eq!(
        DESTROYED.lock().expect("destroy capture lock").as_slice(),
        &[0x3000]
    );
}
