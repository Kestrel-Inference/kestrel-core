// SPDX-License-Identifier: Apache-2.0

use std::ptr::NonNull;
use std::sync::Mutex;

use kestrel_backend_abi::{
    KESTREL_OK, KESTREL_QUANT_BLOCK_SCALED, KESTREL_QUANT_GGUF_Q4_K, KestrelBackendApi,
    KestrelContext, KestrelExpertPool, KestrelStatus,
};

use super::*;

#[derive(Debug)]
struct CreateCapture {
    max_slots: u32,
    gate_up_rows: u32,
    gate_up_cols: u32,
    down_rows: u32,
    down_cols: u32,
    quant_kind: u32,
    group_size: u32,
}

static CREATE_CAPTURE: Mutex<Option<CreateCapture>> = Mutex::new(None);

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
unsafe extern "C" fn capture_create(
    _context: *mut KestrelContext,
    max_slots: u32,
    gate_up_rows: u32,
    gate_up_cols: u32,
    down_rows: u32,
    down_cols: u32,
    quant_kind: u32,
    group_size: u32,
    out: *mut *mut KestrelExpertPool,
) -> KestrelStatus {
    // SAFETY: test passes a valid out pointer.
    unsafe { *out = NonNull::<KestrelExpertPool>::dangling().as_ptr() };
    *CREATE_CAPTURE.lock().expect("create capture lock") = Some(CreateCapture {
        max_slots,
        gate_up_rows,
        gate_up_cols,
        down_rows,
        down_cols,
        quant_kind,
        group_size,
    });
    KESTREL_OK
}

unsafe extern "C" fn create_without_out(
    _context: *mut KestrelContext,
    _max_slots: u32,
    _gate_up_rows: u32,
    _gate_up_cols: u32,
    _down_rows: u32,
    _down_cols: u32,
    _quant_kind: u32,
    _group_size: u32,
    _out: *mut *mut KestrelExpertPool,
) -> KestrelStatus {
    KESTREL_OK
}

#[test]
fn create_expert_pool_validates_layout_and_forwards_arguments() {
    let fixture = Fixture::new();
    let context = fixture.context();
    assert_invalid(
        context
            .create_expert_pool(
                1,
                ExpertPoolLayout {
                    gate_up_rows: 0,
                    ..w4_layout()
                },
            )
            .map(|_| ()),
        "gate_up_rows",
    );
    assert_invalid(
        context
            .create_expert_pool(
                1,
                ExpertPoolLayout {
                    gate_up_cols: 31,
                    ..w4_layout()
                },
            )
            .map(|_| ()),
        "divisible by 32",
    );
    assert_invalid(
        context
            .create_expert_pool(
                1,
                ExpertPoolLayout {
                    down_cols: 0,
                    ..w8_layout()
                },
            )
            .map(|_| ()),
        "down_cols",
    );

    assert_invalid(
        context
            .create_expert_pool(
                1,
                ExpertPoolLayout {
                    gate_up_rows: 4,
                    gate_up_cols: 255,
                    down_rows: 4,
                    down_cols: 256,
                    quant_kind: HostQuantKind::GgufQ4_K,
                },
            )
            .map(|_| ()),
        "divisible by 256",
    );

    assert_unsupported(
        context.create_expert_pool(0, w4_layout()),
        "expert_pool_create",
    );

    let mut api = KestrelBackendApi::new();
    api.expert_pool_create = Some(capture_create);
    let fixture = Fixture::with_api(api);
    let context = fixture.context();
    let pool = context
        .create_expert_pool(0, w4_layout())
        .expect("created expert pool");
    assert_eq!(pool.max_slots(), 0);
    assert_eq!(pool.layout(), w4_layout());
    let captured = CREATE_CAPTURE
        .lock()
        .expect("create capture lock")
        .take()
        .expect("create captured");
    assert_eq!(captured.max_slots, 0);
    assert_eq!(captured.gate_up_rows, 2 * INTERMEDIATE);
    assert_eq!(captured.gate_up_cols, HIDDEN);
    assert_eq!(captured.down_rows, HIDDEN);
    assert_eq!(captured.down_cols, INTERMEDIATE);
    assert_eq!(captured.quant_kind, KESTREL_QUANT_BLOCK_SCALED);
    assert_eq!(captured.group_size, 32);
    drop(pool);

    let native_layout = ExpertPoolLayout {
        gate_up_rows: 4,
        gate_up_cols: 256,
        down_rows: 2,
        down_cols: 256,
        quant_kind: HostQuantKind::GgufQ4_K,
    };
    let pool = context
        .create_expert_pool(1, native_layout)
        .expect("created native expert pool");
    assert_eq!(pool.layout(), native_layout);
    let captured = CREATE_CAPTURE
        .lock()
        .expect("create capture lock")
        .take()
        .expect("create captured native");
    assert_eq!(captured.quant_kind, KESTREL_QUANT_GGUF_Q4_K);
    assert_eq!(captured.group_size, 256);
    assert_eq!(captured.gate_up_cols, 256);
    drop(pool);

    let mut api = KestrelBackendApi::new();
    api.expert_pool_create = Some(create_without_out);
    let fixture = Fixture::with_api(api);
    let error = fixture
        .context()
        .create_expert_pool(1, w4_layout())
        .expect_err("null pool");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("null expert pool"));
}
