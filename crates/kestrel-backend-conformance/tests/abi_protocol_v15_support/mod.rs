// SPDX-License-Identifier: Apache-2.0

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use super::{assert_invalid_or_unsupported, host_quant_matrix};

pub(crate) fn check_pool_lifecycle(
    api: &KestrelBackendApi,
    context: *mut KestrelContext,
    stream: *mut KestrelStream,
    foreign_context: *mut KestrelContext,
    foreign_stream: *mut KestrelStream,
) {
    let pool_create = api
        .expert_pool_create
        .expect("v1.5 expert_pool_create entry");
    let pool_destroy = api
        .expert_pool_destroy
        .expect("v1.5 expert_pool_destroy entry");
    let pool_upload = api
        .expert_pool_upload
        .expect("v1.5 expert_pool_upload entry");

    // ---- expert_pool_create validation ----
    let mut pool = ptr::null_mut();
    assert_eq!(
        unsafe {
            pool_create(
                ptr::null_mut(),
                1,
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
    assert!(pool.is_null(), "failed create must set *out = NULL");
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
                ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    let mut sentinel: *mut KestrelExpertPool = ptr::dangling_mut();
    assert_eq!(
        unsafe {
            pool_create(
                context,
                1,
                0,
                4,
                4,
                2,
                KESTREL_QUANT_PER_CHANNEL,
                0,
                &mut sentinel,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(sentinel.is_null());
    let mut sentinel: *mut KestrelExpertPool = ptr::dangling_mut();
    assert_eq!(
        unsafe {
            pool_create(
                context,
                1,
                4,
                16,
                4,
                32,
                KESTREL_QUANT_BLOCK_SCALED,
                32,
                &mut sentinel,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(sentinel.is_null());
    let mut sentinel: *mut KestrelExpertPool = ptr::dangling_mut();
    let status = unsafe { pool_create(context, 1, 4, 4, 4, 2, 99, 0, &mut sentinel) };
    assert_invalid_or_unsupported(status, "create pool unknown quant kind");
    assert!(sentinel.is_null());
    let mut sentinel: *mut KestrelExpertPool = ptr::dangling_mut();
    let status = unsafe {
        pool_create(
            context,
            1,
            4,
            4,
            4,
            2,
            KESTREL_QUANT_BLOCK_SCALED,
            16,
            &mut sentinel,
        )
    };
    assert_invalid_or_unsupported(status, "create pool wrong W4 group");
    assert!(sentinel.is_null());

    let mut w4_pool = ptr::null_mut();
    assert_eq!(
        unsafe {
            pool_create(
                context,
                1,
                64,
                32,
                32,
                32,
                KESTREL_QUANT_BLOCK_SCALED,
                32,
                &mut w4_pool,
            )
        },
        KESTREL_OK,
        "create W4 group-32 pool"
    );
    assert!(!w4_pool.is_null());
    assert_eq!(unsafe { pool_destroy(w4_pool) }, KESTREL_OK);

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
                &mut pool,
            )
        },
        KESTREL_OK
    );
    assert!(!pool.is_null());
    assert_eq!(
        unsafe { pool_destroy(ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut fake_handle = [0u64; 8];
    assert_eq!(
        unsafe { pool_destroy(fake_handle.as_mut_ptr().cast::<KestrelExpertPool>()) },
        KESTREL_ERR_INVALID_ARG,
        "zeroed handle magic rejected"
    );

    // ---- expert_pool_upload validation and ownership ----
    let gate_data: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8];
    let down_data: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let scale_bytes = [0u8, 0x38, 0u8, 0x38, 0u8, 0x38, 0u8, 0x38];
    let gate_desc = host_quant_matrix(KESTREL_QUANT_PER_CHANNEL, 4, 4, 0, &gate_data, &scale_bytes);
    let down_desc = host_quant_matrix(KESTREL_QUANT_PER_CHANNEL, 4, 2, 0, &down_data, &scale_bytes);
    assert_eq!(
        unsafe { pool_upload(context, stream, ptr::null_mut(), 0, &gate_desc, &down_desc,) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 1, &gate_desc, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, ptr::null(), &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &gate_desc, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload(ptr::null_mut(), stream, pool, 0, &gate_desc, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload(context, ptr::null_mut(), pool, 0, &gate_desc, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload(context, foreign_stream, pool, 0, &gate_desc, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            pool_upload(
                foreign_context,
                foreign_stream,
                pool,
                0,
                &gate_desc,
                &down_desc,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.struct_size = (size_of::<KestrelHostQuantMatrix>() - 4) as u32;
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.reserved0 = 1;
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.quant_kind = KESTREL_QUANT_BLOCK_SCALED;
    bad.group_size = 32;
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.group_size = 32;
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.rows = 5;
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.cols = 8;
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.data_bytes -= 1;
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.scales_bytes -= 1;
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.data = ptr::null();
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad = gate_desc;
    bad.scales = ptr::null();
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &bad, &down_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &down_desc, &gate_desc) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &gate_desc, &down_desc) },
        KESTREL_OK
    );
    // Replacement upload overwrites the same slot.
    let gate_data_2: [u8; 16] = [
        255, 2, 253, 4, 5, 250, 7, 8, 9, 10, 245, 12, 13, 14, 241, 16,
    ];
    let gate_desc_2 = host_quant_matrix(
        KESTREL_QUANT_PER_CHANNEL,
        4,
        4,
        0,
        &gate_data_2,
        &scale_bytes,
    );
    assert_eq!(
        unsafe { pool_upload(context, stream, pool, 0, &gate_desc_2, &down_desc) },
        KESTREL_OK
    );
    assert_eq!(unsafe { pool_destroy(pool) }, KESTREL_OK);
}
