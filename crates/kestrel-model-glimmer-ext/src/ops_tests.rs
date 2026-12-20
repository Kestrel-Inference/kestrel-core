// SPDX-License-Identifier: Apache-2.0

use core::ffi::c_void;

use kestrel_backend::BackendError;
use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

use crate::{
    KESTREL_GLIMMER_EXT_V1_SIZE, KESTREL_GLIMMER_EXT_VERSION, KestrelGlimmerExtensionV1,
    KestrelGlimmerKvWriteQuantArgs, KestrelGlimmerLogitSoftcapArgs,
    KestrelGlimmerPagedAttentionQuantArgs, empty_glimmer_extension_v1,
};

use crate::ops::validate_and_copy_table;

unsafe extern "C" fn stub_logit_softcap(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelGlimmerLogitSoftcapArgs,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_kv_write_quant(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelGlimmerKvWriteQuantArgs,
) -> KestrelStatus {
    KESTREL_OK
}

unsafe extern "C" fn stub_paged_attention_quant(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelGlimmerPagedAttentionQuantArgs,
) -> KestrelStatus {
    KESTREL_OK
}

fn full_table() -> KestrelGlimmerExtensionV1 {
    let mut table = empty_glimmer_extension_v1();
    table.logit_softcap = Some(stub_logit_softcap);
    table.kv_write_quant = Some(stub_kv_write_quant);
    table.paged_attention_quant = Some(stub_paged_attention_quant);
    table
}

#[test]
fn table_copy_validates_header_version_size_and_entries() {
    let table = full_table();
    let pointer = (&table as *const KestrelGlimmerExtensionV1).cast::<c_void>();
    let copied = validate_and_copy_table(
        KESTREL_GLIMMER_EXT_VERSION,
        pointer,
        KESTREL_GLIMMER_EXT_V1_SIZE,
    )
    .expect("valid table");
    assert_eq!(copied.struct_size, KESTREL_GLIMMER_EXT_V1_SIZE);
    assert_eq!(copied.version, KESTREL_GLIMMER_EXT_VERSION);
    assert!(copied.logit_softcap.is_some());
    assert!(copied.kv_write_quant.is_some());
    assert!(copied.paged_attention_quant.is_some());

    assert!(matches!(
        validate_and_copy_table(0, pointer, KESTREL_GLIMMER_EXT_V1_SIZE),
        Err(BackendError::Abi { .. })
    ));
    assert!(matches!(
        validate_and_copy_table(
            KESTREL_GLIMMER_EXT_VERSION,
            pointer,
            KESTREL_GLIMMER_EXT_V1_SIZE - 1
        ),
        Err(BackendError::Abi { .. })
    ));
    assert!(matches!(
        validate_and_copy_table(
            KESTREL_GLIMMER_EXT_VERSION,
            std::ptr::null(),
            KESTREL_GLIMMER_EXT_V1_SIZE
        ),
        Err(BackendError::Abi { .. })
    ));

    let mut short_header = full_table();
    short_header.struct_size = KESTREL_GLIMMER_EXT_V1_SIZE - 1;
    let short_pointer = (&short_header as *const KestrelGlimmerExtensionV1).cast::<c_void>();
    assert!(matches!(
        validate_and_copy_table(
            KESTREL_GLIMMER_EXT_VERSION,
            short_pointer,
            KESTREL_GLIMMER_EXT_V1_SIZE
        ),
        Err(BackendError::Abi { .. })
    ));

    let mut wrong_table_version = full_table();
    wrong_table_version.version = KESTREL_GLIMMER_EXT_VERSION + 1;
    let wrong_pointer = (&wrong_table_version as *const KestrelGlimmerExtensionV1).cast::<c_void>();
    assert!(matches!(
        validate_and_copy_table(
            KESTREL_GLIMMER_EXT_VERSION,
            wrong_pointer,
            KESTREL_GLIMMER_EXT_V1_SIZE
        ),
        Err(BackendError::Abi { .. })
    ));

    for (missing, field) in [
        {
            let mut table = full_table();
            table.logit_softcap = None;
            (table, "logit_softcap")
        },
        {
            let mut table = full_table();
            table.kv_write_quant = None;
            (table, "kv_write_quant")
        },
        {
            let mut table = full_table();
            table.paged_attention_quant = None;
            (table, "paged_attention_quant")
        },
    ] {
        let pointer = (&missing as *const KestrelGlimmerExtensionV1).cast::<c_void>();
        let error = validate_and_copy_table(
            KESTREL_GLIMMER_EXT_VERSION,
            pointer,
            KESTREL_GLIMMER_EXT_V1_SIZE,
        )
        .expect_err("missing entry");
        assert!(matches!(error, BackendError::Abi { .. }));
        assert!(error.to_string().contains(field));
    }
}
