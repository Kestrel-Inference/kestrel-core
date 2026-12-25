// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

use crate::{
    KESTREL_GLIMMER_EXT_V1_SIZE, KESTREL_GLIMMER_EXT_VERSION, KestrelGlimmerExtensionV1,
    KestrelGlimmerKvWriteQuantArgs, KestrelGlimmerLogitSoftcapArgs,
    KestrelGlimmerPagedAttentionQuantArgs, empty_glimmer_extension_v1,
};

use crate::ops::validate_glimmer_table;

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
fn table_validation_checks_version_and_entries() {
    let table = full_table();
    validate_glimmer_table(&table).expect("valid table");
    assert_eq!(table.struct_size, KESTREL_GLIMMER_EXT_V1_SIZE);
    assert_eq!(table.version, KESTREL_GLIMMER_EXT_VERSION);
    assert!(table.logit_softcap.is_some());
    assert!(table.kv_write_quant.is_some());
    assert!(table.paged_attention_quant.is_some());

    let mut wrong_table_version = full_table();
    wrong_table_version.version = KESTREL_GLIMMER_EXT_VERSION + 1;
    assert_eq!(
        validate_glimmer_table(&wrong_table_version),
        Err(format!(
            "version {} does not match expected {KESTREL_GLIMMER_EXT_VERSION}",
            KESTREL_GLIMMER_EXT_VERSION + 1
        ))
    );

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
        let error = validate_glimmer_table(&missing).expect_err("missing entry");
        assert_eq!(error, format!("is missing function pointer `{field}`"));
    }
}
