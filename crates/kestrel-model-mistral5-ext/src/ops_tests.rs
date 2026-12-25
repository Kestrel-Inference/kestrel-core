// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

use crate::{
    KESTREL_MISTRAL5_EXT_V1_SIZE, KESTREL_MISTRAL5_EXT_VERSION, KestrelMistral5ClampedRelu2Args,
    KestrelMistral5DsaAttentionArgs, KestrelMistral5DsaIndexerArgs, KestrelMistral5ExtensionV1,
    KestrelMistral5GdpArgs, KestrelMistral5LatentMoeArgs, KestrelMistral5LatentMoeCachedArgs,
    KestrelMistral5LatentMoeRouteArgs, KestrelMistral5WideReadArgs, KestrelMistral5WideWriteArgs,
    empty_mistral5_extension_v1,
};

use crate::ops::validate_mistral5_table;

unsafe extern "C" fn stub_wide_read(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelMistral5WideReadArgs,
) -> KestrelStatus {
    KESTREL_OK
}
unsafe extern "C" fn stub_wide_write(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelMistral5WideWriteArgs,
) -> KestrelStatus {
    KESTREL_OK
}
unsafe extern "C" fn stub_clamped_relu2(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelMistral5ClampedRelu2Args,
) -> KestrelStatus {
    KESTREL_OK
}
unsafe extern "C" fn stub_gdp(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelMistral5GdpArgs,
) -> KestrelStatus {
    KESTREL_OK
}
unsafe extern "C" fn stub_dsa_indexer(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelMistral5DsaIndexerArgs,
) -> KestrelStatus {
    KESTREL_OK
}
unsafe extern "C" fn stub_dsa_attention(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelMistral5DsaAttentionArgs,
) -> KestrelStatus {
    KESTREL_OK
}
unsafe extern "C" fn stub_latent_moe(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelMistral5LatentMoeArgs,
) -> KestrelStatus {
    KESTREL_OK
}
unsafe extern "C" fn stub_latent_moe_route(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelMistral5LatentMoeRouteArgs,
) -> KestrelStatus {
    KESTREL_OK
}
unsafe extern "C" fn stub_latent_moe_cached(
    _context: *mut KestrelContext,
    _stream: *mut KestrelStream,
    _args: *const KestrelMistral5LatentMoeCachedArgs,
) -> KestrelStatus {
    KESTREL_OK
}

fn full_table() -> KestrelMistral5ExtensionV1 {
    let mut table = empty_mistral5_extension_v1();
    table.wide_read = Some(stub_wide_read);
    table.wide_write = Some(stub_wide_write);
    table.clamped_relu2 = Some(stub_clamped_relu2);
    table.gdp = Some(stub_gdp);
    table.dsa_indexer = Some(stub_dsa_indexer);
    table.dsa_attention = Some(stub_dsa_attention);
    table.latent_moe = Some(stub_latent_moe);
    table.latent_moe_route = Some(stub_latent_moe_route);
    table.latent_moe_cached = Some(stub_latent_moe_cached);
    table
}

#[test]
fn table_validation_checks_version_and_entries() {
    let table = full_table();
    validate_mistral5_table(&table).expect("valid table");
    assert_eq!(table.struct_size, KESTREL_MISTRAL5_EXT_V1_SIZE);
    assert_eq!(table.version, KESTREL_MISTRAL5_EXT_VERSION);
    assert!(table.wide_read.is_some());
    assert!(table.latent_moe.is_some());
    assert!(table.latent_moe_route.is_some());
    assert!(table.latent_moe_cached.is_some());

    let mut wrong_table_version = full_table();
    wrong_table_version.version = KESTREL_MISTRAL5_EXT_VERSION + 1;
    assert_eq!(
        validate_mistral5_table(&wrong_table_version),
        Err(format!(
            "version {} does not match expected {KESTREL_MISTRAL5_EXT_VERSION}",
            KESTREL_MISTRAL5_EXT_VERSION + 1
        ))
    );

    let mut missing = full_table();
    missing.gdp = None;
    let error = validate_mistral5_table(&missing).expect_err("missing entry");
    assert_eq!(error, "is missing function pointer `gdp`");

    let mut missing_cached = full_table();
    missing_cached.latent_moe_cached = None;
    let error = validate_mistral5_table(&missing_cached).expect_err("missing cached entry");
    assert_eq!(error, "is missing function pointer `latent_moe_cached`");
}
