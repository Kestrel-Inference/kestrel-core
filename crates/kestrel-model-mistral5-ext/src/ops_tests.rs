// SPDX-License-Identifier: Apache-2.0

use core::ffi::c_void;

use kestrel_backend::BackendError;
use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

use crate::{
    KESTREL_MISTRAL5_EXT_V1_SIZE, KESTREL_MISTRAL5_EXT_VERSION, KestrelMistral5ClampedRelu2Args,
    KestrelMistral5DsaAttentionArgs, KestrelMistral5DsaIndexerArgs, KestrelMistral5ExtensionV1,
    KestrelMistral5GdpArgs, KestrelMistral5LatentMoeArgs, KestrelMistral5LatentMoeCachedArgs,
    KestrelMistral5LatentMoeRouteArgs, KestrelMistral5WideReadArgs, KestrelMistral5WideWriteArgs,
    empty_mistral5_extension_v1,
};

use crate::ops::validate_and_copy_table;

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
fn table_copy_validates_header_version_size_and_entries() {
    let table = full_table();
    let pointer = (&table as *const KestrelMistral5ExtensionV1).cast::<c_void>();
    let copied = validate_and_copy_table(
        KESTREL_MISTRAL5_EXT_VERSION,
        pointer,
        KESTREL_MISTRAL5_EXT_V1_SIZE,
    )
    .expect("valid table");
    assert_eq!(copied.struct_size, KESTREL_MISTRAL5_EXT_V1_SIZE);
    assert_eq!(copied.version, KESTREL_MISTRAL5_EXT_VERSION);
    assert!(copied.wide_read.is_some());
    assert!(copied.latent_moe.is_some());
    assert!(copied.latent_moe_route.is_some());
    assert!(copied.latent_moe_cached.is_some());

    assert!(matches!(
        validate_and_copy_table(0, pointer, KESTREL_MISTRAL5_EXT_V1_SIZE),
        Err(BackendError::Abi { .. })
    ));
    assert!(matches!(
        validate_and_copy_table(
            KESTREL_MISTRAL5_EXT_VERSION,
            pointer,
            KESTREL_MISTRAL5_EXT_V1_SIZE - 1
        ),
        Err(BackendError::Abi { .. })
    ));
    assert!(matches!(
        validate_and_copy_table(
            KESTREL_MISTRAL5_EXT_VERSION,
            std::ptr::null(),
            KESTREL_MISTRAL5_EXT_V1_SIZE
        ),
        Err(BackendError::Abi { .. })
    ));

    let mut short_header = full_table();
    short_header.struct_size = KESTREL_MISTRAL5_EXT_V1_SIZE - 1;
    let short_pointer = (&short_header as *const KestrelMistral5ExtensionV1).cast::<c_void>();
    assert!(matches!(
        validate_and_copy_table(
            KESTREL_MISTRAL5_EXT_VERSION,
            short_pointer,
            KESTREL_MISTRAL5_EXT_V1_SIZE
        ),
        Err(BackendError::Abi { .. })
    ));

    let mut wrong_table_version = full_table();
    wrong_table_version.version = KESTREL_MISTRAL5_EXT_VERSION + 1;
    let wrong_pointer =
        (&wrong_table_version as *const KestrelMistral5ExtensionV1).cast::<c_void>();
    assert!(matches!(
        validate_and_copy_table(
            KESTREL_MISTRAL5_EXT_VERSION,
            wrong_pointer,
            KESTREL_MISTRAL5_EXT_V1_SIZE
        ),
        Err(BackendError::Abi { .. })
    ));

    let mut missing = full_table();
    missing.gdp = None;
    let missing_pointer = (&missing as *const KestrelMistral5ExtensionV1).cast::<c_void>();
    let error = validate_and_copy_table(
        KESTREL_MISTRAL5_EXT_VERSION,
        missing_pointer,
        KESTREL_MISTRAL5_EXT_V1_SIZE,
    )
    .expect_err("missing entry");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("gdp"));

    let mut missing_cached = full_table();
    missing_cached.latent_moe_cached = None;
    let missing_cached_pointer =
        (&missing_cached as *const KestrelMistral5ExtensionV1).cast::<c_void>();
    let error = validate_and_copy_table(
        KESTREL_MISTRAL5_EXT_VERSION,
        missing_cached_pointer,
        KESTREL_MISTRAL5_EXT_V1_SIZE,
    )
    .expect_err("missing cached entry");
    assert!(matches!(error, BackendError::Abi { .. }));
    assert!(error.to_string().contains("latent_moe_cached"));
}
