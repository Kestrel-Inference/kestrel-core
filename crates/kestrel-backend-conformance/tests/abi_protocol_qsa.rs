// SPDX-License-Identifier: Apache-2.0

mod common;

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_qwen4_ext::{
    KESTREL_QSA_INDEXER_FLAG_INTERLEAVED, KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED,
    KESTREL_QWEN4_QSA_EXT_NAME, KESTREL_QWEN4_QSA_EXT_V1_SIZE, KESTREL_QWEN4_QSA_EXT_VERSION,
    KestrelQsaAttentionArgs, KestrelQsaIndexerArgs, KestrelQwen4QsaExtensionV1,
};

use common::Symbols;

#[test]
#[ignore = "requires built plugin cdylib; run kestrel conformance"]
fn qsa_ops_protocol() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    assert_eq!(info.abi_major, 1);
    assert_eq!(info.abi_minor, 0);
    assert_eq!(info.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    let (plugin, api) = symbols.open_plugin(&info);
    assert_eq!(api.struct_size as usize, 400);
    assert_eq!(api.struct_size, KESTREL_BACKEND_API_SIZE);
    assert_eq!(KESTREL_BACKEND_API_SIZE, 400);
    assert!(api.struct_size >= KESTREL_BACKEND_API_SIZE);
    assert_eq!(api.abi_major, 1);
    assert_eq!(api.abi_minor, 0);
    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let stream_create = api.stream_create.expect("stream_create");
    let stream_destroy = api.stream_destroy.expect("stream_destroy");
    let release = api.plugin_release.expect("plugin_release");

    // v1.0 requires exact minor 0; other minors are rejected.
    for rejected_minor in [1_u32, 2_u32, 3_u32, 4_u32] {
        let mut also_plugin = ptr::null_mut();
        let mut also_api: *const KestrelBackendApi = ptr::null();
        assert_eq!(
            unsafe {
                (symbols.open)(
                    KESTREL_BACKEND_ABI_MAJOR,
                    rejected_minor,
                    &info,
                    &mut also_plugin,
                    &mut also_api,
                )
            },
            KESTREL_ERR_UNSUPPORTED,
            "open rejects minor {rejected_minor}"
        );
        assert!(also_plugin.is_null());
        assert!(also_api.is_null());
    }
    let mut also_plugin = ptr::null_mut();
    let mut also_api: *const KestrelBackendApi = ptr::null();
    assert_eq!(
        unsafe {
            (symbols.open)(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &info,
                &mut also_plugin,
                &mut also_api,
            )
        },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { ptr::read_unaligned(also_api.cast::<u32>()) },
        KESTREL_BACKEND_API_SIZE
    );
    assert_eq!(unsafe { release(also_plugin) }, KESTREL_OK);

    let extension = common::query_extension_info(
        &api,
        plugin,
        KESTREL_QWEN4_QSA_EXT_NAME,
        KESTREL_QWEN4_QSA_EXT_VERSION,
    )
    .expect("qwen4.qsa.ops extension");
    assert_eq!(extension.version, KESTREL_QWEN4_QSA_EXT_VERSION);
    assert_eq!(extension.vtable_size, KESTREL_QWEN4_QSA_EXT_V1_SIZE);
    assert_eq!(extension.vtable_size, 24);
    assert_eq!(
        extension.struct_size,
        size_of::<KestrelExtensionInfo>() as u32
    );
    // SAFETY: descriptor validated; vtable is plugin-owned for its lifetime.
    let table = unsafe { &*extension.vtable.cast::<KestrelQwen4QsaExtensionV1>() };
    assert_eq!(table.struct_size, KESTREL_QWEN4_QSA_EXT_V1_SIZE);
    assert_eq!(table.version, KESTREL_QWEN4_QSA_EXT_VERSION);
    let indexer = table.qsa_indexer.expect("qsa_indexer entry");
    let attention = table.qsa_attention.expect("qsa_attention entry");

    let mut context = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(plugin, 0, &mut context) },
        KESTREL_OK
    );
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { stream_create(context, &mut stream) }, KESTREL_OK);

    assert_eq!(
        unsafe { indexer(context, stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut indexer_args = KestrelQsaIndexerArgs::new();
    assert_eq!(
        unsafe { indexer(context, stream, &indexer_args) },
        KESTREL_ERR_INVALID_ARG,
        "empty qsa indexer args"
    );
    indexer_args.struct_size = (size_of::<KestrelQsaIndexerArgs>() - 4) as u32;
    assert_eq!(
        unsafe { indexer(context, stream, &indexer_args) },
        KESTREL_ERR_INVALID_ARG,
        "short qsa indexer args"
    );
    indexer_args.struct_size = size_of::<KestrelQsaIndexerArgs>() as u32;
    indexer_args.flags = KESTREL_QSA_INDEXER_FLAG_INTERLEAVED | 4;
    assert_eq!(
        unsafe { indexer(context, stream, &indexer_args) },
        KESTREL_ERR_INVALID_ARG,
        "qsa indexer unknown flags"
    );
    indexer_args.flags =
        KESTREL_QSA_INDEXER_FLAG_INTERLEAVED | KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED | 4;
    assert_eq!(
        unsafe { indexer(context, stream, &indexer_args) },
        KESTREL_ERR_INVALID_ARG,
        "qsa indexer unknown flag bits with prevalidated"
    );
    indexer_args.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
    assert_eq!(
        unsafe { indexer(context, stream, &indexer_args) },
        KESTREL_ERR_INVALID_ARG,
        "prevalidated qsa indexer still validates views"
    );

    assert_eq!(
        unsafe { attention(context, stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut attention_args = KestrelQsaAttentionArgs::new();
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "empty qsa attention args"
    );
    attention_args.struct_size = (size_of::<KestrelQsaAttentionArgs>() - 4) as u32;
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "short qsa attention args"
    );
    attention_args.struct_size = size_of::<KestrelQsaAttentionArgs>() as u32;
    attention_args.flags = 1;
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "qsa attention flags"
    );
    attention_args.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED | 1;
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "qsa attention unknown flag bits with prevalidated"
    );
    attention_args.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "prevalidated qsa attention still validates views"
    );

    assert_eq!(unsafe { stream_destroy(stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}
