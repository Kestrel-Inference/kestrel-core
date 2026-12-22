// SPDX-License-Identifier: Apache-2.0

mod common;

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;
use kestrel_model_dflash2_ext::{
    KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_V1_SIZE, KESTREL_DFLASH2_EXT_VERSION,
    KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED, KestrelDflash2AttentionArgs, KestrelDflash2ConvArgs,
    KestrelDflash2ExtensionV1, KestrelDflash2SelectorArgs,
};

use common::Symbols;

#[test]
#[ignore = "requires built plugin cdylib; run kestrel conformance"]
fn dflash2_ops_protocol() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    assert_eq!(info.abi_major, 1);
    assert_eq!(info.abi_minor, 0);
    assert_eq!(info.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    let (plugin, api) = symbols.open_plugin(&info);
    assert_eq!(api.struct_size as usize, 400);
    assert_eq!(api.struct_size, KESTREL_BACKEND_API_SIZE);
    assert_eq!(api.abi_major, 1);
    assert_eq!(api.abi_minor, 0);
    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let stream_create = api.stream_create.expect("stream_create");
    let stream_destroy = api.stream_destroy.expect("stream_destroy");
    let release = api.plugin_release.expect("plugin_release");
    let topk = api.topk.expect("topk core entry");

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

    let extension = common::query_extension_info(
        &api,
        plugin,
        KESTREL_DFLASH2_EXT_NAME,
        KESTREL_DFLASH2_EXT_VERSION,
    )
    .expect("dflash2.ops extension");
    assert_eq!(extension.version, KESTREL_DFLASH2_EXT_VERSION);
    assert_eq!(extension.vtable_size, KESTREL_DFLASH2_EXT_V1_SIZE);
    assert_eq!(extension.vtable_size, 32);
    assert_eq!(
        extension.struct_size,
        size_of::<KestrelExtensionInfo>() as u32
    );
    // SAFETY: descriptor validated; vtable is plugin-owned for its lifetime.
    let table = unsafe { &*extension.vtable.cast::<KestrelDflash2ExtensionV1>() };
    assert_eq!(table.struct_size, KESTREL_DFLASH2_EXT_V1_SIZE);
    assert_eq!(table.version, KESTREL_DFLASH2_EXT_VERSION);
    let conv = table.dflash2_conv.expect("dflash2_conv entry");
    let attention = table.dflash2_attention.expect("dflash2_attention entry");
    let selector = table.dflash2_selector.expect("dflash2_selector entry");

    let mut context = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(plugin, 0, &mut context) },
        KESTREL_OK
    );
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { stream_create(context, &mut stream) }, KESTREL_OK);

    assert_eq!(
        unsafe { conv(context, stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut conv_args = KestrelDflash2ConvArgs::new();
    assert_eq!(
        unsafe { conv(context, stream, &conv_args) },
        KESTREL_ERR_INVALID_ARG,
        "empty dflash2 conv args"
    );
    conv_args.struct_size = (size_of::<KestrelDflash2ConvArgs>() - 4) as u32;
    assert_eq!(
        unsafe { conv(context, stream, &conv_args) },
        KESTREL_ERR_INVALID_ARG,
        "short dflash2 conv args"
    );
    conv_args.struct_size = size_of::<KestrelDflash2ConvArgs>() as u32;
    conv_args.flags = 1;
    assert_eq!(
        unsafe { conv(context, stream, &conv_args) },
        KESTREL_ERR_INVALID_ARG,
        "dflash2 conv flags"
    );

    assert_eq!(
        unsafe { attention(context, stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut attention_args = KestrelDflash2AttentionArgs::new();
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "empty dflash2 attention args"
    );
    attention_args.struct_size = (size_of::<KestrelDflash2AttentionArgs>() - 4) as u32;
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "short dflash2 attention args"
    );
    attention_args.struct_size = size_of::<KestrelDflash2AttentionArgs>() as u32;
    attention_args.flags = 1;
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "dflash2 attention flags"
    );
    attention_args.flags = KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED | 1;
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "dflash2 attention unknown flag bits"
    );
    attention_args.flags = KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED;
    assert_eq!(
        unsafe { attention(context, stream, &attention_args) },
        KESTREL_ERR_INVALID_ARG,
        "prevalidated dflash2 attention still validates views"
    );

    assert_eq!(
        unsafe { topk(context, stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut topk_args = KestrelTopkArgs::new();
    assert_eq!(
        unsafe { topk(context, stream, &topk_args) },
        KESTREL_ERR_INVALID_ARG,
        "empty topk args"
    );
    topk_args.struct_size = (size_of::<KestrelTopkArgs>() - 4) as u32;
    assert_eq!(
        unsafe { topk(context, stream, &topk_args) },
        KESTREL_ERR_INVALID_ARG,
        "short topk args"
    );
    topk_args.struct_size = size_of::<KestrelTopkArgs>() as u32;
    topk_args.flags = 1;
    assert_eq!(
        unsafe { topk(context, stream, &topk_args) },
        KESTREL_ERR_INVALID_ARG,
        "topk flags"
    );

    assert_eq!(
        unsafe { selector(context, stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut selector_args = KestrelDflash2SelectorArgs::new();
    assert_eq!(
        unsafe { selector(context, stream, &selector_args) },
        KESTREL_ERR_INVALID_ARG,
        "empty dflash2 selector args"
    );
    selector_args.struct_size = (size_of::<KestrelDflash2SelectorArgs>() - 4) as u32;
    assert_eq!(
        unsafe { selector(context, stream, &selector_args) },
        KESTREL_ERR_INVALID_ARG,
        "short dflash2 selector args"
    );
    selector_args.struct_size = size_of::<KestrelDflash2SelectorArgs>() as u32;
    selector_args.flags = 1;
    assert_eq!(
        unsafe { selector(context, stream, &selector_args) },
        KESTREL_ERR_INVALID_ARG,
        "dflash2 selector flags"
    );
    selector_args.flags = KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED | 1;
    assert_eq!(
        unsafe { selector(context, stream, &selector_args) },
        KESTREL_ERR_INVALID_ARG,
        "dflash2 selector unknown flag bits"
    );
    selector_args.flags = KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED;
    assert_eq!(
        unsafe { selector(context, stream, &selector_args) },
        KESTREL_ERR_INVALID_ARG,
        "prevalidated dflash2 selector still validates views"
    );

    assert_eq!(unsafe { stream_destroy(stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}
