// SPDX-License-Identifier: Apache-2.0

mod common;

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use common::Symbols;

#[repr(C)]
struct ExtendedExtensionInfo {
    base: KestrelExtensionInfo,
    trailing: [u8; 16],
}

#[test]
#[ignore = "requires built plugin cdylib; run kestrel conformance"]
fn query_extension_v2_protocol() {
    use kestrel_model_dflash2_ext::{
        KESTREL_DFLASH2_EXT_NAME, KESTREL_DFLASH2_EXT_V1_SIZE, KESTREL_DFLASH2_EXT_VERSION,
        KestrelDflash2ExtensionV1,
    };
    use kestrel_model_glimmer_ext::{
        KESTREL_GLIMMER_EXT_NAME, KESTREL_GLIMMER_EXT_V1_SIZE, KESTREL_GLIMMER_EXT_VERSION,
        KestrelGlimmerExtensionV1,
    };
    use kestrel_model_mistral5_ext::{
        KESTREL_MISTRAL5_EXT_NAME, KESTREL_MISTRAL5_EXT_V1_SIZE, KESTREL_MISTRAL5_EXT_VERSION,
        KestrelMistral5ExtensionV1,
    };
    use kestrel_model_qwen4_ext::{
        KESTREL_QWEN4_OPS_EXT_NAME, KESTREL_QWEN4_OPS_EXT_V1_SIZE, KESTREL_QWEN4_OPS_EXT_VERSION,
        KESTREL_QWEN4_QSA_EXT_NAME, KESTREL_QWEN4_QSA_EXT_V1_SIZE, KESTREL_QWEN4_QSA_EXT_VERSION,
        KestrelQwen4OpsExtensionV1, KestrelQwen4QsaExtensionV1,
    };
    use kestrel_vision_ext::{
        KESTREL_VISION_EXT_ABI_MAJOR, KESTREL_VISION_EXT_ABI_MINOR, KESTREL_VISION_EXT_NAME,
        KESTREL_VISION_EXT_V1_SIZE, KESTREL_VISION_EXT_VERSION, KestrelVisionApi,
    };

    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    let (plugin, api) = symbols.open_plugin(&info);
    let query = api.query_extension.expect("query_extension");
    let release = api.plugin_release.expect("plugin_release");

    assert_eq!(KESTREL_EXTENSION_INFO_SIZE, 24);
    assert_eq!(size_of::<KestrelExtensionInfo>() as u32, 24);

    // Known extension tables: validate descriptor and table headers/entries.
    let mut qwen4_ops_info = empty_extension_info();
    qwen4_ops_info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    assert_eq!(
        unsafe {
            query(
                plugin,
                KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                KESTREL_QWEN4_OPS_EXT_VERSION,
                &mut qwen4_ops_info,
            )
        },
        KESTREL_OK
    );
    assert_eq!(qwen4_ops_info.struct_size, 24);
    assert_eq!(qwen4_ops_info.version, KESTREL_QWEN4_OPS_EXT_VERSION);
    assert_eq!(qwen4_ops_info.vtable_size, KESTREL_QWEN4_OPS_EXT_V1_SIZE);
    assert_eq!(qwen4_ops_info.vtable_size, 48);
    assert_eq!(qwen4_ops_info.reserved0, 0);
    assert!(!qwen4_ops_info.vtable.is_null());
    // SAFETY: version and vtable_size validated; table is plugin-owned for its lifetime.
    let qwen4_ops = unsafe { &*qwen4_ops_info.vtable.cast::<KestrelQwen4OpsExtensionV1>() };
    assert_eq!(qwen4_ops.struct_size, 48);
    assert_eq!(qwen4_ops.version, KESTREL_QWEN4_OPS_EXT_VERSION);
    assert!(qwen4_ops.gdn_core.is_some());
    assert!(qwen4_ops.hyper_connection_pre.is_some());
    assert!(qwen4_ops.hyper_connection_post.is_some());
    assert!(qwen4_ops.ple_forward.is_some());
    assert!(qwen4_ops.ple_forward_embedded.is_some());

    let mut qsa_info = empty_extension_info();
    qsa_info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    assert_eq!(
        unsafe {
            query(
                plugin,
                KESTREL_QWEN4_QSA_EXT_NAME.as_ptr(),
                KESTREL_QWEN4_QSA_EXT_VERSION,
                &mut qsa_info,
            )
        },
        KESTREL_OK
    );
    assert_eq!(qsa_info.struct_size, 24);
    assert_eq!(qsa_info.version, KESTREL_QWEN4_QSA_EXT_VERSION);
    assert_eq!(qsa_info.vtable_size, KESTREL_QWEN4_QSA_EXT_V1_SIZE);
    assert_eq!(qsa_info.vtable_size, 24);
    assert!(!qsa_info.vtable.is_null());
    // SAFETY: version and vtable_size validated; table is plugin-owned for its lifetime.
    let qsa = unsafe { &*qsa_info.vtable.cast::<KestrelQwen4QsaExtensionV1>() };
    assert_eq!(qsa.struct_size, 24);
    assert_eq!(qsa.version, KESTREL_QWEN4_QSA_EXT_VERSION);
    assert!(qsa.qsa_indexer.is_some());
    assert!(qsa.qsa_attention.is_some());

    let mut dflash2_info = empty_extension_info();
    dflash2_info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    assert_eq!(
        unsafe {
            query(
                plugin,
                KESTREL_DFLASH2_EXT_NAME.as_ptr(),
                KESTREL_DFLASH2_EXT_VERSION,
                &mut dflash2_info,
            )
        },
        KESTREL_OK
    );
    assert_eq!(dflash2_info.struct_size, 24);
    assert_eq!(dflash2_info.version, KESTREL_DFLASH2_EXT_VERSION);
    assert_eq!(dflash2_info.vtable_size, KESTREL_DFLASH2_EXT_V1_SIZE);
    assert_eq!(dflash2_info.vtable_size, 32);
    assert!(!dflash2_info.vtable.is_null());
    // SAFETY: version and vtable_size validated; table is plugin-owned for its lifetime.
    let dflash2 = unsafe { &*dflash2_info.vtable.cast::<KestrelDflash2ExtensionV1>() };
    assert_eq!(dflash2.struct_size, 32);
    assert_eq!(dflash2.version, KESTREL_DFLASH2_EXT_VERSION);
    assert!(dflash2.dflash2_conv.is_some());
    assert!(dflash2.dflash2_attention.is_some());
    assert!(dflash2.dflash2_selector.is_some());

    // Mistral 5 extension: required on the reference plugin; optional for
    // other plugins (they may return UNSUPPORTED until extension kernels land).
    let mut mistral5_info = empty_extension_info();
    mistral5_info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    let mistral5_status = unsafe {
        query(
            plugin,
            KESTREL_MISTRAL5_EXT_NAME.as_ptr(),
            KESTREL_MISTRAL5_EXT_VERSION,
            &mut mistral5_info,
        )
    };
    let is_reference = {
        let name_bytes = &info.name[..];
        let end = name_bytes
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(name_bytes.len());
        &name_bytes[..end] == b"kestrel-backend-cpu"
    };
    if mistral5_status == KESTREL_OK {
        assert_eq!(mistral5_info.struct_size, 24);
        assert_eq!(mistral5_info.version, KESTREL_MISTRAL5_EXT_VERSION);
        assert_eq!(mistral5_info.vtable_size, KESTREL_MISTRAL5_EXT_V1_SIZE);
        assert_eq!(mistral5_info.vtable_size, 80);
        assert_eq!(mistral5_info.reserved0, 0);
        assert!(!mistral5_info.vtable.is_null());
        // SAFETY: version and vtable_size validated; table is plugin-owned.
        let table = unsafe { &*mistral5_info.vtable.cast::<KestrelMistral5ExtensionV1>() };
        assert_eq!(table.struct_size, 80);
        assert_eq!(table.version, KESTREL_MISTRAL5_EXT_VERSION);
        assert!(table.wide_read.is_some());
        assert!(table.wide_write.is_some());
        assert!(table.clamped_relu2.is_some());
        assert!(table.gdp.is_some());
        assert!(table.dsa_indexer.is_some());
        assert!(table.dsa_attention.is_some());
        assert!(table.latent_moe.is_some());
        assert!(table.latent_moe_route.is_some());
        assert!(table.latent_moe_cached.is_some());
    } else {
        assert_eq!(mistral5_status, KESTREL_ERR_UNSUPPORTED);
        assert!(!is_reference, "reference plugin must expose mistral5.ops");
    }

    // Glimmer extension: required on the reference plugin; optional for
    // other plugins (they may return UNSUPPORTED until extension kernels land).
    let mut glimmer_info = empty_extension_info();
    glimmer_info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    let glimmer_status = unsafe {
        query(
            plugin,
            KESTREL_GLIMMER_EXT_NAME.as_ptr(),
            KESTREL_GLIMMER_EXT_VERSION,
            &mut glimmer_info,
        )
    };
    if glimmer_status == KESTREL_OK {
        assert_eq!(glimmer_info.struct_size, 24);
        assert_eq!(glimmer_info.version, KESTREL_GLIMMER_EXT_VERSION);
        assert_eq!(glimmer_info.vtable_size, KESTREL_GLIMMER_EXT_V1_SIZE);
        assert_eq!(glimmer_info.vtable_size, 32);
        assert_eq!(glimmer_info.reserved0, 0);
        assert!(!glimmer_info.vtable.is_null());
        // SAFETY: version and vtable_size validated; table is plugin-owned.
        let table = unsafe { &*glimmer_info.vtable.cast::<KestrelGlimmerExtensionV1>() };
        assert_eq!(table.struct_size, 32);
        assert_eq!(table.version, KESTREL_GLIMMER_EXT_VERSION);
        assert!(table.logit_softcap.is_some());
        assert!(table.kv_write_quant.is_some());
        assert!(table.paged_attention_quant.is_some());
    } else {
        assert_eq!(glimmer_status, KESTREL_ERR_UNSUPPORTED);
        assert!(!is_reference, "reference plugin must expose glimmer.ops");
    }

    // Generic vision extension: required on the reference plugin; optional for
    // other plugins (they may return UNSUPPORTED until vision kernels land).
    let mut vision_info = empty_extension_info();
    vision_info.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    let vision_status = unsafe {
        query(
            plugin,
            KESTREL_VISION_EXT_NAME.as_ptr(),
            KESTREL_VISION_EXT_VERSION,
            &mut vision_info,
        )
    };
    if vision_status == KESTREL_OK {
        assert_eq!(vision_info.struct_size, 24);
        assert_eq!(vision_info.version, KESTREL_VISION_EXT_VERSION);
        assert_eq!(vision_info.vtable_size, KESTREL_VISION_EXT_V1_SIZE);
        assert_eq!(vision_info.vtable_size, 80);
        assert_eq!(vision_info.reserved0, 0);
        assert!(!vision_info.vtable.is_null());
        // SAFETY: version and vtable_size validated; table is plugin-owned.
        let table = unsafe { &*vision_info.vtable.cast::<KestrelVisionApi>() };
        assert_eq!(table.struct_size, 80);
        assert_eq!(table.version, KESTREL_VISION_EXT_VERSION);
        assert_eq!(table.abi_major, KESTREL_VISION_EXT_ABI_MAJOR);
        assert_eq!(table.abi_minor, KESTREL_VISION_EXT_ABI_MINOR);
        assert!(table.normalize_patchify.is_some());
        assert!(table.layernorm.is_some());
        assert!(table.gelu.is_some());
        assert!(table.rope_2d.is_some());
        assert!(table.varlen_sdpa.is_some());
        assert!(table.spatial_merge.is_some());
        assert!(table.row_gather.is_some());
        assert!(table.scatter_embed.is_some());
    } else {
        assert_eq!(vision_status, KESTREL_ERR_UNSUPPORTED);
        assert!(
            !is_reference,
            "reference plugin must expose kestrel.vision.ops"
        );
    }

    // Repeated query returns the same plugin-owned vtable.
    let mut repeat = empty_extension_info();
    repeat.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    assert_eq!(
        unsafe {
            query(
                plugin,
                KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                KESTREL_QWEN4_OPS_EXT_VERSION,
                &mut repeat,
            )
        },
        KESTREL_OK
    );
    assert_eq!(repeat.vtable, qwen4_ops_info.vtable);

    // Unknown name and wrong version return UNSUPPORTED and leave out untouched.
    let unknown = c"qwen4.unknown";
    for (name, version, expected) in [
        (unknown, 1u32, KESTREL_ERR_UNSUPPORTED),
        (KESTREL_QWEN4_OPS_EXT_NAME, 0, KESTREL_ERR_UNSUPPORTED),
        (KESTREL_QWEN4_OPS_EXT_NAME, 2, KESTREL_ERR_UNSUPPORTED),
        (KESTREL_QWEN4_QSA_EXT_NAME, 2, KESTREL_ERR_UNSUPPORTED),
        (KESTREL_DFLASH2_EXT_NAME, 0, KESTREL_ERR_UNSUPPORTED),
        (KESTREL_MISTRAL5_EXT_NAME, 0, KESTREL_ERR_UNSUPPORTED),
        (
            KESTREL_MISTRAL5_EXT_NAME,
            KESTREL_MISTRAL5_EXT_VERSION + 1,
            KESTREL_ERR_UNSUPPORTED,
        ),
        (KESTREL_GLIMMER_EXT_NAME, 0, KESTREL_ERR_UNSUPPORTED),
        (KESTREL_GLIMMER_EXT_NAME, 2, KESTREL_ERR_UNSUPPORTED),
        (KESTREL_VISION_EXT_NAME, 0, KESTREL_ERR_UNSUPPORTED),
        (KESTREL_VISION_EXT_NAME, 2, KESTREL_ERR_UNSUPPORTED),
    ] {
        let mut untouched = empty_extension_info();
        untouched.struct_size = size_of::<KestrelExtensionInfo>() as u32;
        untouched.version = 0xAA;
        untouched.vtable_size = 0xBB;
        assert_eq!(
            unsafe { query(plugin, name.as_ptr(), version, &mut untouched) },
            expected,
            "{:?} version {version}",
            name
        );
        assert_eq!(untouched.version, 0xAA);
        assert_eq!(untouched.vtable_size, 0xBB);
        assert!(untouched.vtable.is_null());
    }

    // Null required arguments return INVALID_ARG.
    let mut info_out = empty_extension_info();
    info_out.struct_size = size_of::<KestrelExtensionInfo>() as u32;
    assert_eq!(
        unsafe {
            query(
                ptr::null_mut(),
                KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                1,
                &mut info_out,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { query(plugin, ptr::null(), 1, &mut info_out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe {
            query(
                plugin,
                KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                1,
                ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );

    // Caller struct_size smaller than 24 returns INVALID_ARG without overwriting.
    for bad_size in [0u32, 4, 20] {
        let mut small = [0xCCu8; 24];
        small[..4].copy_from_slice(&bad_size.to_ne_bytes());
        assert_eq!(
            unsafe {
                query(
                    plugin,
                    KESTREL_QWEN4_OPS_EXT_NAME.as_ptr(),
                    1,
                    small.as_mut_ptr().cast::<KestrelExtensionInfo>(),
                )
            },
            KESTREL_ERR_INVALID_ARG,
            "extension struct_size {bad_size}"
        );
        assert!(
            small[4..].iter().all(|&byte| byte == 0xCC),
            "truncated extension query wrote past caller capacity"
        );
    }

    // Larger caller capacity: writes exactly 24 bytes, sets own struct_size, leaves trailing bytes.
    let mut extended = ExtendedExtensionInfo {
        base: empty_extension_info(),
        trailing: [0x5A; 16],
    };
    extended.base.struct_size = size_of::<ExtendedExtensionInfo>() as u32;
    assert_eq!(
        unsafe {
            query(
                plugin,
                KESTREL_DFLASH2_EXT_NAME.as_ptr(),
                KESTREL_DFLASH2_EXT_VERSION,
                &mut extended.base,
            )
        },
        KESTREL_OK
    );
    assert_eq!(extended.base.struct_size, 24);
    assert_eq!(extended.base.version, KESTREL_DFLASH2_EXT_VERSION);
    assert_eq!(extended.base.vtable_size, 32);
    assert_eq!(extended.trailing, [0x5A; 16]);

    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}

#[test]
#[ignore = "requires built plugin cdylib; run kestrel conformance"]
fn ple_forward_embedded_extension_protocol() {
    use kestrel_model_qwen4_ext::{
        KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED, KESTREL_QWEN4_OPS_EXT_NAME,
        KESTREL_QWEN4_OPS_EXT_VERSION, KestrelGdnCoreArgs, KestrelPleEmbeddedArgs,
        KestrelPleForwardArgs, KestrelQwen4OpsExtensionV1,
    };

    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    let (plugin, api) = symbols.open_plugin(&info);
    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let stream_create = api.stream_create.expect("stream_create");
    let stream_destroy = api.stream_destroy.expect("stream_destroy");
    let release = api.plugin_release.expect("plugin_release");
    let extension = common::query_extension_info(
        &api,
        plugin,
        KESTREL_QWEN4_OPS_EXT_NAME,
        KESTREL_QWEN4_OPS_EXT_VERSION,
    )
    .expect("qwen4.ops extension");
    // SAFETY: descriptor validated by query_extension_info; table is plugin-owned.
    let table = unsafe { &*extension.vtable.cast::<KestrelQwen4OpsExtensionV1>() };
    let embedded = table
        .ple_forward_embedded
        .expect("qwen4.ops ple_forward_embedded entry");
    let mut context = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(plugin, 0, &mut context) },
        KESTREL_OK
    );
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { stream_create(context, &mut stream) }, KESTREL_OK);

    assert_eq!(
        unsafe { embedded(context, stream, ptr::null()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut args = KestrelPleEmbeddedArgs::new();
    assert_eq!(
        unsafe { embedded(context, stream, &args) },
        KESTREL_ERR_INVALID_ARG,
        "empty ple embedded args"
    );
    args.struct_size = (size_of::<KestrelPleEmbeddedArgs>() - 4) as u32;
    assert_eq!(
        unsafe { embedded(context, stream, &args) },
        KESTREL_ERR_INVALID_ARG,
        "short ple embedded args"
    );
    args.struct_size = size_of::<KestrelPleEmbeddedArgs>() as u32;
    args.flags = 1;
    assert_eq!(
        unsafe { embedded(context, stream, &args) },
        KESTREL_ERR_INVALID_ARG,
        "ple embedded args flags"
    );
    args.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED | 1;
    assert_eq!(
        unsafe { embedded(context, stream, &args) },
        KESTREL_ERR_INVALID_ARG,
        "ple embedded unknown flag bits with prevalidated"
    );
    args.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
    assert_eq!(
        unsafe { embedded(context, stream, &args) },
        KESTREL_ERR_INVALID_ARG,
        "prevalidated ple embedded still validates views"
    );

    let ple_forward = table.ple_forward.expect("qwen4.ops ple_forward entry");
    let mut ple_args = KestrelPleForwardArgs::new();
    assert_eq!(
        unsafe { ple_forward(context, stream, &ple_args) },
        KESTREL_ERR_INVALID_ARG,
        "empty ple forward args"
    );
    ple_args.flags = 1;
    assert_eq!(
        unsafe { ple_forward(context, stream, &ple_args) },
        KESTREL_ERR_INVALID_ARG,
        "ple forward args flags"
    );
    ple_args.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED | 1;
    assert_eq!(
        unsafe { ple_forward(context, stream, &ple_args) },
        KESTREL_ERR_INVALID_ARG,
        "ple forward unknown flag bits with prevalidated"
    );
    ple_args.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
    assert_eq!(
        unsafe { ple_forward(context, stream, &ple_args) },
        KESTREL_ERR_INVALID_ARG,
        "prevalidated ple forward still validates views"
    );

    let gdn_core = table.gdn_core.expect("qwen4.ops gdn_core entry");
    let mut gdn_args = KestrelGdnCoreArgs::new();
    assert_eq!(
        unsafe { gdn_core(context, stream, &gdn_args) },
        KESTREL_ERR_INVALID_ARG,
        "empty gdn core args"
    );
    gdn_args.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED | 4;
    assert_eq!(
        unsafe { gdn_core(context, stream, &gdn_args) },
        KESTREL_ERR_INVALID_ARG,
        "gdn core unknown flag bits with prevalidated"
    );
    gdn_args.flags = KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED;
    assert_eq!(
        unsafe { gdn_core(context, stream, &gdn_args) },
        KESTREL_ERR_INVALID_ARG,
        "prevalidated gdn core still validates views"
    );

    assert_eq!(unsafe { stream_destroy(stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}

#[test]
#[ignore = "requires built plugin cdylib; run kestrel conformance"]
fn rope_and_kv_write_flag_protocol() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    let (plugin, api) = symbols.open_plugin(&info);
    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let stream_create = api.stream_create.expect("stream_create");
    let stream_destroy = api.stream_destroy.expect("stream_destroy");
    let rope = api.rope.expect("rope");
    let kv_cache_write = api.kv_cache_write.expect("kv_cache_write");
    let release = api.plugin_release.expect("plugin_release");
    let mut context = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(plugin, 0, &mut context) },
        KESTREL_OK
    );
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { stream_create(context, &mut stream) }, KESTREL_OK);

    let mut rope_args = KestrelRopeArgs::new();
    rope_args.flags = 1 << 3;
    assert_eq!(
        unsafe { rope(context, stream, &rope_args) },
        KESTREL_ERR_UNSUPPORTED,
        "rope unknown flag bit"
    );
    rope_args.flags = KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED | (1 << 3);
    assert_eq!(
        unsafe { rope(context, stream, &rope_args) },
        KESTREL_ERR_UNSUPPORTED,
        "rope unknown flag bit with prevalidated"
    );
    rope_args.flags = KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED;
    let status = unsafe { rope(context, stream, &rope_args) };
    assert!(
        status == KESTREL_ERR_INVALID_ARG || status == KESTREL_ERR_UNSUPPORTED,
        "prevalidated rope must reject empty views (got {status})"
    );

    let mut kv_args = KestrelKvWriteArgs::new();
    kv_args.flags = 1;
    assert_eq!(
        unsafe { kv_cache_write(context, stream, &kv_args) },
        KESTREL_ERR_UNSUPPORTED,
        "kv_write bit0 is reserved"
    );
    kv_args.flags = KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED | 1;
    assert_eq!(
        unsafe { kv_cache_write(context, stream, &kv_args) },
        KESTREL_ERR_UNSUPPORTED,
        "kv_write reserved bit0 with prevalidated"
    );
    kv_args.flags = KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED;
    let status = unsafe { kv_cache_write(context, stream, &kv_args) };
    assert!(
        status == KESTREL_ERR_INVALID_ARG || status == KESTREL_ERR_UNSUPPORTED,
        "prevalidated kv_write must reject empty views (got {status})"
    );

    assert_eq!(unsafe { stream_destroy(stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}
