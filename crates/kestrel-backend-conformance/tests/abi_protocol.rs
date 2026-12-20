// SPDX-License-Identifier: Apache-2.0

mod common;

use core::mem::size_of;
use core::ptr;

use kestrel_backend_abi::*;

use common::{Symbols, fixed_utf8};

#[repr(C)]
struct ExtendedInfo {
    base: KestrelPluginInfo,
    trailing: [u8; 24],
}

#[repr(C)]
struct ExtendedCaps {
    base: KestrelDeviceCaps,
    trailing: [u8; 32],
}

#[test]
#[ignore = "requires built plugin cdylib; run tools/v3/check_p0.sh"]
fn query_and_caps_struct_size_protocol() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let query = symbols.query;

    assert_eq!(
        unsafe {
            query(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                ptr::null_mut(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );

    let mut small = [0xCCu8; 16];
    small[..4].copy_from_slice(&8u32.to_ne_bytes());
    assert_eq!(
        unsafe {
            query(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                small.as_mut_ptr().cast::<KestrelPluginInfo>(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(
        small[8..].iter().all(|&byte| byte == 0xCC),
        "truncated query wrote past caller capacity"
    );

    let info = symbols.query_info();
    assert_eq!(info.struct_size as usize, size_of::<KestrelPluginInfo>());
    assert_eq!(info.abi_major, KESTREL_BACKEND_ABI_MAJOR);
    assert!(info.device_count >= 1, "device_count {}", info.device_count);
    fixed_utf8(&info.name, "PluginInfo.name");
    fixed_utf8(&info.plugin_version, "PluginInfo.plugin_version");
    fixed_utf8(&info.vendor, "PluginInfo.vendor");
    fixed_utf8(&info.arch, "PluginInfo.arch");

    let mut scratch = empty_plugin_info();
    assert_eq!(
        unsafe {
            query(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &mut scratch,
            )
        },
        KESTREL_OK
    );
    assert_eq!(scratch.abi_major, KESTREL_BACKEND_ABI_MAJOR);
    assert_eq!(scratch.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    for (major, minor) in [
        (0, KESTREL_BACKEND_ABI_MINOR),
        (KESTREL_BACKEND_ABI_MAJOR + 1, KESTREL_BACKEND_ABI_MINOR),
        (KESTREL_BACKEND_ABI_MAJOR, 1),
        (KESTREL_BACKEND_ABI_MAJOR, 2),
        (KESTREL_BACKEND_ABI_MAJOR, info.abi_minor.saturating_add(1)),
    ] {
        assert_eq!(
            unsafe { query(major, minor, &mut scratch) },
            KESTREL_ERR_UNSUPPORTED,
            "query({major}, {minor})"
        );
    }

    let mut extended_info = ExtendedInfo {
        base: empty_plugin_info(),
        trailing: [0x5A; 24],
    };
    extended_info.base.struct_size = size_of::<ExtendedInfo>() as u32;
    assert_eq!(
        unsafe {
            query(
                KESTREL_BACKEND_ABI_MAJOR,
                KESTREL_BACKEND_ABI_MINOR,
                &mut extended_info.base,
            )
        },
        KESTREL_OK
    );
    assert_eq!(
        extended_info.base.struct_size as usize,
        size_of::<KestrelPluginInfo>()
    );
    assert_eq!(
        extended_info.trailing, [0x5A; 24],
        "query wrote into trailing caller capacity"
    );

    let (plugin, api) = symbols.open_plugin(&info);
    let device_count = api.plugin_device_count.expect("plugin_device_count");
    let device_caps = api.plugin_device_caps.expect("plugin_device_caps");
    let release = api.plugin_release.expect("plugin_release");

    let mut count = 0u32;
    assert_eq!(unsafe { device_count(plugin, &mut count) }, KESTREL_OK);
    assert_eq!(count, info.device_count);
    assert_eq!(
        unsafe { device_count(plugin, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { device_count(ptr::null_mut(), &mut count) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut caps = empty_device_caps();
    caps.struct_size = size_of::<KestrelDeviceCaps>() as u32;
    assert_eq!(unsafe { device_caps(plugin, 0, &mut caps) }, KESTREL_OK);
    assert_eq!(caps.struct_size as usize, size_of::<KestrelDeviceCaps>());
    assert_eq!(caps.caps_version, KESTREL_DEVICE_CAPS_VERSION);
    assert!(caps.warp_size > 0, "warp_size {}", caps.warp_size);
    assert_eq!(
        caps.quant_mask & quant_bit(KESTREL_QUANT_NONE),
        quant_bit(KESTREL_QUANT_NONE)
    );
    fixed_utf8(&caps.vendor, "DeviceCaps.vendor");
    fixed_utf8(&caps.device_name, "DeviceCaps.device_name");
    fixed_utf8(&caps.arch, "DeviceCaps.arch");

    let mut extended_caps = ExtendedCaps {
        base: empty_device_caps(),
        trailing: [0x5A; 32],
    };
    extended_caps.base.struct_size = size_of::<ExtendedCaps>() as u32;
    assert_eq!(
        unsafe { device_caps(plugin, 0, &mut extended_caps.base) },
        KESTREL_OK
    );
    assert_eq!(
        extended_caps.base.struct_size as usize,
        size_of::<KestrelDeviceCaps>()
    );
    assert_eq!(
        extended_caps.trailing, [0x5A; 32],
        "device_caps wrote into trailing caller capacity"
    );

    let mut small_caps = [0xCCu8; 16];
    small_caps[..4].copy_from_slice(&8u32.to_ne_bytes());
    assert_eq!(
        unsafe {
            device_caps(
                plugin,
                0,
                small_caps.as_mut_ptr().cast::<KestrelDeviceCaps>(),
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(
        small_caps[8..].iter().all(|&byte| byte == 0xCC),
        "truncated device_caps wrote past caller capacity"
    );
    assert_eq!(
        unsafe { device_caps(plugin, count, &mut caps) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { device_caps(plugin, 0, ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { device_caps(ptr::null_mut(), 0, &mut caps) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
    assert_eq!(unsafe { release(ptr::null_mut()) }, KESTREL_ERR_INVALID_ARG);
}

#[repr(C)]
struct ExtendedAddArgs {
    base: KestrelAddArgs,
    trailing: [u8; 16],
}

#[repr(C)]
struct ExtendedWeight {
    base: KestrelWeightView,
    trailing: [u8; 16],
}

fn make_tensor_view(buffer: *mut KestrelBuffer, dtype: u32, shape: &[u64]) -> KestrelTensorView {
    let mut view = empty_tensor_view();
    view.dtype = dtype;
    view.quant = quant_schema_plain(dtype);
    view.buffer = buffer;
    view.rank = shape.len() as u32;
    let mut strides = [0u64; KESTREL_MAX_TENSOR_RANK as usize];
    let mut accumulated = 1u64;
    for index in (0..shape.len()).rev() {
        strides[index] = accumulated;
        accumulated *= shape[index];
    }
    view.shape[..shape.len()].copy_from_slice(shape);
    view.strides[..shape.len()].copy_from_slice(&strides[..shape.len()]);
    view
}

#[test]
#[ignore = "requires built plugin cdylib; run tools/v3/check_p0.sh"]
fn in_struct_truncation_and_extended_tolerance() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    let (plugin, api) = symbols.open_plugin(&info);
    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let buffer_alloc = api.buffer_alloc.expect("buffer_alloc");
    let buffer_free = api.buffer_free.expect("buffer_free");
    let stream_create = api.stream_create.expect("stream_create");
    let stream_destroy = api.stream_destroy.expect("stream_destroy");
    let copy_h2d = api.copy_h2d.expect("copy_h2d");
    let add = api.add.expect("add");
    let prepare_weight = api.prepare_weight.expect("prepare_weight");
    let prepared_weight_destroy = api
        .prepared_weight_destroy
        .expect("prepared_weight_destroy");
    let release = api.plugin_release.expect("plugin_release");

    let mut context = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(plugin, 0, &mut context) },
        KESTREL_OK
    );
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { stream_create(context, &mut stream) }, KESTREL_OK);
    let mut a_buffer = ptr::null_mut();
    let mut b_buffer = ptr::null_mut();
    let mut out_buffer = ptr::null_mut();
    assert_eq!(
        unsafe { buffer_alloc(context, 16, &mut a_buffer) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { buffer_alloc(context, 16, &mut b_buffer) },
        KESTREL_OK
    );
    assert_eq!(
        unsafe { buffer_alloc(context, 16, &mut out_buffer) },
        KESTREL_OK
    );
    let initial = [0.5f32, -1.0, 1.5, -0.25];
    let initial_bytes: Vec<u8> = initial
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    for buffer in [a_buffer, b_buffer, out_buffer] {
        assert_eq!(
            unsafe {
                copy_h2d(
                    stream,
                    initial_bytes.as_ptr().cast(),
                    buffer,
                    0,
                    initial_bytes.len() as u64,
                )
            },
            KESTREL_OK
        );
    }

    let mut add_args = KestrelAddArgs::new();
    add_args.a = make_tensor_view(a_buffer, KESTREL_DTYPE_F32, &[2, 2]);
    add_args.b = make_tensor_view(b_buffer, KESTREL_DTYPE_F32, &[2, 2]);
    add_args.out = make_tensor_view(out_buffer, KESTREL_DTYPE_F32, &[2, 2]);
    assert_eq!(
        unsafe { add(context, stream, &add_args) },
        KESTREL_OK,
        "baseline add"
    );

    let mut truncated_view = add_args;
    truncated_view.a.struct_size = (size_of::<KestrelTensorView>() - 4) as u32;
    assert_eq!(
        unsafe { add(context, stream, &truncated_view) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut zero_view = add_args;
    zero_view.a.struct_size = 0;
    assert_eq!(
        unsafe { add(context, stream, &zero_view) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut truncated_quant = add_args;
    truncated_quant.a.quant.struct_size = (size_of::<KestrelQuantSchema>() - 4) as u32;
    assert_eq!(
        unsafe { add(context, stream, &truncated_quant) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut truncated_args = add_args;
    truncated_args.struct_size = (size_of::<KestrelAddArgs>() - 4) as u32;
    assert_eq!(
        unsafe { add(context, stream, &truncated_args) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut zero_args = add_args;
    zero_args.struct_size = 0;
    assert_eq!(
        unsafe { add(context, stream, &zero_args) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut extended_add = ExtendedAddArgs {
        base: add_args,
        trailing: [0xA5; 16],
    };
    extended_add.base.struct_size = size_of::<ExtendedAddArgs>() as u32;
    assert_eq!(
        unsafe { add(context, stream, &extended_add.base) },
        KESTREL_OK,
        "extended add args"
    );
    assert_eq!(
        extended_add.trailing, [0xA5; 16],
        "add wrote into trailing args capacity"
    );

    let host_values = [0.5f32, -1.0, 1.5, 0.25];
    let mut weight_view = empty_weight_view();
    weight_view.dtype = KESTREL_DTYPE_F32;
    weight_view.quant = quant_schema_plain(KESTREL_DTYPE_F32);
    weight_view.rank = 2;
    weight_view.shape[0] = 2;
    weight_view.shape[1] = 2;
    weight_view.strides[0] = 2;
    weight_view.strides[1] = 1;
    weight_view.data = KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_HOST,
        host_data: host_values.as_ptr().cast(),
        host_bytes: size_of_val(&host_values) as u64,
        buffer: ptr::null_mut(),
        byte_offset: 0,
        byte_length: 0,
    };

    let mut prepared = ptr::null_mut();
    assert_eq!(
        unsafe { prepare_weight(context, &weight_view, &mut prepared) },
        KESTREL_OK,
        "baseline prepare_weight"
    );
    assert_eq!(unsafe { prepared_weight_destroy(prepared) }, KESTREL_OK);

    let mut truncated_weight = weight_view;
    truncated_weight.struct_size = (size_of::<KestrelWeightView>() - 4) as u32;
    assert_eq!(
        unsafe { prepare_weight(context, &truncated_weight, &mut prepared) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut truncated_weight_quant = weight_view;
    truncated_weight_quant.quant.struct_size = (size_of::<KestrelQuantSchema>() - 4) as u32;
    assert_eq!(
        unsafe { prepare_weight(context, &truncated_weight_quant, &mut prepared) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut truncated_source = weight_view;
    truncated_source.data.struct_size = (size_of::<KestrelDataSource>() - 4) as u32;
    assert_eq!(
        unsafe { prepare_weight(context, &truncated_source, &mut prepared) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut zero_source = weight_view;
    zero_source.data.struct_size = 0;
    assert_eq!(
        unsafe { prepare_weight(context, &zero_source, &mut prepared) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut bad_rank = weight_view;
    bad_rank.rank = 1;
    assert_eq!(
        unsafe { prepare_weight(context, &bad_rank, &mut prepared) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut none_source = weight_view;
    none_source.data.kind = KESTREL_SOURCE_NONE;
    assert_eq!(
        unsafe { prepare_weight(context, &none_source, &mut prepared) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut unknown_source = weight_view;
    unknown_source.data.kind = 99;
    assert_eq!(
        unsafe { prepare_weight(context, &unknown_source, &mut prepared) },
        KESTREL_ERR_UNSUPPORTED
    );

    let mut extended_weight = ExtendedWeight {
        base: weight_view,
        trailing: [0x3C; 16],
    };
    extended_weight.base.struct_size = size_of::<ExtendedWeight>() as u32;
    assert_eq!(
        unsafe { prepare_weight(context, &extended_weight.base, &mut prepared) },
        KESTREL_OK,
        "extended weight view"
    );
    assert_eq!(
        extended_weight.trailing, [0x3C; 16],
        "prepare_weight wrote into trailing weight capacity"
    );
    assert_eq!(unsafe { prepared_weight_destroy(prepared) }, KESTREL_OK);

    assert_eq!(unsafe { buffer_free(a_buffer) }, KESTREL_OK);
    assert_eq!(unsafe { buffer_free(b_buffer) }, KESTREL_OK);
    assert_eq!(unsafe { buffer_free(out_buffer) }, KESTREL_OK);
    assert_eq!(unsafe { stream_destroy(stream) }, KESTREL_OK);
    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}

fn host_data_source(bytes: &[u8]) -> KestrelDataSource {
    KestrelDataSource {
        struct_size: size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_HOST,
        host_data: if bytes.is_empty() {
            ptr::null()
        } else {
            bytes.as_ptr().cast()
        },
        host_bytes: bytes.len() as u64,
        buffer: ptr::null_mut(),
        byte_offset: 0,
        byte_length: 0,
    }
}

fn quant_schema(kind: u32, storage_dtype: u32, group_size: u32) -> KestrelQuantSchema {
    KestrelQuantSchema {
        struct_size: size_of::<KestrelQuantSchema>() as u32,
        kind,
        storage_dtype,
        scale_dtype: KESTREL_DTYPE_F16,
        zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
        group_size,
        flags: 0,
        reserved0: 0,
    }
}

fn quantized_weight_view(
    shape: [u64; 2],
    kind: u32,
    storage_dtype: u32,
    group_size: u32,
    data: &[u8],
    scales: &[u8],
) -> KestrelWeightView {
    let mut view = empty_weight_view();
    view.dtype = storage_dtype;
    view.quant = quant_schema(kind, storage_dtype, group_size);
    view.rank = 2;
    view.flags = 0;
    view.shape[0] = shape[0];
    view.shape[1] = shape[1];
    view.strides[0] = shape[1];
    view.strides[1] = 1;
    view.data = host_data_source(data);
    view.scales = host_data_source(scales);
    view.zero_points = empty_data_source();
    view
}

fn prepare_status(
    context: *mut KestrelContext,
    api: &KestrelBackendApi,
    view: &KestrelWeightView,
) -> KestrelStatus {
    let prepare = api.prepare_weight.expect("prepare_weight");
    let destroy = api
        .prepared_weight_destroy
        .expect("prepared_weight_destroy");
    let mut out = ptr::null_mut();
    let status = unsafe { prepare(context, view, &mut out) };
    if status == KESTREL_OK {
        assert!(!out.is_null(), "prepare_weight returned null");
        assert_eq!(unsafe { destroy(out) }, KESTREL_OK);
    }
    status
}

fn assert_invalid_or_unsupported(label: &str, status: KestrelStatus) {
    assert!(
        status == KESTREL_ERR_INVALID_ARG || status == KESTREL_ERR_UNSUPPORTED,
        "{label}: unexpected status {status}"
    );
}

#[test]
#[ignore = "requires built plugin cdylib; run tools/v3/check_p0.sh"]
fn quantized_weight_views_validate_canonical_v12_layouts() {
    let symbols = Symbols::load(&common::resolve_plugin_path());
    let info = symbols.query_info();
    let (plugin, api) = symbols.open_plugin(&info);
    let context_create = api.context_create.expect("context_create");
    let context_destroy = api.context_destroy.expect("context_destroy");
    let release = api.plugin_release.expect("plugin_release");
    let mut context = ptr::null_mut();
    assert_eq!(
        unsafe { context_create(plugin, 0, &mut context) },
        KESTREL_OK
    );

    let w4_shape = [2u64, 64];
    let w4_data = [0x35u8; 64];
    let w4_scales = [0x00u8, 0x38, 0x00, 0x34, 0x00, 0x00, 0x00, 0xB8];
    let w8_shape = [3u64, 4];
    let w8_data = [
        0x01u8, 0xFF, 0x02, 0xFE, 0x80, 0x7F, 0x00, 0xF8, 0x03, 0xFC, 0x05, 0xFA,
    ];
    let w8_scales = [0x00u8, 0x38, 0x00, 0x34, 0x00, 0x00];
    let zero_point = [0u8];

    let valid_w4 = quantized_weight_view(
        w4_shape,
        KESTREL_QUANT_BLOCK_SCALED,
        KESTREL_DTYPE_INT4,
        32,
        &w4_data,
        &w4_scales,
    );
    assert_eq!(
        prepare_status(context, &api, &valid_w4),
        KESTREL_OK,
        "valid W4 block-scaled weight"
    );
    let valid_w8 = quantized_weight_view(
        w8_shape,
        KESTREL_QUANT_PER_CHANNEL,
        KESTREL_DTYPE_INT8,
        0,
        &w8_data,
        &w8_scales,
    );
    assert_eq!(
        prepare_status(context, &api, &valid_w8),
        KESTREL_OK,
        "valid W8 per-channel weight"
    );

    let mut unsupported = valid_w4;
    unsupported.quant.kind = KESTREL_QUANT_PER_TENSOR;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "unsupported quant kind"
    );
    let mut unsupported = valid_w4;
    unsupported.quant.group_size = 16;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "block-scaled group_size 16"
    );
    let mut unsupported = valid_w8;
    unsupported.quant.group_size = 32;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "per-channel group_size 32"
    );
    let mut unsupported = valid_w4;
    unsupported.flags = 1;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "view flags set"
    );
    let mut unsupported = valid_w4;
    unsupported.quant.flags = KESTREL_QUANT_FLAG_ASYMMETRIC;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "quant flags asymmetric"
    );
    let mut unsupported = valid_w4;
    unsupported.quant.storage_dtype = KESTREL_DTYPE_INT8;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "quant storage_dtype mismatch"
    );
    let mut unsupported = valid_w4;
    unsupported.quant.scale_dtype = KESTREL_DTYPE_F32;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "quant scale_dtype F32"
    );
    let mut unsupported = valid_w4;
    unsupported.quant.zero_point_dtype = KESTREL_DTYPE_UINT8;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "quant zero_point_dtype UINT8"
    );
    let mut unsupported = valid_w4;
    unsupported.dtype = KESTREL_DTYPE_INT8;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "view dtype mismatch"
    );
    let mut unsupported = valid_w4;
    unsupported.zero_points = host_data_source(&zero_point);
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "zero_points present"
    );
    let mut unsupported = valid_w8;
    unsupported.zero_points = host_data_source(&zero_point);
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "per-channel zero_points present"
    );
    let mut unsupported = valid_w8;
    unsupported.strides[0] = 3;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "weight strides mismatch"
    );
    let mut unsupported = valid_w4;
    unsupported.data.kind = 99;
    assert_eq!(
        prepare_status(context, &api, &unsupported),
        KESTREL_ERR_UNSUPPORTED,
        "unknown data source kind"
    );

    let mut either = valid_w4;
    either.quant.reserved0 = 1;
    assert_invalid_or_unsupported("quant reserved0=1", prepare_status(context, &api, &either));

    let mut invalid = valid_w4;
    invalid.rank = 1;
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "rank 1"
    );
    let mut invalid = valid_w4;
    invalid.shape[1] = 48;
    invalid.strides[0] = 48;
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "block-scaled cols not divisible by 32"
    );
    let mut invalid = valid_w4;
    invalid.data.struct_size = 4;
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "data source struct_size"
    );
    let mut invalid = valid_w4;
    invalid.data.host_bytes = 63;
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "block-scaled short data"
    );
    let mut invalid = valid_w4;
    invalid.scales.host_bytes = 7;
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "block-scaled short scales"
    );
    let mut invalid = valid_w4;
    invalid.data.host_data = ptr::null();
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "null data pointer"
    );
    let mut invalid = valid_w4;
    invalid.scales.host_data = ptr::null();
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "null scales pointer"
    );
    let mut invalid = valid_w4;
    invalid.scales.kind = KESTREL_SOURCE_NONE;
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "missing scales source"
    );
    let mut invalid = valid_w8;
    invalid.data.host_bytes = 11;
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "per-channel short data"
    );
    let mut invalid = valid_w8;
    invalid.scales.host_bytes = 5;
    assert_eq!(
        prepare_status(context, &api, &invalid),
        KESTREL_ERR_INVALID_ARG,
        "per-channel short scales"
    );

    assert_eq!(unsafe { context_destroy(context) }, KESTREL_OK);
    assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
}
