// SPDX-License-Identifier: Apache-2.0

use std::ffi::c_void;
use std::mem::size_of;

use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_INT4, KESTREL_DTYPE_INT8, KESTREL_DTYPE_INT32,
    KESTREL_DTYPE_INT64, KESTREL_DTYPE_MXFP4, KESTREL_DTYPE_MXFP8, KESTREL_DTYPE_NVFP4,
    KESTREL_DTYPE_UINT4, KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32, KESTREL_DTYPE_UINT64,
    KESTREL_DTYPE_UNKNOWN, KESTREL_QUANT_FLAG_ASYMMETRIC, KESTREL_QUANT_GGUF_Q4_K,
    KESTREL_QUANT_MXFP4, KESTREL_QUANT_NVFP4, KESTREL_QUANT_PER_GROUP, KESTREL_QUANT_PER_TENSOR,
    KESTREL_SOURCE_DEVICE, KESTREL_SOURCE_HOST, KESTREL_SOURCE_NONE, KESTREL_TENSOR_FLAG_NONE,
    KestrelQuantSchema, KestrelTensorView, empty_weight_view, quant_schema_plain,
};

use super::{TensorView, WeightDataSource, WeightView, raw_optional};
use crate::error::BackendError;
use crate::handles::test_buffer;
use crate::ops::HostQuantKind;

fn sample_quant(kind: u32) -> KestrelQuantSchema {
    let mut quant = quant_schema_plain(KESTREL_DTYPE_F32);
    quant.kind = kind;
    quant.scale_dtype = KESTREL_DTYPE_F16;
    quant.zero_point_dtype = KESTREL_DTYPE_UINT8;
    quant.group_size = 32;
    quant.flags = KESTREL_QUANT_FLAG_ASYMMETRIC;
    quant
}

#[test]
fn dense_tensor_view_computes_layout_and_raw_fields() {
    let buffer = test_buffer(64);
    assert_eq!(buffer.len(), 64);
    assert!(!buffer.is_empty());
    assert!(test_buffer(0).is_empty());

    let view = TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[2, 3]).expect("rank 2 view");
    assert_eq!(view.dtype(), KESTREL_DTYPE_F32);
    assert_eq!(view.rank(), 2);
    assert_eq!(view.shape(), &[2, 3]);
    assert!(std::ptr::eq(view.buffer(), &buffer));

    let raw = view.raw();
    assert_eq!(raw.struct_size, size_of::<KestrelTensorView>() as u32);
    assert_eq!(raw.dtype, KESTREL_DTYPE_F32);
    assert_eq!(raw.quant.kind, kestrel_backend_abi::KESTREL_QUANT_NONE);
    assert_eq!(raw.quant.storage_dtype, KESTREL_DTYPE_F32);
    assert_eq!(raw.buffer, buffer.raw());
    assert_eq!(raw.byte_offset, 0);
    assert_eq!(raw.rank, 2);
    assert_eq!(raw.flags, KESTREL_TENSOR_FLAG_NONE);
    assert_eq!(raw.shape, [2, 3, 0, 0]);
    assert_eq!(raw.strides, [3, 1, 0, 0]);

    let rank3 = TensorView::dense(&buffer, KESTREL_DTYPE_F16, &[2, 3, 4]).expect("rank 3 view");
    assert_eq!(rank3.shape(), &[2, 3, 4]);
    assert_eq!(rank3.raw().strides, [12, 4, 1, 0]);

    let rank4 = TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[1, 2, 1, 2]).expect("rank 4 view");
    assert_eq!(rank4.shape(), &[1, 2, 1, 2]);
    assert_eq!(rank4.raw().strides, [4, 2, 2, 1]);

    let rank1 = TensorView::dense(&buffer, KESTREL_DTYPE_INT64, &[5]).expect("rank 1 view");
    assert_eq!(rank1.shape(), &[5]);
    assert_eq!(rank1.raw().strides, [1, 0, 0, 0]);
}

#[test]
fn dense_tensor_view_validates_rank_dtype_and_extent() {
    let buffer = test_buffer(10);
    assert!(matches!(
        TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[]),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[1, 1, 1, 1, 1]),
        Err(BackendError::InvalidArgument { .. })
    ));

    for bad_dtype in [
        KESTREL_DTYPE_UNKNOWN,
        KESTREL_DTYPE_INT4,
        KESTREL_DTYPE_UINT4,
        KESTREL_DTYPE_NVFP4,
        KESTREL_DTYPE_MXFP4,
        KESTREL_DTYPE_MXFP8,
        99,
    ] {
        assert!(matches!(
            TensorView::dense(&buffer, bad_dtype, &[1]),
            Err(BackendError::InvalidArgument { .. })
        ));
    }

    for dtype in [
        KESTREL_DTYPE_F32,
        KESTREL_DTYPE_F16,
        KESTREL_DTYPE_BF16,
        KESTREL_DTYPE_FP8_E4M3,
        KESTREL_DTYPE_FP8_E5M2,
        KESTREL_DTYPE_INT8,
        KESTREL_DTYPE_UINT8,
        KESTREL_DTYPE_INT32,
        KESTREL_DTYPE_UINT32,
        KESTREL_DTYPE_INT64,
        KESTREL_DTYPE_UINT64,
    ] {
        let wide = test_buffer(8);
        let view = TensorView::dense(&wide, dtype, &[1]).expect("supported dtype");
        let raw = view.raw();
        assert_eq!(raw.dtype, dtype);
        assert_eq!(raw.quant.kind, kestrel_backend_abi::KESTREL_QUANT_NONE);
        assert_eq!(raw.quant.storage_dtype, dtype);
    }

    assert!(TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[3]).is_err());
    assert!(TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[2]).is_ok());
    assert!(TensorView::dense_at(&buffer, KESTREL_DTYPE_F32, &[2], 2).is_ok());
    assert!(TensorView::dense_at(&buffer, KESTREL_DTYPE_F32, &[2], 3).is_err());
    assert!(TensorView::dense_at(&buffer, KESTREL_DTYPE_F32, &[1], u64::MAX).is_err());
    assert!(TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[u64::MAX, 2]).is_err());
    assert!(TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[1, u64::MAX, u64::MAX]).is_err());
}

#[test]
fn dense_tensor_view_allows_zero_sized_dimensions() {
    let buffer = test_buffer(10);
    let zero_view =
        TensorView::dense_at(&buffer, KESTREL_DTYPE_F32, &[0, 5], 10).expect("zero extent at end");
    let raw = zero_view.raw();
    assert_eq!(raw.shape, [0, 5, 0, 0]);
    assert_eq!(raw.strides, [5, 1, 0, 0]);
    assert!(TensorView::dense_at(&buffer, KESTREL_DTYPE_F32, &[0, 5], 11).is_err());

    let empty_buffer = test_buffer(0);
    assert!(TensorView::dense(&empty_buffer, KESTREL_DTYPE_F32, &[0, 5]).is_ok());
    assert!(TensorView::dense(&empty_buffer, KESTREL_DTYPE_F32, &[1]).is_err());
}

#[test]
fn tensor_view_with_quant_and_optional_raw_views() {
    let buffer = test_buffer(32);
    let view = TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[2]).expect("view");
    let quant = sample_quant(KESTREL_QUANT_PER_GROUP);
    let quantized = view.with_quant(quant).expect("valid quant");
    let raw = quantized.raw();
    assert_eq!(raw.quant.kind, KESTREL_QUANT_PER_GROUP);
    assert_eq!(raw.quant.scale_dtype, KESTREL_DTYPE_F16);
    assert_eq!(raw.quant.zero_point_dtype, KESTREL_DTYPE_UINT8);
    assert_eq!(raw.quant.group_size, 32);
    assert_eq!(raw.quant.flags, KESTREL_QUANT_FLAG_ASYMMETRIC);

    let view = TensorView::dense(&buffer, KESTREL_DTYPE_F32, &[2]).expect("view");
    let mut invalid_quant = sample_quant(KESTREL_QUANT_PER_TENSOR);
    invalid_quant.struct_size = 4;
    assert!(matches!(
        view.with_quant(invalid_quant),
        Err(BackendError::InvalidArgument { .. })
    ));

    let empty = raw_optional(None);
    assert_eq!(empty.struct_size, size_of::<KestrelTensorView>() as u32);
    assert_eq!(empty.dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(empty.quant.kind, kestrel_backend_abi::KESTREL_QUANT_NONE);
    assert!(empty.buffer.is_null());
    assert_eq!(empty.byte_offset, 0);
    assert_eq!(empty.rank, 0);
    assert_eq!(empty.flags, KESTREL_TENSOR_FLAG_NONE);
    assert_eq!(empty.shape, [0; 4]);
    assert_eq!(empty.strides, [0; 4]);

    let present = raw_optional(Some(&quantized));
    assert_eq!(present.buffer, buffer.raw());
    assert!(!present.buffer.is_null());
    assert_eq!(present.dtype, KESTREL_DTYPE_F32);
    assert_eq!(present.rank, 1);
    assert_eq!(present.shape, [2, 0, 0, 0]);
    assert_eq!(present.strides, [1, 0, 0, 0]);
    assert_eq!(present.struct_size, quantized.raw().struct_size);
}

#[test]
fn weight_view_host_and_device_validate_layout_and_extent() {
    let host_data = [7u8; 12];
    let host = WeightView::host(KESTREL_DTYPE_F16, &[2, 3], &host_data).expect("host weight");
    let raw = host.raw();
    assert_eq!(
        raw.struct_size,
        size_of::<kestrel_backend_abi::KestrelWeightView>() as u32
    );
    assert_eq!(raw.dtype, KESTREL_DTYPE_F16);
    assert_eq!(raw.quant.kind, kestrel_backend_abi::KESTREL_QUANT_NONE);
    assert_eq!(raw.quant.storage_dtype, KESTREL_DTYPE_F16);
    assert_eq!(raw.rank, 2);
    assert_eq!(raw.flags, KESTREL_TENSOR_FLAG_NONE);
    assert_eq!(raw.shape, [2, 3, 0, 0]);
    assert_eq!(raw.strides, [3, 1, 0, 0]);
    assert_eq!(raw.data.kind, KESTREL_SOURCE_HOST);
    assert_eq!(raw.data.host_data, host_data.as_ptr().cast::<c_void>());
    assert_eq!(raw.data.host_bytes, 12);
    assert!(raw.data.buffer.is_null());
    assert_eq!(
        raw.data.struct_size,
        size_of::<kestrel_backend_abi::KestrelDataSource>() as u32
    );
    for source in [raw.scales, raw.zero_points] {
        assert_eq!(source.kind, KESTREL_SOURCE_NONE);
        assert!(source.host_data.is_null());
        assert_eq!(source.host_bytes, 0);
        assert!(source.buffer.is_null());
        assert_eq!(source.byte_offset, 0);
        assert_eq!(source.byte_length, 0);
    }

    assert!(matches!(
        WeightView::host(KESTREL_DTYPE_F16, &[2, 3], &[0u8; 11]),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host(KESTREL_DTYPE_F16, &[2, 3], &[0u8; 13]),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host(KESTREL_DTYPE_F16, &[6], &[0u8; 12]),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host(KESTREL_DTYPE_F16, &[2, 3, 1], &[0u8; 12]),
        Err(BackendError::InvalidArgument { .. })
    ));
    let zero_host = WeightView::host(KESTREL_DTYPE_F16, &[0, 3], &[]).expect("zero weight");
    assert_eq!(zero_host.raw().data.host_bytes, 0);
    assert!(WeightView::host(KESTREL_DTYPE_F16, &[0, 3], &[1]).is_err());
    assert!(WeightView::host(KESTREL_DTYPE_UNKNOWN, &[1, 1], &[]).is_err());

    let buffer = test_buffer(64);
    let device =
        WeightView::device(KESTREL_DTYPE_F32, &[2, 3], &buffer, 4, 24).expect("device weight");
    let raw = device.raw();
    assert_eq!(raw.data.kind, KESTREL_SOURCE_DEVICE);
    assert_eq!(raw.data.buffer, buffer.raw());
    assert_eq!(raw.data.byte_offset, 4);
    assert_eq!(raw.data.byte_length, 24);
    assert!(raw.data.host_data.is_null());
    assert_eq!(raw.data.host_bytes, 0);
    assert_eq!(raw.strides, [3, 1, 0, 0]);

    assert!(matches!(
        WeightView::device(KESTREL_DTYPE_F32, &[2, 3], &buffer, 4, 20),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::device(KESTREL_DTYPE_F32, &[2, 3], &buffer, 41, 24),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::device(KESTREL_DTYPE_F32, &[2, 3], &buffer, u64::MAX, 24),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::device(KESTREL_DTYPE_F32, &[0, 3], &buffer, u64::MAX, 0),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(WeightView::device(KESTREL_DTYPE_F32, &[0, 3], &buffer, 64, 0).is_ok());
}

#[test]
fn weight_view_attaches_quant_scales_and_zero_points() {
    let buffer = test_buffer(64);
    let host_data = [1u8; 24];
    let view = WeightView::host(KESTREL_DTYPE_F32, &[2, 3], &host_data).expect("host weight");

    let scales = [2u8; 4];
    let view = view
        .with_scales(WeightDataSource::Host(&scales))
        .expect("host scales");
    let raw = view.raw();
    assert_eq!(raw.scales.kind, KESTREL_SOURCE_HOST);
    assert_eq!(raw.scales.host_data, scales.as_ptr().cast::<c_void>());
    assert_eq!(raw.scales.host_bytes, 4);
    assert_eq!(raw.zero_points.kind, KESTREL_SOURCE_NONE);

    let view = view
        .with_zero_points(WeightDataSource::Device {
            buffer: &buffer,
            byte_offset: 8,
            byte_length: 4,
        })
        .expect("device zero points");
    let raw = view.raw();
    assert_eq!(raw.zero_points.kind, KESTREL_SOURCE_DEVICE);
    assert_eq!(raw.zero_points.buffer, buffer.raw());
    assert_eq!(raw.zero_points.byte_offset, 8);
    assert_eq!(raw.zero_points.byte_length, 4);

    let view = WeightView::host(KESTREL_DTYPE_F32, &[2, 3], &host_data).expect("host weight");
    assert!(matches!(
        view.with_scales(WeightDataSource::Device {
            buffer: &buffer,
            byte_offset: 62,
            byte_length: 4,
        }),
        Err(BackendError::InvalidArgument { .. })
    ));

    let view = WeightView::host(KESTREL_DTYPE_F32, &[2, 3], &host_data).expect("host weight");
    assert!(matches!(
        view.with_zero_points(WeightDataSource::Device {
            buffer: &buffer,
            byte_offset: 62,
            byte_length: 4,
        }),
        Err(BackendError::InvalidArgument { .. })
    ));

    let view = WeightView::host(KESTREL_DTYPE_F32, &[2, 3], &host_data).expect("host weight");
    let view = view
        .with_quant(sample_quant(KESTREL_QUANT_PER_TENSOR))
        .expect("valid quant");
    let raw = view.raw();
    assert_eq!(raw.quant.kind, KESTREL_QUANT_PER_TENSOR);
    assert_eq!(raw.quant.group_size, 32);

    let view = WeightView::host(KESTREL_DTYPE_F32, &[2, 3], &host_data).expect("host weight");
    let mut invalid_quant = sample_quant(KESTREL_QUANT_PER_TENSOR);
    invalid_quant.struct_size = 0;
    assert!(matches!(
        view.with_quant(invalid_quant),
        Err(BackendError::InvalidArgument { .. })
    ));
}

#[test]
fn weight_view_default_raw_uses_empty_data_sources() {
    let raw = empty_weight_view();
    assert_eq!(
        raw.struct_size,
        size_of::<kestrel_backend_abi::KestrelWeightView>() as u32
    );
    assert_eq!(raw.data.kind, KESTREL_SOURCE_NONE);
    assert_eq!(raw.scales.kind, KESTREL_SOURCE_NONE);
    assert_eq!(raw.zero_points.kind, KESTREL_SOURCE_NONE);
}

#[test]
fn weight_view_host_native_quant_descriptor_and_validation() {
    let q4k_data = vec![0x5Au8; 2 * 144];
    let view = WeightView::host_native_quant(HostQuantKind::GgufQ4_K, &[2, 256], &q4k_data)
        .expect("native q4_k weight");
    let raw = view.raw();
    assert_eq!(raw.dtype, KESTREL_DTYPE_UINT8);
    assert_eq!(raw.quant.kind, KESTREL_QUANT_GGUF_Q4_K);
    assert_eq!(raw.quant.storage_dtype, KESTREL_DTYPE_UINT8);
    assert_eq!(raw.quant.scale_dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(raw.quant.zero_point_dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(raw.quant.group_size, 256);
    assert_eq!(raw.quant.flags, 0);
    assert_eq!(raw.quant.reserved0, 0);
    assert_eq!(raw.rank, 2);
    assert_eq!(raw.shape, [2, 256, 0, 0]);
    assert_eq!(raw.strides, [256, 1, 0, 0]);
    assert_eq!(raw.data.kind, KESTREL_SOURCE_HOST);
    assert_eq!(raw.data.host_data, q4k_data.as_ptr().cast::<c_void>());
    assert_eq!(raw.data.host_bytes, q4k_data.len() as u64);
    assert_eq!(raw.scales.kind, KESTREL_SOURCE_NONE);
    assert_eq!(raw.zero_points.kind, KESTREL_SOURCE_NONE);

    let mxfp4_data = vec![0x3Fu8; 2 * 17];
    let mx = WeightView::host_native_quant(HostQuantKind::MxFp4E2M1, &[2, 32], &mxfp4_data)
        .expect("native mxfp4 weight");
    let raw_mx = mx.raw();
    assert_eq!(raw_mx.dtype, KESTREL_DTYPE_UINT8);
    assert_eq!(raw_mx.quant.kind, KESTREL_QUANT_MXFP4);
    assert_eq!(raw_mx.quant.group_size, 32);
    assert_eq!(raw_mx.strides, [32, 1, 0, 0]);

    assert!(matches!(
        WeightView::host_native_quant(HostQuantKind::GgufQ4_K, &[2, 256], &q4k_data[..287]),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host_native_quant(HostQuantKind::GgufQ4_K, &[2, 255], &q4k_data),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host_native_quant(HostQuantKind::GgufQ4_K, &[0, 256], &[]),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host_native_quant(HostQuantKind::GgufQ4_K, &[2, 0], &[]),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host_native_quant(HostQuantKind::GgufQ4_K, &[2, 256, 1], &q4k_data),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host_native_quant(HostQuantKind::GgufQ4_K, &[1], &q4k_data),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host_native_quant(HostQuantKind::W4Group32, &[2, 256], &q4k_data),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::host_native_quant(HostQuantKind::W8PerChannel, &[2, 32], &mxfp4_data),
        Err(BackendError::InvalidArgument { .. })
    ));

    let buffer = test_buffer(512);
    let device = WeightView::native_quant(
        HostQuantKind::GgufQ4_K,
        &[2, 256],
        WeightDataSource::Device {
            buffer: &buffer,
            byte_offset: 8,
            byte_length: q4k_data.len() as u64,
        },
    )
    .expect("device native weight");
    let raw_device = device.raw();
    assert_eq!(raw_device.data.kind, KESTREL_SOURCE_DEVICE);
    assert_eq!(raw_device.data.buffer, buffer.raw());
    assert_eq!(raw_device.data.byte_offset, 8);
    assert_eq!(raw_device.data.byte_length, q4k_data.len() as u64);
    assert_eq!(raw_device.scales.kind, KESTREL_SOURCE_NONE);

    assert!(matches!(
        WeightView::native_quant(
            HostQuantKind::GgufQ4_K,
            &[2, 256],
            WeightDataSource::Device {
                buffer: &buffer,
                byte_offset: 8,
                byte_length: 287,
            },
        ),
        Err(BackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        WeightView::native_quant(
            HostQuantKind::GgufQ4_K,
            &[2, 256],
            WeightDataSource::Device {
                buffer: &buffer,
                byte_offset: 300,
                byte_length: q4k_data.len() as u64,
            },
        ),
        Err(BackendError::InvalidArgument { .. })
    ));
}

#[test]
fn weight_view_host_nvfp4_descriptor_and_validation() {
    let data = vec![0x21u8; 2 * 16];
    let mut scales = vec![0x38u8; 2 * 2];
    scales.extend_from_slice(&0.5f32.to_le_bytes());
    let view = WeightView::host_nvfp4(&[2, 32], &data, &scales).expect("nvfp4 weight");
    let raw = view.raw();
    assert_eq!(raw.dtype, KESTREL_DTYPE_UINT8);
    assert_eq!(raw.quant.kind, KESTREL_QUANT_NVFP4);
    assert_eq!(raw.quant.storage_dtype, KESTREL_DTYPE_UINT8);
    assert_eq!(raw.quant.scale_dtype, KESTREL_DTYPE_UINT8);
    assert_eq!(raw.quant.zero_point_dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(raw.quant.group_size, 16);
    assert_eq!(raw.quant.flags, 0);
    assert_eq!(raw.rank, 2);
    assert_eq!(raw.shape, [2, 32, 0, 0]);
    assert_eq!(raw.strides, [32, 1, 0, 0]);
    assert_eq!(raw.data.kind, KESTREL_SOURCE_HOST);
    assert_eq!(raw.scales.kind, KESTREL_SOURCE_HOST);
    assert_eq!(raw.scales.host_bytes, scales.len() as u64);

    assert!(WeightView::host_nvfp4(&[2, 32], &data[..31], &scales).is_err());
    assert!(WeightView::host_nvfp4(&[2, 24], &data, &scales).is_err());
    assert!(WeightView::host_nvfp4(&[2, 32], &data, &scales[..7]).is_err());
    let mut bad_scales = scales.clone();
    let tail = bad_scales.len() - 4;
    bad_scales[tail..].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(WeightView::host_nvfp4(&[2, 32], &data, &bad_scales).is_err());

    // A quant schema claiming NVFP4 with non-NVFP4 fields is rejected.
    let mut bad_schema = sample_quant(KESTREL_QUANT_NVFP4);
    bad_schema.storage_dtype = KESTREL_DTYPE_F32;
    let buffer = test_buffer(64);
    let tensor = TensorView::dense(&buffer, KESTREL_DTYPE_UINT8, &[2, 32]).expect("view");
    assert!(tensor.with_quant(bad_schema).is_err());
}
