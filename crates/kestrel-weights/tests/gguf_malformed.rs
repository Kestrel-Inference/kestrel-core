// SPDX-License-Identifier: Apache-2.0
mod common;
mod gguf_support;

use common::{TempDir, encode};
use gguf_support::{
    ALIGNMENT, GGML_TYPE_F32, GgufTensor, MAX_ARRAY_ELEMENTS, MAX_GGUF_ALIGNMENT,
    MAX_METADATA_STRING_BYTES, MAX_NAME_BYTES, assert_invalid, build_gguf, header_writer,
    write_tensor_info,
};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_weights::{WeightError, WeightReader};

#[test]
fn gguf_rejects_bad_header_and_version() {
    let dir = TempDir::new("gguf-bad-header");
    assert_invalid(&dir, b"GGU");
    assert_invalid(&dir, b"GGUX");
    for version in [0u32, 1, 4] {
        let mut writer = header_writer(version, 0, 0);
        writer.bytes.resize(ALIGNMENT as usize, 0);
        assert_invalid(&dir, &writer.bytes);
    }
    let mut writer = header_writer(3, 1_000_001, 0);
    writer.bytes.resize(ALIGNMENT as usize, 0);
    assert_invalid(&dir, &writer.bytes);
    let mut writer = header_writer(3, 0, 1_000_001);
    writer.bytes.resize(ALIGNMENT as usize, 0);
    assert_invalid(&dir, &writer.bytes);
    assert_invalid(&dir, &header_writer(3, 0, 0).bytes);
}

#[test]
fn gguf_rejects_malformed_metadata() {
    let dir = TempDir::new("gguf-bad-metadata");

    let mut writer = header_writer(3, 0, 1);
    writer.u64(100);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.u64(2);
    writer.raw(&[0xff, 0xfe]);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("");
    writer.u32(4);
    writer.u32(1);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.u64(MAX_NAME_BYTES + 1);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("k");
    writer.u32(13);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("k");
    writer.u32(4);
    writer.u16(1);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("k");
    writer.u32(8);
    writer.u64(MAX_METADATA_STRING_BYTES + 1);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("k");
    writer.u32(8);
    writer.u64(4);
    writer.raw(b"ab");
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("k");
    writer.u32(9);
    writer.u32(9);
    writer.u64(0);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("k");
    writer.u32(9);
    writer.u32(13);
    writer.u64(0);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("k");
    writer.u32(9);
    writer.u32(4);
    writer.u64(MAX_ARRAY_ELEMENTS + 1);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("k");
    writer.u32(9);
    writer.u32(4);
    writer.u64(2);
    writer.u32(1);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("k");
    writer.u32(9);
    writer.u32(8);
    writer.u64(1);
    writer.u64(5);
    writer.raw(b"ab");
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 0, 1);
    writer.string("general.alignment");
    writer.u32(8);
    writer.string("32");
    writer.bytes.resize(ALIGNMENT as usize, 0);
    assert_invalid(&dir, &writer.bytes);

    for alignment in [0u64, 3, MAX_GGUF_ALIGNMENT * 2, MAX_GGUF_ALIGNMENT + 1] {
        let mut writer = header_writer(3, 0, 1);
        writer.string("general.alignment");
        writer.u32(10);
        writer.u64(alignment);
        writer.bytes.resize(ALIGNMENT as usize, 0);
        assert_invalid(&dir, &writer.bytes);
    }
}

#[test]
fn gguf_rejects_malformed_tensor_infos() {
    let dir = TempDir::new("gguf-bad-tensors");

    let mut writer = header_writer(3, 1, 0);
    writer.string("");
    writer.u32(1);
    writer.u64(4);
    writer.u32(GGML_TYPE_F32);
    writer.u64(0);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 1, 0);
    writer.u64(MAX_NAME_BYTES + 1);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 1, 0);
    writer.u64(2);
    writer.raw(&[0xff, 0xfe]);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 1, 0);
    writer.string("t");
    writer.u32(0);
    writer.u32(GGML_TYPE_F32);
    writer.u64(0);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 1, 0);
    writer.string("t");
    writer.u32(5);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 1, 0);
    writer.string("t");
    writer.u32(1);
    writer.u64(0);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 1, 0);
    writer.string("t");
    writer.u32(2);
    writer.u64(u64::MAX);
    writer.u64(2);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 1, 0);
    writer.string("t");
    writer.u32(1);
    writer.u64(4);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 2, 0);
    write_tensor_info(&mut writer, "t", &[4], GGML_TYPE_F32, 0);
    write_tensor_info(&mut writer, "t", &[4], GGML_TYPE_F32, 0);
    assert_invalid(&dir, &writer.bytes);

    for ggml_type in [24u32, 999] {
        let mut writer = header_writer(3, 1, 0);
        write_tensor_info(&mut writer, "q", &[4], ggml_type, 0);
        let path = dir.write("unsupported.gguf", &writer.bytes);
        match WeightReader::open(&path) {
            Err(WeightError::UnsupportedDtype { dtype, context }) => {
                assert_eq!(dtype, ggml_type);
                assert!(context.contains('q'));
            }
            other => panic!("expected UnsupportedDtype, got {other:?}"),
        }
    }

    let mut writer = header_writer(3, 1, 0);
    write_tensor_info(&mut writer, "t", &[4], GGML_TYPE_F32, 16);
    let padded = writer.bytes.len() + 64;
    writer.bytes.resize(padded, 0);
    assert_invalid(&dir, &writer.bytes);

    let mut writer = header_writer(3, 1, 0);
    write_tensor_info(&mut writer, "t", &[4], GGML_TYPE_F32, !31u64);
    let padded = writer.bytes.len() + 64;
    writer.bytes.resize(padded, 0);
    assert_invalid(&dir, &writer.bytes);

    let data = encode(&[1.0, 2.0, 3.0, 4.0], KESTREL_DTYPE_F32);
    let mut bytes = build_gguf(
        3,
        ALIGNMENT,
        true,
        &[],
        0,
        &[GgufTensor {
            name: "t",
            dims: &[4],
            ggml_type: GGML_TYPE_F32,
            data: &data,
        }],
    );
    let _ = bytes.pop();
    assert_invalid(&dir, &bytes);
}
