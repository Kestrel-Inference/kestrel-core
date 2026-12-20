// SPDX-License-Identifier: Apache-2.0
mod common;

use common::{
    FixtureTensor, TempDir, encode, header_file, open_bytes, raw_header_file, safetensors_bytes,
    write_index,
};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32};
use kestrel_weights::{WeightError, WeightReader};

#[test]
fn sharded_index_rejects_invalid_maps() {
    let dir = TempDir::new("index-invalid");
    let a = encode(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let b = encode(&[3.0, 4.0], KESTREL_DTYPE_F32);
    let shard1 = safetensors_bytes(&[FixtureTensor {
        name: "a",
        dtype: "F32",
        shape: &[2],
        data: &a,
    }]);
    let shard2 = safetensors_bytes(&[FixtureTensor {
        name: "b",
        dtype: "F32",
        shape: &[2],
        data: &b,
    }]);
    dir.write("s1.safetensors", &shard1);
    dir.write("s2.safetensors", &shard2);

    let duplicate_key = r#"{"weight_map":{"a":"s1.safetensors","a":"s2.safetensors"}}"#;
    dir.write("model.safetensors.index.json", duplicate_key.as_bytes());
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("duplicate key"),
        WeightError::InvalidFormat { .. }
    ));

    let missing_weight_map = serde_json::json!({"metadata": {}});
    write_index(&dir, &missing_weight_map);
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("missing weight_map"),
        WeightError::InvalidFormat { .. }
    ));

    let empty_map = serde_json::json!({"weight_map": {}});
    write_index(&dir, &empty_map);
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("empty map"),
        WeightError::InvalidFormat { .. }
    ));

    let non_object_map = serde_json::json!({"weight_map": ["a", "s1.safetensors"]});
    write_index(&dir, &non_object_map);
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("non-object map"),
        WeightError::InvalidFormat { .. }
    ));

    let non_string_value = serde_json::json!({"weight_map": {"a": 7}});
    write_index(&dir, &non_string_value);
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("non-string shard"),
        WeightError::InvalidFormat { .. }
    ));

    let empty_tensor_name = serde_json::json!({"weight_map": {"": "s1.safetensors"}});
    write_index(&dir, &empty_tensor_name);
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("empty tensor name"),
        WeightError::InvalidFormat { .. }
    ));

    let missing_mapped_tensor =
        serde_json::json!({"weight_map": {"a": "s1.safetensors", "ghost": "s1.safetensors"}});
    write_index(&dir, &missing_mapped_tensor);
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("mapped tensor missing"),
        WeightError::InvalidFormat { .. }
    ));

    let missing_shard = serde_json::json!({"weight_map": {"a": "nope.safetensors"}});
    write_index(&dir, &missing_shard);
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("missing shard"),
        WeightError::Io { .. }
    ));

    dir.write("model.safetensors.index.json", b"{not json");
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("malformed index json"),
        WeightError::InvalidFormat { .. }
    ));

    dir.write("model.safetensors.index.json", b"[]");
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("array index"),
        WeightError::InvalidFormat { .. }
    ));
}

#[test]
fn sharded_index_rejects_duplicate_tensor_across_shards() {
    let dir = TempDir::new("index-duplicate-shard-tensor");
    let a = encode(&[1.0], KESTREL_DTYPE_F32);
    let b = encode(&[2.0], KESTREL_DTYPE_F32);
    let duplicate = encode(&[3.0], KESTREL_DTYPE_F32);
    dir.write(
        "s1.safetensors",
        &safetensors_bytes(&[
            FixtureTensor {
                name: "a",
                dtype: "F32",
                shape: &[1],
                data: &a,
            },
            FixtureTensor {
                name: "shared",
                dtype: "F32",
                shape: &[1],
                data: &duplicate,
            },
        ]),
    );
    dir.write(
        "s2.safetensors",
        &safetensors_bytes(&[
            FixtureTensor {
                name: "b",
                dtype: "F32",
                shape: &[1],
                data: &b,
            },
            FixtureTensor {
                name: "shared",
                dtype: "F32",
                shape: &[1],
                data: &duplicate,
            },
        ]),
    );
    write_index(
        &dir,
        &serde_json::json!({"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}}),
    );
    assert!(matches!(
        WeightReader::open(dir.path()).expect_err("duplicate across shards"),
        WeightError::InvalidFormat { .. }
    ));
}

#[test]
fn sharded_index_rejects_non_plain_shard_names() {
    let dir = TempDir::new("index-traversal");
    let bad_names = [
        "../escape.safetensors",
        "..\\escape.safetensors",
        "sub/dir.safetensors",
        "sub\\dir.safetensors",
        "/absolute.safetensors",
        "C:\\absolute.safetensors",
        "C:relative.safetensors",
        ".",
        "..",
        "",
        "bad\0name.safetensors",
    ];
    for bad_name in bad_names {
        write_index(&dir, &serde_json::json!({"weight_map": {"t": bad_name}}));
        let error = WeightReader::open(dir.path()).expect_err("non-plain shard name fails");
        assert!(
            matches!(error, WeightError::InvalidFormat { .. }),
            "shard name {bad_name:?} produced {error:?}"
        );
    }
}

#[test]
fn malformed_safetensors_files_fail_closed() {
    let dir = TempDir::new("malformed");

    let error = open_bytes(&dir, &[]).expect_err("empty file");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let error = open_bytes(&dir, &[0, 0, 0, 0]).expect_err("short prefix");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let huge_header_len = 64u64 * 1024 * 1024 + 1;
    let error = open_bytes(&dir, &huge_header_len.to_le_bytes()).expect_err("huge header");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let error = open_bytes(&dir, &0u64.to_le_bytes()).expect_err("zero header len");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let mut one_header = 1u64.to_le_bytes().to_vec();
    one_header.push(b'{');
    let error = open_bytes(&dir, &one_header).expect_err("tiny header len");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let mut truncated_header = 100u64.to_le_bytes().to_vec();
    truncated_header.extend_from_slice(&[b' '; 10]);
    let error = open_bytes(&dir, &truncated_header).expect_err("header past eof");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let mut invalid_json = 8u64.to_le_bytes().to_vec();
    invalid_json.extend_from_slice(b"not json");
    let error = open_bytes(&dir, &invalid_json).expect_err("invalid json");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let error = open_bytes(&dir, &raw_header_file("[]", &[])).expect_err("array header");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let duplicate_header = r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let error = open_bytes(&dir, &raw_header_file(duplicate_header, &[0u8; 4]))
        .expect_err("duplicate header entry");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));
}

#[test]
fn malformed_tensor_headers_fail_closed() {
    let dir = TempDir::new("malformed-tensor");
    let data4 = [0u8; 4];

    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "tensor entry not object",
            header_file(&serde_json::json!({"t": 7}), &data4),
        ),
        (
            "missing dtype",
            header_file(
                &serde_json::json!({"t": {"shape": [1], "data_offsets": [0, 4]}}),
                &data4,
            ),
        ),
        (
            "dtype non-string",
            header_file(
                &serde_json::json!({"t": {"dtype": 1, "shape": [1], "data_offsets": [0, 4]}}),
                &data4,
            ),
        ),
        (
            "missing shape",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "data_offsets": [0, 4]}}),
                &data4,
            ),
        ),
        (
            "shape non-array",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": 1, "data_offsets": [0, 4]}}),
                &data4,
            ),
        ),
        (
            "shape negative",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}}),
                &data4,
            ),
        ),
        (
            "shape float",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [1.0], "data_offsets": [0, 4]}}),
                &data4,
            ),
        ),
        (
            "shape rank over limit",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [1, 1, 1, 1, 1, 1, 1, 1, 1], "data_offsets": [0, 4]}}),
                &data4,
            ),
        ),
        (
            "shape product overflow",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [u64::MAX, 2], "data_offsets": [0, 4]}}),
                &data4,
            ),
        ),
        (
            "missing offsets",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [1]}}),
                &data4,
            ),
        ),
        (
            "offsets non-array",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [1], "data_offsets": 4}}),
                &data4,
            ),
        ),
        (
            "offsets wrong len",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}),
                &data4,
            ),
        ),
        (
            "offsets negative",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [1], "data_offsets": [-1, 4]}}),
                &data4,
            ),
        ),
        (
            "offsets reversed",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [0], "data_offsets": [4, 0]}}),
                &data4,
            ),
        ),
        (
            "offsets past data region",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [1], "data_offsets": [0, 8]}}),
                &data4,
            ),
        ),
        (
            "shape offset mismatch",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}),
                &data4,
            ),
        ),
        (
            "truncated data",
            header_file(
                &serde_json::json!({"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}),
                &[0u8; 4],
            ),
        ),
    ];

    for (label, bytes) in cases {
        let error = open_bytes(&dir, &bytes).expect_err(label);
        assert!(
            matches!(error, WeightError::InvalidFormat { .. }),
            "case '{label}' gave {error:?}"
        );
    }
}

#[test]
fn unsupported_tensor_dtypes_return_unsupported_dtype() {
    let dir = TempDir::new("unsupported-dtype");
    let data4 = [0u8; 4];
    let int32_file = header_file(
        &serde_json::json!({"t": {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]}}),
        &data4,
    );
    let error = open_bytes(&dir, &int32_file).expect_err("I32 is unsupported");
    assert!(matches!(
        error,
        WeightError::UnsupportedDtype {
            dtype: KESTREL_DTYPE_INT32,
            ..
        }
    ));

    let unknown_file = header_file(
        &serde_json::json!({"t": {"dtype": "F64", "shape": [1], "data_offsets": [0, 8]}}),
        &[0u8; 8],
    );
    let error = open_bytes(&dir, &unknown_file).expect_err("F64 is unsupported");
    assert!(matches!(
        error,
        WeightError::UnsupportedDtype { dtype: 0, .. }
    ));

    for dtype in ["F8_E4M3FN", "FP8"] {
        let unknown_fp8 = header_file(
            &serde_json::json!({"t": {"dtype": dtype, "shape": [1], "data_offsets": [0, 1]}}),
            &[0u8; 1],
        );
        let error = open_bytes(&dir, &unknown_fp8).expect_err("unknown FP8 dtype is rejected");
        assert!(
            matches!(error, WeightError::UnsupportedDtype { dtype: 0, .. }),
            "dtype {dtype} produced {error:?}"
        );
    }
}
