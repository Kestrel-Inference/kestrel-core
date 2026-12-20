// SPDX-License-Identifier: Apache-2.0
mod common;

use common::{
    FixtureTensor, TempDir, encode, header_file, open_bytes, safetensors_bytes, sample_file,
    write_index,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_INT8, KESTREL_DTYPE_INT32, KESTREL_DTYPE_INT64,
    KESTREL_DTYPE_UINT64,
};
use kestrel_weights::{TensorInfo, WeightError, WeightReader};

#[test]
fn single_file_reads_tensors_metadata_and_values() {
    let dir = TempDir::new("single");
    let path = dir.write("sample.safetensors", &sample_file());
    let reader = WeightReader::open(&path).expect("open safetensors file");

    assert!(reader.has_tensor("w_f32"));
    assert!(reader.has_tensor("w_f16"));
    assert!(reader.has_tensor("w_bf16"));
    assert!(!reader.has_tensor("missing"));
    assert_eq!(reader.shape("w_f32").expect("shape"), &[2, 2]);
    assert_eq!(reader.dtype("w_f32").expect("dtype"), KESTREL_DTYPE_F32);
    assert_eq!(
        reader.tensor_info("w_f32"),
        Some(&TensorInfo {
            dtype: KESTREL_DTYPE_F32,
            shape: vec![2, 2],
            data_len: 16,
        })
    );
    assert_eq!(reader.tensor_info("missing"), None);
    assert_eq!(
        reader.read_raw("w_f32").expect("raw"),
        encode(&[1.0, -2.0, 3.5, 4.25], KESTREL_DTYPE_F32)
    );
    assert_eq!(
        reader.read_f32("w_f32").expect("decode f32"),
        vec![1.0, -2.0, 3.5, 4.25]
    );
    assert_eq!(
        reader.read_f32("w_f16").expect("decode f16"),
        vec![0.5, 1.5]
    );
    assert_eq!(
        reader.read_f32("w_bf16").expect("decode bf16"),
        vec![2.0, -4.0]
    );
    assert_eq!(
        reader
            .read_converted("w_f32", KESTREL_DTYPE_F16)
            .expect("convert to f16"),
        encode(&[1.0, -2.0, 3.5, 4.25], KESTREL_DTYPE_F16)
    );
    assert_eq!(
        reader
            .read_converted("w_f16", KESTREL_DTYPE_F32)
            .expect("convert to f32"),
        encode(&[0.5, 1.5], KESTREL_DTYPE_F32)
    );
    assert_eq!(
        reader
            .read_converted("w_bf16", KESTREL_DTYPE_F16)
            .expect("convert bf16 to f16"),
        encode(&[2.0, -4.0], KESTREL_DTYPE_F16)
    );
    assert_eq!(
        reader
            .read_converted("w_f16", KESTREL_DTYPE_F16)
            .expect("same dtype"),
        encode(&[0.5, 1.5], KESTREL_DTYPE_F16)
    );
    assert_eq!(reader.total_bytes(), 16 + 4 + 4);
}

#[test]
fn directory_without_index_uses_model_safetensors() {
    let dir = TempDir::new("dir-model");
    dir.write("model.safetensors", &sample_file());
    let reader = WeightReader::open(dir.path()).expect("open model.safetensors in directory");
    assert_eq!(reader.total_bytes(), 24);
    assert_eq!(reader.shape("w_f16").expect("shape"), &[2]);
}

#[test]
fn directory_without_model_files_fails_with_invalid_format() {
    let empty = TempDir::new("dir-empty");
    let error = WeightReader::open(empty.path()).expect_err("empty dir fails");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let other = TempDir::new("dir-other");
    other.write("other.bin", &[1, 2, 3]);
    let error = WeightReader::open(other.path()).expect_err("unrelated dir fails");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));
}

#[test]
fn missing_tensor_errors_are_typed() {
    let dir = TempDir::new("missing");
    let path = dir.write("sample.safetensors", &sample_file());
    let reader = WeightReader::open(&path).expect("open file");

    assert!(matches!(
        reader.shape("nope").expect_err("shape"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
    assert!(matches!(
        reader.dtype("nope").expect_err("dtype"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
    assert!(matches!(
        reader.read_raw("nope").expect_err("raw"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
    assert!(matches!(
        reader
            .read_converted("nope", KESTREL_DTYPE_F16)
            .expect_err("converted"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
    assert!(matches!(
        reader.read_f32("nope").expect_err("f32"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
    assert!(matches!(
        reader
            .concat_rows_converted(&["w_f32", "nope"], KESTREL_DTYPE_F16)
            .expect_err("concat"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
}

#[test]
fn concat_rows_converted_merges_compatible_tensors() {
    let dir = TempDir::new("concat");
    let a = encode(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let b = encode(&[3.0, 4.0, 5.0, 6.0], KESTREL_DTYPE_F16);
    let empty_rows: Vec<u8> = Vec::new();
    let col3 = encode(&[1.0, 2.0, 3.0], KESTREL_DTYPE_F32);
    let vector = encode(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let zero_cols: Vec<u8> = Vec::new();
    let path = dir.write(
        "concat.safetensors",
        &safetensors_bytes(&[
            FixtureTensor {
                name: "a",
                dtype: "F32",
                shape: &[1, 2],
                data: &a,
            },
            FixtureTensor {
                name: "b",
                dtype: "F16",
                shape: &[2, 2],
                data: &b,
            },
            FixtureTensor {
                name: "empty_rows",
                dtype: "F32",
                shape: &[0, 2],
                data: &empty_rows,
            },
            FixtureTensor {
                name: "col3",
                dtype: "F32",
                shape: &[1, 3],
                data: &col3,
            },
            FixtureTensor {
                name: "vector",
                dtype: "F32",
                shape: &[2],
                data: &vector,
            },
            FixtureTensor {
                name: "zero_cols",
                dtype: "F32",
                shape: &[2, 0],
                data: &zero_cols,
            },
        ]),
    );
    let reader = WeightReader::open(&path).expect("open concat fixture");

    let (bytes, shape) = reader
        .concat_rows_converted(&["a", "b"], KESTREL_DTYPE_F16)
        .expect("concat to f16");
    assert_eq!(shape, vec![3, 2]);
    assert_eq!(
        bytes,
        encode(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], KESTREL_DTYPE_F16)
    );

    let (bytes, shape) = reader
        .concat_rows_converted(&["a", "b"], KESTREL_DTYPE_BF16)
        .expect("concat to bf16");
    assert_eq!(shape, vec![3, 2]);
    assert_eq!(
        bytes,
        encode(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], KESTREL_DTYPE_BF16)
    );

    let (bytes, shape) = reader
        .concat_rows_converted(&["empty_rows", "a"], KESTREL_DTYPE_F32)
        .expect("concat with empty rows");
    assert_eq!(shape, vec![1, 2]);
    assert_eq!(bytes, encode(&[1.0, 2.0], KESTREL_DTYPE_F32));

    let (bytes, shape) = reader
        .concat_rows_converted(&["a"], KESTREL_DTYPE_F32)
        .expect("single tensor concat");
    assert_eq!(shape, vec![1, 2]);
    assert_eq!(bytes, encode(&[1.0, 2.0], KESTREL_DTYPE_F32));
}

#[test]
fn concat_rows_converted_rejects_invalid_layouts() {
    let dir = TempDir::new("concat-errors");
    let a = encode(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let col3 = encode(&[1.0, 2.0, 3.0], KESTREL_DTYPE_F32);
    let vector = encode(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let zero_cols: Vec<u8> = Vec::new();
    let path = dir.write(
        "concat-errors.safetensors",
        &safetensors_bytes(&[
            FixtureTensor {
                name: "a",
                dtype: "F32",
                shape: &[1, 2],
                data: &a,
            },
            FixtureTensor {
                name: "col3",
                dtype: "F32",
                shape: &[1, 3],
                data: &col3,
            },
            FixtureTensor {
                name: "vector",
                dtype: "F32",
                shape: &[2],
                data: &vector,
            },
            FixtureTensor {
                name: "zero_cols",
                dtype: "F32",
                shape: &[2, 0],
                data: &zero_cols,
            },
        ]),
    );
    let reader = WeightReader::open(&path).expect("open errors fixture");

    assert!(matches!(
        reader
            .concat_rows_converted(&[], KESTREL_DTYPE_F16)
            .expect_err("empty names"),
        WeightError::Shape(_)
    ));
    assert!(matches!(
        reader
            .concat_rows_converted(&["a", "col3"], KESTREL_DTYPE_F16)
            .expect_err("column mismatch"),
        WeightError::Shape(_)
    ));
    assert!(matches!(
        reader
            .concat_rows_converted(&["a", "vector"], KESTREL_DTYPE_F16)
            .expect_err("rank mismatch"),
        WeightError::Shape(_)
    ));
    assert!(matches!(
        reader
            .concat_rows_converted(&["a", "zero_cols"], KESTREL_DTYPE_F16)
            .expect_err("zero columns"),
        WeightError::Shape(_)
    ));
    assert!(matches!(
        reader
            .concat_rows_converted(&["a"], KESTREL_DTYPE_INT32)
            .expect_err("unsupported dst"),
        WeightError::UnsupportedDtype {
            dtype: KESTREL_DTYPE_INT32,
            ..
        }
    ));
}

#[test]
fn read_converted_rejects_unsupported_destination_dtype() {
    let dir = TempDir::new("converted-errors");
    let path = dir.write("sample.safetensors", &sample_file());
    let reader = WeightReader::open(&path).expect("open file");
    assert!(matches!(
        reader
            .read_converted("w_f32", KESTREL_DTYPE_INT8)
            .expect_err("unsupported dst"),
        WeightError::UnsupportedDtype {
            dtype: KESTREL_DTYPE_INT8,
            ..
        }
    ));
    assert!(matches!(
        reader
            .read_converted("w_f32", 999)
            .expect_err("unknown dst"),
        WeightError::UnsupportedDtype { dtype: 999, .. }
    ));
}

#[test]
fn safetensors_fp8_tensors_decode_and_convert_to_f16_and_bf16() {
    let dir = TempDir::new("fp8");
    let e4m3_data = [0x00u8, 0x38, 0x39, 0x40, 0x7e, 0xb8];
    let e5m2_data = [0x3cu8, 0x41, 0x7b, 0xbc];
    let path = dir.write(
        "fp8.safetensors",
        &safetensors_bytes(&[
            FixtureTensor {
                name: "w_e4m3",
                dtype: "F8_E4M3",
                shape: &[2, 3],
                data: &e4m3_data,
            },
            FixtureTensor {
                name: "w_e5m2",
                dtype: "F8_E5M2",
                shape: &[4],
                data: &e5m2_data,
            },
        ]),
    );
    let reader = WeightReader::open(&path).expect("open FP8 fixture");

    assert_eq!(
        reader.dtype("w_e4m3").expect("e4m3 dtype"),
        KESTREL_DTYPE_FP8_E4M3
    );
    assert_eq!(
        reader.dtype("w_e5m2").expect("e5m2 dtype"),
        KESTREL_DTYPE_FP8_E5M2
    );
    assert_eq!(reader.shape("w_e4m3").expect("e4m3 shape"), &[2, 3]);
    assert_eq!(reader.tensor_info("w_e4m3").expect("e4m3 info").data_len, 6);
    assert_eq!(reader.tensor_info("w_e5m2").expect("e5m2 info").data_len, 4);

    let e4m3_values = [0.0f32, 1.0, 1.125, 2.0, 448.0, -1.0];
    let e5m2_values = [1.0f32, 2.5, 57_344.0, -1.0];
    assert_eq!(
        reader.read_f32("w_e4m3").expect("read e4m3 f32"),
        e4m3_values
    );
    assert_eq!(
        reader.read_f32("w_e5m2").expect("read e5m2 f32"),
        e5m2_values
    );
    assert_eq!(
        reader
            .read_converted("w_e4m3", KESTREL_DTYPE_F16)
            .expect("e4m3 to f16"),
        encode(&e4m3_values, KESTREL_DTYPE_F16)
    );
    assert_eq!(
        reader
            .read_converted("w_e4m3", KESTREL_DTYPE_BF16)
            .expect("e4m3 to bf16"),
        encode(&e4m3_values, KESTREL_DTYPE_BF16)
    );
    assert_eq!(
        reader
            .read_converted("w_e5m2", KESTREL_DTYPE_F16)
            .expect("e5m2 to f16"),
        encode(&e5m2_values, KESTREL_DTYPE_F16)
    );
    assert_eq!(
        reader
            .read_converted("w_e5m2", KESTREL_DTYPE_BF16)
            .expect("e5m2 to bf16"),
        encode(&e5m2_values, KESTREL_DTYPE_BF16)
    );
    assert_eq!(reader.read_raw("w_e5m2").expect("raw e5m2"), e5m2_data);
    assert_eq!(reader.total_bytes(), 10);
}

#[test]
fn sharded_directory_with_index_reads_all_shards() {
    let dir = TempDir::new("sharded");
    let shard1 = encode(&[1.0, 2.0], KESTREL_DTYPE_F32);
    let shard1_b = encode(&[3.0, 4.0, 5.0, 6.0], KESTREL_DTYPE_F32);
    let shard2_c = encode(&[7.0, 8.0], KESTREL_DTYPE_F16);
    let shard2_d = encode(&[9.0, -10.0], KESTREL_DTYPE_BF16);
    dir.write(
        "shard-1.safetensors",
        &safetensors_bytes(&[
            FixtureTensor {
                name: "a",
                dtype: "F32",
                shape: &[1, 2],
                data: &shard1,
            },
            FixtureTensor {
                name: "b",
                dtype: "F32",
                shape: &[2, 2],
                data: &shard1_b,
            },
        ]),
    );
    dir.write(
        "shard-2.safetensors",
        &safetensors_bytes(&[
            FixtureTensor {
                name: "c",
                dtype: "F16",
                shape: &[2],
                data: &shard2_c,
            },
            FixtureTensor {
                name: "d",
                dtype: "BF16",
                shape: &[1, 2],
                data: &shard2_d,
            },
        ]),
    );
    write_index(
        &dir,
        &serde_json::json!({
            "metadata": {"format": "pt"},
            "weight_map": {
                "a": "shard-1.safetensors",
                "b": "shard-1.safetensors",
                "c": "shard-2.safetensors",
                "d": "shard-2.safetensors"
            }
        }),
    );

    let reader = WeightReader::open(dir.path()).expect("open sharded index");
    assert!(reader.has_tensor("a"));
    assert!(reader.has_tensor("b"));
    assert!(reader.has_tensor("c"));
    assert!(reader.has_tensor("d"));
    assert!(!reader.has_tensor("e"));
    assert_eq!(reader.shape("a").expect("shape a"), &[1, 2]);
    assert_eq!(reader.dtype("b").expect("dtype b"), KESTREL_DTYPE_F32);
    assert_eq!(reader.dtype("c").expect("dtype c"), KESTREL_DTYPE_F16);
    assert_eq!(reader.dtype("d").expect("dtype d"), KESTREL_DTYPE_BF16);
    assert_eq!(reader.tensor_info("b").expect("b info").data_len, 16);
    assert_eq!(reader.read_f32("a").expect("a values"), vec![1.0, 2.0]);
    assert_eq!(
        reader.read_f32("b").expect("b values"),
        vec![3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!(reader.read_f32("c").expect("c values"), vec![7.0, 8.0]);
    assert_eq!(reader.read_f32("d").expect("d values"), vec![9.0, -10.0]);
    assert_eq!(
        reader.read_raw("c").expect("raw c"),
        encode(&[7.0, 8.0], KESTREL_DTYPE_F16)
    );
    assert_eq!(reader.total_bytes(), 8 + 16 + 4 + 4);
}

#[test]
fn empty_header_metadata_zero_dim_and_scalar_tensors_are_supported() {
    let dir = TempDir::new("edge-tensors");
    let empty = header_file(&serde_json::json!({}), &[]);
    let reader = open_bytes(&dir, &empty).expect("empty header opens");
    assert_eq!(reader.total_bytes(), 0);
    assert!(!reader.has_tensor("anything"));

    let scalar_data = encode(&[3.0], KESTREL_DTYPE_F32);
    let zero_dim_data: Vec<u8> = Vec::new();
    let file = header_file(
        &serde_json::json!({
            "__metadata__": {"format": "pt", "version": "1"},
            "scalar": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
            "zero_dim": {"dtype": "F32", "shape": [0, 4], "data_offsets": [4, 4]},
            "rank8": {"dtype": "F32", "shape": [1, 1, 1, 1, 1, 1, 1, 1], "data_offsets": [4, 8]},
        }),
        &[scalar_data.clone(), zero_dim_data, scalar_data].concat(),
    );
    let reader = open_bytes(&dir, &file).expect("edge tensors open");
    assert_eq!(reader.shape("scalar").expect("scalar shape"), &[] as &[u64]);
    assert_eq!(reader.read_f32("scalar").expect("scalar value"), vec![3.0]);
    assert_eq!(reader.shape("zero_dim").expect("zero dim shape"), &[0, 4]);
    assert!(
        reader
            .read_raw("zero_dim")
            .expect("zero dim raw")
            .is_empty()
    );
    assert_eq!(
        reader.tensor_info("zero_dim").expect("zero info").data_len,
        0
    );
    assert_eq!(reader.shape("rank8").expect("rank8 shape").len(), 8);
    assert_eq!(reader.total_bytes(), 8);
}

#[test]
fn i64_u64_metadata_tensors_open_and_read_raw_but_not_decode() {
    let dir = TempDir::new("i64-u64-metadata");
    let data = [1i64.to_le_bytes(), 7u64.to_le_bytes()].concat();
    let file = header_file(
        &serde_json::json!({
            "i64": {"dtype": "I64", "shape": [1], "data_offsets": [0, 8]},
            "u64": {"dtype": "U64", "shape": [1], "data_offsets": [8, 16]}
        }),
        &data,
    );
    let reader = open_bytes(&dir, &file).expect("metadata tensors open");
    assert_eq!(reader.dtype("i64").expect("i64 dtype"), KESTREL_DTYPE_INT64);
    assert_eq!(
        reader.dtype("u64").expect("u64 dtype"),
        KESTREL_DTYPE_UINT64
    );
    assert_eq!(reader.read_raw("i64").expect("i64 raw"), data[..8]);
    assert_eq!(reader.read_raw("u64").expect("u64 raw"), data[8..]);
    assert!(matches!(
        reader.read_f32("i64").expect_err("i64 not decodable"),
        WeightError::UnsupportedDtype {
            dtype: KESTREL_DTYPE_INT64,
            ..
        }
    ));
    assert!(matches!(
        reader
            .read_converted("i64", KESTREL_DTYPE_F32)
            .expect_err("i64 conversion unsupported"),
        WeightError::UnsupportedDtype {
            dtype: KESTREL_DTYPE_INT64,
            ..
        }
    ));
}
