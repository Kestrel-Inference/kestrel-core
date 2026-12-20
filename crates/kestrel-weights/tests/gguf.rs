// SPDX-License-Identifier: Apache-2.0
mod common;
mod gguf_support;

use common::{
    FixtureTensor as SafetensorsTensor, TempDir, encode, safetensors_bytes, sample_file,
    write_index,
};
use gguf_support::{
    DEFAULT_GGUF_ALIGNMENT, EMBED_VALUES, GATE_VALUES, GGML_TYPE_F32, GgufTensor, MetaWriter,
    OUTPUT_VALUES, Q_VALUES, SAMPLE_TOTAL_BYTES, UP_VALUES, build_gguf, sample_gguf,
    single_tensor_gguf,
};
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_weights::{TensorInfo, WeightError, WeightReader};

#[test]
fn gguf_file_maps_hf_names_and_reads_values() {
    let dir = TempDir::new("gguf-file");
    let path = dir.write("model.gguf", &sample_gguf(3));
    let reader = WeightReader::open(&path).expect("open GGUF file");

    assert_eq!(reader.total_bytes(), SAMPLE_TOTAL_BYTES);
    for name in [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.mlp.gate_proj.bias",
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "extra.unmapped.weight",
    ] {
        assert!(reader.has_tensor(name), "expected tensor {name}");
    }
    assert!(!reader.has_tensor("model.layers.1.mlp.gate_proj.weight"));
    assert!(!reader.has_tensor("lm_head.bias"));
    assert!(!reader.has_tensor("nope"));

    assert_eq!(
        reader.tensor_info("model.embed_tokens.weight"),
        Some(&TensorInfo {
            dtype: KESTREL_DTYPE_F32,
            shape: vec![2, 4],
            data_len: 32,
        })
    );
    assert_eq!(
        reader.shape("model.embed_tokens.weight").expect("shape"),
        &[2, 4]
    );
    assert_eq!(reader.shape("model.norm.weight").expect("shape"), &[4]);
    assert_eq!(reader.shape("lm_head.weight").expect("shape"), &[3, 2]);
    assert_eq!(
        reader
            .shape("model.layers.0.self_attn.q_proj.weight")
            .expect("shape"),
        &[2, 4]
    );
    assert_eq!(
        reader
            .shape("model.layers.0.mlp.gate_proj.weight")
            .expect("shape"),
        &[3, 2]
    );
    assert_eq!(
        reader
            .shape("model.layers.0.self_attn.q_norm.weight")
            .expect("shape"),
        &[2]
    );
    assert_eq!(
        reader
            .shape("model.layers.0.self_attn.q_proj.bias")
            .expect("shape"),
        &[4]
    );
    assert_eq!(reader.shape("extra.unmapped.weight").expect("shape"), &[2]);
    assert_eq!(
        reader.dtype("model.embed_tokens.weight").expect("dtype"),
        KESTREL_DTYPE_F32
    );
    assert_eq!(
        reader.dtype("lm_head.weight").expect("dtype"),
        KESTREL_DTYPE_F16
    );
    assert_eq!(
        reader
            .dtype("model.layers.0.self_attn.q_proj.weight")
            .expect("dtype"),
        KESTREL_DTYPE_BF16
    );

    assert_eq!(
        reader.read_raw("model.embed_tokens.weight").expect("raw"),
        encode(&EMBED_VALUES, KESTREL_DTYPE_F32)
    );
    assert_eq!(
        reader.read_f32("model.embed_tokens.weight").expect("f32"),
        EMBED_VALUES.to_vec()
    );
    assert_eq!(
        reader.read_f32("lm_head.weight").expect("f32"),
        OUTPUT_VALUES.to_vec()
    );
    assert_eq!(
        reader
            .read_converted("lm_head.weight", KESTREL_DTYPE_F32)
            .expect("converted"),
        encode(&OUTPUT_VALUES, KESTREL_DTYPE_F32)
    );
    assert_eq!(
        reader
            .read_raw("model.layers.0.self_attn.q_proj.weight")
            .expect("raw"),
        encode(&Q_VALUES, KESTREL_DTYPE_BF16)
    );
    assert_eq!(
        reader
            .read_converted("model.layers.0.self_attn.q_proj.weight", KESTREL_DTYPE_F32)
            .expect("converted"),
        encode(&Q_VALUES, KESTREL_DTYPE_F32)
    );
    assert_eq!(
        reader
            .read_f32("blk.0.attn_k.weight")
            .expect("exact GGUF name"),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        reader
            .read_f32("model.layers.0.self_attn.q_proj.bias")
            .expect("q bias"),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        reader
            .read_f32("model.layers.0.mlp.gate_proj.bias")
            .expect("gate bias"),
        vec![5.0, 6.0, 7.0]
    );
    assert_eq!(
        reader
            .read_f32("extra.unmapped.weight")
            .expect("literal lookup"),
        vec![9.0, 10.0]
    );
    assert!(matches!(
        reader.read_raw("nope").expect_err("missing tensor"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
    assert!(matches!(
        reader.shape("nope").expect_err("missing shape"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
    assert!(matches!(
        reader.dtype("nope").expect_err("missing dtype"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
    assert!(matches!(
        reader
            .read_converted("nope", KESTREL_DTYPE_F32)
            .expect_err("missing converted"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
    assert!(matches!(
        reader.read_f32("nope").expect_err("missing f32"),
        WeightError::MissingTensor { name } if name == "nope"
    ));
}

#[test]
fn gguf_concat_rows_uses_hf_and_literal_names() {
    let dir = TempDir::new("gguf-concat");
    let path = dir.write("model.gguf", &sample_gguf(3));
    let reader = WeightReader::open(&path).expect("open GGUF file");

    let mut expected_values = GATE_VALUES.to_vec();
    expected_values.extend_from_slice(&UP_VALUES);
    let expected = encode(&expected_values, KESTREL_DTYPE_F32);
    let (bytes, shape) = reader
        .concat_rows_converted(
            &[
                "model.layers.0.mlp.gate_proj.weight",
                "model.layers.0.mlp.up_proj.weight",
            ],
            KESTREL_DTYPE_F32,
        )
        .expect("concat mapped names");
    assert_eq!(shape, vec![6, 2]);
    assert_eq!(bytes, expected);

    let (bytes, shape) = reader
        .concat_rows_converted(
            &["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            KESTREL_DTYPE_F16,
        )
        .expect("concat literal names");
    assert_eq!(shape, vec![6, 2]);
    assert_eq!(bytes, encode(&expected_values, KESTREL_DTYPE_F16));
}

#[test]
fn directory_selection_supports_gguf_layouts() {
    let dir = TempDir::new("gguf-dir-model");
    dir.write("model.gguf", &sample_gguf(3));
    let reader = WeightReader::open(dir.path()).expect("open model.gguf dir");
    assert!(reader.has_tensor("model.embed_tokens.weight"));

    let dir = TempDir::new("gguf-dir-single");
    dir.write("weights-00001.gguf", &sample_gguf(3));
    let reader = WeightReader::open(dir.path()).expect("open single gguf dir");
    assert!(reader.has_tensor("model.embed_tokens.weight"));

    let dir = TempDir::new("gguf-dir-preferred");
    dir.write("aaa.gguf", &single_tensor_gguf("aaa.only.weight", 1.0));
    dir.write("model.gguf", &sample_gguf(3));
    let reader = WeightReader::open(dir.path()).expect("prefer model.gguf");
    assert!(reader.has_tensor("model.embed_tokens.weight"));
    assert!(!reader.has_tensor("aaa.only.weight"));

    let dir = TempDir::new("gguf-dir-sorted");
    dir.write("zeta.gguf", &single_tensor_gguf("zeta.only.weight", 2.0));
    dir.write("alpha.gguf", &single_tensor_gguf("alpha.only.weight", 3.0));
    dir.write("notes.txt", b"not a model");
    let reader = WeightReader::open(dir.path()).expect("sorted first gguf");
    assert!(reader.has_tensor("alpha.only.weight"));
    assert_eq!(
        reader.read_f32("alpha.only.weight").expect("value"),
        vec![3.0]
    );
    assert!(!reader.has_tensor("zeta.only.weight"));
}

#[test]
fn directory_merges_split_gguf_shards() {
    let dir = TempDir::new("gguf-split");
    dir.write(
        "model-00001-of-00002.gguf",
        &single_tensor_gguf("first.weight", 1.5),
    );
    dir.write(
        "model-00002-of-00002.gguf",
        &single_tensor_gguf("second.weight", 2.5),
    );
    dir.write("mmproj-F16.gguf", &single_tensor_gguf("mmproj.weight", 9.0));
    let reader = WeightReader::open(dir.path()).expect("open split gguf dir");
    assert!(reader.has_tensor("first.weight"));
    assert!(reader.has_tensor("second.weight"));
    assert!(!reader.has_tensor("mmproj.weight"));
    assert_eq!(reader.read_f32("first.weight").expect("first"), vec![1.5]);
    assert_eq!(reader.read_f32("second.weight").expect("second"), vec![2.5]);

    let shard = dir.path().join("model-00002-of-00002.gguf");
    let reader = WeightReader::open(&shard).expect("open shard file resolves siblings");
    assert!(reader.has_tensor("first.weight"));
    assert!(reader.has_tensor("second.weight"));

    let broken = TempDir::new("gguf-split-missing");
    broken.write(
        "model-00001-of-00002.gguf",
        &single_tensor_gguf("first.weight", 1.5),
    );
    let error = WeightReader::open(broken.path()).expect_err("missing shard must fail");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));
}

#[test]
fn directory_prefers_safetensors_and_index_over_gguf() {
    let dir = TempDir::new("gguf-dir-prefer-safetensors");
    dir.write("model.gguf", &sample_gguf(3));
    dir.write("model.safetensors", &sample_file());
    let reader = WeightReader::open(dir.path()).expect("prefer model.safetensors");
    assert!(reader.has_tensor("w_f32"));
    assert!(!reader.has_tensor("model.embed_tokens.weight"));

    let dir = TempDir::new("gguf-dir-prefer-index");
    dir.write("model.gguf", &sample_gguf(3));
    let data = encode(&[1.0, 2.0], KESTREL_DTYPE_F32);
    dir.write(
        "shard.safetensors",
        &safetensors_bytes(&[SafetensorsTensor {
            name: "indexed.weight",
            dtype: "F32",
            shape: &[2],
            data: &data,
        }]),
    );
    write_index(
        &dir,
        &serde_json::json!({"weight_map": {"indexed.weight": "shard.safetensors"}}),
    );
    let reader = WeightReader::open(dir.path()).expect("prefer index");
    assert!(reader.has_tensor("indexed.weight"));
    assert_eq!(
        reader.read_f32("indexed.weight").expect("value"),
        vec![1.0, 2.0]
    );
    assert!(!reader.has_tensor("token_embd.weight"));
}

#[test]
fn gguf_default_alignment_and_version_2_are_supported() {
    let dir = TempDir::new("gguf-v2");
    let data = encode(&[3.5, -1.25, 2.0], KESTREL_DTYPE_F32);
    let bytes = build_gguf(
        2,
        DEFAULT_GGUF_ALIGNMENT,
        false,
        &[],
        0,
        &[GgufTensor {
            name: "blk.3.attn_output.weight",
            dims: &[1, 3],
            ggml_type: GGML_TYPE_F32,
            data: &data,
        }],
    );
    let path = dir.write("v2.gguf", &bytes);
    let reader = WeightReader::open(&path).expect("open v2 GGUF");
    assert_eq!(
        reader
            .shape("model.layers.3.self_attn.o_proj.weight")
            .expect("shape"),
        &[3, 1]
    );
    assert_eq!(
        reader
            .read_f32("model.layers.3.self_attn.o_proj.weight")
            .expect("values"),
        vec![3.5, -1.25, 2.0]
    );
    assert_eq!(reader.total_bytes(), 12);
}

#[test]
fn gguf_skips_all_metadata_types_and_reads_uint32_alignment() {
    let mut meta = MetaWriter::new();
    meta.add("u8", 0, |w| w.u8(1));
    meta.add("i8", 1, |w| w.u8(0xff));
    meta.add("u16", 2, |w| w.u16(2));
    meta.add("i16", 3, |w| w.u16(0xfffe));
    meta.add("u32", 4, |w| w.u32(4));
    meta.add("i32", 5, |w| w.u32(0xffff_fffc));
    meta.add("f32", 6, |w| w.f32(1.5));
    meta.add("bool", 7, |w| w.u8(1));
    meta.add("string", 8, |w| w.string("hello"));
    meta.add("arr_u32", 9, |w| {
        w.u32(4);
        w.u64(3);
        w.u32(1);
        w.u32(2);
        w.u32(3);
    });
    meta.add("arr_str", 9, |w| {
        w.u32(8);
        w.u64(2);
        w.string("a");
        w.string("bc");
    });
    meta.add("empty_arr", 9, |w| {
        w.u32(12);
        w.u64(0);
    });
    meta.add("u64", 10, |w| w.u64(10));
    meta.add("i64", 11, |w| w.u64(0xffff_ffff_ffff_fffe));
    meta.add("f64", 12, |w| w.f64(2.5));
    meta.add("general.alignment", 4, |w| w.u32(16));

    let data = encode(&[3.5, -1.25], KESTREL_DTYPE_F32);
    let bytes = build_gguf(
        3,
        16,
        false,
        meta.payload(),
        meta.count,
        &[GgufTensor {
            name: "blk.0.attn_q.weight",
            dims: &[1, 2],
            ggml_type: GGML_TYPE_F32,
            data: &data,
        }],
    );
    let dir = TempDir::new("gguf-metadata");
    let path = dir.write("meta.gguf", &bytes);
    let reader = WeightReader::open(&path).expect("open metadata GGUF");
    assert_eq!(
        reader
            .shape("model.layers.0.self_attn.q_proj.weight")
            .expect("shape"),
        &[2, 1]
    );
    assert_eq!(
        reader
            .read_f32("model.layers.0.self_attn.q_proj.weight")
            .expect("values"),
        vec![3.5, -1.25]
    );
}

#[test]
fn directory_rejects_directories_named_like_gguf_models() {
    let dir = TempDir::new("gguf-dir-nested");
    std::fs::create_dir(dir.path().join("nested.gguf")).expect("create nested dir");
    let error = WeightReader::open(dir.path()).expect_err("only directory named gguf");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));

    let dir = TempDir::new("gguf-dir-model-is-dir");
    std::fs::create_dir(dir.path().join("model.gguf")).expect("create model.gguf dir");
    let error = WeightReader::open(dir.path()).expect_err("model.gguf is directory");
    assert!(matches!(error, WeightError::InvalidFormat { .. }));
}
