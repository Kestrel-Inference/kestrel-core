use core::mem::size_of;

use crate::{
    KESTREL_BACKEND_ABI_MAJOR, KESTREL_BACKEND_ABI_MINOR, KESTREL_BACKEND_API_SIZE,
    KESTREL_DEVICE_CAPS_VERSION, KESTREL_DTYPE_BF16, KESTREL_DTYPE_UNKNOWN, KESTREL_ERR_ABORTED,
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_CANCELLED, KESTREL_ERR_DEVICE, KESTREL_ERR_INTERNAL,
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_NOT_FOUND, KESTREL_ERR_OUT_OF_MEMORY,
    KESTREL_ERR_UNSUPPORTED, KESTREL_EXTENSION_INFO_SIZE, KESTREL_OK, KESTREL_QUANT_NONE,
    KESTREL_SOURCE_NONE, KESTREL_TENSOR_FLAG_NONE, KestrelAddArgs, KestrelArgmaxArgs,
    KestrelAttentionArgs, KestrelBackendApi, KestrelDataSource, KestrelDeviceCaps,
    KestrelEmbeddingArgs, KestrelExpertUpload, KestrelExtensionInfo, KestrelGemmArgs,
    KestrelHostQuantMatrix, KestrelKvWriteArgs, KestrelMoeForwardArgs, KestrelMoeForwardCachedArgs,
    KestrelMoeRouteArgs, KestrelPluginInfo, KestrelQuantSchema, KestrelRmsNormArgs,
    KestrelRopeArgs, KestrelSampleArgs, KestrelSigmoidMulArgs, KestrelSiluMulArgs,
    KestrelTensorView, KestrelTopkArgs, KestrelWeightView, empty_data_source, empty_device_caps,
    empty_extension_info, empty_plugin_info, empty_tensor_view, empty_weight_view, fixed_str_bytes,
    quant_schema_plain, status_is_ok,
};

#[test]
fn quant_schema_plain_initializes_plain_schema() {
    let schema = quant_schema_plain(KESTREL_DTYPE_BF16);
    assert_eq!(schema.struct_size, size_of::<KestrelQuantSchema>() as u32);
    assert_eq!(schema.kind, KESTREL_QUANT_NONE);
    assert_eq!(schema.storage_dtype, KESTREL_DTYPE_BF16);
    assert_eq!(schema.scale_dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(schema.zero_point_dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(schema.group_size, 0);
    assert_eq!(schema.flags, 0);
    assert_eq!(schema.reserved0, 0);
}

#[test]
fn empty_data_source_initializes_all_fields() {
    let source = empty_data_source();
    assert_eq!(source.struct_size, size_of::<KestrelDataSource>() as u32);
    assert_eq!(source.kind, KESTREL_SOURCE_NONE);
    assert!(source.host_data.is_null());
    assert_eq!(source.host_bytes, 0);
    assert!(source.buffer.is_null());
    assert_eq!(source.byte_offset, 0);
    assert_eq!(source.byte_length, 0);
}

fn assert_empty_tensor_view(view: &KestrelTensorView) {
    assert_eq!(view.struct_size, size_of::<KestrelTensorView>() as u32);
    assert_eq!(view.dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(
        view.quant.struct_size,
        size_of::<KestrelQuantSchema>() as u32
    );
    assert_eq!(view.quant.kind, KESTREL_QUANT_NONE);
    assert_eq!(view.quant.storage_dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(view.quant.scale_dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(view.quant.zero_point_dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(view.quant.group_size, 0);
    assert_eq!(view.quant.flags, 0);
    assert_eq!(view.quant.reserved0, 0);
    assert!(view.buffer.is_null());
    assert_eq!(view.byte_offset, 0);
    assert_eq!(view.rank, 0);
    assert_eq!(view.flags, KESTREL_TENSOR_FLAG_NONE);
    assert_eq!(view.shape, [0; 4]);
    assert_eq!(view.strides, [0; 4]);
}

#[test]
fn empty_tensor_view_initializes_all_fields() {
    assert_empty_tensor_view(&empty_tensor_view());
}

#[test]
fn empty_weight_view_initializes_all_fields() {
    let weight = empty_weight_view();
    assert_eq!(weight.struct_size, size_of::<KestrelWeightView>() as u32);
    assert_eq!(weight.dtype, KESTREL_DTYPE_UNKNOWN);
    assert_eq!(
        weight.quant.struct_size,
        size_of::<KestrelQuantSchema>() as u32
    );
    assert_eq!(weight.quant.kind, KESTREL_QUANT_NONE);
    assert_eq!(weight.rank, 0);
    assert_eq!(weight.flags, 0);
    assert_eq!(weight.shape, [0; 4]);
    assert_eq!(weight.strides, [0; 4]);
    for source in [&weight.data, &weight.scales, &weight.zero_points] {
        assert_eq!(source.struct_size, size_of::<KestrelDataSource>() as u32);
        assert_eq!(source.kind, KESTREL_SOURCE_NONE);
        assert!(source.host_data.is_null());
        assert_eq!(source.host_bytes, 0);
        assert!(source.buffer.is_null());
        assert_eq!(source.byte_offset, 0);
        assert_eq!(source.byte_length, 0);
    }
}

#[test]
fn empty_device_caps_initializes_all_fields() {
    let caps = empty_device_caps();
    assert_eq!(caps.struct_size, size_of::<KestrelDeviceCaps>() as u32);
    assert_eq!(caps.caps_version, KESTREL_DEVICE_CAPS_VERSION);
    assert!(caps.vendor.iter().all(|&byte| byte == 0));
    assert!(caps.device_name.iter().all(|&byte| byte == 0));
    assert!(caps.arch.iter().all(|&byte| byte == 0));
    assert_eq!(caps.compute_major, 0);
    assert_eq!(caps.compute_minor, 0);
    assert_eq!(caps.vram_total_bytes, 0);
    assert_eq!(caps.vram_free_bytes, 0);
    assert_eq!(caps.memory_bandwidth_bytes_per_sec, 0);
    assert_eq!(caps.compute_units, 0);
    assert_eq!(caps.max_shared_mem_per_block, 0);
    assert_eq!(caps.warp_size, 0);
    assert_eq!(caps.concurrency_flags, 0);
    assert_eq!(caps.dtype_mask, 0);
    assert_eq!(caps.quant_mask, 0);
    assert_eq!(caps.feature_mask, 0);
    assert_eq!(caps.max_concurrency_hint, 0);
    assert_eq!(caps.reserved0, 0);
}

#[test]
fn empty_plugin_info_initializes_all_fields() {
    let info = empty_plugin_info();
    assert_eq!(info.struct_size, size_of::<KestrelPluginInfo>() as u32);
    assert_eq!(info.abi_major, KESTREL_BACKEND_ABI_MAJOR);
    assert_eq!(info.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    assert_eq!(info.device_count, 0);
    assert!(info.name.iter().all(|&byte| byte == 0));
    assert!(info.plugin_version.iter().all(|&byte| byte == 0));
    assert!(info.vendor.iter().all(|&byte| byte == 0));
    assert!(info.arch.iter().all(|&byte| byte == 0));
    assert_eq!(info.feature_mask, 0);
    assert_eq!(info.reserved0, 0);
    assert_eq!(info.reserved1, 0);
}

#[test]
fn empty_extension_info_initializes_all_fields() {
    let info = empty_extension_info();
    assert_eq!(info.struct_size, size_of::<KestrelExtensionInfo>() as u32);
    assert_eq!(info.struct_size, KESTREL_EXTENSION_INFO_SIZE);
    assert_eq!(info.version, 0);
    assert!(info.vtable.is_null());
    assert_eq!(info.vtable_size, 0);
    assert_eq!(info.reserved0, 0);
}

#[test]
fn args_new_constructors_initialize_struct_size_and_zeroed_payload() {
    let embedding = KestrelEmbeddingArgs::new();
    assert_eq!(
        embedding.struct_size,
        size_of::<KestrelEmbeddingArgs>() as u32
    );
    assert_eq!(embedding.flags, 0);
    assert!(embedding.weight.is_null());
    assert_empty_tensor_view(&embedding.token_ids);
    assert_empty_tensor_view(&embedding.out);

    let rms_norm = KestrelRmsNormArgs::new();
    assert_eq!(rms_norm.struct_size, size_of::<KestrelRmsNormArgs>() as u32);
    assert_eq!(rms_norm.flags, 0);
    assert_empty_tensor_view(&rms_norm.input);
    assert_empty_tensor_view(&rms_norm.weight);
    assert_empty_tensor_view(&rms_norm.out);
    assert_eq!(rms_norm.eps.to_bits(), 0);
    assert_eq!(rms_norm.reserved0, 0);

    let add = KestrelAddArgs::new();
    assert_eq!(add.struct_size, size_of::<KestrelAddArgs>() as u32);
    assert_eq!(add.flags, 0);
    assert_empty_tensor_view(&add.a);
    assert_empty_tensor_view(&add.b);
    assert_empty_tensor_view(&add.out);

    let silu_mul = KestrelSiluMulArgs::new();
    assert_eq!(silu_mul.struct_size, size_of::<KestrelSiluMulArgs>() as u32);
    assert_eq!(silu_mul.flags, 0);
    assert_empty_tensor_view(&silu_mul.input);
    assert_empty_tensor_view(&silu_mul.out);

    let rope = KestrelRopeArgs::new();
    assert_eq!(rope.struct_size, size_of::<KestrelRopeArgs>() as u32);
    assert_eq!(rope.flags, 0);
    assert_empty_tensor_view(&rope.q);
    assert_empty_tensor_view(&rope.k);
    assert_empty_tensor_view(&rope.positions);
    assert_empty_tensor_view(&rope.cos_sin_cache);
    assert_eq!(rope.rotary_dim, 0);
    assert_eq!(rope.reserved0, 0);

    let kv_write = KestrelKvWriteArgs::new();
    assert_eq!(kv_write.struct_size, size_of::<KestrelKvWriteArgs>() as u32);
    assert_eq!(kv_write.flags, 0);
    assert_empty_tensor_view(&kv_write.k_cache);
    assert_empty_tensor_view(&kv_write.v_cache);
    assert_empty_tensor_view(&kv_write.k);
    assert_empty_tensor_view(&kv_write.v);
    assert_empty_tensor_view(&kv_write.slot_mapping);
}

#[test]
fn args_new_constructors_initialize_tensor_payloads() {
    let attention = KestrelAttentionArgs::new();
    assert_eq!(
        attention.struct_size,
        size_of::<KestrelAttentionArgs>() as u32
    );
    assert_eq!(attention.flags, 0);
    assert_empty_tensor_view(&attention.q);
    assert_empty_tensor_view(&attention.k_cache);
    assert_empty_tensor_view(&attention.v_cache);
    assert_empty_tensor_view(&attention.out);
    assert_empty_tensor_view(&attention.block_table);
    assert_empty_tensor_view(&attention.seq_lens);
    assert_empty_tensor_view(&attention.query_lens);
    assert_eq!(attention.softmax_scale.to_bits(), 0);
    assert_eq!(attention.sliding_window, 0);
    assert_eq!(attention.num_q_heads, 0);
    assert_eq!(attention.num_kv_heads, 0);
    assert_eq!(attention.head_dim, 0);
    assert_eq!(attention.block_size, 0);
    assert_eq!(attention.reserved0, 0);
    assert_eq!(attention.reserved1, 0);

    let gemm = KestrelGemmArgs::new();
    assert_eq!(gemm.struct_size, size_of::<KestrelGemmArgs>() as u32);
    assert_eq!(gemm.flags, 0);
    assert_empty_tensor_view(&gemm.a);
    assert!(gemm.weight.is_null());
    assert_empty_tensor_view(&gemm.c);
    assert_empty_tensor_view(&gemm.bias);
    assert_eq!(gemm.alpha.to_bits(), 0);
    assert_eq!(gemm.beta.to_bits(), 0);
    assert_eq!(gemm.reserved0, 0);
    assert_eq!(gemm.reserved1, 0);

    let argmax = KestrelArgmaxArgs::new();
    assert_eq!(argmax.struct_size, size_of::<KestrelArgmaxArgs>() as u32);
    assert_eq!(argmax.flags, 0);
    assert_empty_tensor_view(&argmax.logits);
    assert_empty_tensor_view(&argmax.out_indices);
    assert_empty_tensor_view(&argmax.out_values);

    let sample = KestrelSampleArgs::new();
    assert_eq!(sample.struct_size, size_of::<KestrelSampleArgs>() as u32);
    assert_eq!(sample.flags, 0);
    assert_empty_tensor_view(&sample.logits);
    assert_empty_tensor_view(&sample.out_tokens);
    assert!(sample.temperatures.is_null());
    assert!(sample.top_p.is_null());
    assert!(sample.top_k.is_null());
    assert!(sample.seeds.is_null());
    assert_eq!(sample.num_rows, 0);
    assert_eq!(sample.reserved0, 0);
    assert!(sample.min_p.is_null());

    let sigmoid_mul = KestrelSigmoidMulArgs::new();
    assert_eq!(
        sigmoid_mul.struct_size,
        size_of::<KestrelSigmoidMulArgs>() as u32
    );
    assert_eq!(sigmoid_mul.flags, 0);
    assert_empty_tensor_view(&sigmoid_mul.value);
    assert_empty_tensor_view(&sigmoid_mul.gate);
    assert_empty_tensor_view(&sigmoid_mul.out);

    let topk = KestrelTopkArgs::new();
    assert_eq!(topk.struct_size, size_of::<KestrelTopkArgs>() as u32);
    assert_eq!(topk.flags, 0);
    assert_empty_tensor_view(&topk.logits);
    assert_empty_tensor_view(&topk.out_indices);
    assert_empty_tensor_view(&topk.out_values);
    assert_eq!(topk.rows, 0);
    assert_eq!(topk.vocab, 0);
    assert_eq!(topk.k, 0);
    assert_eq!(topk.reserved0, 0);
}

#[test]
fn args_new_constructors_initialize_moe_and_host_payloads() {
    let moe_forward = KestrelMoeForwardArgs::new();
    assert_eq!(
        moe_forward.struct_size,
        size_of::<KestrelMoeForwardArgs>() as u32
    );
    assert_eq!(moe_forward.flags, 0);
    assert_empty_tensor_view(&moe_forward.hidden);
    assert_empty_tensor_view(&moe_forward.out);
    assert!(moe_forward.router_weight.is_null());
    assert!(moe_forward.expert_gate_up.is_null());
    assert!(moe_forward.expert_down.is_null());
    assert!(moe_forward.shared_gate_up.is_null());
    assert!(moe_forward.shared_down.is_null());
    assert!(moe_forward.shared_gate_weight.is_null());
    assert_eq!(moe_forward.num_experts, 0);
    assert_eq!(moe_forward.top_k, 0);
    assert_eq!(moe_forward.moe_intermediate_size, 0);
    assert_eq!(moe_forward.shared_intermediate_size, 0);
    assert_eq!(moe_forward.hidden_size, 0);
    assert_eq!(moe_forward.reserved0, 0);

    let matrix = KestrelHostQuantMatrix::new();
    assert_eq!(
        matrix.struct_size,
        size_of::<KestrelHostQuantMatrix>() as u32
    );
    assert_eq!(matrix.quant_kind, KESTREL_QUANT_NONE);
    assert_eq!(matrix.rows, 0);
    assert_eq!(matrix.cols, 0);
    assert_eq!(matrix.group_size, 0);
    assert_eq!(matrix.reserved0, 0);
    assert_eq!(matrix.cache_key, 0);
    assert!(matrix.data.is_null());
    assert!(matrix.scales.is_null());
    assert_eq!(matrix.data_bytes, 0);
    assert_eq!(matrix.scales_bytes, 0);

    let route = KestrelMoeRouteArgs::new();
    assert_eq!(route.struct_size, size_of::<KestrelMoeRouteArgs>() as u32);
    assert_eq!(route.flags, 0);
    assert_empty_tensor_view(&route.hidden);
    assert!(route.router_weight.is_null());
    assert_empty_tensor_view(&route.selected_idx);
    assert_empty_tensor_view(&route.selected_prob);
    assert_eq!(route.num_experts, 0);
    assert_eq!(route.top_k, 0);
    assert_eq!(route.hidden_size, 0);
    assert_eq!(route.reserved0, 0);

    let cached = KestrelMoeForwardCachedArgs::new();
    assert_eq!(
        cached.struct_size,
        size_of::<KestrelMoeForwardCachedArgs>() as u32
    );
    assert_eq!(cached.flags, 0);
    assert_empty_tensor_view(&cached.hidden);
    assert_empty_tensor_view(&cached.out);
    assert_empty_tensor_view(&cached.selected_idx);
    assert_empty_tensor_view(&cached.selected_prob);
    assert_empty_tensor_view(&cached.expert_slots);
    assert!(cached.shared_gate_up.is_null());
    assert!(cached.shared_down.is_null());
    assert!(cached.shared_gate_weight.is_null());
    assert!(cached.pool.is_null());
    assert_eq!(cached.num_experts, 0);
    assert_eq!(cached.top_k, 0);
    assert_eq!(cached.moe_intermediate_size, 0);
    assert_eq!(cached.shared_intermediate_size, 0);
    assert_eq!(cached.hidden_size, 0);
    assert_eq!(cached.reserved0, 0);

    let host_quant_matrix = KestrelHostQuantMatrix::new();
    assert_eq!(
        host_quant_matrix.struct_size,
        size_of::<KestrelHostQuantMatrix>() as u32
    );
    assert_eq!(host_quant_matrix.quant_kind, KESTREL_QUANT_NONE);
    assert!(host_quant_matrix.data.is_null());
    assert!(host_quant_matrix.scales.is_null());

    let expert_upload = KestrelExpertUpload::new();
    assert_eq!(
        expert_upload.struct_size,
        size_of::<KestrelExpertUpload>() as u32
    );
    assert_eq!(expert_upload.slot, 0);
    assert_eq!(expert_upload.gate_up.quant_kind, KESTREL_QUANT_NONE);
    assert_eq!(
        expert_upload.gate_up.struct_size,
        size_of::<KestrelHostQuantMatrix>() as u32
    );
    assert_eq!(expert_upload.down.quant_kind, KESTREL_QUANT_NONE);
    assert!(expert_upload.down.data.is_null());
    assert!(expert_upload.down.scales.is_null());

    let info = KestrelExtensionInfo::new();
    assert_eq!(info.struct_size, KESTREL_EXTENSION_INFO_SIZE);
    assert_eq!(info.version, 0);
    assert!(info.vtable.is_null());
    assert_eq!(info.vtable_size, 0);
    assert_eq!(info.reserved0, 0);
}

#[test]
fn backend_api_new_initializes_versioned_empty_vtable() {
    let api = KestrelBackendApi::new();
    assert_eq!(api.struct_size, size_of::<KestrelBackendApi>() as u32);
    assert_eq!(api.struct_size, KESTREL_BACKEND_API_SIZE);
    assert_eq!(api.abi_major, KESTREL_BACKEND_ABI_MAJOR);
    assert_eq!(api.abi_minor, KESTREL_BACKEND_ABI_MINOR);
    assert_eq!(api.reserved0, 0);
    assert!(api.plugin_release.is_none());
    assert!(api.plugin_device_count.is_none());
    assert!(api.plugin_device_caps.is_none());
    assert!(api.context_create.is_none());
    assert!(api.context_destroy.is_none());
    assert!(api.buffer_alloc.is_none());
    assert!(api.buffer_free.is_none());
    assert!(api.pinned_host_alloc.is_none());
    assert!(api.pinned_host_free.is_none());
    assert!(api.stream_create.is_none());
    assert!(api.stream_destroy.is_none());
    assert!(api.stream_sync.is_none());
    assert!(api.event_create.is_none());
    assert!(api.event_destroy.is_none());
    assert!(api.event_record.is_none());
    assert!(api.stream_wait_event.is_none());
    assert!(api.event_elapsed_ns.is_none());
    assert!(api.copy_h2d.is_none());
    assert!(api.copy_d2h.is_none());
    assert!(api.copy_d2d.is_none());
    assert!(api.memset_bytes.is_none());
    assert!(api.prepare_weight.is_none());
    assert!(api.prepared_weight_destroy.is_none());
    assert!(api.embedding_lookup.is_none());
    assert!(api.rms_norm.is_none());
    assert!(api.add.is_none());
    assert!(api.silu_and_mul.is_none());
    assert!(api.rope.is_none());
    assert!(api.kv_cache_write.is_none());
    assert!(api.paged_attention_prefill.is_none());
    assert!(api.paged_attention_decode.is_none());
    assert!(api.gemm.is_none());
    assert!(api.argmax.is_none());
    assert!(api.sample.is_none());
    assert!(api.query_extension.is_none());
    assert!(api.sigmoid_mul.is_none());
    assert!(api.topk.is_none());
    assert!(api.moe_forward.is_none());
    assert!(api.moe_route.is_none());
    assert!(api.expert_pool_create.is_none());
    assert!(api.expert_pool_destroy.is_none());
    assert!(api.expert_pool_upload.is_none());
    assert!(api.moe_forward_cached.is_none());
    assert!(api.stream_begin_capture.is_none());
    assert!(api.stream_end_capture.is_none());
    assert!(api.graph_launch.is_none());
    assert!(api.graph_destroy.is_none());
    assert!(api.expert_pool_upload_batch.is_none());
}

#[test]
fn args_default_matches_new() {
    let embedding: KestrelEmbeddingArgs = Default::default();
    assert_eq!(
        embedding.struct_size,
        KestrelEmbeddingArgs::new().struct_size
    );
    let rms_norm: KestrelRmsNormArgs = Default::default();
    assert_eq!(rms_norm.struct_size, KestrelRmsNormArgs::new().struct_size);
    let add: KestrelAddArgs = Default::default();
    assert_eq!(add.struct_size, KestrelAddArgs::new().struct_size);
    let silu_mul: KestrelSiluMulArgs = Default::default();
    assert_eq!(silu_mul.struct_size, KestrelSiluMulArgs::new().struct_size);
    let rope: KestrelRopeArgs = Default::default();
    assert_eq!(rope.struct_size, KestrelRopeArgs::new().struct_size);
    let kv_write: KestrelKvWriteArgs = Default::default();
    assert_eq!(kv_write.struct_size, KestrelKvWriteArgs::new().struct_size);
    let attention: KestrelAttentionArgs = Default::default();
    assert_eq!(
        attention.struct_size,
        KestrelAttentionArgs::new().struct_size
    );
    let gemm: KestrelGemmArgs = Default::default();
    assert_eq!(gemm.struct_size, KestrelGemmArgs::new().struct_size);
    let argmax: KestrelArgmaxArgs = Default::default();
    assert_eq!(argmax.struct_size, KestrelArgmaxArgs::new().struct_size);
    let sample: KestrelSampleArgs = Default::default();
    assert_eq!(sample.struct_size, KestrelSampleArgs::new().struct_size);
    let moe_forward: KestrelMoeForwardArgs = Default::default();
    assert_eq!(
        moe_forward.struct_size,
        KestrelMoeForwardArgs::new().struct_size
    );
    let sigmoid_mul: KestrelSigmoidMulArgs = Default::default();
    assert_eq!(
        sigmoid_mul.struct_size,
        KestrelSigmoidMulArgs::new().struct_size
    );
    let topk: KestrelTopkArgs = Default::default();
    assert_eq!(topk.struct_size, KestrelTopkArgs::new().struct_size);
    let host: KestrelHostQuantMatrix = Default::default();
    assert_eq!(host.struct_size, KestrelHostQuantMatrix::new().struct_size);
    let upload: KestrelExpertUpload = Default::default();
    assert_eq!(upload.struct_size, KestrelExpertUpload::new().struct_size);
    let route: KestrelMoeRouteArgs = Default::default();
    assert_eq!(route.struct_size, KestrelMoeRouteArgs::new().struct_size);
    let cached: KestrelMoeForwardCachedArgs = Default::default();
    assert_eq!(
        cached.struct_size,
        KestrelMoeForwardCachedArgs::new().struct_size
    );
    let extension: KestrelExtensionInfo = Default::default();
    assert_eq!(
        extension.struct_size,
        KestrelExtensionInfo::new().struct_size
    );
    let api: KestrelBackendApi = Default::default();
    assert_eq!(api.struct_size, KestrelBackendApi::new().struct_size);
}

#[test]
fn fixed_str_bytes_returns_prefix_before_first_nul() {
    assert_eq!(fixed_str_bytes(b""), b"");
    assert_eq!(fixed_str_bytes(b"abc\0def"), b"abc");
    assert_eq!(fixed_str_bytes(b"abc\0"), b"abc");
    assert_eq!(fixed_str_bytes(b"\0abc"), b"");
    assert_eq!(fixed_str_bytes(b"full-width-no-nul"), b"full-width-no-nul");

    let mut full = [b'x'; 32];
    assert_eq!(fixed_str_bytes(&full), &full[..]);
    full[31] = 0;
    assert_eq!(fixed_str_bytes(&full), &[b'x'; 31]);
    let all_nul = [0u8; 64];
    assert_eq!(fixed_str_bytes(&all_nul), b"");
}

#[test]
fn status_is_ok_accepts_only_ok() {
    assert!(status_is_ok(KESTREL_OK));
    assert!(!status_is_ok(KESTREL_ERR_INVALID_ARG));
    assert!(!status_is_ok(KESTREL_ERR_UNSUPPORTED));
    assert!(!status_is_ok(KESTREL_ERR_OUT_OF_MEMORY));
    assert!(!status_is_ok(KESTREL_ERR_DEVICE));
    assert!(!status_is_ok(KESTREL_ERR_CANCELLED));
    assert!(!status_is_ok(KESTREL_ERR_ABORTED));
    assert!(!status_is_ok(KESTREL_ERR_INTERNAL));
    assert!(!status_is_ok(KESTREL_ERR_NOT_FOUND));
    assert!(!status_is_ok(KESTREL_ERR_BUFFER_TOO_SMALL));
}
