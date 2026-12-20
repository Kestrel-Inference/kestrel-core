use crate::consts::*;
use crate::types::*;
use crate::vtable::KestrelBackendApi;

pub const fn empty_quant_schema() -> KestrelQuantSchema {
    KestrelQuantSchema {
        struct_size: core::mem::size_of::<KestrelQuantSchema>() as u32,
        kind: KESTREL_QUANT_NONE,
        storage_dtype: KESTREL_DTYPE_UNKNOWN,
        scale_dtype: KESTREL_DTYPE_UNKNOWN,
        zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
        group_size: 0,
        flags: 0,
        reserved0: 0,
    }
}

pub const fn quant_schema_plain(storage_dtype: u32) -> KestrelQuantSchema {
    KestrelQuantSchema {
        struct_size: core::mem::size_of::<KestrelQuantSchema>() as u32,
        kind: KESTREL_QUANT_NONE,
        storage_dtype,
        scale_dtype: KESTREL_DTYPE_UNKNOWN,
        zero_point_dtype: KESTREL_DTYPE_UNKNOWN,
        group_size: 0,
        flags: 0,
        reserved0: 0,
    }
}

pub const fn empty_data_source() -> KestrelDataSource {
    KestrelDataSource {
        struct_size: core::mem::size_of::<KestrelDataSource>() as u32,
        kind: KESTREL_SOURCE_NONE,
        host_data: core::ptr::null(),
        host_bytes: 0,
        buffer: core::ptr::null_mut(),
        byte_offset: 0,
        byte_length: 0,
    }
}

pub const fn empty_tensor_view() -> KestrelTensorView {
    KestrelTensorView {
        struct_size: core::mem::size_of::<KestrelTensorView>() as u32,
        dtype: KESTREL_DTYPE_UNKNOWN,
        quant: empty_quant_schema(),
        buffer: core::ptr::null_mut(),
        byte_offset: 0,
        rank: 0,
        flags: KESTREL_TENSOR_FLAG_NONE,
        shape: [0; KESTREL_MAX_TENSOR_RANK as usize],
        strides: [0; KESTREL_MAX_TENSOR_RANK as usize],
    }
}

pub const fn empty_weight_view() -> KestrelWeightView {
    KestrelWeightView {
        struct_size: core::mem::size_of::<KestrelWeightView>() as u32,
        dtype: KESTREL_DTYPE_UNKNOWN,
        quant: empty_quant_schema(),
        rank: 0,
        flags: 0,
        shape: [0; KESTREL_MAX_TENSOR_RANK as usize],
        strides: [0; KESTREL_MAX_TENSOR_RANK as usize],
        data: empty_data_source(),
        scales: empty_data_source(),
        zero_points: empty_data_source(),
    }
}

pub const fn empty_device_caps() -> KestrelDeviceCaps {
    KestrelDeviceCaps {
        struct_size: core::mem::size_of::<KestrelDeviceCaps>() as u32,
        caps_version: KESTREL_DEVICE_CAPS_VERSION,
        vendor: [0; 32],
        device_name: [0; 128],
        arch: [0; 32],
        compute_major: 0,
        compute_minor: 0,
        vram_total_bytes: 0,
        vram_free_bytes: 0,
        memory_bandwidth_bytes_per_sec: 0,
        compute_units: 0,
        max_shared_mem_per_block: 0,
        warp_size: 0,
        concurrency_flags: 0,
        dtype_mask: 0,
        quant_mask: 0,
        feature_mask: 0,
        max_concurrency_hint: 0,
        reserved0: 0,
    }
}

pub const fn empty_plugin_info() -> KestrelPluginInfo {
    KestrelPluginInfo {
        struct_size: core::mem::size_of::<KestrelPluginInfo>() as u32,
        abi_major: KESTREL_BACKEND_ABI_MAJOR,
        abi_minor: KESTREL_BACKEND_ABI_MINOR,
        device_count: 0,
        name: [0; 64],
        plugin_version: [0; 32],
        vendor: [0; 32],
        arch: [0; 32],
        feature_mask: 0,
        reserved0: 0,
        reserved1: 0,
    }
}

pub const fn empty_extension_info() -> KestrelExtensionInfo {
    KestrelExtensionInfo {
        struct_size: core::mem::size_of::<KestrelExtensionInfo>() as u32,
        version: 0,
        vtable: core::ptr::null(),
        vtable_size: 0,
        reserved0: 0,
    }
}

impl KestrelEmbeddingArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            weight: core::ptr::null_mut(),
            token_ids: empty_tensor_view(),
            out: empty_tensor_view(),
        }
    }
}

impl KestrelRmsNormArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            input: empty_tensor_view(),
            weight: empty_tensor_view(),
            out: empty_tensor_view(),
            eps: 0.0,
            reserved0: 0,
        }
    }
}

impl KestrelAddArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            a: empty_tensor_view(),
            b: empty_tensor_view(),
            out: empty_tensor_view(),
        }
    }
}

impl KestrelSiluMulArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            input: empty_tensor_view(),
            out: empty_tensor_view(),
        }
    }
}

impl KestrelRopeArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            q: empty_tensor_view(),
            k: empty_tensor_view(),
            positions: empty_tensor_view(),
            cos_sin_cache: empty_tensor_view(),
            rotary_dim: 0,
            reserved0: 0,
        }
    }
}

impl KestrelKvWriteArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            k_cache: empty_tensor_view(),
            v_cache: empty_tensor_view(),
            k: empty_tensor_view(),
            v: empty_tensor_view(),
            slot_mapping: empty_tensor_view(),
        }
    }
}

impl KestrelAttentionArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            q: empty_tensor_view(),
            k_cache: empty_tensor_view(),
            v_cache: empty_tensor_view(),
            out: empty_tensor_view(),
            block_table: empty_tensor_view(),
            seq_lens: empty_tensor_view(),
            query_lens: empty_tensor_view(),
            softmax_scale: 0.0,
            sliding_window: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            block_size: 0,
            reserved0: 0,
            reserved1: 0,
        }
    }
}

impl KestrelGemmArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            a: empty_tensor_view(),
            weight: core::ptr::null_mut(),
            c: empty_tensor_view(),
            bias: empty_tensor_view(),
            alpha: 0.0,
            beta: 0.0,
            reserved0: 0,
            reserved1: 0,
        }
    }
}

impl KestrelArgmaxArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            logits: empty_tensor_view(),
            out_indices: empty_tensor_view(),
            out_values: empty_tensor_view(),
        }
    }
}

impl KestrelSampleArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            logits: empty_tensor_view(),
            out_tokens: empty_tensor_view(),
            temperatures: core::ptr::null(),
            top_p: core::ptr::null(),
            top_k: core::ptr::null(),
            seeds: core::ptr::null(),
            num_rows: 0,
            reserved0: 0,
            min_p: core::ptr::null(),
        }
    }
}

impl KestrelExtensionInfo {
    pub const fn new() -> Self {
        empty_extension_info()
    }
}

impl KestrelMoeForwardArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            hidden: empty_tensor_view(),
            out: empty_tensor_view(),
            router_weight: core::ptr::null_mut(),
            expert_gate_up: core::ptr::null(),
            expert_down: core::ptr::null(),
            shared_gate_up: core::ptr::null_mut(),
            shared_down: core::ptr::null_mut(),
            shared_gate_weight: core::ptr::null_mut(),
            num_experts: 0,
            top_k: 0,
            moe_intermediate_size: 0,
            shared_intermediate_size: 0,
            hidden_size: 0,
            reserved0: 0,
        }
    }
}

impl KestrelSigmoidMulArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            value: empty_tensor_view(),
            gate: empty_tensor_view(),
            out: empty_tensor_view(),
        }
    }
}

impl KestrelTopkArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            logits: empty_tensor_view(),
            out_indices: empty_tensor_view(),
            out_values: empty_tensor_view(),
            rows: 0,
            vocab: 0,
            k: 0,
            reserved0: 0,
        }
    }
}

impl KestrelHostQuantMatrix {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            quant_kind: KESTREL_QUANT_NONE,
            rows: 0,
            cols: 0,
            group_size: 0,
            reserved0: 0,
            cache_key: 0,
            data: core::ptr::null(),
            scales: core::ptr::null(),
            data_bytes: 0,
            scales_bytes: 0,
        }
    }
}

impl KestrelExpertUpload {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            slot: 0,
            gate_up: KestrelHostQuantMatrix::new(),
            down: KestrelHostQuantMatrix::new(),
        }
    }
}

impl KestrelMoeRouteArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            hidden: empty_tensor_view(),
            router_weight: core::ptr::null_mut(),
            selected_idx: empty_tensor_view(),
            selected_prob: empty_tensor_view(),
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            reserved0: 0,
        }
    }
}

impl KestrelMoeForwardCachedArgs {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: 0,
            hidden: empty_tensor_view(),
            out: empty_tensor_view(),
            selected_idx: empty_tensor_view(),
            selected_prob: empty_tensor_view(),
            expert_slots: empty_tensor_view(),
            shared_gate_up: core::ptr::null_mut(),
            shared_down: core::ptr::null_mut(),
            shared_gate_weight: core::ptr::null_mut(),
            pool: core::ptr::null_mut(),
            num_experts: 0,
            top_k: 0,
            moe_intermediate_size: 0,
            shared_intermediate_size: 0,
            hidden_size: 0,
            reserved0: 0,
        }
    }
}

impl KestrelBackendApi {
    pub const fn new() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            abi_major: KESTREL_BACKEND_ABI_MAJOR,
            abi_minor: KESTREL_BACKEND_ABI_MINOR,
            reserved0: 0,
            plugin_release: None,
            plugin_device_count: None,
            plugin_device_caps: None,
            context_create: None,
            context_destroy: None,
            buffer_alloc: None,
            buffer_free: None,
            pinned_host_alloc: None,
            pinned_host_free: None,
            stream_create: None,
            stream_destroy: None,
            stream_sync: None,
            event_create: None,
            event_destroy: None,
            event_record: None,
            stream_wait_event: None,
            event_elapsed_ns: None,
            copy_h2d: None,
            copy_d2h: None,
            copy_d2d: None,
            memset_bytes: None,
            prepare_weight: None,
            prepared_weight_destroy: None,
            embedding_lookup: None,
            rms_norm: None,
            add: None,
            silu_and_mul: None,
            rope: None,
            kv_cache_write: None,
            paged_attention_prefill: None,
            paged_attention_decode: None,
            gemm: None,
            argmax: None,
            sample: None,
            query_extension: None,
            sigmoid_mul: None,
            topk: None,
            moe_forward: None,
            moe_route: None,
            expert_pool_create: None,
            expert_pool_destroy: None,
            expert_pool_upload: None,
            moe_forward_cached: None,
            stream_begin_capture: None,
            stream_end_capture: None,
            graph_launch: None,
            graph_destroy: None,
            expert_pool_upload_batch: None,
        }
    }
}

macro_rules! impl_default_via_new {
    ($($name:ident),+ $(,)?) => {
        $(
            impl Default for $name {
                fn default() -> Self {
                    Self::new()
                }
            }
        )+
    };
}

impl_default_via_new!(
    KestrelEmbeddingArgs,
    KestrelRmsNormArgs,
    KestrelAddArgs,
    KestrelSiluMulArgs,
    KestrelRopeArgs,
    KestrelKvWriteArgs,
    KestrelAttentionArgs,
    KestrelGemmArgs,
    KestrelArgmaxArgs,
    KestrelSampleArgs,
    KestrelExtensionInfo,
    KestrelMoeForwardArgs,
    KestrelSigmoidMulArgs,
    KestrelTopkArgs,
    KestrelHostQuantMatrix,
    KestrelExpertUpload,
    KestrelMoeRouteArgs,
    KestrelMoeForwardCachedArgs,
    KestrelBackendApi,
);

pub fn fixed_str_bytes(buf: &[u8]) -> &[u8] {
    match buf.iter().position(|&byte| byte == 0) {
        Some(end) => &buf[..end],
        None => buf,
    }
}

pub const fn status_is_ok(status: KestrelStatus) -> bool {
    status == KESTREL_OK
}
