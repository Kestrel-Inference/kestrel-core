use core::ffi::{c_char, c_void};

use crate::consts::KestrelStatus;
use crate::types::{
    KestrelAddArgs, KestrelArgmaxArgs, KestrelAttentionArgs, KestrelBuffer, KestrelContext,
    KestrelDeviceCaps, KestrelEmbeddingArgs, KestrelEvent, KestrelExpertPool, KestrelExpertUpload,
    KestrelExtensionInfo, KestrelGemmArgs, KestrelGraph, KestrelHostBuffer, KestrelHostQuantMatrix,
    KestrelKvWriteArgs, KestrelMoeForwardArgs, KestrelMoeForwardCachedArgs, KestrelMoeRouteArgs,
    KestrelPlugin, KestrelPluginInfo, KestrelPreparedWeight, KestrelRmsNormArgs, KestrelRopeArgs,
    KestrelSampleArgs, KestrelSigmoidMulArgs, KestrelSiluMulArgs, KestrelStream, KestrelTopkArgs,
    KestrelWeightView,
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelBackendApi {
    pub struct_size: u32,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub reserved0: u32,
    pub plugin_release: Option<unsafe extern "C" fn(plugin: *mut KestrelPlugin) -> KestrelStatus>,
    pub plugin_device_count: Option<
        unsafe extern "C" fn(plugin: *mut KestrelPlugin, out_count: *mut u32) -> KestrelStatus,
    >,
    pub plugin_device_caps: Option<
        unsafe extern "C" fn(
            plugin: *mut KestrelPlugin,
            device_index: u32,
            out: *mut KestrelDeviceCaps,
        ) -> KestrelStatus,
    >,
    pub context_create: Option<
        unsafe extern "C" fn(
            plugin: *mut KestrelPlugin,
            device_index: u32,
            out: *mut *mut KestrelContext,
        ) -> KestrelStatus,
    >,
    pub context_destroy:
        Option<unsafe extern "C" fn(context: *mut KestrelContext) -> KestrelStatus>,
    pub buffer_alloc: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            bytes: u64,
            out: *mut *mut KestrelBuffer,
        ) -> KestrelStatus,
    >,
    pub buffer_free: Option<unsafe extern "C" fn(buffer: *mut KestrelBuffer) -> KestrelStatus>,
    pub pinned_host_alloc: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            bytes: u64,
            out: *mut *mut KestrelHostBuffer,
            out_ptr: *mut *mut c_void,
        ) -> KestrelStatus,
    >,
    pub pinned_host_free:
        Option<unsafe extern "C" fn(buffer: *mut KestrelHostBuffer) -> KestrelStatus>,
    pub stream_create: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            out: *mut *mut KestrelStream,
        ) -> KestrelStatus,
    >,
    pub stream_destroy: Option<unsafe extern "C" fn(stream: *mut KestrelStream) -> KestrelStatus>,
    pub stream_sync: Option<unsafe extern "C" fn(stream: *mut KestrelStream) -> KestrelStatus>,
    pub event_create: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            out: *mut *mut KestrelEvent,
        ) -> KestrelStatus,
    >,
    pub event_destroy: Option<unsafe extern "C" fn(event: *mut KestrelEvent) -> KestrelStatus>,
    pub event_record: Option<
        unsafe extern "C" fn(event: *mut KestrelEvent, stream: *mut KestrelStream) -> KestrelStatus,
    >,
    pub stream_wait_event: Option<
        unsafe extern "C" fn(stream: *mut KestrelStream, event: *mut KestrelEvent) -> KestrelStatus,
    >,
    pub event_elapsed_ns: Option<
        unsafe extern "C" fn(
            start: *mut KestrelEvent,
            end: *mut KestrelEvent,
            out_ns: *mut u64,
        ) -> KestrelStatus,
    >,
    pub copy_h2d: Option<
        unsafe extern "C" fn(
            stream: *mut KestrelStream,
            src: *const c_void,
            dst: *mut KestrelBuffer,
            dst_offset: u64,
            bytes: u64,
        ) -> KestrelStatus,
    >,
    pub copy_d2h: Option<
        unsafe extern "C" fn(
            stream: *mut KestrelStream,
            src: *mut KestrelBuffer,
            src_offset: u64,
            dst: *mut c_void,
            bytes: u64,
        ) -> KestrelStatus,
    >,
    pub copy_d2d: Option<
        unsafe extern "C" fn(
            stream: *mut KestrelStream,
            dst: *mut KestrelBuffer,
            dst_offset: u64,
            src: *mut KestrelBuffer,
            src_offset: u64,
            bytes: u64,
        ) -> KestrelStatus,
    >,
    pub memset_bytes: Option<
        unsafe extern "C" fn(
            stream: *mut KestrelStream,
            dst: *mut KestrelBuffer,
            dst_offset: u64,
            value: u32,
            bytes: u64,
        ) -> KestrelStatus,
    >,
    pub prepare_weight: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            weight: *const KestrelWeightView,
            out: *mut *mut KestrelPreparedWeight,
        ) -> KestrelStatus,
    >,
    pub prepared_weight_destroy:
        Option<unsafe extern "C" fn(weight: *mut KestrelPreparedWeight) -> KestrelStatus>,
    pub embedding_lookup: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelEmbeddingArgs,
        ) -> KestrelStatus,
    >,
    pub rms_norm: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelRmsNormArgs,
        ) -> KestrelStatus,
    >,
    pub add: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelAddArgs,
        ) -> KestrelStatus,
    >,
    pub silu_and_mul: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelSiluMulArgs,
        ) -> KestrelStatus,
    >,
    pub rope: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelRopeArgs,
        ) -> KestrelStatus,
    >,
    pub kv_cache_write: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelKvWriteArgs,
        ) -> KestrelStatus,
    >,
    pub paged_attention_prefill: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelAttentionArgs,
        ) -> KestrelStatus,
    >,
    pub paged_attention_decode: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelAttentionArgs,
        ) -> KestrelStatus,
    >,
    pub gemm: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelGemmArgs,
        ) -> KestrelStatus,
    >,
    pub argmax: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelArgmaxArgs,
        ) -> KestrelStatus,
    >,
    pub sample: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelSampleArgs,
        ) -> KestrelStatus,
    >,
    pub query_extension: Option<
        unsafe extern "C" fn(
            plugin: *mut KestrelPlugin,
            name: *const c_char,
            want_version: u32,
            out: *mut KestrelExtensionInfo,
        ) -> KestrelStatus,
    >,
    pub sigmoid_mul: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelSigmoidMulArgs,
        ) -> KestrelStatus,
    >,
    pub topk: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelTopkArgs,
        ) -> KestrelStatus,
    >,
    pub moe_forward: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMoeForwardArgs,
        ) -> KestrelStatus,
    >,
    pub moe_route: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMoeRouteArgs,
        ) -> KestrelStatus,
    >,
    pub expert_pool_create: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            max_slots: u32,
            gate_up_rows: u32,
            gate_up_cols: u32,
            down_rows: u32,
            down_cols: u32,
            quant_kind: u32,
            group_size: u32,
            out: *mut *mut KestrelExpertPool,
        ) -> KestrelStatus,
    >,
    pub expert_pool_destroy:
        Option<unsafe extern "C" fn(pool: *mut KestrelExpertPool) -> KestrelStatus>,
    pub expert_pool_upload: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            pool: *mut KestrelExpertPool,
            slot: u32,
            gate_up: *const KestrelHostQuantMatrix,
            down: *const KestrelHostQuantMatrix,
        ) -> KestrelStatus,
    >,
    pub moe_forward_cached: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMoeForwardCachedArgs,
        ) -> KestrelStatus,
    >,
    pub stream_begin_capture: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
        ) -> KestrelStatus,
    >,
    pub stream_end_capture: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            out: *mut *mut KestrelGraph,
        ) -> KestrelStatus,
    >,
    pub graph_launch: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            graph: *mut KestrelGraph,
        ) -> KestrelStatus,
    >,
    pub graph_destroy: Option<unsafe extern "C" fn(graph: *mut KestrelGraph) -> KestrelStatus>,
    pub expert_pool_upload_batch: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            pool: *mut KestrelExpertPool,
            uploads: *const KestrelExpertUpload,
            count: u64,
        ) -> KestrelStatus,
    >,
}

pub type KestrelPluginQueryV1Fn = unsafe extern "C" fn(
    want_major: u32,
    want_minor: u32,
    out: *mut KestrelPluginInfo,
) -> KestrelStatus;

pub type KestrelPluginOpenV1Fn = unsafe extern "C" fn(
    abi_major: u32,
    abi_minor: u32,
    info: *const KestrelPluginInfo,
    plugin_out: *mut *mut KestrelPlugin,
    api_out: *mut *const KestrelBackendApi,
) -> KestrelStatus;
