#include "kestrel_backend_v1.h"

#include <stdlib.h>
#include <string.h>

struct KestrelPlugin {
    uint32_t abi_major;
    uint32_t abi_minor;
};

static void copy_string(char *dst, size_t capacity, const char *src) {
    size_t i = 0u;

    while (i + 1u < capacity && src[i] != '\0') {
        dst[i] = src[i];
        ++i;
    }
    dst[i] = '\0';
}

KESTREL_BACKEND_API KestrelStatus kestrel_plugin_query_v1(uint32_t want_major,
                                                       uint32_t want_minor,
                                                       KestrelPluginInfo *out) {
    KestrelPluginInfo info;

    if (want_major != KESTREL_BACKEND_ABI_MAJOR || want_minor != KESTREL_BACKEND_ABI_MINOR) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (out == NULL || out->struct_size < sizeof(KestrelPluginInfo)) {
        return KESTREL_ERR_INVALID_ARG;
    }

    memset(&info, 0, sizeof(info));
    info.struct_size = (uint32_t)sizeof(KestrelPluginInfo);
    info.abi_major = KESTREL_BACKEND_ABI_MAJOR;
    info.abi_minor = KESTREL_BACKEND_ABI_MINOR;
    info.device_count = 1u;
    copy_string(info.name, sizeof(info.name), "kestrel-backend-example");
    copy_string(info.plugin_version, sizeof(info.plugin_version), "0.1.0");
    copy_string(info.vendor, sizeof(info.vendor), "example");
    copy_string(info.arch, sizeof(info.arch), "example");
    info.feature_mask = 0u;
    memcpy(out, &info, sizeof(info));
    return KESTREL_OK;
}

static KestrelStatus example_plugin_release(KestrelPlugin *plugin) {
    if (plugin == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    free(plugin);
    return KESTREL_OK;
}

static KestrelStatus example_plugin_device_count(KestrelPlugin *plugin, uint32_t *out_count) {
    if (plugin == NULL || out_count == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out_count = 1u;
    return KESTREL_OK;
}

static KestrelStatus example_plugin_device_caps(KestrelPlugin *plugin, uint32_t device_index,
                                               KestrelDeviceCaps *out) {
    KestrelDeviceCaps caps;

    if (plugin == NULL || device_index != 0u || out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out->struct_size < sizeof(KestrelDeviceCaps)) {
        return KESTREL_ERR_INVALID_ARG;
    }

    memset(&caps, 0, sizeof(caps));
    caps.struct_size = (uint32_t)sizeof(KestrelDeviceCaps);
    caps.caps_version = KESTREL_DEVICE_CAPS_VERSION;
    copy_string(caps.vendor, sizeof(caps.vendor), "example");
    copy_string(caps.device_name, sizeof(caps.device_name), "Kestrel Example Plugin Device");
    copy_string(caps.arch, sizeof(caps.arch), "example");
    caps.warp_size = 1u;
    caps.max_concurrency_hint = 1u;
    caps.dtype_mask = KESTREL_DTYPE_BIT(KESTREL_DTYPE_F32);
    caps.quant_mask = KESTREL_QUANT_BIT(KESTREL_QUANT_NONE);
    caps.feature_mask = 0u;
    memcpy(out, &caps, sizeof(caps));
    return KESTREL_OK;
}

static KestrelStatus example_context_create(KestrelPlugin *plugin, uint32_t device_index,
                                           KestrelContext **out) {
    (void)plugin;
    (void)device_index;
    (void)out;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_context_destroy(KestrelContext *context) {
    (void)context;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_buffer_alloc(KestrelContext *context, uint64_t bytes,
                                         KestrelBuffer **out) {
    (void)context;
    (void)bytes;
    (void)out;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_buffer_free(KestrelBuffer *buffer) {
    (void)buffer;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_pinned_host_alloc(KestrelContext *context, uint64_t bytes,
                                              KestrelHostBuffer **out, void **out_ptr) {
    (void)context;
    (void)bytes;
    (void)out;
    (void)out_ptr;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_pinned_host_free(KestrelHostBuffer *buffer) {
    (void)buffer;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_stream_create(KestrelContext *context, KestrelStream **out) {
    (void)context;
    (void)out;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_stream_destroy(KestrelStream *stream) {
    (void)stream;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_stream_sync(KestrelStream *stream) {
    (void)stream;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_event_create(KestrelContext *context, KestrelEvent **out) {
    (void)context;
    (void)out;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_event_destroy(KestrelEvent *event) {
    (void)event;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_event_record(KestrelEvent *event, KestrelStream *stream) {
    (void)event;
    (void)stream;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_stream_wait_event(KestrelStream *stream, KestrelEvent *event) {
    (void)stream;
    (void)event;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_event_elapsed_ns(KestrelEvent *start, KestrelEvent *end,
                                             uint64_t *out_ns) {
    (void)start;
    (void)end;
    (void)out_ns;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_copy_h2d(KestrelStream *stream, const void *src, KestrelBuffer *dst,
                                     uint64_t dst_offset, uint64_t bytes) {
    (void)stream;
    (void)src;
    (void)dst;
    (void)dst_offset;
    (void)bytes;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_copy_d2h(KestrelStream *stream, KestrelBuffer *src, uint64_t src_offset,
                                     void *dst, uint64_t bytes) {
    (void)stream;
    (void)src;
    (void)src_offset;
    (void)dst;
    (void)bytes;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_copy_d2d(KestrelStream *stream, KestrelBuffer *dst, uint64_t dst_offset,
                                     KestrelBuffer *src, uint64_t src_offset, uint64_t bytes) {
    (void)stream;
    (void)dst;
    (void)dst_offset;
    (void)src;
    (void)src_offset;
    (void)bytes;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_memset_bytes(KestrelStream *stream, KestrelBuffer *dst,
                                         uint64_t dst_offset, uint32_t value, uint64_t bytes) {
    (void)stream;
    (void)dst;
    (void)dst_offset;
    (void)value;
    (void)bytes;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_prepare_weight(KestrelContext *context, const KestrelWeightView *weight,
                                           KestrelPreparedWeight **out) {
    (void)context;
    (void)weight;
    (void)out;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_prepared_weight_destroy(KestrelPreparedWeight *weight) {
    (void)weight;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_embedding_lookup(KestrelContext *context, KestrelStream *stream,
                                             const KestrelEmbeddingArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_rms_norm(KestrelContext *context, KestrelStream *stream,
                                     const KestrelRmsNormArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_add(KestrelContext *context, KestrelStream *stream,
                                const KestrelAddArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_silu_and_mul(KestrelContext *context, KestrelStream *stream,
                                         const KestrelSiluMulArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_rope(KestrelContext *context, KestrelStream *stream,
                                 const KestrelRopeArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_kv_cache_write(KestrelContext *context, KestrelStream *stream,
                                           const KestrelKvWriteArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_paged_attention_prefill(KestrelContext *context, KestrelStream *stream,
                                                    const KestrelAttentionArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_paged_attention_decode(KestrelContext *context, KestrelStream *stream,
                                                   const KestrelAttentionArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_gemm(KestrelContext *context, KestrelStream *stream,
                                 const KestrelGemmArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_argmax(KestrelContext *context, KestrelStream *stream,
                                   const KestrelArgmaxArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_sample(KestrelContext *context, KestrelStream *stream,
                                   const KestrelSampleArgs *args) {
    (void)context;
    (void)stream;
    (void)args;
    return KESTREL_ERR_UNSUPPORTED;
}

static KestrelStatus example_query_extension(KestrelPlugin *plugin, const char *name,
                                            uint32_t want_version, KestrelExtensionInfo *out) {
    (void)want_version;
    if (plugin == NULL || name == NULL || out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out->struct_size < KESTREL_EXTENSION_INFO_SIZE) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_ERR_UNSUPPORTED;
}

static const KestrelBackendApi k_backend_api = {
    (uint32_t)sizeof(KestrelBackendApi),
    KESTREL_BACKEND_ABI_MAJOR,
    KESTREL_BACKEND_ABI_MINOR,
    0u,
    example_plugin_release,
    example_plugin_device_count,
    example_plugin_device_caps,
    example_context_create,
    example_context_destroy,
    example_buffer_alloc,
    example_buffer_free,
    example_pinned_host_alloc,
    example_pinned_host_free,
    example_stream_create,
    example_stream_destroy,
    example_stream_sync,
    example_event_create,
    example_event_destroy,
    example_event_record,
    example_stream_wait_event,
    example_event_elapsed_ns,
    example_copy_h2d,
    example_copy_d2h,
    example_copy_d2d,
    example_memset_bytes,
    example_prepare_weight,
    example_prepared_weight_destroy,
    example_embedding_lookup,
    example_rms_norm,
    example_add,
    example_silu_and_mul,
    example_rope,
    example_kv_cache_write,
    example_paged_attention_prefill,
    example_paged_attention_decode,
    example_gemm,
    example_argmax,
    example_sample,
    example_query_extension,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL
};

KESTREL_BACKEND_API KestrelStatus kestrel_plugin_open_v1(uint32_t abi_major, uint32_t abi_minor,
                                                      const KestrelPluginInfo *info,
                                                      KestrelPlugin **plugin_out,
                                                      const KestrelBackendApi **api_out) {
    KestrelPlugin *plugin;

    if (abi_major != KESTREL_BACKEND_ABI_MAJOR || abi_minor != KESTREL_BACKEND_ABI_MINOR) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (info == NULL || plugin_out == NULL || api_out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (info->struct_size < sizeof(KestrelPluginInfo)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (info->abi_major != KESTREL_BACKEND_ABI_MAJOR ||
        info->abi_minor != KESTREL_BACKEND_ABI_MINOR) {
        return KESTREL_ERR_UNSUPPORTED;
    }

    plugin = (KestrelPlugin *)calloc(1u, sizeof(KestrelPlugin));
    if (plugin == NULL) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    plugin->abi_major = abi_major;
    plugin->abi_minor = abi_minor;

    *plugin_out = plugin;
    *api_out = &k_backend_api;
    return KESTREL_OK;
}