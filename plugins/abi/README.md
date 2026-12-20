# Kestrel Backend Plugin SDK (C ABI v1.0)

The host engine talks to accelerator backends exclusively through the versioned C ABI defined in
[`kestrel_backend_v1.h`](../../crates/kestrel-backend-abi/include/kestrel_backend_v1.h).
Backend ABI v1.0 requires major version 1 and minor version 0 exactly; any other major or minor
is rejected with `KESTREL_ERR_UNSUPPORTED`. Plugins may be written in any
language/toolchain that can export the two C entry points and fill `KestrelBackendApi`; the Rust CPU
reference plugin lives in the separate `kestrel-backend-cpu` repository.

## Entry points

Every plugin shared library exports exactly two symbols:

```c
KestrelStatus kestrel_plugin_query_v1(uint32_t want_major, uint32_t want_minor,
                                    KestrelPluginInfo *out);
KestrelStatus kestrel_plugin_open_v1(uint32_t abi_major, uint32_t abi_minor,
                                   const KestrelPluginInfo *info,
                                   KestrelPlugin **plugin_out,
                                   const KestrelBackendApi **api_out);
```

- `query` requires `want_major == 1` and `want_minor == 0`; any other version
  returns `KESTREL_ERR_UNSUPPORTED`. It fills `KestrelPluginInfo` (including
  `struct_size = sizeof(KestrelPluginInfo)`, NUL-terminated UTF-8 strings, ABI version, device count,
  feature mask).
- `open` requires `abi_major == 1` and `abi_minor == 0`; any other version
  returns `KESTREL_ERR_UNSUPPORTED`. A non-null `info` must report `abi_major == 1` and
  `abi_minor == 0` (mismatch returns `KESTREL_ERR_UNSUPPORTED`); null pointers or
  `info->struct_size < sizeof(KestrelPluginInfo)` return `KESTREL_ERR_INVALID_ARG`. The returned
  vtable must be the full v1.0 table with `struct_size >= KESTREL_BACKEND_API_SIZE` (400 bytes:
  the 34 base entries through `sample`, required `query_extension`, 8 optional generic entries at
  offsets 296..352, 4 optional graph entries at offsets 360..384, and the optional batch upload
  entry `expert_pool_upload_batch` at offset 392), `abi_major == 1`, and
  `abi_minor == 0`. Shorter vtables are rejected. Optional generic entries
  (`sigmoid_mul`, `topk`, `moe_forward`, `moe_route`, `expert_pool_create/destroy/upload`,
  `moe_forward_cached`), graph entries (`stream_begin_capture`, `stream_end_capture`,
  `graph_launch`, `graph_destroy`), and `expert_pool_upload_batch` may be NULL and map to
  `KESTREL_ERR_UNSUPPORTED` when called.
- All objects and errors cross the boundary as opaque handles, plain C structs and status codes.
  Never throw C++ exceptions, unwind, panic or call `abort` across the boundary; convert failures
  to `KestrelStatus` codes.

## Model-specific extension tables

The core vtable is model-agnostic. A backend that supports a model family advertises its optional
operation table via `query_extension`:

```c
KestrelStatus query_extension(KestrelPlugin *plugin, const char *name,
                             uint32_t want_version, KestrelExtensionInfo *out);
```

`KestrelExtensionInfo` is 24 bytes (`struct_size`, `version`, `vtable`, `vtable_size`, `reserved0`).
The caller sets `struct_size = 24`; the plugin writes at most `min(caller_size, 24)` bytes and sets
`struct_size = 24`, exact version, plugin-lifetime vtable pointer and byte size. Unknown name/version
returns `KESTREL_ERR_UNSUPPORTED`; null arguments or `struct_size < 24` return `KESTREL_ERR_INVALID_ARG`.
Contract headers live in this repository under the extension contract crates:

- `crates/kestrel-model-qwen4-ext/include/kestrel_qwen4_ext_v1.h`: `qwen4.ops` v1 (48 bytes) and
  `qwen4.qsa.ops` v1 (24 bytes).
- `crates/kestrel-model-dflash2-ext/include/kestrel_dflash2_ext_v1.h`: `dflash2.ops` v1 (32 bytes).
- `crates/kestrel-model-glimmer-ext/include/kestrel_glimmer_ext_v1.h`: `glimmer.ops` v1 (32 bytes).
- `crates/kestrel-model-mistral5-ext/include/kestrel_mistral5_ext_v1.h`: `mistral5.ops` v1 (80 bytes).
- `crates/kestrel-vision-ext/include/kestrel_vision_ext_v1.h`: `kestrel.vision.ops` v1 (80 bytes).

A new model can define its own extension contract crate/header and backend plugins can implement it
without changing `kestrel_backend_v1.h` or the generic host.

## `struct_size` protocol

Every struct starts with `uint32_t struct_size`. Callers initialize it to the number of bytes they
provide. Out-structs are truncated to the caller's size; callees write at most the caller's size
and then set `out->struct_size` to their own full struct size. In-structs are read only within
`min(caller_size, callee_size)` and must be at least the full v1.0 struct size; oversized
in-structs are tolerated without writing trailing bytes.

## Views and ownership

- `KestrelTensorView` references device memory inside a `KestrelBuffer` with a dtype, optional
  neutral `KestrelQuantSchema`, explicit element strides, shape and byte offset.
- `KestrelWeightView` is consumed by `prepare_weight`; the plugin returns an opaque
  `KestrelPreparedWeight` holding its private optimal layout (quantization, packing, transposition).
  Canonical layouts are W4 group-32 (`KESTREL_QUANT_BLOCK_SCALED`) and W8 per-channel
  (`KESTREL_QUANT_PER_CHANNEL`).
- Optional views are encoded as zeroed views with `buffer == NULL` (for example RoPE `k`,
  GEMM `bias`, decode `query_lens`, argmax `out_values`).
- Release order: every `KestrelPreparedWeight`, `KestrelGraph`, `KestrelEvent`, `KestrelStream`,
  `KestrelBuffer`, `KestrelHostBuffer`, `KestrelExpertPool` must be released before its
  `KestrelContext`; every context must be released before the plugin. The Rust host facade enforces
  this with RAII handle ownership.
- Concurrency: a plugin declares `KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE` in `KestrelDeviceCaps`
  when the same context may be used from multiple host threads with distinct streams. Stream
  submission order is owned by the host.

## Host-side validation

- Minimal CPU cross-check: `kestrel conformance --plugin <path-to-library-or-plugin.json>`.
- C/C++ header layout probes: `bash scripts/check_abi.sh`.
- Minimal C99 example plugin: `plugins/abi/example/kestrel_backend_example.c`; compile and
  export-symbol check with `bash scripts/check_abi.sh`.
- Plugin packages ship a `plugin.json` manifest whose `library` entry names the platform library
  and whose `abiMajor`/`abiMinor` exactly match this header (`abiMajor = 1`, `abiMinor = 0`).