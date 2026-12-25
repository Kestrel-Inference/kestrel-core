# Kestrel v1 Architecture

## Request and dependency boundaries

HTTP and CLI adapters validate input and construct requests. The engine coordinates
loading, execution, cancellation and cleanup. Planning owns capacity decisions.
KV and storage own cache lifetimes and page I/O. A model package translates
checkpoint geometry into a plan and executes its forward pass through backend
contracts. Hardware-specific allocation, copies and kernels stay in the plugin.

See [memory placement and its limits](memory.md) and [delivery checks](delivery.md).
A device budget is an estimate. Only a completed run with the target checkpoint
establishes usable context length and speed.

### Generation and model execution

The HTTP completion and chat handlers prepare one request in
`kestrel-serve/src/http/generation.rs`. Both streaming and buffered responses
use the same prompt limits, stop tokens, media and worker queue. The worker
owns the engine. Its batch policy updates queue metadata and selects jobs.
The response side retains the parser until the output has been consumed.
Each model's ABI adapter borrows media only during the call and checks both
output capacities before publishing the rendered chat payloads.

Glimmer resolves the weight budget, quantization, sliding rings, full KV
capacity and optional draft state in `engine/load_plan.rs`. The engine applies
that plan in `engine/load.rs`. The plan accounts for FP32 dense preparation,
text workspace and the largest temporary MLP alongside the resident prefix.
`weights/mlp.rs` assigns each remaining layer to a bounded host cache or
to the checkpoint. Host entries own the same packed NVFP4 codes and scales
used for immediate uploads. File-backed layers and the optional vision swap retain a shared reader.
Both paths synchronize before releasing temporary device weights. The vision
loader validates scales before uploading the corresponding matrix.

The Glimmer placement policy swaps the vision tower for cached MLPs
when the host holds the nonresident layers. A host embedding table stages
the requested rows before graph capture. Greedy prompt lookup and the
draft runtime share target verification. An unmatched lookup reuses the
single-token decode graph. Request diagnostics stay in the model package.
Synchronized stage measurements disable graph replay.

Prefill restores a prefix and processes the remaining chunks. The KV pool
validates logical ranges and physical slot limits before allocating blocks.
Glimmer shares attention metadata between dense and quantized paths.
Its verification pass publishes one complete vocabulary row for prefix reuse.
Speculative decoding rolls back rejected positions before emitting accepted
output. The backend owns device allocations, transfers and kernels.

### Shared model package glue

`kestrel-model-package` owns the repeated Model Package ABI v1.0 boundary code:
buffer/retry protocol, panic containment, media validation, engine and
protocol callbacks, and JSON option value parsers. It also provides
`export_model_package!` for the plugin query/open exports, shared multimodal
validation/projection layout helpers (`media_row_layout`,
`chunk_local_positions`, unique image deduplication and span/index checks), and
`validate_single_frame_rgb`. Model packages implement the
`Package` trait (identity, `load_engine`, `create_protocol`) plus a small
`PackageEngine` implementation for batch generation and stats. Shared engine
runtime pieces live in `kestrel-engine`: `decode_graph` owns the decode-graph
warm-up/capture/replay policy, `prefix_cache` owns the byte-bounded prefix
snapshot LRU and its environment resolution, and `delivery` owns token
delivery timing and percentile reports. `kestrel-storage` owns the sparse
in-memory page cache, the memory/file `TieredPageStore` (bounded async prefetch
queue and page counters), and the cross-platform `read_exact_at` positioned
read helper; `kestrel_backend::copy_extension_table` validates and copies model
extension vtables. The shared `decode_graph` driver also owns the
replay/capture/eager decision and warm-up bookkeeping, while model engines keep
only their geometry and forward-call glue.

### Execution and validation boundaries

The dense engine calls `DenseModel::load_partition` with a `WeightSource` and
`StageSettings`. The source describes ownership of the reader. The settings
bound the layer interval and KV capacity and identify the stages responsible
for embeddings and logits. In `model/stage.rs`, `StageLayout` derives geometry
from the validated batch. `StageBuffers` owns scratch storage. `StagePass`
borrows that storage for projection, attention, feed-forward and final output.

Glimmer and Qwen35 also make weight ownership explicit at load time.
Glimmer checks image spans before projecting distinct images. Qwen35 plans
recurrent state separately from full attention. Mistral5 validates checkpoint
parameters before deriving FP32 kernel scalars. Its resident and cached expert
paths use the same rounded values. Qwen4 validates the KV write layout before
staging page updates. Its expert runtime owns slot selection, uploads and
invalidation. The prefix cache owns checkpoint slots and uses `CheckpointMeta`
for retention, fork protection and reconstruction cost.

Mistral5 builds a single `LoadPlan` for each checkpoint. The engine checks
host backing and device slot capacity before opening a device context.
`runtime/offload/plan.rs` computes the pool geometry and packed layout used
by both the writer and the runtime. The reader checks shard assignments
against the index and samples the open handles for the pack fingerprint.
This sample identifies a cache entry and cannot verify the entire checkpoint.
Each writer owns an exclusive temporary file until it publishes a complete
pack. Readers check its v1 header and streamed index on the same handle they
use for positioned reads.

During routing, `selection.rs` admits whole tokens and pins the distinct
experts of the admitted prefix. `cache.rs` maps layer and expert directly
to a device slot and tracks recency with slot indices. Eviction invalidates
the previous layer's table. The runtime uploads missing payloads before
publishing the slot table and invalidates the cache on dispatch failure.

The dense and draft loaders share the split-half rotary table in
`kestrel-weights/src/rotary.rs`. Both loaders and Qwen35 compute the FP32
attention scale when they load the model. DFlash2 validates the query width
before multiplying dimensions. Qwen35 checks gated projection and convolution
widths before memory planning. Its recurrent state stays separate from KV.

Image decoders bound dimensions before bilinear interpolation. The core uses
integer pixel-center weights and rounds only the final channel. Audio resampling
uses the sample-rate remainder so an integral frame has zero contribution from
its neighbor. Glimmer owns its Lanczos filter, patch windows and position tables.
Window traversal clips the final tile to actual patches. Pixtral uses integer
ratios for the longest edge and integer square roots for the merged-cell budget.

The CPU plugin checks stream ownership before extension calls write outputs.
In `matrix.rs`, `RowProjection` lets a borrowed weight and a cached expert slot
supply the same dot product. Qwen4 owns gate and up projections in
`ops_qwen4/expert.rs`. Mistral5 reuses the scratch allocated by
`ops_mistral5/latent.rs` across tokens in a batch. Kernels keep binary64
accumulators until the specified FP32 result. The conformance crate implements
its reference arithmetic independently.

The CPU plugin validates paged attention batches before iterating over
sequences. Independent conformance fixtures exercise prefill and decode with
their own token counts and carry recurrent state across the two calls.
[Probe review](probe-review.md) records the Rust signatures still shared with
plugins pinned to the released core and the numerical rounding boundaries.

## Components

Kestrel is split into independently versioned repositories that meet only at
versioned C ABIs:

- `kestrel-core` (this repo): pure-Rust host crates, CLI, OpenAI-compatible
  HTTP/SSE server, ABI contracts (`kestrel_backend_v1.h`,
  `kestrel_model_v1.h`), extension interface crates, generic planning, weights,
  quant/storage/KV, vision preprocessing, the DFlash2 runtime and reference
  implementation, and conformance.
- `kestrel-backend-cpu` and `kestrel-backend-<vendor>`: loadable backend plugins
  implementing `kestrel_plugin_query_v1` / `kestrel_plugin_open_v1`.
- `kestrel-model-<family>`: loadable model packages implementing
  `kestrel_model_plugin_query_v1` / `kestrel_model_plugin_open_v1` and owning
  tokenizer/chat/template/output parsing, model weights/forward/state and
  engine loops.

`kestrel-dflash2` owns draft weight preparation, workspace sizing, context
projection, ring KV and proposal selection. Each pass uses a single device
context, stream, row count and slot offset. A model package maps target layers
to taps and owns verification, rollback and prefix snapshots. It resolves draft
options before estimating memory and uses the same options when loading.
Qwen4 rollback snapshots copy only the indexer pooled groups reachable at the
current sequence boundary and grow per-slot shadow storage on demand. The
backend skips DFlash2 device-data validation when a caller passes the
prevalidated-inputs flag, and checks those invariants on device data otherwise.
Packed Glimmer drafts split the FC input by tap, with the same column
partition for codes and scales. Noncausal attention reads through the end
of the proposed block while retaining the left bound for each query. RoPE
and ring writes use each token's true position. A rejected suffix is removed
from the target KV pool. Only accepted context rows advance the draft state,
using the original tap stride. The sliding ring includes the spare query tail.
Glimmer resolves overrides in the package and compares text placement costs
before loading. After swapping out vision weights, it checks actual free bytes
again to cover allocator overhead and the largest transient layer.

## Contracts (v1.0, strict)

- Backend Plugin ABI v1.0: major 1, minor 0, 400-byte vtable (43 generic
  entries including `query_extension`, optional graph/batch tail entries),
  exact version and full-size vtable required. Extension vtables are queried by
  name and exact version (`qwen4.ops`, `qwen4.qsa.ops`, `dflash2.ops`,
  `glimmer.ops`, `mistral5.ops`, `kestrel.vision.ops`).
- Model Package ABI v1.0: major 1, minor 0, 128-byte / 14-entry vtable
  (engine create/generate/destroy/stats + protocol create/destroy/model_info/
  tokenize/detokenize/chat_render + output parser create/destroy/push).
- Old ABI/version compatibility branches do not exist. Any version or size
  mismatch fails closed with `KESTREL_ERR_UNSUPPORTED` or
  `KESTREL_ERR_INVALID_ARG`. Plugin/package manifests declare `abiMajor=1`,
  `abiMinor=0`, `pluginVersion`/`packageVersion` at release 1.0.0.

## Repository dependency flow

```text
kestrel-core  <--- git tag v1.0.0 ---  kestrel-model-* (Rust model packages)
      ^                                  kestrel-model-qwen38 -> kestrel-model-qwen4
      |
      +----- C ABI header snapshots ----- kestrel-backend-nvidia (C++/CUDA)
      +----- git tag v1.0.0 ------------ kestrel-backend-cpu (Rust cdylib)
runtime: kestrel binary --dlopen--> backend plugin cdylib + model package cdylib
```

Backend plugin repositories are vendor/architecture-owned and may be pulled or
built independently. Model repositories are model-family-owned and depend on a
pinned core tag; `kestrel-model-qwen38` additionally depends on the pinned
`kestrel-model-qwen4` package crate.

## Loading and compatibility

The `kestrel` CLI/serve loads plugins and model packages from explicit
`--plugin` / `--model-package` paths or manifests. The host verifies manifest
ABI identity, library symbols, exact ABI major/minor and required vtable entries
before use. Missing extensions or capabilities return
`KESTREL_ERR_UNSUPPORTED`.

## Generation capacity

The CLI resolves the serving window once from protocol metadata before engine startup.
An explicit context limit also bounds admission. When the model has no declared window,
serve falls back to 2048 positions and generate to 256. The HTTP and SSE paths share
tokenization and budget resolution. Omitted output limits use the remaining positions
after chat rendering. Explicit zero, conflicting aliases and requests larger than the
remaining window retain their separate validation paths.
