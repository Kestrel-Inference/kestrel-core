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
