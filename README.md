# Kestrel Inference Runtime

**Kestrel** is a pure-Rust LLM inference host with versioned C-ABI plugins for
hardware backends and loadable model packages. It is designed for real
application serving on heterogeneous hardware with byte-budgeted
VRAM / RAM / SSD tiers, minimal per-architecture releases, and strict
vendor/model neutrality in the host.

Current release: **Kestrel v1.0** (Backend Plugin ABI v1.0, Model Package ABI v1.0).

## Repositories

All repositories live under `github.com/Kestrel-Inference`:

| Repository | Role |
|---|---|
| `kestrel-core` (this repo) | Pure-Rust host, CLI, OpenAI HTTP/SSE serving, ABI contracts, generic planning/weights/KV/vision/DFlash2 code, conformance suite, C ABI examples |
| `kestrel-backend-cpu` | CPU reference/conformance backend plugin |
| `kestrel-backend-nvidia` | Native NVIDIA CUDA/C++ backend plugin (per-architecture builds: `sm_75`, `sm_86`, `sm_89`, ...) |
| `kestrel-model-qwen4` | Qwen4/Qwen3.8-Exp model package |
| `kestrel-model-qwen38` | Qwen3.8-Flash-Next model package |
| `kestrel-model-qwen35` | Qwen3.5/3.8 dense hybrid model package |
| `kestrel-model-glimmer` | Glimmer 1.5 model package |
| `kestrel-model-mistral5` | Mistral 5 Nano model package |

`kestrel-core` never links backend or model implementations. At runtime the CLI
loads whichever backend plugin and model package you point it at over the
versioned C ABI (`plugin.json` / `model.json` + shared library).

## Build

```bash
cargo build --release --manifest-path crates/Cargo.toml -p kestrel-cli
```

The binary is `crates/target/release/kestrel` (`kestrel.exe` on Windows).

### Backends (fetch only what you need)

```bash
# CPU reference backend
git clone https://github.com/Kestrel-Inference/kestrel-backend-cpu.git backends/cpu
cargo build --manifest-path backends/cpu/Cargo.toml --release

# NVIDIA backend (sm_75 example)
git clone https://github.com/Kestrel-Inference/kestrel-backend-nvidia.git backends/nvidia
KESTREL_CUDA_ENV_SH="<path to CUDA env script if needed>" \
  KESTREL_NVIDIA_ARCH=sm_75 bash backends/nvidia/build.sh
```

### Model packages (fetch only what you need)

```bash
git clone https://github.com/Kestrel-Inference/kestrel-model-qwen4.git models/qwen4
cargo build --manifest-path models/qwen4/Cargo.toml --release
```

Each model repository pins `kestrel-core` by git tag `v1.0.0`; bump the tag and
`cargo update` when upgrading core.

## Run

```bash
./crates/target/release/kestrel conformance \
  --plugin crates/target/release/kestrel_backend_cpu.dll

./crates/target/release/kestrel serve \
  --plugin crates/target/release/kestrel_backend_cpu.dll \
  --model /path/to/checkpoint \
  --model-package path/to/staged/model/package
```

Endpoints: `/health`, `/metrics`, `/v1/models`, `/v1/completions`,
`/v1/chat/completions`, `/tokenize`. Optional `--api-key KEY` protects
non-health routes with `Authorization: Bearer` or `x-api-key`. Images are
accepted for vision-capable model packages (`vision` capability).

## Contracts

- Backend Plugin ABI v1.0: `crates/kestrel-backend-abi/include/kestrel_backend_v1.h`
  (`KESTREL_BACKEND_ABI_MAJOR=1`, `MINOR=0`, 400-byte vtable, required
  `kestrel_plugin_query_v1` / `kestrel_plugin_open_v1`, extension query).
- Model Package ABI v1.0: `crates/kestrel-model-abi/include/kestrel_model_v1.h`
  (`KESTREL_MODEL_ABI_MAJOR=1`, `MINOR=0`, 128-byte vtable, 14 required entries,
  `kestrel_model_plugin_query_v1` / `kestrel_model_plugin_open_v1`).
- Extension contracts: `qwen4.ops`, `qwen4.qsa.ops`, `dflash2.ops`,
  `glimmer.ops`, `mistral5.ops`, `kestrel.vision.ops` (all version 1).
- Version 1.0 is the sole supported baseline: there is no old ABI/version compatibility
  code; mismatched versions fail closed with `KESTREL_ERR_UNSUPPORTED`.

## Testing

```bash
cargo test --manifest-path crates/Cargo.toml --workspace
bash scripts/check.sh
```

CPU-only integration smoke tests that require a backend plugin are skipped
unless `KESTREL_REF_PLUGIN_PATH` (or `KESTREL_BACKEND_PLUGIN`) points at a built
plugin. C99/C++20 ABI layout probes are run by `scripts/check_abi.sh`.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.