# Kestrel Inference Runtime

**Kestrel** is a pure-Rust LLM inference host with versioned C-ABI plugins for
hardware backends and loadable model packages. It is designed for real
application serving on heterogeneous hardware with byte-budgeted
VRAM / RAM / SSD tiers, minimal per-architecture releases, and strict
vendor/model neutrality in the host.

Current contracts are Backend Plugin ABI v1.0 and Model Package ABI v1.0.

Read [architecture](docs/architecture.md), [memory placement](docs/memory.md)
and [verification](docs/delivery.md). Device size is an input to planning.
Tier availability depends on the model package and checkpoint format.

[Development handoff and macOS setup](docs/progress.md) covers the current
multi-repository baseline, remaining Clippy diagnostics and local integration.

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

## Build and run

From the core checkout, place independently cloned repositories next to it.
Use Rust from rust-toolchain.toml. The following example uses Bash on Linux,
the CPU reference backend and Qwen4. Set MODEL_DIR to a local checkpoint.

```bash
git clone https://github.com/Kestrel-Inference/kestrel-backend-cpu.git ../kestrel-backend-cpu
git clone https://github.com/Kestrel-Inference/kestrel-model-qwen4.git ../kestrel-model-qwen4
export CARGO_TARGET_DIR="$PWD/crates/target"
cargo build --release --manifest-path crates/Cargo.toml -p kestrel-cli
cargo build --release --manifest-path ../kestrel-backend-cpu/Cargo.toml
cargo build --release --manifest-path ../kestrel-model-qwen4/Cargo.toml
bin="$CARGO_TARGET_DIR/release"
"$bin/kestrel" conformance --plugin "$bin/libkestrel_backend_cpu.so"
"$bin/kestrel" serve --plugin "$bin/libkestrel_backend_cpu.so" \
  --model "$MODEL_DIR" --model-package "$bin/libkestrel_model_qwen4.so"
```

Windows uses `kestrel.exe`, `kestrel_backend_cpu.dll` and
`kestrel_model_qwen4.dll`. For GPU inference build the backend for the target
architecture and pass its generated `build/plugin.json`. Model packages pin
core by tag. Use `scripts/linked.sh` to exercise unpublished changes locally.

Endpoints include `/health`, `/metrics`, `/v1/models`, `/v1/completions`,
`/v1/chat/completions` and `/tokenize`. Optional `--api-key KEY` protects
non-health routes. Images require a vision-capable model package.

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

Use `bash scripts/check.sh --all` for the checked-out sibling repositories.
Set `KESTREL_REF_PLUGIN_PATH` for core-only integration and
`KESTREL_NVIDIA_PLUGIN` for device conformance. C99/C++20 probes are included.
External checkpoint checks require their documented inputs.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.
