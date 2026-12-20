# Kestrel Agent Instructions

These instructions apply to all repositories under `github.com/Kestrel-Inference`.
Kestrel is the independent v1 line (pure-Rust host + versioned C ABI backend
plugins and model packages). There is no compatibility layer for previous versions.

## Repository boundaries

- `kestrel-core`: generic host crates, CLI/serve, ABI contracts, contract-only
  extension crates, generic conformance, C ABI examples. It must contain no
  vendor backend implementations and no model package implementations.
- `kestrel-backend-<vendor>`: hardware backend plugins (cdylib/shared library
  implementing Backend Plugin ABI v1.0 + supported extensions). Backend repo
  source may include vendor/arch names; it must not contain host logic.
- `kestrel-model-<name>`: loadable model packages (cdylib + `model.json`
  implementing Model Package ABI v1.0) and model-specific protocol/engine code.
  They may use model family names; generic host code must not.
- Model extension contracts (`kestrel-model-*-ext`) are interface-only crates in
  `kestrel-core`; implementations live in model packages and backend plugins.

## Hard rules

- Zero Python (`.py` files, Python subprocesses) and zero `libtorch`/`libpython`
  links in any repo; no hot-path `getenv()`.
- `unsafe` is confined to `kestrel-backend` (safe facade + loader/FFI), plugin
  crates, model package crates/extension crates, and raw ABI conformance tests.
  ABI contract crates may declare `unsafe extern "C" fn` pointer types only.
  All other crates are `#![forbid(unsafe_code)]`.
- Generic host crates stay vendor/arch/model neutral. Names such as NVIDIA,
  AMD, Ascend, CUDA, HIP, `sm_XX`, kernel code, or model-family branches are
  forbidden in generic crates; neutral ABI dtype names (NVFP4/FP8/MXFP4) are
  allowed. Backend-specific code lives only in backend repos; model-specific
  code lives only in model repos and model-owned extension contract crates.
- Keep every `.rs` file <= 800 LOC.
- ABI layout lockstep: header changes require C99/C++20 compile/layout probes and
  Rust layout tests in lockstep. Backend ABI v1.0 and Model Package ABI v1.0 are
  strict: exact major/minor match, full current struct sizes, fail closed.
- No version compatibility code: do not accept old ABI minors, old struct sizes,
  old symbols, old manifests, or old-version fallback branches. Version
  bumps replace the single current contract; old plugins/packages fail closed.
- No hardcoded workstation/NAS/cluster paths under source or scripts. Tests that
  need external checkpoints/metadata use environment variables and skip when
  unset.
- Never pass Rust ABI, C++ exceptions, panics, or `longjmp` across C ABI
  boundaries. Plugins/packages fail closed (`KESTREL_ERR_UNSUPPORTED` for
  unavailable extensions/capabilities).
- Do not add duplicate/work-only busywork; keep changes substantive and tested.
- Commit sign-off + AI attribution (`Co-authored-by: ...`, `Signed-off-by: ...`)
  when committing.

## Verification

- Core: `bash scripts/check.sh` (hygiene, ABI probes, fmt/clippy/tests, example
  plugin); install/fetch `kestrel-backend-cpu` for full engine integration.
- Backend repos: build plugin per architecture (e.g. `KESTREL_NVIDIA_ARCH=sm_86
  bash build.sh`) and run `kestrel conformance --plugin ...` from a matching
  `kestrel-core` v1.0 build.
- Model repos: `cargo test` with `KESTREL_REF_PLUGIN_PATH` pointing to a built
  CPU/NVIDIA backend plugin; real checkpoint tests are env-gated.