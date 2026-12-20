#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path crates/Cargo.toml --workspace
bash scripts/check_abi.sh
PLUGIN="${KESTREL_REF_PLUGIN_PATH:-${KESTREL_BACKEND_PLUGIN:-}}"
if [[ -z "$PLUGIN" ]]; then
  for candidate in     crates/target/debug/kestrel_backend_cpu.dll     crates/target/debug/libkestrel_backend_cpu.so     crates/target/debug/libkestrel_backend_cpu.dylib     ../kestrel-backend-cpu/target/debug/kestrel_backend_cpu.dll     ../kestrel-backend-cpu/target/debug/libkestrel_backend_cpu.so; do
    if [[ -f "$candidate" ]]; then PLUGIN="$candidate"; break; fi
  done
fi
if [[ -n "$PLUGIN" && -f "$PLUGIN" ]]; then
  cargo run --manifest-path crates/Cargo.toml -p kestrel-cli -- conformance --plugin "$PLUGIN"
else
  echo "note: no backend plugin found; conformance skipped (set KESTREL_REF_PLUGIN_PATH or build kestrel-backend-cpu)"
fi
