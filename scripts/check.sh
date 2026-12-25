#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  --guardrails) exec bash scripts/guardrails.sh ;;
  --all) all=true ;;
  "") all=false ;;
  *) echo 'usage: bash scripts/check.sh [--guardrails|--all]' >&2; exit 2 ;;
esac
source scripts/local_patch.sh
patch_root="$(mktemp -d "${TMPDIR:-/tmp}/kestrel-check-patch.XXXXXXXX")"
trap 'rm -rf "$patch_root"' EXIT
bash scripts/guardrails.sh
bash scripts/check_abi.sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/crates/target}"
if command -v cygpath >/dev/null; then CARGO_TARGET_DIR=$(cygpath -am "$CARGO_TARGET_DIR"); fi
target="$CARGO_TARGET_DIR/debug"
plugin="${KESTREL_REF_PLUGIN_PATH:-${KESTREL_BACKEND_PLUGIN:-}}"
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) cpu=kestrel_backend_cpu.dll ;;
  Darwin) cpu=libkestrel_backend_cpu.dylib ;;
  *) cpu=libkestrel_backend_cpu.so ;;
esac
if $all && [[ -f ../kestrel-backend-cpu/Cargo.toml ]]; then
  cargo build --manifest-path ../kestrel-backend-cpu/Cargo.toml
  # Linked builds can replace the same cdylib while tests are loading it.
  snapshot=$(mktemp -d "$target/conformance.XXXXXXXX")
  trap 'rm -f "$snapshot/$cpu"; rmdir "$snapshot"' EXIT
  cp "$target/$cpu" "$snapshot/$cpu"
  plugin="$snapshot/$cpu"
elif ! $all && [[ -z "$plugin" ]]; then
  for candidate in "$target/$cpu" "../kestrel-backend-cpu/target/debug/$cpu"; do
    if [[ -f "$candidate" ]]; then plugin="$candidate"; break; fi
  done
fi
if [[ -n "$plugin" ]]; then
  [[ -f "$plugin" ]] || { echo "plugin not found: $plugin" >&2; exit 1; }
  export KESTREL_REF_PLUGIN_PATH="$plugin"
elif $all; then
  echo '--all requires the CPU backend checkout or KESTREL_REF_PLUGIN_PATH' >&2
  exit 1
else
  echo 'SKIP plugin-dependent checks: set KESTREL_REF_PLUGIN_PATH'
fi
shopt -s nullglob
repos=(.)
if $all; then repos+=(../kestrel-backend-cpu ../kestrel-model-*); fi
for repo in "${repos[@]}"; do
  manifest="$repo/Cargo.toml"
  if [[ "$repo" == . ]]; then manifest=crates/Cargo.toml; fi
  [[ -f "$manifest" ]] || { echo "SKIP absent $repo"; continue; }
  echo "verifying $repo"
  args=(--manifest-path "$manifest" --workspace)
  if [[ "$repo" != . ]]; then
    patch_file="$patch_root/$(printf '%s' "$repo" | tr '/.' '__').toml"
    local_patch_for "$manifest" "$patch_file"
    args+=(--config "$patch_file")
  fi
  bash scripts/lint.sh "$repo"
  cargo test "${args[@]}"
  if $all && [[ "$repo" == . ]]; then
    cargo test --manifest-path "$manifest" -p kestrel-engine \
      --test dense_e2e --test engine_behavior_e2e --test gguf_quant_e2e -- --ignored
  fi
  cargo build "${args[@]}"
done
if $all && [[ -n "${KESTREL_NVIDIA_PLUGIN:-}" ]]; then
  bash scripts/lint.sh ../kestrel-backend-nvidia
fi
for backend in "$plugin" "${KESTREL_NVIDIA_PLUGIN:-}"; do
  [[ -n "$backend" ]] || continue
  "$target/kestrel" conformance --plugin "$backend"
done
if [[ -z "${KESTREL_NVIDIA_PLUGIN:-}" ]]; then echo 'SKIP GPU conformance: set KESTREL_NVIDIA_PLUGIN'; fi
