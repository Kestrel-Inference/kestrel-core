#!/usr/bin/env bash
# Emit a Cargo --config patch file mapping published kestrel-core and
# kestrel-model-qwen4 git dependencies to the local sibling working trees.
# This lets local cross-repo changes (for example a new core crate) resolve
# without a pushed release tag. Callers must source this file from
# kestrel-core/scripts (root = kestrel-core).
# Usage: local_patch_for <manifest> <out>

local_patch_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

# List the kestrel-* crates a manifest takes from the kestrel-core git remote.
local_patch_core_crates() {
  awk '/^kestrel-.* = .*kestrel-core\.git/ {print $1}' "$1"
}

local_patch_for() {
  local manifest="$1" out="$2" root="$local_patch_root" crate
  local qwen4_manifest="$root/../kestrel-model-qwen4/Cargo.toml"
  local manifests=("$manifest")
  # A local kestrel-model-qwen4 pulls its own kestrel-core crates (extensions,
  # quant, storage, models, ...). Patch those too, otherwise the same core
  # crate arrives twice (local path and published tag) and types no longer match.
  if awk '/^kestrel-model-qwen4 = .*kestrel-model-qwen4\.git/ {found=1} END {exit !found}' "$manifest" \
    && [[ -f "$qwen4_manifest" ]]; then
    manifests+=("$qwen4_manifest")
  fi
  {
    echo '[patch."https://github.com/Kestrel-Inference/kestrel-core.git"]'
    for m in "${manifests[@]}"; do
      local_patch_core_crates "$m"
    done | sort -u |
      while IFS= read -r crate; do
        [[ -n "$crate" ]] || continue
        [[ -d "$root/crates/$crate" ]] || continue
        printf '%s = { path = "%s" }\n' "$crate" "$root/crates/$crate"
      done
    if [[ "${#manifests[@]}" -gt 1 ]]; then
      printf '[patch."https://github.com/Kestrel-Inference/kestrel-model-qwen4.git"]\n'
      printf 'kestrel-model-qwen4 = { path = "%s" }\n' "$root/../kestrel-model-qwen4"
    fi
  } > "$out"
}
