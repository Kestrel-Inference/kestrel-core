#!/usr/bin/env bash
# Emit a Cargo --config patch file mapping published kestrel-core and
# kestrel-model-qwen4 git dependencies to the local sibling working trees.
# This lets local cross-repo changes (for example a new core crate) resolve
# without a pushed release tag. Callers must source this file from
# kestrel-core/scripts (root = kestrel-core).
# Usage: local_patch_for <manifest> <out>

local_patch_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

local_patch_for() {
  local manifest="$1" out="$2" root="$local_patch_root" crate
  {
    echo '[patch."https://github.com/Kestrel-Inference/kestrel-core.git"]'
    awk '/^kestrel-.* = .*kestrel-core\.git/ {print $1}' "$manifest" | sort -u |
      while IFS= read -r crate; do
        [[ -n "$crate" ]] || continue
        printf '%s = { path = "%s" }\n' "$crate" "$root/crates/$crate"
      done
    if awk '/^kestrel-model-qwen4 = .*kestrel-model-qwen4\.git/ {found=1} END {exit !found}' "$manifest"; then
      printf '[patch."https://github.com/Kestrel-Inference/kestrel-model-qwen4.git"]\n'
      printf 'kestrel-model-qwen4 = { path = "%s" }\n' "$root/../kestrel-model-qwen4"
    fi
  } > "$out"
}
