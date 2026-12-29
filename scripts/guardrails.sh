#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v rg >/dev/null
shopt -s nullglob
source scripts/local_patch.sh
local_patch_tmp="$(mktemp -d "${TMPDIR:-/tmp}/kestrel-guardrails-patch.XXXXXXXX")"
trap 'rm -rf "$local_patch_tmp"' EXIT
repos=(. ../kestrel-backend-* ../kestrel-model-*)
# The model package ABI minor the manifests must declare: read from the Rust
# constant so a bump in kestrel-model-abi keeps guardrails in sync.
model_abi_minor=$(sed -nE 's/^pub const KESTREL_MODEL_ABI_MINOR: u32 = ([0-9]+);$/\1/p' \
  crates/kestrel-model-abi/src/consts.rs) || true
if [[ -z "$model_abi_minor" ]]; then
  echo "guardrails: KESTREL_MODEL_ABI_MINOR not found in kestrel-model-abi/src/consts.rs" >&2
  exit 1
fi

reject() {
  if rg --line-number --no-heading "$@"; then
    echo "guardrails: prohibited source pattern" >&2
    exit 1
  else
    local status=$?
    if ((status != 1)); then exit "$status"; fi
  fi
}

for repo in "${repos[@]}"; do
  (
    cd "$repo"
    echo "guardrails: $repo"
    # The index still lists old paths during an unstaged module move.
    git ls-files --cached --others --exclude-standard -z -- '*.rs' |
      while IFS= read -r -d '' source; do
        if [[ -e "$source" || -L "$source" ]]; then printf '%s\0' "$source"; fi
      done |
      xargs -0 -r awk 'FNR == 801 {print FILENAME ": exceeds 800 lines"; bad=1} END {exit bad}'
    git ls-files --cached --others --exclude-standard |
      awk '/\.(py|safetensors|gguf|qpack|dll|so|dylib|cubin|ptx)$/ { print "prohibited artifact: " $0;bad=1 } END {exit bad}'
    reject -g '*.rs' -g '*.cc' -g '*.cpp' -g '*.cu' -g '*.cuh' -g '*.h' -g '*.c' \
      '\b(TODO|FIXME|XXX)\b|\bdbg!\s*\(|\buse\s+crate\s*::\s*\*\s*;|\b(libtorch|libpython)\b|[A-Za-z]:[\\/]Users[\\/]|/home/[^/]+/|/Users/[A-Za-z0-9_.-]+/' .
    if [[ -f model.json || -f plugin.json ]]; then
      # model.json declares the model package ABI (KESTREL_MODEL_ABI_MINOR);
      # plugin.json declares the backend ABI, which stays at minor 0.
      for manifest in model.json plugin.json; do
        [[ -f "$manifest" ]] || continue
        rg -q '"abiMajor"\s*:\s*1\s*[,}]' "$manifest"
        if [[ "$manifest" == model.json ]]; then
          rg -q "\"abiMinor\"\s*:\s*${model_abi_minor}\s*[,}]" "$manifest"
        else
          rg -q '"abiMinor"\s*:\s*0\s*[,}]' "$manifest"
        fi
      done
    fi
    if [[ "$repo" == . ]]; then
      manifest=crates/Cargo.toml
    elif [[ -f Cargo.toml ]]; then
      manifest=Cargo.toml
    else
      exit 0
    fi
    patch_args=()
    if [[ "$repo" != . ]]; then
      patch_file="$local_patch_tmp/$(printf '%s' "$repo" | tr '/.' '__').toml"
      local_patch_for "$manifest" "$patch_file"
      patch_args=(--config "$patch_file")
    fi
    cargo tree ${patch_args[@]+"${patch_args[@]}"} --manifest-path "$manifest" --workspace --depth 1 --prefix depth --no-dedupe -e normal,build |
      awk '
      /^0/ {owner=substr($1,2); next}
      /^1/ {
        dep=substr($1,2)
        if (owner == "kestrel-backend-abi" ||
            (owner == "kestrel-model-abi" && dep != "kestrel-backend-abi") ||
            dep ~ /^kestrel-(cli|backend-cpu|backend-nvidia)$/ ||
            (dep == "tokio" && owner !~ /^kestrel-(cli|serve)$/) ||
            (dep == "kestrel-serve" && owner != "kestrel-cli") ||
            (dep == "kestrel-engine" && owner !~ /^kestrel-(cli|serve|model-)/) ||
            (dep ~ /^kestrel-model-/ && dep !~ /(-abi|-protocol|-ext)$/ &&
             dep != "kestrel-model-package" &&
             !(owner == "kestrel-model-qwen38" && dep == "kestrel-model-qwen4"))) {
          print "forbidden dependency: " owner " -> " dep; bad=1
        }
      }
      END {exit bad}'
  )
done
for entry in crates/*/src/{lib,main}.rs; do
  # kestrel-backend and *-ext are audited FFI/extension boundaries;
  # kestrel-model-package is the audited model package ABI glue boundary
  # (its lib.rs denies unsafe_op_in_unsafe_fn instead of forbidding unsafe).
  case "$entry" in crates/kestrel-backend/*|crates/*-ext/*|crates/kestrel-model-package/*) continue ;; esac
  rg -q '^#!\[forbid\(unsafe_code\)\]' "$entry" || { echo "missing forbid(unsafe_code): $entry" >&2; exit 1; }
done
reject -i -g '*.rs' -g '!**/*-ext/**' -g '!**/kestrel-backend-conformance/**' \
  '\b(nvidia|cuda|hip|ascend|sm_[0-9]+|amd)\b|\bkestrel_model_(qwen\w*|glimmer|mistral\w*)\b' crates
if [[ -d ../kestrel-backend-nvidia ]]; then
  for header in crates/*/include/*.h; do
    [[ "$header" == */kestrel_model_v1.h ]] && continue
    diff --strip-trailing-cr -q "$header" "../kestrel-backend-nvidia/abi/include/$(basename "$header")"
  done
fi
echo 'guardrails passed'
