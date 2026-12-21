#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v rg >/dev/null
shopt -s nullglob
repos=(. ../kestrel-backend-* ../kestrel-model-*)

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
      '\b(TODO|FIXME|XXX)\b|\bdbg!\s*\(|\buse\s+crate\s*::\s*\*\s*;|\b(libtorch|libpython)\b|[A-Za-z]:[\\/]Users[\\/]|/home/[^/]+/' .
    if [[ -f model.json || -f plugin.json ]]; then
      for manifest in model.json plugin.json; do
        [[ -f "$manifest" ]] || continue
        rg -q '"abiMajor"\s*:\s*1\s*[,}]' "$manifest"
        rg -q '"abiMinor"\s*:\s*0\s*[,}]' "$manifest"
      done
    fi
    if [[ "$repo" == . ]]; then
      manifest=crates/Cargo.toml
    elif [[ -f Cargo.toml ]]; then
      manifest=Cargo.toml
    else
      exit 0
    fi
    cargo tree --manifest-path "$manifest" --workspace --depth 1 --prefix depth --no-dedupe -e normal,build |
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
             !(owner == "kestrel-model-qwen38" && dep == "kestrel-model-qwen4"))) {
          print "forbidden dependency: " owner " -> " dep; bad=1
        }
      }
      END {exit bad}'
  )
done
for entry in crates/*/src/{lib,main}.rs; do
  case "$entry" in crates/kestrel-backend/*|crates/*-ext/*) continue ;; esac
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
