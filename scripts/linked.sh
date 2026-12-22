#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo=${1:?usage: bash scripts/linked.sh ../kestrel-model-qwen38 test}
shift
[[ -f "$repo/Cargo.toml" ]] || { echo "missing $repo/Cargo.toml" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -f "$tmp/link.toml" "$tmp/tree"; rmdir "$tmp"' EXIT
native_path() {
  if command -v cygpath >/dev/null; then cygpath -am "$1"; else (cd "$1" && pwd -P); fi
}
manifests=("$repo/Cargo.toml")
if rg -q '^kestrel-model-qwen4 = ' "$repo/Cargo.toml"; then
  manifests+=(../kestrel-model-qwen4/Cargo.toml)
  printf '[patch."https://github.com/Kestrel-Inference/kestrel-model-qwen4.git"]\nkestrel-model-qwen4 = { path = "%s" }\n' \
    "$(native_path ../kestrel-model-qwen4)" > "$tmp/link.toml"
fi
{
  echo '[patch."https://github.com/Kestrel-Inference/kestrel-core.git"]'
  awk '/^kestrel-.* = .*kestrel-core\.git/ {print $1}' "${manifests[@]}" | sort -u |
    while read -r crate; do
      printf '%s = { path = "%s" }\n' "$crate" "$(native_path "crates/$crate")"
    done
} >> "$tmp/link.toml"
args=(--manifest-path "$repo/Cargo.toml" --config "$tmp/link.toml")
cargo tree "${args[@]}" --prefix none > "$tmp/tree"
if rg -i 'https://github.com/Kestrel-Inference/' "$tmp/tree"; then
  echo 'local integration still resolved a published Kestrel dependency' >&2
  exit 1
fi
features=()
if rg -q '^prevalidated-inputs\s*=\s*\[\]' "$repo/Cargo.toml"; then
  features=(--features prevalidated-inputs)
fi
if (( ${#features[@]} > 0 )); then
  cargo "${1:-test}" "${args[@]}" "${features[@]}" "${@:2}"
else
  cargo "${1:-test}" "${args[@]}" "${@:2}"
fi
