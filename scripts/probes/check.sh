#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
repo=${1:?expected repository directory}
manifest="$repo/Cargo.toml"
name=$(basename "$repo")
if [[ "$repo" == . ]]; then manifest=crates/Cargo.toml; name=kestrel-core; fi
export CLIPPY_CONF_DIR="$PWD/scripts/probes"
if command -v cygpath >/dev/null; then CLIPPY_CONF_DIR=$(cygpath -w "$CLIPPY_CONF_DIR"); fi
output=$(mktemp)
trap 'rm -f "$output"' EXIT
lints=(too_many_arguments cognitive_complexity too_many_lines float_cmp cast_possible_truncation clone_on_ref_ptr redundant_clone)
cargo_extra=()
if [[ -n "${KESTREL_LOCAL_PATCH:-}" ]]; then cargo_extra=(--config "$KESTREL_LOCAL_PATCH"); fi
flags=()
for lint in "${lints[@]}"; do flags+=(--force-warn "clippy::$lint"); done
if [[ "${2:-}" == --details ]]; then
  exec cargo clippy ${cargo_extra[@]+"${cargo_extra[@]}"} --manifest-path "$manifest" --workspace --quiet --message-format=short -- "${flags[@]}"
fi
if ! cargo clippy ${cargo_extra[@]+"${cargo_extra[@]}"} --manifest-path "$manifest" --workspace --quiet --message-format=json -- "${flags[@]}" >"$output"; then
  rg '"level":"error"' "$output" >&2
  exit 1
fi
counts=$(awk -v names="${lints[*]}" '
  BEGIN {n=split(names,items," ")}
  /"reason":"compiler-message"/ && match($0,/"code":"clippy::[a-z_]+"/) {
    key=substr($0,RSTART+16,RLENGTH-17)
    hits[key]++
  }
  END {for(i=1;i<=n;i++) printf " %d",hits[items[i]]+0}
' "$output")
echo "$name$counts"
if [[ "${2:-}" == --report ]]; then exit 0; fi
read -ra observed <<< "$counts"
row=$(awk -v name="$name" -v columns="${#lints[@]}" '
  $1==name {
    rows++
    if (NF != columns+1) exit 1
    for (i=2;i<=NF;i++) if ($i !~ /^(0|[1-9][0-9]*)$/) exit 1
    $1=""; print
  }
  END {if (rows != 1) exit 1}
' scripts/probes/limits.txt) || { echo "invalid or missing probe limits: $name" >&2; exit 1; }
read -ra limits <<< "$row"
for i in "${!lints[@]}"; do
  if (( observed[i] > limits[i] )); then
    echo "$name ${lints[i]}: ${observed[i]} > ${limits[i]}" >&2
    echo "Run bash scripts/probes/check.sh $repo --details from kestrel-core for source locations." >&2
    exit 1
  fi
done
