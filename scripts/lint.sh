#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo=${1:-.}
case "$repo" in
  .) manifest=crates/Cargo.toml ;;
  ../kestrel-backend-nvidia) exec bash "$repo/lint.sh" ;;
  ../kestrel-backend-cpu|../kestrel-model-*) manifest="$repo/Cargo.toml" ;;
  *) echo "unknown repository: $repo" >&2; exit 2 ;;
esac
args=(--manifest-path "$manifest" --workspace)
strict=(-D warnings -D clippy::allow_attributes_without_reason -D clippy::dbg_macro)
production=(-D clippy::unwrap_used -D clippy::expect_used -D clippy::panic
            -D clippy::float_cmp -D clippy::clone_on_ref_ptr -D clippy::redundant_clone)
cargo fmt --manifest-path "$manifest" --all --check
cargo clippy "${args[@]}" --all-targets -- "${strict[@]}"
cargo clippy "${args[@]}" -- "${strict[@]}" "${production[@]}"
bash scripts/probes/check.sh "$repo"
