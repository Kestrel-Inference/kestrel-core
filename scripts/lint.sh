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
source scripts/local_patch.sh
args=(--manifest-path "$manifest" --workspace)
cargo_extra=()
probe_env=()
if [[ "$repo" != . ]]; then
  patch_tmp="$(mktemp -d "${TMPDIR:-/tmp}/kestrel-lint-patch.XXXXXXXX")"
  trap 'rm -rf "$patch_tmp"' EXIT
  local_patch_for "$manifest" "$patch_tmp/patch.toml"
  cargo_extra=(--config "$patch_tmp/patch.toml")
  probe_env=(KESTREL_LOCAL_PATCH="$patch_tmp/patch.toml")
fi
strict=(-D warnings -D clippy::allow_attributes_without_reason -D clippy::dbg_macro)
production=(-D clippy::unwrap_used -D clippy::expect_used -D clippy::panic
            -D clippy::float_cmp -D clippy::clone_on_ref_ptr -D clippy::redundant_clone)
cargo fmt --manifest-path "$manifest" --all --check
cargo clippy ${cargo_extra[@]+"${cargo_extra[@]}"} "${args[@]}" --all-targets -- "${strict[@]}"
cargo clippy ${cargo_extra[@]+"${cargo_extra[@]}"} "${args[@]}" -- "${strict[@]}" "${production[@]}"
if [[ ${#probe_env[@]} -gt 0 ]]; then
  env "${probe_env[@]}" bash scripts/probes/check.sh "$repo"
else
  bash scripts/probes/check.sh "$repo"
fi
