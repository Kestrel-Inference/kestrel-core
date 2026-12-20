#!/usr/bin/env bash
# Fetch/build an optional backend plugin repository on demand.
# Usage: scripts/backend.sh fetch <cpu|nvidia> [ref]
#        scripts/backend.sh build <cpu|nvidia>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CMD="${1:-}"; NAME="${2:-}"; REF="${3:-v1.0.0}"
if [[ -z "$CMD" || -z "$NAME" ]]; then
  echo "usage: $0 fetch|build <backend> [ref]" >&2; exit 2
fi
case "$NAME" in
  cpu) REPO="kestrel-backend-cpu" ;;
  nvidia) REPO="kestrel-backend-nvidia" ;;
  *) echo "unknown backend: $NAME" >&2; exit 2 ;;
esac
DIR="$ROOT/backends/$NAME"
if [[ "$CMD" == "fetch" ]]; then
  if [[ ! -d "$DIR/.git" ]]; then
    git clone --branch "$REF" "https://github.com/Kestrel-Inference/$REPO.git" "$DIR"
  fi
  echo "fetched $NAME at $DIR"
elif [[ "$CMD" == "build" ]]; then
  [[ -d "$DIR" ]] || { echo "fetch $NAME first" >&2; exit 1; }
  if [[ "$NAME" == "nvidia" ]]; then
    KESTREL_NVIDIA_ARCH="${KESTREL_NVIDIA_ARCH:-sm_86}" bash "$DIR/build.sh"
  else
    cargo build --manifest-path "$DIR/Cargo.toml" --release
  fi
else
  echo "unknown command: $CMD" >&2; exit 2
fi
