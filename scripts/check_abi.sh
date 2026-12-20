#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
find_cc() {
  local env_name="$1"; shift
  local cand="${!env_name:-}"
  if [[ -n "$cand" ]] && command -v "$cand" >/dev/null 2>&1; then CC_BIN="$cand"; return 0; fi
  for c in "$@"; do
    if [[ -x "$c" ]] || command -v "$c" >/dev/null 2>&1; then CC_BIN="$c"; return 0; fi
  done
  return 1
}
find_cc CC cc gcc clang "/c/Program Files/LLVM/bin/clang.exe" || { echo "no C compiler found" >&2; exit 1; }
CC="$CC_BIN"
find_cc CXX c++ g++ clang++ "/c/Program Files/LLVM/bin/clang++.exe" || { echo "no C++ compiler found" >&2; exit 1; }
CXX="$CC_BIN"
B="-Icrates/kestrel-backend-abi/include"
PIC_FLAG="-fPIC"
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) PIC_FLAG="" ;; esac
"$CC" -std=c99 -Wall -Wextra -Werror $B crates/kestrel-backend-abi/tests/c/abi_layout_probe.c -o "$OUT/abi.o" -c
"$CXX" -std=c++20 -Wall -Wextra -Werror $B crates/kestrel-backend-abi/tests/c/abi_compile_probe.cpp -o "$OUT/abi_probe.o" -c
"$CC" -std=c99 -Wall -Wextra -Werror -Icrates/kestrel-model-abi/include $B crates/kestrel-model-abi/tests/c/model_layout_probe.c -o "$OUT/model.o" -c
"$CXX" -std=c++20 -Wall -Wextra -Werror -Icrates/kestrel-model-abi/include $B crates/kestrel-model-abi/tests/c/model_compile_probe.cpp -o "$OUT/model_probe.o" -c
"$CC" -std=c99 -Wall -Wextra -Werror -shared $PIC_FLAG $B -Iplugins/abi/example plugins/abi/example/kestrel_backend_example.c -o "$OUT/example_backend.so"
"$CC" -std=c99 -Wall -Wextra -Werror -shared $PIC_FLAG $B -Icrates/kestrel-model-abi/include -Iplugins/abi/example_model plugins/abi/example_model/kestrel_model_example.c -o "$OUT/example_model.so"
echo "ABI probes and C examples compiled successfully"
