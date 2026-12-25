#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob
repos=(. ../kestrel-backend-cpu ../kestrel-backend-nvidia ../kestrel-model-*)
for repo in "${repos[@]}"; do
  [[ -e "$repo/.git" ]] || continue
  path=../kestrel-core/.githooks
  if [[ "$repo" == . ]]; then path=.githooks; fi
  configured=$(git -C "$repo" config --get core.hooksPath || true)
  [[ "$configured" != "$path" ]] || continue
  if [[ -n "$configured" ]] || (cd "$repo" && [[ -f "$(git rev-parse --git-path hooks/pre-commit)" ]]); then
    echo "preserving existing hooks in $repo" >&2
    continue
  fi
  git -C "$repo" config --local core.hooksPath "$path"
  echo "enabled $repo hooks (pre-commit, commit-msg)"
done
