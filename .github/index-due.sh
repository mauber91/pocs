#!/usr/bin/env bash
# Full checkout, including remote branches. Fail closed on unreadable index history.
set -euo pipefail
previous=refs/remotes/origin/research-index
if git show-ref --verify --quiet "$previous"; then
  revision=$(git show "$previous:index.json" | jq -er '.revision')
  if [[ "$revision" == "$(git rev-parse HEAD)" ]]; then
    echo 'Index already current.' >&2
    echo 'due=false'
    exit 0
  fi
  published=$(git log -1 --format=%ct "$previous")
  if (( $(date +%s) - published < 6 * 3600 )); then
    echo 'Last publication was less than six hours ago.' >&2
    echo 'due=false'
    exit 0
  fi
fi
echo 'due=true'
