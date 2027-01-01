#!/usr/bin/env bash
# Full checkout, including remote branches. Fail closed on unreadable index history.
set -euo pipefail
previous=refs/remotes/origin/research-index
if git show-ref --verify --quiet "$previous"; then
  published=$(git log -1 --format=%ct "$previous")
  if (( $(date +%s) - published < 6 * 3600 )); then
    echo 'Last publication was less than six hours ago.' >&2
    echo 'due=false'
    exit 0
  fi
  index=$(git show "$previous:index.json")
  if [[ "$(jq -er '.revision' <<< "$index")" == "$(git rev-parse HEAD)" ]]; then
    while read -r name; do
      latest=$(git ls-remote --exit-code "https://github.com/mauber91/$name.git" refs/heads/main | cut -f1)
      indexed=$(jq -r --arg name "$name" '.projects[].source | select(.repo == $name) | .revision' <<< "$index")
      if [[ "$latest" != "$indexed" ]]; then
        echo 'due=true'
        exit 0
      fi
    done < .github/portal-sources.txt
    echo 'Index already current.' >&2
    echo 'due=false'
    exit 0
  fi
fi
echo 'due=true'
