#!/bin/bash
# Use the CLI checkout for a release, or fetch a matched pair for standalone use.
set -eu
destination="$(dirname "$0")/src"
revision=879d7ae053335208149fe6d9e5cfc9bfffbafada
source_url="https://raw.githubusercontent.com/tmaeda11235/sourceform-cli/$revision/src/voice"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
for file in canon_profile.json world_profile.json; do
  if [ -n "${1:-}" ]; then
    cp "$1/$file" "$stage/$file"
  else
    curl -fsSL "$source_url/$file" -o "$stage/$file"
  fi
  python3 -m json.tool "$stage/$file" >/dev/null
done
mv "$stage"/*.json "$destination/"
