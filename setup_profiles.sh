#!/bin/bash
# Use the CLI checkout for a release, or fetch a matched pair for standalone use.
set -eu
destination="$(dirname "$0")/src"
revision=4363c7834ac17b8372ac42449024ef277d0be556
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
