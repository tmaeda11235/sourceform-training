#!/bin/bash
# Use the CLI checkout for a release, or fetch its pinned settings for standalone use.
set -eu
destination="$(dirname "$0")/src"
revision=e5cd8af412337eff66fb56b0368de21af56adac3
source_url="https://raw.githubusercontent.com/tmaeda11235/sourceform-cli/$revision/src/voice"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
for file in canon_profile.json world_profile.json canon_revision.txt; do
  if [ -n "${1:-}" ]; then
    cp "$1/$file" "$stage/$file"
  else
    curl -fsSL "$source_url/$file" -o "$stage/$file"
  fi
  if [[ "$file" == *.json ]]; then
    python3 -m json.tool "$stage/$file" >/dev/null
  elif [[ $(wc -c < "$stage/$file") != 41 ]] || ! grep -Exq '[0-9a-f]{40}' "$stage/$file"; then
    echo "Expected a full Canon revision in $file" >&2
    exit 1
  fi
done
mv "$stage"/* "$destination/"
