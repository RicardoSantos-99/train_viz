#!/bin/sh
# Checks that every widget's JavaScript parses and that its imports resolve, with Node.
# The assets are ES modules served by Kino; Node needs them as .mjs to load them.
# Usage: sh scripts/check_js.sh
set -e
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
for f in lib/train_viz/kino/*.js; do
  name=$(basename "$f" .js)
  sed 's#"\./\([a-z0-9_]*\)\.js"#"./\1.mjs"#' "$f" > "$dir/$name.mjs"
done
for f in "$dir"/*.mjs; do
  node --check "$f"
  node -e "import(process.argv[1]).catch(e => { console.error(process.argv[1], e.message); process.exit(1) })" "$f"
done
echo "$(ls "$dir" | wc -l | tr -d ' ') JavaScript modules OK"
