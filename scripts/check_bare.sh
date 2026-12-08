#!/bin/sh
# TrainViz compiles, without a warning, with none of its optional dependencies (Axon,
# Kino): what a script that reads recordings, or a notebook with a Python training, may
# hold. Builds a throwaway project that depends on this checkout.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir -p "$dir/lib"
cat > "$dir/mix.exs" <<EOF
defmodule Bare.MixProject do
  use Mix.Project
  def project, do: [app: :bare, version: "0.1.0", deps: [{:train_viz, path: "$root"}]]
end
EOF
cd "$dir"
mix deps.get > /dev/null
mix deps.compile > /dev/null 2>&1 || true
if ! out=$(mix deps.compile train_viz --force 2>&1); then
  echo "$out"
  exit 1
fi
if echo "$out" | grep -q "warning:"; then
  echo "$out"
  echo "TrainViz compiles with warnings without its optional dependencies"
  exit 1
fi
mix run -e 'true = is_pid(TrainViz.Python.listen(path: false))' > /dev/null
echo "TrainViz compiles and runs without Axon and Kino"
