#!/bin/sh
# TrainViz compiles, without a warning, with none of its optional dependencies (Axon,
# Kino): what a script that reads recordings may hold; and with Kino but not Axon: what a
# notebook with a Python training holds (notebooks/python.livemd). Builds a throwaway
# project that depends on this checkout.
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
# A loss spike as a training in Python sends it, taken apart already: read without Axon.
spike='e = fn r, s -> %{row: r, index: 10 + r, loss: s * 9, share: s, norm: s, target: 1.0, prediction: 2.0, input: []} end
spike = %{step: 30, epoch: 0, loss: 9.0, median: 1.0, ratio: 9.0,
  flight: %{index: 3, explained: %{n: 4, examples: [e.(0, 0.1), e.(1, 0.8), e.(2, 0.05), e.(3, 0.05)], median_loss: 0.9, layers: []}}}
true = TrainViz.Flight.explain(spike).text =~ "example 11 alone 80%"'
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
mix run -e "$spike" > /dev/null
echo "TrainViz compiles and runs without Axon and Kino"

cat > "$dir/mix.exs" <<EOF
defmodule Bare.MixProject do
  use Mix.Project
  def project do
    [app: :bare, version: "0.1.0",
     deps: [{:train_viz, path: "$root"}, {:kino_vega_lite, "~> 0.1"}]]
  end
end
EOF
mix deps.get > /dev/null
mix deps.compile > /dev/null 2>&1 || true
if ! out=$(mix deps.compile train_viz --force 2>&1); then
  echo "$out"
  exit 1
fi
if echo "$out" | grep -q "warning:"; then
  echo "$out"
  echo "TrainViz compiles with warnings with Kino and without Axon"
  exit 1
fi
mix run -e 'true = Code.ensure_loaded?(TrainViz.Kino.WhatIf) and not Code.ensure_loaded?(Axon)' > /dev/null
mix run -e "$spike"'
true = Code.ensure_loaded?(TrainViz.Kino.Flight)
try do
  TrainViz.Kino.Flight.new(model: :m, loss: :l)
rescue
  e in ArgumentError -> true = e.message =~ "needs Axon"
end' > /dev/null
echo "TrainViz compiles and runs with Kino, without Axon"
