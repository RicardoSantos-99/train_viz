defmodule Tycho.DoctestTest do
  use ExUnit.Case, async: false

  doctest Tycho
  doctest Tycho.Architecture
  doctest Tycho.Blocks
  doctest Tycho.Control
  doctest Tycho.Genetic
  doctest Tycho.Runs
  doctest Tycho.Search
  doctest Tycho.Threshold
  doctest Tycho.Topology
end
