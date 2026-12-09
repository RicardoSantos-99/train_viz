defmodule TrainViz.DoctestTest do
  use ExUnit.Case, async: false

  doctest TrainViz
  doctest TrainViz.Architecture
  doctest TrainViz.Blocks
  doctest TrainViz.Control
  doctest TrainViz.Genetic
  doctest TrainViz.Runs
  doctest TrainViz.Search
  doctest TrainViz.Topology
end
