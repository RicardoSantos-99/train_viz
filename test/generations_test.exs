defmodule TrainViz.Kino.GenerationsTest do
  use ExUnit.Case, async: false
  alias TrainViz.Kino.Generations

  test "summary computes quartiles and samples large populations" do
    r = Generations.summary(%{generation: 2, fitness: Enum.map(0..999, &(&1 / 1.0))})
    assert r.g == 2 and r.n == 1000
    assert r.best == 999.0 and r.worst == 0.0
    assert_in_delta r.mean, 499.5, 1.0e-9
    assert r.q1 == 250.0 and r.median == 500.0 and r.q3 == 749.0
    assert length(r.points) == 200
    assert hd(r.points) == 0.0 and List.last(r.points) == 999.0
    assert r.div == nil
  end

  test "widget receives generations without crashing" do
    w = Generations.new(id: :test_generations, range: {0, 1})

    for g <- 0..4 do
      TrainViz.Genetic.generation(g, Enum.map(1..30, &(&1 / 30 * g / 4)),
        population: Nx.iota({30, 5})
      )
    end

    assert Process.alive?(w.pid)

    assert :telemetry.list_handlers([:train_viz, :event])
           |> Enum.any?(&(&1.id == :test_generations))

    TrainViz.stop(:test_generations)

    assert_raise ArgumentError, ~r/:range/, fn -> Generations.new(id: :t, range: {1, 0}) end
  end
end
