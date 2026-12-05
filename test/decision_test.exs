defmodule TrainViz.Kino.DecisionTest do
  use ExUnit.Case, async: true
  alias TrainViz.Kino.Decision

  defp dense(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "binary with {n, 1} labels receives epoch events" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    x = Nx.iota({10, 2}, type: :f32)
    y = Nx.iota({10, 1}) |> Nx.remainder(2)
    w = Decision.new(model, x, y, id: :test_decision, classes: ["no", "yes"])

    TrainViz.emit(%{}, %{
      type: :epoch,
      epoch: 0,
      params: %{"dense_0" => dense(2, 3), "dense_1" => dense(3, 1)}
    })

    assert Process.alive?(w.pid)
    TrainViz.stop(:test_decision)
  end

  test "several classes with one-hot and three inputs" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :softmax)
    x = Nx.iota({6, 3}, type: :f32)
    y = Nx.equal(Nx.new_axis(Nx.tensor([0, 1, 2, 0, 1, 2]), 1), Nx.iota({1, 3}))
    w = Decision.new(model, x, y, id: :test_decision_multi, axes: {0, 2})
    assert Process.alive?(w.pid)
    TrainViz.stop(:test_decision_multi)
  end

  test "validates the shape of x and the axes" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
    y = Nx.tensor([0, 1])

    assert_raise ArgumentError, ~r/shape/, fn ->
      Decision.new(model, Nx.iota({2, 3}), y, id: :t)
    end

    assert_raise ArgumentError, ~r/:axes/, fn ->
      Decision.new(model, Nx.iota({2, 2}), y, id: :t, axes: {0, 2})
    end

    one = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/2 inputs/, fn ->
      Decision.new(one, Nx.iota({2, 1}), y, id: :t)
    end
  end
end
