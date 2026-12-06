defmodule TrainViz.Kino.ConfusionTest do
  use ExUnit.Case, async: true
  alias TrainViz.Kino.Confusion

  defp dense(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "classes from indices, {n, 1} and one-hot; anything else is refused" do
    labels = &TrainViz.Examples.labels!/1
    assert labels.(Nx.tensor([0, 2, 1])) == [0, 2, 1]
    assert labels.(Nx.tensor([[0.0], [1.0]])) == [0, 1]
    assert labels.(Nx.tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]])) == [2, 0, 1]
    assert labels.(Nx.iota({30})) == Enum.to_list(0..29)

    assert_raise ArgumentError, ~r/needs class labels.*0.5/, fn ->
      labels.(Nx.tensor([0.5, 1.0]))
    end

    assert_raise ArgumentError, ~r/needs class labels/, fn -> labels.(Nx.tensor([-1, 1])) end

    assert_raise ArgumentError, ~r/needs class labels.*:nan/, fn ->
      labels.(Nx.tensor([:nan, 1.0]))
    end
  end

  test "binary widget receives epoch events" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :relu)
      |> Axon.dense(1, activation: :sigmoid)

    x = Nx.iota({8, 2}, type: :f32)
    y = Nx.iota({8, 1}) |> Nx.remainder(2)
    w = Confusion.new(model, x, y, id: :test_confusion, classes: ["no", "yes"])

    TrainViz.emit(%{}, %{
      type: :epoch,
      epoch: 0,
      params: %{"dense_0" => dense(2, 3), "dense_1" => dense(3, 1)}
    })

    assert Process.alive?(w.pid)
    TrainViz.stop(:test_confusion)
  end

  test "several classes with one-hot" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :softmax)
    x = Nx.iota({6, 3}, type: :f32)
    y = Nx.equal(Nx.new_axis(Nx.tensor([0, 1, 2, 0, 1, 2]), 1), Nx.iota({1, 3}))
    w = Confusion.new(model, x, y, id: :test_confusion_multi, max_samples: 4)
    assert Process.alive?(w.pid)
    TrainViz.stop(:test_confusion_multi)
  end

  test "validates the shape of x" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/shape/, fn ->
      Confusion.new(model, Nx.iota({2, 3}), Nx.tensor([0, 1]), id: :t)
    end
  end
end
