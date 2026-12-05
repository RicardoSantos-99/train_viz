defmodule TrainViz.Kino.GraphTest do
  use ExUnit.Case, async: true
  alias TrainViz.Kino.Graph

  defp dense(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "sorts layers in natural order and skips what is not dense" do
    params = %{
      "dense_10" => dense(3, 1),
      "dense_2" => dense(4, 3),
      "dense_0" => dense(2, 4),
      "norm" => %{"gamma" => Nx.tensor([1.0])}
    }

    layers = Graph.layers(params)
    assert Enum.map(layers, & &1.name) == ["dense_0", "dense_2", "dense_10"]
    assert hd(layers).kernel == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert hd(layers).bias == [0.0, 1.0, 2.0, 3.0]
  end

  test "respects an explicit order" do
    params = %{"a" => dense(2, 2), "b" => dense(2, 1)}
    assert Enum.map(Graph.layers(params, ["b", "a"]), & &1.name) == ["b", "a"]
  end

  test "layer without bias" do
    params = %{"p" => %{"kernel" => Nx.iota({2, 1}, type: :f32)}}
    assert [%{bias: nil}] = Graph.layers(params)
  end

  test "widget receives epoch events without breaking" do
    widget = Graph.new(id: :test_graph)
    TrainViz.emit(%{}, %{type: :epoch, epoch: 0, params: %{"dense_0" => dense(2, 1)}})
    TrainViz.emit(%{loss: 1.0}, %{type: :step, step: 1})
    assert Process.alive?(widget.pid)
    TrainViz.stop(:test_graph)
  end

  test "widget from an Axon model, with samples" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :tanh) |> Axon.dense(1)
    x = Nx.iota({5, 2}, type: :f32)
    widget = Graph.new(model, id: :test_graph_model, samples: x, labels: Nx.iota({5, 1}))

    TrainViz.emit(%{}, %{
      type: :epoch,
      epoch: 0,
      params: %{"dense_0" => dense(2, 3), "dense_1" => dense(3, 1)}
    })

    assert Process.alive?(widget.pid)
    TrainViz.stop(:test_graph_model)
  end

  test "validates the style options" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    for a <- [:plot, :name, :both, false, true],
        e <- [:center, :border],
        shape <- [:circle, :square] do
      w = Graph.new(model, id: :test_style, activations: a, edges: e, thickness: 2, shape: shape)
      assert Process.alive?(w.pid)
    end

    assert_raise ArgumentError, ~r/:activations/, fn ->
      Graph.new(model, id: :test_style, activations: :bars)
    end

    assert_raise ArgumentError, ~r/:edges/, fn ->
      Graph.new(model, id: :test_style, edges: :middle)
    end

    assert_raise ArgumentError, ~r/:shape/, fn ->
      Graph.new(model, id: :test_style, shape: :hexagon)
    end

    TrainViz.stop(:test_style)
  end

  test "validates the heatmap options" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(2, activation: :relu) |> Axon.dense(1)
    w = Graph.new(model, id: :test_map, heatmaps: true, axes: {0, 2}, resolution: 16)
    assert Process.alive?(w.pid)

    assert_raise ArgumentError, ~r/out of the network's 3 inputs/, fn ->
      Graph.new(model, id: :test_map, heatmaps: true, axes: {0, 3})
    end

    assert_raise ArgumentError, ~r/:axes/, fn ->
      Graph.new(model, id: :test_map, axes: {1, 1})
    end

    TrainViz.stop(:test_map)
  end
end
