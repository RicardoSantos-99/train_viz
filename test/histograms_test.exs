defmodule TrainViz.Kino.HistogramsTest do
  use ExUnit.Case, async: false
  alias TrainViz.Kino.Histograms

  defp dense(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "with a model and samples, receives epochs with gradients" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :relu) |> Axon.dense(1)
    w = Histograms.new(model, samples: Nx.iota({5, 2}, type: :f32), id: :test_hist)
    params = %{"dense_0" => dense(2, 3), "dense_1" => dense(3, 1)}
    TrainViz.emit(%{}, %{type: :epoch, epoch: 0, params: params, gradients: params})
    assert Process.alive?(w.pid)
    TrainViz.stop(:test_hist)
  end

  test "without a model, and sample validation" do
    w = Histograms.new(id: :test_hist_no_model)
    TrainViz.emit(%{}, %{type: :epoch, epoch: 0, params: %{"a" => dense(2, 2)}})
    assert Process.alive?(w.pid)
    TrainViz.stop(:test_hist_no_model)

    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/2 columns/, fn ->
      Histograms.new(model, samples: Nx.iota({3, 3}), id: :t)
    end
  end

  test "summarize computes statistics on all values and samples at fixed positions" do
    t = Nx.iota({100, 50}, type: :f32)
    s = Histograms.summarize(t)

    assert s.n == 5000
    assert_in_delta s.mean, 2499.5, 1.0e-6
    assert s.absmax == 4999.0
    assert hd(s.pct) == 0.0 and List.last(s.pct) == 4999.0
    assert length(s.sample) <= 1024
    assert Enum.take(s.sample, 2) == [0.0, 5.0]
    assert s.change == nil

    s2 = Histograms.summarize(Nx.add(t, 1), t)
    assert s2.change > 0 and s2.change < 1.0e-3
    # a convolution kernel is just another tensor
    assert %{n: 54} = Histograms.summarize(Nx.iota({3, 3, 2, 3}))
  end

  test "activations find dead and saturated neurons" do
    topo = TrainViz.Topology.new(1, [{2, :relu}, {1, :sigmoid}])

    params = %{
      "dense_0" => %{"kernel" => Nx.tensor([[1.0, -1.0]]), "bias" => Nx.tensor([0.0, 0.0])},
      "dense_1" => %{"kernel" => Nx.tensor([[50.0], [0.0]]), "bias" => Nx.tensor([10.0])}
    }

    [relu, sig] = Histograms.activations(topo, params, Nx.tensor([[1.0], [2.0], [3.0]]))
    assert relu.dead == [1]
    assert relu.units == 2
    assert sig.saturated == [0]
    assert {sig.lo, sig.hi} == {0.0, 1.0}
  end

  test "snapshot orders layers, pairs gradients and keeps kernels for the next change" do
    params = %{
      "dense_1" => dense(3, 1),
      "dense_0" => dense(2, 3),
      "norm" => %{"gamma" => Nx.iota({3})}
    }

    assigns = %{topology: nil, samples: nil, previous: %{}}
    {snap, kernels} = Histograms.snapshot(4, params, params, assigns)

    assert snap.epoch == 4
    assert Enum.map(snap.layers, & &1.name) == ["dense_0", "dense_1"]
    assert hd(snap.layers).gradients.n == 6
    assert Map.keys(kernels) == ["dense_0", "dense_1"]

    {snap, _} = Histograms.snapshot(5, params, nil, %{assigns | previous: kernels})
    assert hd(snap.layers).weights.change == 0.0
    assert hd(snap.layers).gradients == nil
  end

  test "with many layers, a panel per block summarizes its kernels together" do
    params = for i <- 0..19, into: %{}, do: {"blocks.#{i}.dense", dense(2, 3)}
    assigns = %{topology: nil, samples: nil, previous: %{}, group: :auto}
    {snap, kernels} = Histograms.snapshot(0, params, params, assigns)

    assert length(snap.layers) <= 16
    first = hd(snap.layers)
    assert first.name == "blocks.0 … blocks.1"
    assert first.members == 2
    assert first.weights.n == 12 and first.gradients.n == 12
    assert first.activation == nil

    {snap, _} = Histograms.snapshot(1, params, nil, %{assigns | previous: kernels})
    assert hd(snap.layers).weights.change == 0.0

    {snap, _} = Histograms.snapshot(0, params, nil, %{assigns | group: false})
    assert length(snap.layers) == 20
    assert hd(snap.layers).members == 1
  end

  test "summarize a tensor with NaN does not crash" do
    s = Histograms.summarize(Nx.tensor([1.0, :nan, 3.0]), Nx.tensor([1.0, 2.0, 3.0]))
    assert s.n == 3
    assert s.mean == :nan
  end

  test "percentiles of a large tensor come from a strided subset" do
    s = Histograms.summarize(Nx.iota({3_000_000}, type: :f32))
    assert s.n == 3_000_000
    assert hd(s.pct) == 0.0 and List.last(s.pct) == 2_999_999.0
    assert_in_delta Enum.at(s.pct, 4), 1_500_000, 30
  end

  test "a convolutional model has weights but no activations" do
    model =
      Axon.input("img", shape: {nil, 4, 4, 1})
      |> Axon.conv(2, kernel_size: 2)
      |> Axon.flatten()
      |> Axon.dense(1)

    w = Histograms.new(model, samples: Nx.iota({2, 4, 4, 1}), id: :test_hist_conv)
    assert Process.alive?(w.pid)
    TrainViz.stop(:test_hist_conv)
  end
end
