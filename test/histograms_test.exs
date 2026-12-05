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
end
