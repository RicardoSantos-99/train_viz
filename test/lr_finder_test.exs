defmodule TrainViz.LRFinderTest do
  use ExUnit.Case, async: false
  alias TrainViz.LRFinder

  test "suggest picks the steepest descent before the minimum" do
    lrs = for i <- 0..40, do: 1.0e-5 * :math.pow(10, i / 8)
    # flat, then a steep drop around 1e-3, a minimum near 1e-1, then explosion
    smooth = fn lr ->
      x = :math.log10(lr)

      cond do
        x < -3.5 -> 1.0
        x < -1 -> 1.0 - 0.36 * (x + 3.5)
        true -> 0.1 + (x + 1) ** 2
      end
    end

    points = for lr <- lrs, do: %{lr: lr, loss: smooth.(lr), smooth: smooth.(lr)}
    r = LRFinder.suggest(points)
    assert r.steepest > 1.0e-4 and r.steepest < 1.0e-1
    assert_in_delta :math.log10(r.min_loss), -2, 0.2
    assert r.suggestion == min(r.steepest, r.min_loss)

    assert %{suggestion: nil} = LRFinder.suggest([])
  end

  test "runs on a real model, emits events and stops when the loss explodes" do
    parent = self()
    TrainViz.listen(:test_lr, fn m, meta -> send(parent, {meta.type, m, meta}) end)

    {x, _} = Nx.Random.uniform(Nx.Random.key(0), -1.0, 1.0, shape: {256, 2})
    y = x[[.., 0]] |> Nx.greater(0) |> Nx.as_type(:f32) |> Nx.new_axis(1)

    data =
      Enum.zip(Nx.to_batched(x, 32) |> Enum.to_list(), Nx.to_batched(y, 32) |> Enum.to_list())

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(8, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    r =
      LRFinder.run(model, data,
        loss: :binary_cross_entropy,
        optimizer: :sgd,
        min: 1.0e-4,
        max: 100.0,
        steps: 60
      )

    assert length(r.points) in 11..60
    assert r.suggestion > 1.0e-4 and r.suggestion < 100.0
    assert Enum.all?(r.points, &(is_number(&1.loss) and is_number(&1.smooth)))
    assert_received {:lr_range_start, _, _}
    assert_received {:lr_range, %{"lr" => lr0}, _}
    assert_in_delta lr0, 1.0e-4, 1.0e-9
    assert_received {:lr_range_done, _, %{result: ^r}}

    TrainViz.stop(:test_lr)
  end

  test "the chart widget takes the events" do
    chart = TrainViz.Kino.lr_finder(id: :test_lr_chart)
    TrainViz.emit(%{}, %{type: :lr_range_start})
    TrainViz.emit(%{"lr" => 0.1, "loss" => 1.0, "smooth" => 1.0}, %{type: :lr_range})
    TrainViz.emit(%{}, %{type: :lr_range_done, result: %{suggestion: 0.01, min_loss: 0.002}})
    assert %Kino.JS.Live{} = chart
    TrainViz.stop(:test_lr_chart)
  end
end
