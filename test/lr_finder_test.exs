defmodule Tycho.LRFinderTest do
  use ExUnit.Case, async: false
  alias Tycho.LRFinder

  test "suggest takes the rate of the lowest loss, with a margin" do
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
    assert r.suggestion == r.min_loss and r.clear

    assert %{suggestion: nil, steepest: nil, clear: false} = LRFinder.suggest([])
    assert %{clear: false} = LRFinder.suggest([%{lr: 0.1, smooth: 1.0}])
  end

  # The loss of a batch around 1, with the noise of the batches.
  defp noisy(n, fall) do
    {z, _} = Nx.Random.normal(Nx.Random.key(3), 0.0, 0.1, shape: {n})

    for {e, i} <- Enum.with_index(Nx.to_flat_list(z)) do
      x = -6 + 7 * i / (n - 1)
      %{lr: :math.pow(10, x), loss: 1.0 + e - fall.(x)}
    end
    |> Enum.map(&Map.put(&1, :smooth, &1.loss))
  end

  test "a loss that goes below zero does not stop the test" do
    {x, _} = Nx.Random.normal(Nx.Random.key(2), shape: {64, 3})
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(1)
    # Minus how far the answers reach: from about 0 to far below.
    loss = fn _y, p -> Nx.mean(Nx.negate(Nx.tanh(p))) end
    data = Stream.zip(Nx.to_batched(x, 16), Nx.to_batched(x, 16))
    r = LRFinder.run(model, data, loss: loss, steps: 40, max: 1.0)
    assert length(r.points) == 40
    # (The smoothed one can still be on its way there: the weights start anywhere.)
    assert List.last(r.points).loss < 0
  end

  test "the noise from batch to batch is no fall, and does not move the suggestion" do
    refute LRFinder.suggest(noisy(100, fn _ -> 0.0 end)).clear

    # It falls from 1.0e-3 on, and is the lowest at 0.1.
    r = LRFinder.suggest(noisy(100, fn x -> if x < -3, do: 0.0, else: 0.8 - (x + 1) ** 2 / 5 end))
    assert r.clear
    assert_in_delta :math.log10(r.suggestion), -2, 0.4
    assert_in_delta :math.log10(r.steepest), -2.5, 0.8
  end

  test "runs on a real model, emits events and stops when the loss explodes" do
    parent = self()
    Tycho.listen(:test_lr, fn m, meta -> send(parent, {meta.type, m, meta}) end)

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

    Tycho.stop(:test_lr)
  end

  test "the chart marks the suggestion, or says that the loss did not fall" do
    marks = &Tycho.Kino.LRFinder.marks/1
    assert [%{lr: 0.01, label: "suggested 1.0e-02"}] = marks.(%{suggestion: 0.01, clear: true})
    assert [%{lr: 0.01, label: label}] = marks.(%{suggestion: 0.01, clear: false})
    assert label =~ "no clear fall"
    assert marks.(%{suggestion: nil, clear: false}) == []
  end

  test "the chart widget takes the events" do
    chart = Tycho.Kino.LRFinder.new(id: :test_lr_chart)
    Tycho.emit(%{}, %{type: :lr_range_start})
    Tycho.emit(%{"lr" => 0.1, "loss" => 1.0, "smooth" => 1.0}, %{type: :lr_range})
    Tycho.emit(%{}, %{type: :lr_range_done, result: %{suggestion: 0.01, min_loss: 0.002}})
    assert %Kino.JS.Live{} = chart
    Tycho.stop(:test_lr_chart)
  end
end
