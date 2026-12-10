defmodule Tycho.RegressionTest do
  use ExUnit.Case, async: false

  alias Tycho.Regression

  test "metrics" do
    m = Regression.metrics([1.0, 2.0, 4.0], [1.0, 3.0, 3.0])
    assert m.n == 3
    assert_in_delta m.mse, 2 / 3, 1.0e-9
    assert_in_delta m.rmse, :math.sqrt(2 / 3), 1.0e-9
    assert_in_delta m.mae, 2 / 3, 1.0e-9
    assert_in_delta m.bias, 0.0, 1.0e-9
    assert m.max_error == 1.0
    # Variance of the targets: 8/9 per row, 8/3 in all; squared error 2.
    assert_in_delta m.r2, 1 - 2 / (8 / 3), 1.0e-9

    assert Regression.metrics([:nan, 1.0], [1.0, 1.0]).rmse == nil
    assert Regression.metrics([1.0, 1.0], [2.0, 2.0]).r2 == nil
  end

  test "the worst examples and those whose error grew" do
    targets = [0.0, 1.0, 2.0, 3.0]
    indices = [10, 20, 30, 40]

    # Row 20 is fit at epoch 1, then drifts away; row 40 is never fit.
    epochs = [
      [0.5, 0.0, 2.0, 0.0],
      [0.1, 1.0, 2.0, 0.5],
      [0.0, 2.5, 2.0, 1.0]
    ]

    observations =
      epochs
      |> Enum.with_index()
      |> Enum.map(fn {p, e} -> p |> Regression.observe(targets) |> Map.put(:epoch, e) end)

    result = Regression.analyze(observations, targets, indices)
    assert result.epochs == [0, 1, 2]
    assert [%{epoch: 0}, %{epoch: 1}, %{epoch: 2, rmse: _}] = result.metrics
    assert result.worst |> Enum.take(2) == [40, 20]
    assert result.growing == [20] and result.growing_count == 1

    e = Enum.find(result.examples, &(&1.index == 20))
    assert e.best_error == 0.0 and e.best_epoch == 1 and e.growth == 1.5
    assert e.residual == 1.5 and e.history == [0.0, 1.0, 2.5]
    assert [%{"index" => 40} | _] = Regression.rows(result)
  end

  test "a target that inverse: makes infinite says why" do
    y = Nx.tensor([1.0, 500.0])
    assert Regression.targets!(y) == [1.0, 500.0]

    assert_raise ArgumentError, ~r/after inverse:/, fn ->
      Regression.targets!(y, inverse: &Nx.exp/1)
    end
  end

  test "follows an Axon training; output and inverse" do
    key = Nx.Random.key(3)
    {x, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {200, 2})
    {noise, _} = Nx.Random.normal(key, 0.0, 0.05, shape: {200})
    y = x |> Nx.dot(Nx.tensor([2.0, -1.0])) |> Nx.add(0.5) |> Nx.add(noise)
    # The target in the second column, scaled by 10 for training.
    y2 = Nx.stack([Nx.broadcast(0.0, {200}), Nx.divide(y, 10)], axis: 1)

    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2)

    tracker =
      Regression.track(model, x, y2,
        samples: 100,
        output: 1,
        inverse: &Nx.multiply(&1, 10),
        id: :regression_test
      )

    data = Stream.zip(Nx.to_batched(x, 20), Nx.to_batched(y2, 20))

    model
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.05),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "reg")
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 8)

    result = Regression.result(tracker)
    Regression.stop(tracker)

    assert length(result.epochs) == 8
    assert length(result.examples) == 100
    first = hd(result.metrics)
    last = List.last(result.metrics)
    assert last.rmse < first.rmse
    assert last.r2 > 0.9
    # In the target's own units: y spans about -3..3.5.
    assert Enum.max(Enum.map(result.examples, & &1.target)) > 2
    assert hd(result.examples).index == 0

    assert_raise ArgumentError, ~r/has 2 columns, there is no output 2/, fn ->
      Regression.track(model, x, y2, output: 2)
    end

    assert_raise ArgumentError, ~r/unknown option/, fn ->
      Regression.track(model, x, y, colour: 1)
    end
  end
end

defmodule Tycho.Kino.RegressionTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "draws the predictions epoch by epoch, and follows selections" do
    x = Nx.iota({50, 1}, type: :f32) |> Nx.divide(50)
    y = x |> Nx.multiply(3) |> Nx.reshape({50})
    model = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1)

    widget =
      Tycho.Kino.Regression.new(model, x, y,
        features: ["size"],
        target: "price",
        id: :regression_widget
      )

    data = connect(widget)
    assert data.n == 50 and data.target == "price" and data.features == ["size"]
    assert length(hd(data.inputs)) == 50 and data.epochs == []

    model
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "regw")
    |> Axon.Loop.run(
      Stream.zip(Nx.to_batched(x, 10), Nx.to_batched(Nx.new_axis(y, 1), 10)),
      Axon.ModelState.empty(),
      epochs: 3
    )

    assert_broadcast_event(
      widget,
      "update",
      %{epochs: [_ | _], analysis: %{worst: [_ | _]}},
      2000
    )

    Process.sleep(300)
    data = connect(widget)
    assert [%{epoch: 0, predictions: p, metrics: %{rmse: _}} | _] = data.epochs
    assert length(data.epochs) == 3 and length(p) == 50
    assert %{i: _, row: _, best_epoch: _} = hd(data.analysis.worst)

    # A row picked in another widget on the same x.
    Tycho.Selection.publish(Tycho.Selection.link(x, []), 7, self())
    assert_broadcast_event(widget, "select", %{row: 7}, 1000)

    Tycho.stop(:regression_widget)
  end
end
