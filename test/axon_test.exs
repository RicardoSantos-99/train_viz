defmodule TrainViz.AxonTest do
  use ExUnit.Case, async: false

  setup do
    parent = self()
    TrainViz.listen(:test_axon, fn m, meta -> send(parent, {:event, m, meta}) end)
    on_exit(fn -> TrainViz.stop(:test_axon) end)
  end

  test "emits gradients and the run name at the end of each epoch" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.4, 0.8], [0.9, 0.1]])
    y = Nx.tensor([[1.0], [0.0], [1.0], [0.0]])

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :relu)
      |> Axon.dense(1, activation: :sigmoid)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0)
    |> TrainViz.Axon.attach(
      every: 1,
      run: :test,
      hyperparams: [lr: 0.01],
      model: model,
      loss: :binary_cross_entropy,
      gradients: {x, y}
    )
    |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 2)

    # The start carries the initial weights (where a landscape path begins).
    assert_received {:event, _, %{type: :start, run: :test, params: initial}}
    assert Nx.shape(initial["dense_0"]["kernel"]) == {2, 3}

    assert_received {:event, _, %{type: :step, hyperparams: %{lr: 0.01}}}
    assert_received {:event, _, %{type: :epoch, run: :test, gradients: g, params: p} = meta}

    assert meta.hyperparams == %{lr: 0.01}
    assert Map.keys(g) == Map.keys(p)
    assert Nx.shape(g["dense_0"]["kernel"]) == {2, 3}
  end

  test "validation adds validation_loss and the training metrics to epoch events" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.4, 0.8], [0.9, 0.1]])
    y = Nx.tensor([[1.0], [0.0], [1.0], [0.0]])

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(4, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :adam, log: 0)
    |> Axon.Loop.metric(:accuracy)
    |> TrainViz.Axon.attach(
      every: 1,
      params: false,
      model: model,
      loss: :binary_cross_entropy,
      validation: [{x[0..1], y[0..1]}, {x[2..3], y[2..3]}]
    )
    |> Axon.Loop.early_stop("validation_loss", patience: 50)
    |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 3)

    assert_received {:event, m, %{type: :epoch, epoch: 0, step: _} = meta}
    refute Map.has_key?(meta, :params)
    assert is_float(m["validation_loss"]) and m["validation_loss"] > 0
    assert m["validation_accuracy"] in [0.0, 0.25, 0.5, 0.75, 1.0]
    assert Map.has_key?(m, "loss")
  end

  test "custom validation metrics and missing options" do
    assert [{"acc", _}, {"precision", _}] =
             TrainViz.Axon.metric_fns([{"acc", fn _, _ -> 1 end}, {:precision, []}], %{})

    assert [{"accuracy", _}] = TrainViz.Axon.metric_fns(:auto, %{"loss" => 0, "accuracy" => 1})

    assert_raise ArgumentError, ~r/:model/, fn ->
      TrainViz.Axon.attach(Axon.Loop.loop(fn _, s -> s end),
        validation: {Nx.iota({2, 1}), Nx.iota({2})}
      )
    end

    assert_raise ArgumentError, ~r/no :nope/, fn ->
      TrainViz.Axon.metric_fns([:nope], %{})
    end
  end

  test "a filtered listener ignores other runs" do
    parent = self()
    TrainViz.listen(:test_filter, fn _, meta -> send(parent, {:filtered, meta.run}) end, run: :a)

    TrainViz.emit(%{}, %{type: :step, run: :b})
    TrainViz.emit(%{}, %{type: :step, run: :a})
    assert_received {:filtered, :a}
    refute_received {:filtered, :b}
    TrainViz.stop(:test_filter)
  end

  test "reports the mean loss of each interval, not Axon's mean since the start" do
    key = make_ref()
    state = fn i, loss -> %{step_state: %{i: Nx.tensor(i), loss: Nx.tensor(loss)}} end

    # 5 batches averaging 0.6, then 5 more averaging 0.4: Axon says 0.5 at the end
    assert %{"loss" => a} = TrainViz.Axon.interval_loss(%{"loss" => 0.6}, state.(5, 0.6), key)
    assert_in_delta a, 0.6, 1.0e-6
    assert %{"loss" => b} = TrainViz.Axon.interval_loss(%{"loss" => 0.5}, state.(10, 0.5), key)
    assert_in_delta b, 0.4, 1.0e-6

    # without the trainer's step state, the metrics pass through
    assert TrainViz.Axon.interval_loss(%{"x" => 1}, %{step_state: %{}}, key) == %{"x" => 1}

    # A training that diverged: its NaN loss passes through, the training goes on.
    nan = %{"loss" => :nan}
    assert TrainViz.Axon.interval_loss(nan, state.(15, :nan), key) == nan
    assert %{"loss" => 0.3} = TrainViz.Axon.interval_loss(%{"loss" => 0.3}, state.(20, 0.3), key)
  end
end
