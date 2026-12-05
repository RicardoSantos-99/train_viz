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
      gradients: [model: model, loss: :binary_cross_entropy, sample: {x, y}]
    )
    |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 2)

    assert_received {:event, _, %{type: :step, hyperparams: %{lr: 0.01}}}
    assert_received {:event, _, %{type: :epoch, run: :test, gradients: g, params: p} = meta}

    assert meta.hyperparams == %{lr: 0.01}
    assert Map.keys(g) == Map.keys(p)
    assert Nx.shape(g["dense_0"]["kernel"]) == {2, 3}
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
end
