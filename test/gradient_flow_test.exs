defmodule TrainViz.Kino.GradientFlowTest do
  use ExUnit.Case, async: false
  import Kino.Test

  alias TrainViz.Linalg

  setup :configure_livebook_bridge

  defp layer(k), do: %{"kernel" => Nx.tensor(k, type: :f32), "bias" => Nx.tensor([0.0])}

  test "gradient norms and update ratios per layer, input side first" do
    widget = TrainViz.Kino.GradientFlow.new(id: :flow_basic)
    data = connect(widget)
    assert data.rows == []

    p0 = %{"dense_1" => layer([[2.0]]), "dense_0" => layer([[1.0, 1.0]])}
    p1 = %{"dense_1" => layer([[2.0]]), "dense_0" => layer([[1.0, 2.0]])}
    grads = %{"dense_0" => layer([[3.0, 4.0]]), "dense_1" => layer([[1.0e-9]])}

    TrainViz.emit(%{}, %{type: :start, params: p0})
    assert_broadcast_event(widget, "reset", %{rows: [], columns: []})

    TrainViz.emit(%{}, %{type: :epoch, epoch: 1, params: p1, gradients: grads})
    assert_broadcast_event(widget, "reset", %{rows: rows, columns: [column]})
    assert Enum.map(rows, & &1.name) == ["dense_0", "dense_1"]
    assert [g0, g1] = column.gradient
    assert_in_delta g0, 5.0, 1.0e-6
    assert_in_delta g1, 1.0e-9, 1.0e-12
    assert [u0, u1] = column.update
    assert_in_delta u0, 1.0 / :math.sqrt(5.0), 1.0e-6
    assert u1 == +0.0

    # Later epochs come one column at a time; without gradients that view is nil.
    TrainViz.emit(%{}, %{type: :epoch, epoch: 2, params: p0})
    assert_broadcast_event(widget, "column", %{epoch: 2, gradient: nil, update: [u, +0.0]})
    assert_in_delta u, 1.0 / :math.sqrt(2.0), 1.0e-6

    assert %{columns: [_, _]} = connect(widget)
  end

  test "non-finite gradients are marked, and deep models are grouped into blocks" do
    widget = TrainViz.Kino.GradientFlow.new(id: :flow_blocks)
    connect(widget)

    params =
      for i <- 0..19, into: %{} do
        {"block_#{div(i, 4)}_dense_#{i}", layer([[i + 1.0]])}
      end

    grads = Map.put(params, "block_0_dense_0", layer([[:nan]]))

    TrainViz.emit(%{}, %{type: :epoch, epoch: 1, params: params, gradients: grads})
    assert_broadcast_event(widget, "reset", %{rows: rows, columns: [column]})
    assert length(rows) < 20
    assert Enum.sum(Enum.map(rows, & &1.members)) == 20
    assert hd(column.gradient) == "nan"

    # The norm of a block combines its layers: √(Σ‖g‖²).
    names = params |> TrainViz.Topology.kernel_layers() |> Enum.map(&elem(&1, 0))
    groups = TrainViz.Blocks.group(names)
    assert Enum.map(groups, &elem(&1, 0)) == Enum.map(rows, & &1.name)

    for {{_, members}, g} <- Enum.zip(groups, column.gradient), is_number(g) do
      norms = Enum.map(members, &Linalg.norm(params[&1]["kernel"]))
      assert_in_delta g, norms |> Enum.map(&(&1 * &1)) |> Enum.sum() |> :math.sqrt(), 1.0e-4
    end
  end

  test "a deep sigmoid network: the gradient fades toward the input" do
    model =
      Enum.reduce(1..6, Axon.input("x", shape: {nil, 4}), fn _, acc ->
        Axon.dense(acc, 16, activation: :sigmoid)
      end)
      |> Axon.dense(1, activation: :sigmoid)

    key = Nx.Random.key(1)
    {x, key} = Nx.Random.normal(key, shape: {64, 4})
    {noise, _} = Nx.Random.uniform(key, shape: {64, 1})
    y = Nx.greater(noise, 0.5)

    widget = TrainViz.Kino.GradientFlow.new(model, id: :flow_deep)
    connect(widget)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.sgd(learning_rate: 0.1))
    |> TrainViz.Axon.attach(
      model: model,
      loss: :binary_cross_entropy,
      gradients: {x[0..31], y[0..31]}
    )
    |> Axon.Loop.run(
      Stream.repeatedly(fn -> {x, y} end) |> Stream.take(4),
      Axon.ModelState.empty(),
      epochs: 2
    )

    assert_broadcast_event(widget, "reset", %{rows: rows, columns: [first]}, 5_000)
    assert length(rows) == 7
    assert hd(rows).name == "dense_0"
    assert_broadcast_event(widget, "column", %{epoch: _, update: update}, 5_000)
    assert Enum.all?(update, &(is_number(&1) and &1 > 0))

    [input_side | _] = first.gradient
    assert input_side < List.last(first.gradient) / 10
  end
end
