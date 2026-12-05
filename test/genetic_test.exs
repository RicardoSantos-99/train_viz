defmodule TrainViz.GeneticTest do
  use ExUnit.Case, async: false
  alias TrainViz.{Genetic, Topology}

  setup do
    parent = self()
    TrainViz.listen(:test_genetic, fn m, meta -> send(parent, {:event, m, meta}) end)
    on_exit(fn -> TrainViz.stop(:test_genetic) end)
  end

  defp model do
    Axon.input("x", shape: {nil, 2})
    |> Axon.dense(4, activation: :tanh)
    |> Axon.dense(1, activation: :sigmoid)
  end

  test "size and to_params follow the kernel, bias order per layer" do
    assert Genetic.size(model()) == 2 * 4 + 4 + 4 * 1 + 1
    params = Genetic.to_params(Nx.iota({17}), model())

    assert Nx.to_list(params["dense_0"]["kernel"]) == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert Nx.to_list(params["dense_0"]["bias"]) == [8.0, 9.0, 10.0, 11.0]
    assert Nx.to_list(params["dense_1"]["kernel"]) == [[12.0], [13.0], [14.0], [15.0]]
    assert Nx.to_list(params["dense_1"]["bias"]) == [16.0]

    assert_raise ArgumentError, ~r/\{17\}/, fn -> Genetic.to_params(Nx.iota({5}), model()) end
  end

  test "predict matches Axon for every individual" do
    {pop, _} = Nx.Random.normal(Nx.Random.key(1), shape: {4, 17})
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.9, 0.8]])
    out = Genetic.predict(pop, model(), x)
    assert Nx.shape(out) == {4, 3, 1}
    {_, predict} = Axon.build(model())

    for i <- 0..3 do
      axon = predict.(Axon.ModelState.new(Genetic.to_params(pop[i], model())), x)
      assert Nx.to_number(Nx.reduce_max(Nx.abs(Nx.subtract(axon, out[i])))) < 1.0e-6
    end
  end

  test "topology without Axon, with softmax" do
    topo = Topology.new(3, [{5, :relu}, {3, :softmax}])
    assert Genetic.size(topo) == 3 * 5 + 5 + 5 * 3 + 3
    {pop, _} = Nx.Random.normal(Nx.Random.key(2), shape: {2, 38})
    sums = Genetic.predict(pop, topo, Nx.iota({4, 3}, type: :f32)) |> Nx.sum(axes: [2])
    assert Nx.all_close(sums, Nx.broadcast(1.0, {2, 4})) |> Nx.to_number() == 1
  end

  test "generation emits :generation, :step and :epoch with the best individual's weights" do
    pop = Nx.stack([Nx.broadcast(0.0, {17}), Nx.iota({17}, type: :f32), Nx.broadcast(1.0, {17})])

    :ok =
      Genetic.generation(3, [0.2, 0.9, 0.5],
        population: pop,
        topology: model(),
        run: :ga,
        hyperparams: [mutation: 0.1],
        metrics: %{"accuracy" => 0.75}
      )

    assert_received {:event, m,
                     %{type: :generation, generation: 3, fitness: [0.2, 0.9, 0.5]} = meta}

    assert_in_delta m["best"], 0.9, 1.0e-6
    assert_in_delta m["mean"], (0.2 + 0.9 + 0.5) / 3, 1.0e-6
    assert_in_delta m["worst"], 0.2, 1.0e-6
    assert m["accuracy"] == 0.75
    assert meta.run == :ga and meta.hyperparams == %{mutation: 0.1}
    assert meta.diversity > 0

    assert_received {:event, _, %{type: :step, step: 3}}
    assert_received {:event, _, %{type: :epoch, epoch: 3, params: params}}
    assert Nx.to_list(params["dense_1"]["bias"]) == [16.0]
  end

  test "without a topology there is no :epoch; population and fitness must match" do
    Genetic.generation(0, Nx.tensor([1.0, 2.0]))
    assert_received {:event, _, %{type: :generation, diversity: nil}}
    refute_received {:event, _, %{type: :epoch}}

    assert_raise ArgumentError, ~r/3 individuals/, fn ->
      Genetic.generation(0, [1.0, 2.0], population: Nx.iota({3, 4}))
    end
  end
end
