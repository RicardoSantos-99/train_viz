defmodule TreinoViz.GeneticoTest do
  use ExUnit.Case, async: false
  alias TreinoViz.{Genetico, Topologia}

  setup do
    pai = self()
    TreinoViz.ouvir(:teste_genetico, fn m, meta -> send(pai, {:evento, m, meta}) end)
    on_exit(fn -> TreinoViz.parar(:teste_genetico) end)
  end

  defp modelo do
    Axon.input("x", shape: {nil, 2})
    |> Axon.dense(4, activation: :tanh)
    |> Axon.dense(1, activation: :sigmoid)
  end

  test "tamanho e para_params seguem a ordem kernel, viés por camada" do
    assert Genetico.tamanho(modelo()) == 2 * 4 + 4 + 4 * 1 + 1
    params = Genetico.para_params(Nx.iota({17}), modelo())

    assert Nx.to_list(params["dense_0"]["kernel"]) == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert Nx.to_list(params["dense_0"]["bias"]) == [8.0, 9.0, 10.0, 11.0]
    assert Nx.to_list(params["dense_1"]["kernel"]) == [[12.0], [13.0], [14.0], [15.0]]
    assert Nx.to_list(params["dense_1"]["bias"]) == [16.0]

    assert_raise ArgumentError, ~r/\{17\}/, fn -> Genetico.para_params(Nx.iota({5}), modelo()) end
  end

  test "prever bate com o Axon para cada indivíduo" do
    {pop, _} = Nx.Random.normal(Nx.Random.key(1), shape: {4, 17})
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.9, 0.8]])
    saida = Genetico.prever(pop, modelo(), x)
    assert Nx.shape(saida) == {4, 3, 1}
    {_, prever} = Axon.build(modelo())

    for i <- 0..3 do
      axon = prever.(Axon.ModelState.new(Genetico.para_params(pop[i], modelo())), x)
      assert Nx.to_number(Nx.reduce_max(Nx.abs(Nx.subtract(axon, saida[i])))) < 1.0e-6
    end
  end

  test "topologia sem Axon, com softmax" do
    topo = Topologia.nova(3, [{5, :relu}, {3, :softmax}])
    assert Genetico.tamanho(topo) == 3 * 5 + 5 + 5 * 3 + 3
    {pop, _} = Nx.Random.normal(Nx.Random.key(2), shape: {2, 38})
    somas = Genetico.prever(pop, topo, Nx.iota({4, 3}, type: :f32)) |> Nx.sum(axes: [2])
    assert Nx.all_close(somas, Nx.broadcast(1.0, {2, 4})) |> Nx.to_number() == 1
  end

  test "geracao emite :geracao, :passo e :epoca com os pesos do melhor" do
    pop = Nx.stack([Nx.broadcast(0.0, {17}), Nx.iota({17}, type: :f32), Nx.broadcast(1.0, {17})])

    :ok =
      Genetico.geracao(3, [0.2, 0.9, 0.5],
        populacao: pop,
        topologia: modelo(),
        execucao: :ga,
        hiperparametros: [mutacao: 0.1],
        medidas: %{"acurácia" => 0.75}
      )

    assert_received {:evento, m, %{tipo: :geracao, geracao: 3, aptidoes: [0.2, 0.9, 0.5]} = meta}
    assert_in_delta m["melhor"], 0.9, 1.0e-6
    assert_in_delta m["media"], (0.2 + 0.9 + 0.5) / 3, 1.0e-6
    assert_in_delta m["pior"], 0.2, 1.0e-6
    assert m["acurácia"] == 0.75
    assert meta.execucao == :ga and meta.hiperparametros == %{mutacao: 0.1}
    assert meta.diversidade > 0

    assert_received {:evento, _, %{tipo: :passo, passo: 3}}
    assert_received {:evento, _, %{tipo: :epoca, epoca: 3, params: params}}
    assert Nx.to_list(params["dense_1"]["bias"]) == [16.0]
  end

  test "sem topologia não emite :epoca; população e aptidões precisam bater" do
    Genetico.geracao(0, Nx.tensor([1.0, 2.0]))
    assert_received {:evento, _, %{tipo: :geracao, diversidade: nil}}
    refute_received {:evento, _, %{tipo: :epoca}}

    assert_raise ArgumentError, ~r/3 indivíduos/, fn ->
      Genetico.geracao(0, [1.0, 2.0], populacao: Nx.iota({3, 4}))
    end
  end
end
