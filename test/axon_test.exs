defmodule TreinoViz.AxonTest do
  use ExUnit.Case, async: false

  setup do
    pai = self()
    TreinoViz.ouvir(:teste_axon, fn m, meta -> send(pai, {:evento, m, meta}) end)
    on_exit(fn -> TreinoViz.parar(:teste_axon) end)
  end

  test "emite gradientes e o nome da execução no fim de cada época" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.4, 0.8], [0.9, 0.1]])
    y = Nx.tensor([[1.0], [0.0], [1.0], [0.0]])

    modelo =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :relu)
      |> Axon.dense(1, activation: :sigmoid)

    modelo
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0)
    |> TreinoViz.Axon.anexar(
      a_cada: 1,
      execucao: :teste,
      hiperparametros: [taxa: 0.01],
      gradientes: [modelo: modelo, perda: :binary_cross_entropy, amostra: {x, y}]
    )
    |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 2)

    assert_received {:evento, _, %{tipo: :passo, hiperparametros: %{taxa: 0.01}}}

    assert_received {:evento, _,
                     %{tipo: :epoca, execucao: :teste, gradientes: g, params: p} = meta}

    assert meta.hiperparametros == %{taxa: 0.01}
    assert Map.keys(g) == Map.keys(p)
    assert Nx.shape(g["dense_0"]["kernel"]) == {2, 3}
  end

  test "ouvinte com filtro ignora outras execuções" do
    pai = self()

    TreinoViz.ouvir(:teste_filtro, fn _, meta -> send(pai, {:filtrado, meta.execucao}) end,
      execucao: :a
    )

    TreinoViz.emitir(%{}, %{tipo: :passo, execucao: :b})
    TreinoViz.emitir(%{}, %{tipo: :passo, execucao: :a})
    assert_received {:filtrado, :a}
    refute_received {:filtrado, :b}
    TreinoViz.parar(:teste_filtro)
  end
end
