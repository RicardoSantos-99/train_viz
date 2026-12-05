defmodule TreinoViz.Kino.ConfusaoTest do
  use ExUnit.Case, async: true
  alias TreinoViz.Kino.Confusao

  defp densa(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "classes a partir de índices, {n, 1} e one-hot" do
    assert Confusao.classes(Nx.tensor([0, 2, 1])) |> Nx.to_list() == [0, 2, 1]
    assert Confusao.classes(Nx.tensor([[0.0], [1.0]])) |> Nx.to_list() == [0, 1]

    assert Confusao.classes(Nx.tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]])) |> Nx.to_list() ==
             [2, 0, 1]
  end

  test "binário recebe eventos de época" do
    modelo =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :relu)
      |> Axon.dense(1, activation: :sigmoid)

    x = Nx.iota({8, 2}, type: :f32)
    y = Nx.iota({8, 1}) |> Nx.remainder(2)
    w = Confusao.new(modelo, x, y, id: :teste_confusao, classes: ["não", "sim"])

    TreinoViz.emitir(%{}, %{
      tipo: :epoca,
      epoca: 0,
      params: %{"dense_0" => densa(2, 3), "dense_1" => densa(3, 1)}
    })

    assert Process.alive?(w.pid)
    TreinoViz.parar(:teste_confusao)
  end

  test "várias classes com one-hot" do
    modelo = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :softmax)
    x = Nx.iota({6, 3}, type: :f32)
    y = Nx.equal(Nx.new_axis(Nx.tensor([0, 1, 2, 0, 1, 2]), 1), Nx.iota({1, 3}))
    w = Confusao.new(modelo, x, y, id: :teste_confusao_multi, max_amostras: 4)
    assert Process.alive?(w.pid)
    TreinoViz.parar(:teste_confusao_multi)
  end

  test "valida a forma de x" do
    modelo = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/forma/, fn ->
      Confusao.new(modelo, Nx.iota({2, 3}), Nx.tensor([0, 1]), id: :t)
    end
  end
end
