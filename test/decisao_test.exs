defmodule TreinoViz.Kino.DecisaoTest do
  use ExUnit.Case, async: true
  alias TreinoViz.Kino.Decisao

  defp densa(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "binário com rótulos {n, 1} recebe eventos de época" do
    modelo =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    x = Nx.iota({10, 2}, type: :f32)
    y = Nx.iota({10, 1}) |> Nx.remainder(2)
    w = Decisao.new(modelo, x, y, id: :teste_decisao, classes: ["não", "sim"])

    TreinoViz.emitir(%{}, %{
      tipo: :epoca,
      epoca: 0,
      params: %{"dense_0" => densa(2, 3), "dense_1" => densa(3, 1)}
    })

    assert Process.alive?(w.pid)
    TreinoViz.parar(:teste_decisao)
  end

  test "várias classes com one-hot e três entradas" do
    modelo = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :softmax)
    x = Nx.iota({6, 3}, type: :f32)
    y = Nx.equal(Nx.new_axis(Nx.tensor([0, 1, 2, 0, 1, 2]), 1), Nx.iota({1, 3}))
    w = Decisao.new(modelo, x, y, id: :teste_decisao_multi, eixos: {0, 2})
    assert Process.alive?(w.pid)
    TreinoViz.parar(:teste_decisao_multi)
  end

  test "valida forma de x e eixos" do
    modelo = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
    y = Nx.tensor([0, 1])

    assert_raise ArgumentError, ~r/forma/, fn ->
      Decisao.new(modelo, Nx.iota({2, 3}), y, id: :t)
    end

    assert_raise ArgumentError, ~r/:eixos/, fn ->
      Decisao.new(modelo, Nx.iota({2, 2}), y, id: :t, eixos: {0, 2})
    end

    um = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/2 entradas/, fn ->
      Decisao.new(um, Nx.iota({2, 1}), y, id: :t)
    end
  end
end
