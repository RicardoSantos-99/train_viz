defmodule TreinoViz.Kino.HistogramasTest do
  use ExUnit.Case, async: false
  alias TreinoViz.Kino.Histogramas

  defp densa(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "com modelo e amostras recebe épocas com gradientes" do
    modelo = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :relu) |> Axon.dense(1)
    w = Histogramas.new(modelo, amostras: Nx.iota({5, 2}, type: :f32), id: :teste_hist)
    params = %{"dense_0" => densa(2, 3), "dense_1" => densa(3, 1)}
    TreinoViz.emitir(%{}, %{tipo: :epoca, epoca: 0, params: params, gradientes: params})
    assert Process.alive?(w.pid)
    TreinoViz.parar(:teste_hist)
  end

  test "sem modelo e validação das amostras" do
    w = Histogramas.new(id: :teste_hist_sem)
    TreinoViz.emitir(%{}, %{tipo: :epoca, epoca: 0, params: %{"a" => densa(2, 2)}})
    assert Process.alive?(w.pid)
    TreinoViz.parar(:teste_hist_sem)

    modelo = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/2 colunas/, fn ->
      Histogramas.new(modelo, amostras: Nx.iota({3, 3}), id: :t)
    end
  end
end
