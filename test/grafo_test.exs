defmodule TreinoViz.Kino.GrafoTest do
  use ExUnit.Case, async: true
  alias TreinoViz.Kino.Grafo

  defp densa(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "ordena camadas em ordem natural e ignora o que não é densa" do
    params = %{
      "dense_10" => densa(3, 1),
      "dense_2" => densa(4, 3),
      "dense_0" => densa(2, 4),
      "norm" => %{"gamma" => Nx.tensor([1.0])}
    }

    camadas = Grafo.camadas(params)
    assert Enum.map(camadas, & &1.nome) == ["dense_0", "dense_2", "dense_10"]
    assert hd(camadas).kernel == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert hd(camadas).bias == [0.0, 1.0, 2.0, 3.0]
  end

  test "respeita a ordem explícita" do
    params = %{"a" => densa(2, 2), "b" => densa(2, 1)}
    assert Enum.map(Grafo.camadas(params, ["b", "a"]), & &1.nome) == ["b", "a"]
  end

  test "camada sem viés" do
    params = %{"p" => %{"kernel" => Nx.iota({2, 1}, type: :f32)}}
    assert [%{bias: nil}] = Grafo.camadas(params)
  end

  test "widget recebe eventos de época sem quebrar" do
    widget = Grafo.new(id: :teste_grafo)
    TreinoViz.emitir(%{}, %{tipo: :epoca, epoca: 0, params: %{"dense_0" => densa(2, 1)}})
    TreinoViz.emitir(%{loss: 1.0}, %{tipo: :passo, passo: 1})
    assert Process.alive?(widget.pid)
    TreinoViz.parar(:teste_grafo)
  end

  test "widget a partir de um modelo Axon, com amostras" do
    modelo = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :tanh) |> Axon.dense(1)
    x = Nx.iota({5, 2}, type: :f32)
    widget = Grafo.new(modelo, id: :teste_grafo_modelo, amostras: x, rotulos: Nx.iota({5, 1}))

    TreinoViz.emitir(%{}, %{
      tipo: :epoca,
      epoca: 0,
      params: %{"dense_0" => densa(2, 3), "dense_1" => densa(3, 1)}
    })

    assert Process.alive?(widget.pid)
    TreinoViz.parar(:teste_grafo_modelo)
  end

  test "valida as opções de estilo" do
    modelo = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    for f <- [:grafico, :nome, :ambos, false, true],
        a <- [:centro, :borda],
        forma <- [:circulo, :quadrado] do
      w = Grafo.new(modelo, id: :teste_estilo, funcoes: f, arestas: a, espessura: 2, forma: forma)
      assert Process.alive?(w.pid)
    end

    assert_raise ArgumentError, ~r/:funcoes/, fn ->
      Grafo.new(modelo, id: :teste_estilo, funcoes: :barras)
    end

    assert_raise ArgumentError, ~r/:arestas/, fn ->
      Grafo.new(modelo, id: :teste_estilo, arestas: :meio)
    end

    assert_raise ArgumentError, ~r/:forma/, fn ->
      Grafo.new(modelo, id: :teste_estilo, forma: :hexagono)
    end

    TreinoViz.parar(:teste_estilo)
  end

  test "valida as opções de mapa" do
    modelo = Axon.input("x", shape: {nil, 3}) |> Axon.dense(2, activation: :relu) |> Axon.dense(1)
    w = Grafo.new(modelo, id: :teste_mapa, mapas: true, eixos: {0, 2}, resolucao: 16)
    assert Process.alive?(w.pid)

    assert_raise ArgumentError, ~r/fora das 3 entradas/, fn ->
      Grafo.new(modelo, id: :teste_mapa, mapas: true, eixos: {0, 3})
    end

    assert_raise ArgumentError, ~r/:eixos/, fn ->
      Grafo.new(modelo, id: :teste_mapa, eixos: {1, 1})
    end

    TreinoViz.parar(:teste_mapa)
  end
end
