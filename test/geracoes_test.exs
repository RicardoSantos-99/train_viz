defmodule TreinoViz.Kino.GeracoesTest do
  use ExUnit.Case, async: false
  alias TreinoViz.Kino.Geracoes

  test "resumo calcula quartis e amostra populações grandes" do
    r = Geracoes.resumo(%{geracao: 2, aptidoes: Enum.map(0..999, &(&1 / 1.0))})
    assert r.g == 2 and r.n == 1000
    assert r.melhor == 999.0 and r.pior == 0.0
    assert_in_delta r.media, 499.5, 1.0e-9
    assert r.q1 == 250.0 and r.mediana == 500.0 and r.q3 == 749.0
    assert length(r.pontos) == 200
    assert hd(r.pontos) == 0.0 and List.last(r.pontos) == 999.0
    assert r.div == nil
  end

  test "widget recebe gerações sem cair" do
    w = Geracoes.new(id: :teste_geracoes, faixa: {0, 1})

    for g <- 0..4 do
      TreinoViz.Genetico.geracao(g, Enum.map(1..30, &(&1 / 30 * g / 4)),
        populacao: Nx.iota({30, 5})
      )
    end

    assert Process.alive?(w.pid)

    assert :telemetry.list_handlers([:treino_viz, :evento])
           |> Enum.any?(&(&1.id == :teste_geracoes))

    TreinoViz.parar(:teste_geracoes)

    assert_raise ArgumentError, ~r/:faixa/, fn -> Geracoes.new(id: :t, faixa: {1, 0}) end
  end
end
