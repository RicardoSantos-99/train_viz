if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule TreinoViz.Kino do
    @moduledoc """
    Widgets Livebook que escutam eventos do `TreinoViz`.

    Cada função devolve um widget e já registra o ouvinte. Basta colocá-la
    como última expressão de uma célula, antes da célula que treina.
    """

    alias VegaLite, as: Vl

    @doc "Curvas de métricas (loss, accuracy...) ao vivo, por passo."
    def curvas(opts \\ []) do
      id = Keyword.get(opts, :id, :treino_viz_curvas)
      janela = Keyword.get(opts, :janela, 2_000)

      grafico =
        Vl.new(width: 600, height: 250, title: "Métricas por passo")
        |> Vl.mark(:line)
        |> Vl.encode_field(:x, "passo", type: :quantitative, title: "passo")
        |> Vl.encode_field(:y, "valor", type: :quantitative, title: nil)
        |> Vl.encode_field(:color, "metrica", type: :nominal, title: "métrica")
        |> Kino.VegaLite.new()

      TreinoViz.ouvir(
        id,
        fn
          medidas, %{tipo: :passo, passo: passo} ->
            pontos =
              for {nome, v} <- medidas, do: %{passo: passo, metrica: to_string(nome), valor: v}

            Kino.VegaLite.push_many(grafico, pontos, window: janela)

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:execucao])
      )

      grafico
    end

    @doc """
    Fronteira de decisão de um classificador linear em 2D (perceptron),
    redesenhada a cada época.

      * `x` — tensor `{n, 2}`; `y` — rótulos `{n}` ou `{n, 1}` (0/1).
      * `:camada` — nome da camada densa (padrão: a primeira encontrada).

    A fronteira é a reta `w1*x1 + w2*x2 + b = 0`, que é onde a sigmoide vale 0,5.
    """
    def fronteira(x, y, opts \\ []) do
      id = Keyword.get(opts, :id, :treino_viz_fronteira)
      camada = Keyword.get(opts, :camada)

      pontos =
        Enum.zip_with(Nx.to_list(x), Nx.to_flat_list(y), fn [a, b], c ->
          %{x1: a, x2: b, classe: to_string(round(c))}
        end)

      {min1, max1} = extremos(x[[.., 0]])
      {min2, max2} = extremos(x[[.., 1]])
      escala_x = [domain: [min1, max1]]
      escala_y = [domain: [min2, max2]]

      grafico =
        Vl.new(width: 400, height: 400, title: "Fronteira de decisão")
        |> Vl.layers([
          Vl.new()
          |> Vl.data(name: "pontos")
          |> Vl.mark(:circle, opacity: 0.7)
          |> Vl.encode_field(:x, "x1", type: :quantitative, scale: escala_x)
          |> Vl.encode_field(:y, "x2", type: :quantitative, scale: escala_y)
          |> Vl.encode_field(:color, "classe", type: :nominal),
          Vl.new()
          |> Vl.data(name: "fronteira")
          |> Vl.mark(:line, color: "black", stroke_width: 2, clip: true)
          |> Vl.encode_field(:x, "x1", type: :quantitative, scale: escala_x)
          |> Vl.encode_field(:y, "x2", type: :quantitative, scale: escala_y)
          |> Vl.encode_field(:order, "ordem", type: :quantitative)
        ])
        |> Kino.VegaLite.new()

      Kino.VegaLite.push_many(grafico, pontos, dataset: "pontos")

      TreinoViz.ouvir(
        id,
        fn
          _medidas, %{tipo: :epoca, params: params} ->
            case linha(params, camada, min1, max1, min2, max2) do
              nil -> :ok
              reta -> Kino.VegaLite.push_many(grafico, reta, dataset: "fronteira", window: 2)
            end

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:execucao])
      )

      grafico
    end

    defp extremos(t) do
      {mn, mx} = {Nx.to_number(Nx.reduce_min(t)), Nx.to_number(Nx.reduce_max(t))}
      folga = (mx - mn) * 0.1
      {mn - folga, mx + folga}
    end

    defp linha(params, camada, min1, max1, min2, max2) do
      with %{"kernel" => k, "bias" => b} <- escolher_camada(params, camada) do
        [w1, w2] = Nx.to_flat_list(k)
        b = Nx.to_number(b[0])

        if abs(w2) > 1.0e-9 do
          for {x1, i} <- [{min1, 0}, {max1, 1}], do: %{x1: x1, x2: -(w1 * x1 + b) / w2, ordem: i}
        else
          x1 = if abs(w1) > 1.0e-9, do: -b / w1, else: min1
          [%{x1: x1, x2: min2, ordem: 0}, %{x1: x1, x2: max2, ordem: 1}]
        end
      else
        _ -> nil
      end
    end

    defp escolher_camada(params, nil),
      do:
        params
        |> Enum.sort()
        |> Enum.find_value(fn {_, p} -> if is_map_key(p, "kernel"), do: p end)

    defp escolher_camada(params, nome), do: Map.get(params, nome)
  end
end
