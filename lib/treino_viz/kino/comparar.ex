if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule TreinoViz.Kino.Comparar do
    @moduledoc """
    Compara treinos: as curvas de cada execução sobrepostas, uma cor por execução,
    e uma tabela-resumo atualizada a cada época.

        TreinoViz.Kino.Comparar.new(metricas: ["loss", "accuracy"])

        loop |> TreinoViz.Axon.anexar(execucao: "adam 0.01", hiperparametros: [taxa: 0.01])

    Ouve **todas** as execuções (é o ponto do widget). Cada uma é identificada pelo
    `execucao:` do `TreinoViz.Axon.anexar/2`; os `hiperparametros:` aparecem na tabela
    e na dica ao passar o mouse.

    Opções:
      * `:metricas` — quais métricas desenhar, um gráfico para cada (padrão `["loss", "accuracy"]`);
      * `:suavizar` — fator da média móvel exponencial, de 0 (sem) a 0,99 (padrão 0,6), como
        no TensorBoard. A curva crua aparece clarinha atrás da suavizada;
      * `:janela` — quantos pontos manter por gráfico (padrão 5000);
      * `:id` — id do ouvinte (padrão `:treino_viz_comparar`).
    """

    alias VegaLite, as: Vl

    def new(opts \\ []) do
      id = Keyword.get(opts, :id, :treino_viz_comparar)
      metricas = opts |> Keyword.get(:metricas, ["loss", "accuracy"]) |> Enum.map(&to_string/1)
      alfa = opts |> Keyword.get(:suavizar, 0.6) |> max(0.0) |> min(0.99)
      janela = Keyword.get(opts, :janela, 5000)

      graficos = Map.new(metricas, &{&1, grafico(&1)})
      tabela = Kino.Frame.new()

      colunas =
        ["execução", "hiperparâmetros", "épocas"] ++
          Enum.flat_map(metricas, &["#{&1} (última)", "#{&1} (melhor)"])

      {:ok, estado} = Kino.start_child({Agent, fn -> %{} end})

      TreinoViz.ouvir(id, fn medidas, meta ->
        nome = nome_execucao(Map.get(meta, :execucao))
        hiper = Map.get(meta, :hiperparametros, %{})

        case meta do
          %{tipo: :passo, passo: passo} ->
            pontos =
              Agent.get_and_update(estado, &registrar(&1, nome, hiper, medidas, passo, alfa))

            for %{metrica: m} = p <- pontos, g = graficos[m] do
              Kino.VegaLite.push(g, Map.delete(p, :metrica), window: janela)
            end

          %{tipo: :epoca} ->
            linhas =
              Agent.get_and_update(estado, fn s ->
                s = Map.update(s, nome, nova(hiper), &%{&1 | epocas: &1.epocas + 1})
                {resumo(s, metricas), s}
              end)

            # Markdown e não Kino.DataTable: trocar um widget JS a cada época (que pode
            # durar milissegundos) dispara uma corrida no canal do Livebook e congela a página.
            Kino.Frame.render(tabela, Kino.Markdown.new(markdown(linhas, colunas)))

          _ ->
            :ok
        end
      end)

      Kino.Layout.grid(Enum.map(metricas, &graficos[&1]) ++ [tabela])
    end

    defp nova(hiper), do: %{suave: %{}, ultimas: %{}, melhores: %{}, epocas: 0, hiper: hiper}

    # Atualiza a média móvel, a última e a melhor de cada métrica; devolve os pontos a desenhar.
    defp registrar(estado, nome, hiper, medidas, passo, alfa) do
      atual = Map.get(estado, nome, nova(hiper))

      {pontos, atual} =
        Enum.map_reduce(medidas, atual, fn {m, v}, acc ->
          m = to_string(m)
          suave = alfa * Map.get(acc.suave, m, v) + (1 - alfa) * v

          acc = %{
            acc
            | suave: Map.put(acc.suave, m, suave),
              ultimas: Map.put(acc.ultimas, m, v),
              melhores: Map.update(acc.melhores, m, v, &melhor(m, &1, v))
          }

          {%{
             metrica: m,
             execucao: nome,
             passo: passo,
             bruto: v,
             suave: suave,
             hiper: descrever(hiper)
           }, acc}
        end)

      {pontos, Map.put(estado, nome, atual)}
    end

    defp grafico(metrica) do
      base =
        Vl.new()
        |> Vl.encode_field(:x, "passo", type: :quantitative, title: "passo")
        |> Vl.encode_field(:color, "execucao",
          type: :nominal,
          title: "execução",
          scale: [scheme: "category10"]
        )

      Vl.new(width: 560, height: 200, title: metrica)
      |> Vl.layers([
        base
        |> Vl.mark(:line, opacity: 0.2, stroke_width: 1)
        |> Vl.encode_field(:y, "bruto", type: :quantitative, title: nil),
        base
        |> Vl.mark(:line, stroke_width: 2)
        |> Vl.encode_field(:y, "suave", type: :quantitative, title: metrica),
        # Pontos invisíveis e largos só para a dica: a linha fina é difícil de acertar.
        base
        |> Vl.mark(:point, size: 120, opacity: 0)
        |> Vl.encode_field(:y, "suave", type: :quantitative)
        |> Vl.encode(:tooltip, [
          [field: "execucao", type: :nominal, title: "execução"],
          [field: "passo", type: :quantitative],
          [field: "suave", type: :quantitative, title: "#{metrica} (suave)", format: ".4f"],
          [field: "bruto", type: :quantitative, title: metrica, format: ".4f"],
          [field: "hiper", type: :nominal, title: "hiperparâmetros"]
        ])
      ])
      |> Kino.VegaLite.new()
    end

    # Menor é melhor para perdas; maior é melhor para o resto.
    defp melhor(m, a, b) do
      if String.contains?(m, "loss") or String.contains?(m, "perda"),
        do: min(a, b),
        else: max(a, b)
    end

    defp resumo(estado, metricas) do
      for {nome, e} <- Enum.sort(estado) do
        base = %{
          "execução" => nome,
          "hiperparâmetros" => descrever(e.hiper),
          "épocas" => e.epocas
        }

        Enum.reduce(metricas, base, fn m, acc ->
          acc
          |> Map.put("#{m} (última)", arredondar(e.ultimas[m]))
          |> Map.put("#{m} (melhor)", arredondar(e.melhores[m]))
        end)
      end
    end

    defp markdown(linhas, colunas) do
      cabecalho = "| " <> Enum.join(colunas, " | ") <> " |"
      separador = "|" <> String.duplicate(" --- |", length(colunas))

      corpo =
        for l <- linhas do
          "| " <> Enum.map_join(colunas, " | ", &celula(l[&1])) <> " |"
        end

      Enum.join(["**Execuções**", "", cabecalho, separador | corpo], "\n")
    end

    defp celula(nil), do: "–"
    defp celula(""), do: "–"
    defp celula(v) when is_binary(v), do: String.replace(v, "|", "\\|")
    defp celula(v), do: to_string(v)

    defp arredondar(v) when is_float(v), do: Float.round(v, 4)
    defp arredondar(v), do: v

    defp nome_execucao(nil), do: "sem nome"
    defp nome_execucao(n) when is_binary(n), do: n
    defp nome_execucao(n), do: inspect(n)

    defp descrever(h) when map_size(h) == 0, do: ""

    defp descrever(h),
      do: Enum.map_join(Enum.sort(h), ", ", fn {k, v} -> "#{k}: #{inspect(v)}" end)
  end
end
