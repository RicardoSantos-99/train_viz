if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TreinoViz.Kino.Geracoes do
    @moduledoc """
    A evolução de uma população, geração a geração. Ouve os eventos de
    `TreinoViz.Genetico.geracao/3`.

        TreinoViz.Kino.Geracoes.new()

      * **aptidão**: cada indivíduo é um ponto na coluna da sua geração; a faixa azul vai do
        primeiro ao terceiro quartil; as linhas são o melhor (verde), a média (azul) e o
        pior (vermelho); o tracejado é o recorde até ali;
      * **distribuição**: à direita, o histograma da geração sob o mouse (ou da última),
        no mesmo eixo de aptidão;
      * **diversidade**: o desvio padrão médio dos genes. Quando cai perto de zero a
        população virou cópias de um mesmo indivíduo e a evolução para de explorar;
      * no topo, há quantas gerações o recorde não melhora (estagnação).

    Opções:
      * `:titulo` — título do painel (padrão "Evolução");
      * `:faixa` — `{min, max}` fixo para o eixo de aptidão (padrão: automático);
      * `:execucao` — só ouve a execução com esse nome;
      * `:id` — id do ouvinte (padrão `:treino_viz_geracoes`).
    """

    use Kino.JS
    use Kino.JS.Live

    @max_historico 2000
    @max_pontos 200

    def new(opts \\ []) do
      id = Keyword.get(opts, :id, :treino_viz_geracoes)

      faixa =
        case Keyword.get(opts, :faixa) do
          nil -> nil
          {a, b} when is_number(a) and is_number(b) and a < b -> [a, b]
          f -> raise ArgumentError, ":faixa deve ser {min, max}, veio #{inspect(f)}"
        end

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          titulo: Keyword.get(opts, :titulo, "Evolução"),
          faixa: faixa
        })

      TreinoViz.ouvir(
        id,
        fn
          _medidas, %{tipo: :geracao} = meta ->
            Kino.JS.Live.cast(widget, {:geracao, resumo(meta)})

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:execucao])
      )

      widget
    end

    @doc false
    # Estatísticas da geração e uma amostra das aptidões (todas, até @max_pontos).
    def resumo(%{geracao: g, aptidoes: aptidoes} = meta) do
      ordenadas = Enum.sort(aptidoes)
      n = length(ordenadas)
      q = fn p -> Enum.at(ordenadas, round(p * (n - 1))) end

      pontos =
        if n <= @max_pontos,
          do: ordenadas,
          else: for(i <- 0..(@max_pontos - 1), do: q.(i / (@max_pontos - 1)))

      %{
        g: g,
        n: n,
        melhor: List.last(ordenadas),
        pior: hd(ordenadas),
        media: Enum.sum(ordenadas) / n,
        q1: q.(0.25),
        mediana: q.(0.5),
        q3: q.(0.75),
        div: Map.get(meta, :diversidade),
        pontos: pontos
      }
    end

    @impl true
    def init(opts, ctx), do: {:ok, assign(ctx, opts: opts, historico: [])}

    @impl true
    def handle_connect(ctx) do
      {:ok, %{opts: ctx.assigns.opts, historico: Enum.reverse(ctx.assigns.historico)}, ctx}
    end

    @impl true
    def handle_cast({:geracao, r}, ctx) do
      broadcast_event(ctx, "geracao", r)
      {:noreply, update(ctx, :historico, &Enum.take([r | &1], @max_historico))}
    end

    @external_resource Path.join(__DIR__, "geracoes.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "geracoes.js"))
    end
  end
end
