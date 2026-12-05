if Code.ensure_loaded?(Kino.JS.Live) and Code.ensure_loaded?(Axon) do
  defmodule TreinoViz.Kino.Confusao do
    @moduledoc """
    Matriz de confusão a cada época, com precisão, revocação e F1 por classe.

        TreinoViz.Kino.Confusao.new(modelo, x, y, classes: ["pular", "abaixar", "seguir"])

      * linhas: a classe certa; colunas: a que a rede previu. Verde na diagonal (acertos),
        vermelho fora dela (erros); a intensidade é a fração da linha;
      * clique numa célula para ver os exemplos dela, com as entradas e as probabilidades;
        nos erros, os mais confiantes aparecem primeiro (são os mais interessantes);
      * o controle de épocas volta no tempo.

    As previsões são calculadas no navegador com os pesos de cada época, sobre `x`.
    Para medir generalização, passe um conjunto de validação em vez dos dados de treino.

    `y` pode ser o índice da classe (`{n}` ou `{n, 1}`) ou one-hot (`{n, classes}`).

    Opções:
      * `:classes` (ou `:saidas`) — nomes das classes;
      * `:entradas` — nomes das entradas, para a lista de exemplos;
      * `:max_amostras` — quantas amostras usar (padrão 2000);
      * `:execucao` — só ouve o treino anexado com essa mesma `execucao:`;
      * `:id` — id do ouvinte (padrão `:treino_viz_confusao`).
    """

    use Kino.JS
    use Kino.JS.Live

    @max_historico 500

    def new(modelo, x, y, opts \\ []) do
      topologia = TreinoViz.Topologia.de_axon(modelo)
      n = topologia.entrada.unidades
      id = Keyword.get(opts, :id, :treino_viz_confusao)

      unless match?({_, ^n}, Nx.shape(x)) do
        raise ArgumentError, "x deve ter forma {amostras, #{n}}, veio #{inspect(Nx.shape(x))}"
      end

      ordem = Enum.map(topologia.camadas, & &1.nome)
      quantas = min(Nx.axis_size(x, 0), Keyword.get(opts, :max_amostras, 2000))

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          topologia: topologia,
          classes: Keyword.get(opts, :classes, Keyword.get(opts, :saidas)),
          entradas: Keyword.get(opts, :entradas, []),
          amostras: x |> Nx.slice_along_axis(0, quantas) |> Nx.to_list(),
          rotulos: y |> classes() |> Nx.slice_along_axis(0, quantas) |> Nx.to_list()
        })

      TreinoViz.ouvir(
        id,
        fn
          _medidas, %{tipo: :epoca, params: params} = meta ->
            camadas = TreinoViz.Kino.Grafo.camadas(params, ordem)
            Kino.JS.Live.cast(widget, {:snapshot, Map.get(meta, :epoca), camadas})

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:execucao])
      )

      widget
    end

    @doc false
    def classes(%Nx.Tensor{shape: {_, k}} = y) when k > 1, do: Nx.argmax(y, axis: 1)
    def classes(%Nx.Tensor{} = y), do: y |> Nx.flatten() |> Nx.round() |> Nx.as_type(:s32)

    @impl true
    def init(opts, ctx), do: {:ok, assign(ctx, opts: opts, historico: [])}

    @impl true
    def handle_connect(ctx) do
      {:ok, %{opts: ctx.assigns.opts, historico: Enum.reverse(ctx.assigns.historico)}, ctx}
    end

    @impl true
    def handle_cast({:snapshot, epoca, camadas}, ctx) do
      snap = %{epoca: epoca, camadas: camadas}
      broadcast_event(ctx, "snapshot", snap)
      {:noreply, update(ctx, :historico, &Enum.take([snap | &1], @max_historico))}
    end

    @external_resource Path.join(__DIR__, "confusao.js")
    @external_resource Path.join(__DIR__, "rede.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "confusao.js"))
    end

    asset "rede.js" do
      File.read!(Path.join(__DIR__, "rede.js"))
    end
  end
end
