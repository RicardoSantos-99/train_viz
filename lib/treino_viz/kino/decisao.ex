if Code.ensure_loaded?(Kino.JS.Live) and Code.ensure_loaded?(Axon) do
  defmodule TreinoViz.Kino.Decisao do
    @moduledoc """
    Mapa de decisão grande: a saída da rede pintada sobre o plano de entrada, com as
    amostras por cima, redesenhado a cada época.

        TreinoViz.Kino.Decisao.new(modelo, x, y, classes: ["não", "sim"])

      * fundo: cor da classe que a rede escolhe em cada ponto, mais forte onde ela tem
        mais certeza;
      * linha escura: a fronteira de decisão (onde a escolha muda);
      * pontos: as amostras na cor da classe certa; um contorno preto marca as que a
        rede erra;
      * passe o mouse no mapa para ver o que a rede diz naquele ponto;
      * o controle de épocas volta no tempo, como no `TreinoViz.Kino.Grafo`.

    Serve para saída binária (1 unidade, sigmoide) e para várias classes (softmax ou
    linear). Com mais de duas entradas, escolha os eixos em `:eixos`; as outras entradas
    ficam em controles no próprio widget.

    `y` pode ser o índice da classe (`{n}` ou `{n, 1}`) ou one-hot (`{n, classes}`).

    Opções:
      * `:entradas` — nomes das entradas (rótulos dos eixos);
      * `:classes` — nomes das classes (padrão: `:saidas`, ou "0"/"1" no caso binário);
      * `:saidas` — sinônimo de `:classes`, para usar a mesma lista do grafo;
      * `:eixos` — `{i, j}`, as entradas do eixo horizontal e vertical (padrão `{0, 1}`);
      * `:resolucao` — pixels por lado da grade (padrão 100, de 20 a 200);
      * `:max_amostras` — quantas amostras desenhar (padrão 1500);
      * `:execucao` — só ouve o treino anexado com essa mesma `execucao:`;
      * `:id` — id do ouvinte (padrão `:treino_viz_decisao`).
    """

    use Kino.JS
    use Kino.JS.Live

    @max_historico 500

    def new(modelo, x, y, opts \\ []) do
      topologia = TreinoViz.Topologia.de_axon(modelo)
      n = topologia.entrada.unidades
      id = Keyword.get(opts, :id, :treino_viz_decisao)
      max_amostras = Keyword.get(opts, :max_amostras, 1500)

      unless match?({_, ^n}, Nx.shape(x)) do
        raise ArgumentError, "x deve ter forma {amostras, #{n}}, veio #{inspect(Nx.shape(x))}"
      end

      if n < 2, do: raise(ArgumentError, "o mapa de decisão precisa de pelo menos 2 entradas")

      {a, b} = Keyword.get(opts, :eixos, {0, 1})

      unless is_integer(a) and is_integer(b) and a != b and a in 0..(n - 1) and b in 0..(n - 1) do
        raise ArgumentError,
              ":eixos deve ser {i, j} com dois índices diferentes entre 0 e #{n - 1}"
      end

      ordem = Enum.map(topologia.camadas, & &1.nome)
      quantas = min(Nx.axis_size(x, 0), max_amostras)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          topologia: topologia,
          entradas: Keyword.get(opts, :entradas, []),
          classes: Keyword.get(opts, :classes, Keyword.get(opts, :saidas)),
          eixos: [a, b],
          resolucao: opts |> Keyword.get(:resolucao, 100) |> max(20) |> min(200),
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

    # Índice da classe de cada amostra, a partir de índices ou de one-hot.
    defp classes(%Nx.Tensor{shape: {_, k}} = y) when k > 1, do: Nx.argmax(y, axis: 1)
    defp classes(%Nx.Tensor{} = y), do: y |> Nx.flatten() |> Nx.round() |> Nx.as_type(:s32)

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

    @external_resource Path.join(__DIR__, "decisao.js")
    @external_resource Path.join(__DIR__, "rede.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "decisao.js"))
    end

    asset "rede.js" do
      File.read!(Path.join(__DIR__, "rede.js"))
    end
  end
end
