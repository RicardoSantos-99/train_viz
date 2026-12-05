if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TreinoViz.Kino.Grafo do
    @moduledoc """
    A rede como grafo, atualizada a cada época.

    Passe o modelo Axon e o grafo se monta na hora, antes mesmo do treino:

        TreinoViz.Kino.Grafo.new(modelo, amostras: x, rotulos: y)

    Há dois modos de ver a rede:

      * **pesos** — aresta: cor = sinal do peso (azul +, vermelho −), espessura = |peso|;
        nó: cor = viés.
      * **ativações** (precisa do modelo, para saber a ativação de cada camada) — escolha
        uma entrada (controles deslizantes ou "amostra aleatória") e o widget calcula a
        passagem pela rede com os pesos da época mostrada. Nó: cor = ativação (âmbar +,
        roxo −) e um anel nos neurônios mais ativados. Aresta: o sinal que passa por ela,
        `peso × ativação de origem`.

    O controle de épocas volta a qualquer época já vista; "ao vivo" volta ao fim.

    Opções:
      * `:entradas`, `:saidas` — nomes dos nós de entrada e saída, por exemplo
        `entradas: ["distância do obstáculo", "velocidade"], saidas: ["pular", "abaixar"]`.
        No modo ativações, a saída escolhida pela rede fica destacada: a maior, ou,
        com sigmoide, todas acima de 0,5;
      * `:amostras` — tensor `{n, entradas}` para sortear entradas (até 1000 linhas);
      * `:rotulos` — respostas certas dessas amostras, para comparar com a saída. Com várias
        saídas, use o índice da classe (aparece com o nome de `:saidas`);
      * `:funcoes` — como mostrar a ativação acima de cada camada: `:grafico` (padrão, mini
        gráfico da função), `:nome` (etiqueta com o nome), `:ambos` ou `false`;
      * `:espessura` — espessura máxima das arestas, em px (padrão `3`);
      * `:arestas` — onde as arestas terminam: `:centro` do nó (padrão) ou `:borda`;
      * `:forma` — forma dos neurônios: `:circulo` (padrão) ou `:quadrado`;
      * `:mapas` — `true` pinta cada neurônio com um mapa de calor: para cada ponto do
        plano de entrada, quanto aquele neurônio se ativa (precisa do modelo). Fica melhor
        com `forma: :quadrado`. No modo ativações, um ponto branco marca a entrada atual;
      * `:eixos` — quais duas entradas formam o plano do mapa (padrão `{0, 1}`); as demais
        ficam fixas no valor dos controles;
      * `:resolucao` — pixels por lado do mapa (padrão 24, de 8 a 64);
      * `:faixa` — `{min, max}` dos controles de entrada quando não há amostras (padrão `{-1, 1}`);
      * `:camadas` — ordem explícita das camadas, quando não há modelo;
      * `:execucao` — só ouve o treino anexado com essa mesma `execucao:`;
      * `:id` — id do ouvinte (padrão `:treino_viz_grafo`).

    Sem modelo, as camadas densas vêm dos próprios eventos, em ordem natural de nome
    (`dense_2` antes de `dense_10`), e só o modo pesos fica disponível.
    """

    use Kino.JS
    use Kino.JS.Live

    @max_historico 500
    @max_amostras 1000

    def new(modelo_ou_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(modelo, opts) do
      id = Keyword.get(opts, :id, :treino_viz_grafo)
      topologia = topologia(modelo)

      ordem =
        if topologia,
          do: Enum.map(topologia.camadas, & &1.nome),
          else: Keyword.get(opts, :camadas)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          entradas: Keyword.get(opts, :entradas, []),
          saidas: Keyword.get(opts, :saidas, []),
          topologia: topologia,
          amostras: amostras(opts[:amostras]),
          rotulos: rotulos(opts[:rotulos]),
          faixa: Tuple.to_list(Keyword.get(opts, :faixa, {-1.0, 1.0})),
          funcoes: funcoes(Keyword.get(opts, :funcoes, :grafico)),
          espessura: Keyword.get(opts, :espessura, 3),
          arestas: arestas(Keyword.get(opts, :arestas, :centro)),
          forma: forma(Keyword.get(opts, :forma, :circulo)),
          mapas: Keyword.get(opts, :mapas, false) == true,
          eixos: eixos(Keyword.get(opts, :eixos, {0, 1}), topologia),
          resolucao: Keyword.get(opts, :resolucao, 24)
        })

      TreinoViz.ouvir(
        id,
        fn
          _medidas, %{tipo: :epoca, params: params} = meta ->
            Kino.JS.Live.cast(widget, {:snapshot, Map.get(meta, :epoca), camadas(params, ordem)})

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:execucao])
      )

      widget
    end

    defp topologia(nil), do: nil
    defp topologia(%{entrada: _, camadas: _} = t), do: t

    defp topologia(modelo) do
      if Code.ensure_loaded?(TreinoViz.Topologia) and is_struct(modelo, Axon) do
        TreinoViz.Topologia.de_axon(modelo)
      else
        raise ArgumentError, "esperava um modelo Axon ou uma topologia, veio #{inspect(modelo)}"
      end
    end

    defp funcoes(true), do: "grafico"
    defp funcoes(f) when f in [false, nil], do: false
    defp funcoes(f) when f in [:grafico, :nome, :ambos], do: Atom.to_string(f)

    defp funcoes(f),
      do:
        raise(
          ArgumentError,
          ":funcoes deve ser :grafico, :nome, :ambos ou false, veio #{inspect(f)}"
        )

    defp arestas(a) when a in [:centro, :borda], do: Atom.to_string(a)

    defp arestas(a),
      do: raise(ArgumentError, ":arestas deve ser :centro ou :borda, veio #{inspect(a)}")

    defp eixos({a, b}, topologia)
         when is_integer(a) and is_integer(b) and a != b and a >= 0 and b >= 0 do
      n = topologia && topologia.entrada.unidades

      if n && max(a, b) >= n do
        raise ArgumentError, ":eixos #{inspect({a, b})} fora das #{n} entradas da rede"
      end

      [a, b]
    end

    defp eixos(e, _),
      do:
        raise(
          ArgumentError,
          ":eixos deve ser {i, j} com dois índices de entrada diferentes, veio #{inspect(e)}"
        )

    defp forma(f) when f in [:circulo, :quadrado], do: Atom.to_string(f)

    defp forma(f),
      do: raise(ArgumentError, ":forma deve ser :circulo ou :quadrado, veio #{inspect(f)}")

    defp amostras(nil), do: nil

    defp amostras(%Nx.Tensor{} = t),
      do: t |> Nx.slice_along_axis(0, min(Nx.axis_size(t, 0), @max_amostras)) |> Nx.to_list()

    defp rotulos(nil), do: nil

    defp rotulos(%Nx.Tensor{} = t),
      do:
        t
        |> Nx.flatten()
        |> Nx.slice_along_axis(0, min(Nx.size(t), @max_amostras))
        |> Nx.to_list()

    @doc false
    # Transforma os params em uma lista ordenada de camadas densas, em listas puras.
    def camadas(params, ordem \\ nil) do
      densas =
        for {nome, %{"kernel" => %Nx.Tensor{shape: {_, _}} = k} = p} <- params do
          bias = with %Nx.Tensor{} = b <- p["bias"], do: Nx.to_flat_list(b)
          %{nome: to_string(nome), kernel: Nx.to_list(k), bias: bias}
        end

      case ordem do
        nil ->
          Enum.sort_by(densas, &ordem_natural(&1.nome))

        nomes ->
          por_nome = Map.new(densas, &{&1.nome, &1})
          for n <- nomes, c = por_nome[to_string(n)], do: c
      end
    end

    defp ordem_natural(nome) do
      Regex.split(~r/(\d+)/, nome, include_captures: true, trim: true)
      |> Enum.map(fn s ->
        case Integer.parse(s) do
          {n, ""} -> {0, n}
          _ -> {1, s}
        end
      end)
    end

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

    @external_resource Path.join(__DIR__, "grafo.js")
    @external_resource Path.join(__DIR__, "rede.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "grafo.js"))
    end

    asset "rede.js" do
      File.read!(Path.join(__DIR__, "rede.js"))
    end
  end
end
