if Code.ensure_loaded?(Kino.JS.Live) and Code.ensure_loaded?(Axon) do
  defmodule TreinoViz.Kino.Histogramas do
    @moduledoc """
    Distribuições por camada, a cada época, no estilo do TensorBoard.

        TreinoViz.Kino.Histogramas.new(modelo, amostras: x)

    Para cada camada densa:

      * **pesos**: histograma da época mostrada, com o contorno tracejado da primeira
        época para comparar; média, desvio padrão e a razão atualização/peso
        (`‖W_agora − W_anterior‖ / ‖W_agora‖`), que mostra o quanto a camada ainda muda;
      * **pesos ao longo do treino**: faixas de percentis (0–100, 7–93, 16–84, 31–69 e
        a mediana) época a época;
      * **gradientes** (se o treino emitir; veja `TreinoViz.Axon.anexar/2`, opção
        `:gradientes`): histograma e norma, com aviso quando estão sumindo;
      * **ativações** (com `:amostras`): histograma das ativações nas amostras, com a
        contagem de neurônios **mortos** (ReLU sempre zero) e **saturados** (tanh ou
        sigmoide presos nos extremos em 95% das amostras).

    Opções:
      * `:amostras` — tensor `{n, entradas}` para calcular as ativações (até 500 linhas);
      * `:execucao` — só ouve o treino anexado com essa mesma `execucao:`;
      * `:id` — id do ouvinte (padrão `:treino_viz_histogramas`).

    Sem modelo (`new(opts)`), mostra só pesos e gradientes, com as camadas em ordem de nome.
    """

    use Kino.JS
    use Kino.JS.Live

    @max_historico 500
    @max_amostras 500

    def new(modelo_ou_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(modelo, opts) do
      id = Keyword.get(opts, :id, :treino_viz_histogramas)
      topologia = modelo && TreinoViz.Topologia.de_axon(modelo)
      ordem = topologia && Enum.map(topologia.camadas, & &1.nome)

      amostras =
        case opts[:amostras] do
          nil ->
            nil

          x ->
            if topologia && Nx.axis_size(x, 1) != topologia.entrada.unidades do
              raise ArgumentError,
                    ":amostras deve ter #{topologia.entrada.unidades} colunas, veio #{inspect(Nx.shape(x))}"
            end

            x |> Nx.slice_along_axis(0, min(Nx.axis_size(x, 0), @max_amostras)) |> Nx.to_list()
        end

      widget = Kino.JS.Live.new(__MODULE__, %{topologia: topologia, amostras: amostras})

      TreinoViz.ouvir(
        id,
        fn
          _medidas, %{tipo: :epoca, params: params} = meta ->
            gradientes =
              case meta do
                %{gradientes: g} -> TreinoViz.Kino.Grafo.camadas(g, ordem)
                _ -> nil
              end

            snap =
              {Map.get(meta, :epoca), TreinoViz.Kino.Grafo.camadas(params, ordem), gradientes}

            Kino.JS.Live.cast(widget, {:snapshot, snap})

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:execucao])
      )

      widget
    end

    @impl true
    def init(opts, ctx), do: {:ok, assign(ctx, opts: opts, historico: [])}

    @impl true
    def handle_connect(ctx) do
      {:ok, %{opts: ctx.assigns.opts, historico: Enum.reverse(ctx.assigns.historico)}, ctx}
    end

    @impl true
    def handle_cast({:snapshot, {epoca, camadas, gradientes}}, ctx) do
      snap = %{epoca: epoca, camadas: camadas, gradientes: gradientes}
      broadcast_event(ctx, "snapshot", snap)
      {:noreply, update(ctx, :historico, &Enum.take([snap | &1], @max_historico))}
    end

    @external_resource Path.join(__DIR__, "histogramas.js")
    @external_resource Path.join(__DIR__, "rede.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "histogramas.js"))
    end

    asset "rede.js" do
      File.read!(Path.join(__DIR__, "rede.js"))
    end
  end
end
