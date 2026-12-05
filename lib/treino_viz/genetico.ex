defmodule TreinoViz.Genetico do
  @moduledoc """
  Emissor para algoritmos genéticos e neuroevolução.

  O algoritmo é seu: seleção, cruzamento e mutação ficam no seu código. A cada geração,
  chame `geracao/3` com as aptidões da população:

      TreinoViz.Genetico.geracao(g, aptidoes,
        populacao: populacao,
        topologia: modelo,
        execucao: "xor"
      )

  Isso emite três eventos, para que todos os widgets funcionem sem mudar nada:

    * `tipo: :geracao` — as aptidões de todos os indivíduos e a diversidade da população,
      para o `TreinoViz.Kino.Geracoes`;
    * `tipo: :passo` (com `passo` = geração) — `"melhor"`, `"media"` e `"pior"`, para
      `TreinoViz.Kino.curvas/1` e `TreinoViz.Kino.Comparar`;
    * `tipo: :epoca` (com `epoca` = geração) — os pesos do melhor indivíduo, para o
      `TreinoViz.Kino.Grafo`, o `Decisao`, a `Confusao` e os `Histogramas`. Só quando
      há `:topologia` e um genoma (`:melhor` ou `:populacao`).

  ## Genoma

  Para neuroevolução, um indivíduo é um vetor de pesos. `tamanho/1` diz quantos genes
  a rede precisa, `para_params/2` transforma um genoma nos parâmetros da rede (os mesmos
  nomes do Axon) e `prever/3` roda a população inteira de uma vez. A ordem dos genes é,
  camada por camada: o kernel `{entradas, unidades}` linha a linha e depois o viés.

  A topologia pode ser um modelo Axon ou `TreinoViz.Topologia.nova/2`.
  """

  alias TreinoViz.Topologia

  @doc "Quantos genes (pesos e vieses) a rede tem."
  def tamanho(topologia) do
    topologia
    |> Topologia.de()
    |> formas()
    |> Enum.reduce(0, fn {_, e, u, _}, acc -> acc + e * u + u end)
  end

  @doc """
  Transforma um genoma (tensor `{genes}` ou lista) nos parâmetros da rede:
  `%{"dense_0" => %{"kernel" => ..., "bias" => ...}, ...}`.
  """
  def para_params(genoma, topologia) do
    genoma = Nx.as_type(Nx.tensor(genoma), :f32)
    topologia = Topologia.de(topologia)
    esperado = tamanho(topologia)

    unless Nx.shape(genoma) == {esperado} do
      raise ArgumentError,
            "o genoma deve ter forma {#{esperado}} para esta rede, veio #{inspect(Nx.shape(genoma))}"
    end

    topologia
    |> formas()
    |> Enum.map_reduce(0, fn {nome, e, u, _}, ini ->
      kernel = genoma |> Nx.slice([ini], [e * u]) |> Nx.reshape({e, u})
      bias = Nx.slice(genoma, [ini + e * u], [u])
      {{nome, %{"kernel" => kernel, "bias" => bias}}, ini + e * u + u}
    end)
    |> elem(0)
    |> Map.new()
  end

  @doc """
  Saída da rede para cada indivíduo: `populacao` é `{individuos, genes}`, `x` é
  `{amostras, entradas}` e o resultado, `{individuos, amostras, saidas}`.
  """
  def prever(populacao, topologia, x) do
    topologia = Topologia.de(topologia)
    {p, g} = Nx.shape(populacao)
    esperado = tamanho(topologia)

    if g != esperado do
      raise ArgumentError, "a população deve ter #{esperado} genes por indivíduo, veio #{g}"
    end

    {n, _} = Nx.shape(x)
    h = Nx.broadcast(Nx.as_type(x, :f32), {p, n, topologia.entrada.unidades})

    topologia
    |> formas()
    |> Enum.reduce({h, 0}, fn {_, e, u, ativacao}, {h, ini} ->
      w = populacao |> Nx.slice_along_axis(ini, e * u, axis: 1) |> Nx.reshape({p, e, u})
      b = populacao |> Nx.slice_along_axis(ini + e * u, u, axis: 1) |> Nx.reshape({p, 1, u})
      z = h |> Nx.dot([2], [0], w, [1], [0]) |> Nx.add(b)
      {ativar(z, ativacao), ini + e * u + u}
    end)
    |> elem(0)
  end

  @doc """
  Emite os eventos de uma geração. `aptidoes` é um tensor `{individuos}` ou uma lista;
  maior é melhor.

  Opções:
    * `:populacao` — tensor `{individuos, genes}`: dá a diversidade (desvio padrão médio
      dos genes) e, junto com `:topologia`, os pesos do melhor indivíduo;
    * `:melhor` — o genoma a mostrar nos widgets da rede (padrão: o de maior aptidão);
    * `:topologia` — modelo Axon ou `TreinoViz.Topologia.nova/2`;
    * `:medidas` — outras métricas da geração, por exemplo `%{"acurácia do melhor" => 0.9}`;
    * `:execucao`, `:hiperparametros` — como em `TreinoViz.Axon.anexar/2`.
  """
  def geracao(n, aptidoes, opts \\ []) when is_integer(n) do
    apt =
      case aptidoes do
        %Nx.Tensor{} = t -> t |> Nx.as_type(:f64) |> Nx.flatten()
        lista -> lista |> Nx.tensor(type: :f64) |> Nx.flatten()
      end

    lista = Nx.to_flat_list(apt)
    if lista == [], do: raise(ArgumentError, "a população está vazia")

    populacao = opts[:populacao]

    if populacao && elem(Nx.shape(populacao), 0) != length(lista) do
      raise ArgumentError,
            "a população tem #{elem(Nx.shape(populacao), 0)} indivíduos e há #{length(lista)} aptidões"
    end

    medidas =
      Map.merge(
        %{
          "melhor" => Enum.max(lista),
          "media" => Enum.sum(lista) / length(lista),
          "pior" => Enum.min(lista)
        },
        TreinoViz.para_numeros(Map.new(Keyword.get(opts, :medidas, %{})))
      )

    base = %{
      execucao: Keyword.get(opts, :execucao),
      hiperparametros: Map.new(Keyword.get(opts, :hiperparametros, %{}))
    }

    TreinoViz.emitir(
      medidas,
      Map.merge(base, %{
        tipo: :geracao,
        geracao: n,
        aptidoes: lista,
        diversidade: populacao && diversidade(populacao)
      })
    )

    TreinoViz.emitir(medidas, Map.merge(base, %{tipo: :passo, passo: n, epoca: n}))

    melhor =
      Keyword.get_lazy(opts, :melhor, fn ->
        populacao && populacao[Nx.to_number(Nx.argmax(apt))]
      end)

    with %{} = topologia <- opts[:topologia] && Topologia.de(opts[:topologia]),
         %Nx.Tensor{} = genoma <- melhor && Nx.tensor(melhor) do
      params = genoma |> para_params(topologia) |> copiar()
      TreinoViz.emitir(medidas, Map.merge(base, %{tipo: :epoca, epoca: n, params: params}))
    end

    :ok
  end

  @doc "Diversidade da população: o desvio padrão de cada gene, na média."
  def diversidade(populacao) do
    populacao
    |> Nx.as_type(:f32)
    |> Nx.standard_deviation(axes: [0])
    |> Nx.mean()
    |> Nx.to_number()
  end

  defp formas(%{entrada: %{unidades: n}, camadas: camadas}) do
    camadas
    |> Enum.map_reduce(n, fn c, entradas ->
      {{c.nome, entradas, c.unidades, c.ativacao}, c.unidades}
    end)
    |> elem(0)
  end

  defp ativar(z, "linear"), do: z
  defp ativar(z, "tanh"), do: Nx.tanh(z)
  defp ativar(z, "sigmoid"), do: Nx.sigmoid(z)
  defp ativar(z, "relu"), do: Nx.max(z, 0)
  defp ativar(z, "leaky_relu"), do: Nx.select(Nx.greater(z, 0), z, Nx.multiply(z, 0.01))

  defp ativar(z, "softmax") do
    e = Nx.exp(Nx.subtract(z, Nx.reduce_max(z, axes: [-1], keep_axes: true)))
    Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
  end

  defp ativar(z, nome) do
    if Code.ensure_loaded?(Axon.Activations) do
      apply(Axon.Activations, String.to_existing_atom(nome), [z])
    else
      raise ArgumentError, "ativação #{nome} precisa do Axon instalado"
    end
  end

  defp copiar(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)
  defp copiar(%{} = m), do: Map.new(m, fn {k, v} -> {k, copiar(v)} end)
end
