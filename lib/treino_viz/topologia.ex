defmodule TreinoViz.Topologia do
  @moduledoc """
  A forma de uma rede densa em cadeia: entrada, camadas, unidades e ativações.

      TreinoViz.Topologia.de_axon(modelo)
      TreinoViz.Topologia.nova(2, [{6, :tanh}, {1, :sigmoid}])
      #=> %{
      #     entrada: %{nome: "entrada", unidades: 2},
      #     camadas: [
      #       %{nome: "dense_0", unidades: 6, ativacao: "tanh"},
      #       %{nome: "dense_1", unidades: 1, ativacao: "sigmoid"}
      #     ]
      #   }

  Os nomes seguem a mesma regra do Axon (`dense_0`, `dense_1`...) e por isso
  batem com os nomes dos parâmetros emitidos durante o treino.

  Os widgets aceitam tanto um modelo Axon quanto este mapa; use `nova/2` quando a rede
  não vem do Axon (um perceptron à mão, um algoritmo genético).
  """

  @doc """
  Monta uma topologia sem Axon: `entradas` é o número de entradas e `camadas`, uma lista
  de `{unidades, ativacao}`. Opção `:nome_entrada` (padrão `"entrada"`).
  """
  def nova(entradas, camadas, opts \\ []) when is_integer(entradas) and entradas > 0 do
    if camadas == [], do: raise(ArgumentError, "a rede precisa de pelo menos uma camada")

    %{
      entrada: %{nome: Keyword.get(opts, :nome_entrada, "entrada"), unidades: entradas},
      camadas:
        camadas
        |> Enum.with_index()
        |> Enum.map(fn
          {{u, ativacao}, i} when is_integer(u) and u > 0 ->
            %{nome: "dense_#{i}", unidades: u, ativacao: to_string(ativacao)}

          {outra, _} ->
            raise ArgumentError, "camada deve ser {unidades, ativacao}, veio #{inspect(outra)}"
        end)
    }
  end

  @doc "Aceita uma topologia pronta ou um modelo Axon."
  def de(%{entrada: %{unidades: _}, camadas: [_ | _]} = topologia), do: topologia

  def de(modelo) do
    if Code.ensure_loaded?(Axon) and is_struct(modelo, Axon) do
      apply(__MODULE__, :de_axon, [modelo])
    else
      raise ArgumentError, "esperava um modelo Axon ou uma topologia, veio #{inspect(modelo)}"
    end
  end

  if Code.ensure_loaded?(Axon) do
    @ativacoes ~w(celu elu exp gelu hard_sigmoid hard_silu hard_tanh leaky_relu linear
                  log_sigmoid log_softmax mish relu relu6 selu sigmoid silu softmax softplus
                  softsign tanh)a

    @ignoradas ~w(dropout alpha_dropout feature_alpha_dropout)a

    def de_axon(%Axon{output: saida, nodes: nodes}) do
      {nomes, _} = nomear(saida, nodes, {%{}, %{}})
      [primeiro | resto] = caminho(saida, nodes, [])

      unless primeiro.op_name == :input do
        raise ArgumentError, "a rede precisa começar em um Axon.input/2"
      end

      entrada = %{nome: nomes[primeiro.id], unidades: unidades_entrada(primeiro)}

      camadas =
        resto
        |> Enum.reduce([], fn no, camadas -> adicionar(no, nomes[no.id], camadas) end)
        |> Enum.reverse()

      if camadas == [], do: raise(ArgumentError, "a rede não tem nenhuma camada densa")

      %{entrada: entrada, camadas: camadas}
    end

    defp adicionar(%{op_name: :dense, meta: %{units: u}}, nome, camadas),
      do: [%{nome: nome, unidades: u, ativacao: "linear"} | camadas]

    defp adicionar(%{op_name: op}, _nome, camadas) when op in @ignoradas, do: camadas

    defp adicionar(%{op_name: op}, _nome, [%{ativacao: "linear"} = ultima | resto])
         when op in @ativacoes,
         do: [%{ultima | ativacao: Atom.to_string(op)} | resto]

    defp adicionar(%{op_name: op}, nome, _camadas) when op in @ativacoes,
      do: raise(ArgumentError, "ativação #{nome} precisa vir logo depois de uma camada densa")

    defp adicionar(%{op_name: op}, nome, _camadas),
      do: raise(ArgumentError, "camada #{nome} (#{inspect(op)}) ainda não é suportada pelo grafo")

    defp unidades_entrada(%{opts: opts} = no) do
      case opts[:shape] do
        {_, n} when is_integer(n) ->
          n

        outro ->
          raise ArgumentError,
                "a entrada #{inspect(no.name.(:input, %{}))} precisa de shape {nil, n}, veio #{inspect(outro)}"
      end
    end

    # Mesma regra de nomes do Axon: percorre os pais antes e conta por op_name.
    defp nomear(id, nodes, {nomes, _contagem} = acc) do
      if Map.has_key?(nomes, id) do
        acc
      else
        no = nodes[id]
        {nomes, contagem} = Enum.reduce(no.parent, acc, &nomear(&1, nodes, &2))
        nome = no.name.(no.op_name, contagem)
        {Map.put(nomes, id, nome), Map.update(contagem, no.op_name, 1, &(&1 + 1))}
      end
    end

    defp caminho(id, nodes, acc) do
      no = nodes[id]

      case no.parent do
        [] ->
          [no | acc]

        [pai] ->
          caminho(pai, nodes, [no | acc])

        _ ->
          raise ArgumentError,
                "o grafo ainda só desenha redes em cadeia; #{inspect(no.op_name)} tem várias entradas"
      end
    end
  end
end
