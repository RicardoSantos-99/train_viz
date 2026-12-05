defmodule TreinoViz do
  @moduledoc """
  Núcleo do visualizador: o treino só *emite* eventos e quem desenha só *escuta*.

  Todo evento vai para `[:treino_viz, :evento]` via `:telemetry`, com:

    * medidas: mapa de números (`%{loss: 0.3, accuracy: 0.9}`), ou vazio;
    * metadados: `%{tipo: :passo | :epoca | :geracao, ...}`; eventos de época trazem
      `:params`, um mapa aninhado de tensores (camada => %{"kernel" => t, ...});
      eventos de geração (veja `TreinoViz.Genetico`) trazem `:aptidoes` e `:diversidade`.

  Assim o mesmo visualizador serve para perceptron à mão, `Axon.Loop`
  ou algoritmo genético: basta cada um chamar `emitir/2`.
  """

  @evento [:treino_viz, :evento]

  def evento, do: @evento

  @doc "Emite um evento de treino."
  def emitir(medidas, metadados) when is_map(medidas) and is_map(metadados) do
    :telemetry.execute(@evento, medidas, metadados)
  end

  @doc """
  Registra `fun.(medidas, metadados)` como ouvinte. Reusar o mesmo `id`
  substitui o ouvinte anterior (útil ao reexecutar células no Livebook).

  Com `execucao: nome`, só recebe eventos cujo metadado `:execucao` seja `nome`.
  Assim dá para ter widgets de treinos diferentes no mesmo notebook.
  """
  def ouvir(id, fun, opts \\ []) when is_function(fun, 2) do
    :telemetry.detach(id)
    filtro = Keyword.get(opts, :execucao)
    :ok = :telemetry.attach(id, @evento, &__MODULE__.__despachar__/4, {fun, filtro})
  end

  def parar(id), do: :telemetry.detach(id)

  @doc false
  def __despachar__(_evento, medidas, metadados, {fun, nil}), do: fun.(medidas, metadados)

  def __despachar__(_evento, medidas, metadados, {fun, filtro}) do
    if Map.get(metadados, :execucao) == filtro, do: fun.(medidas, metadados), else: :ok
  end

  @doc "Converte tensores escalares em números Elixir."
  def para_numeros(mapa) do
    Map.new(mapa, fn
      {k, %Nx.Tensor{} = t} -> {k, Nx.to_number(t)}
      {k, v} -> {k, v}
    end)
  end
end
