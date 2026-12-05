if Code.ensure_loaded?(Axon) do
  defmodule TreinoViz.Axon do
    @moduledoc """
    Adaptador para `Axon.Loop`: anexa handlers que emitem eventos do `TreinoViz`.

        loop |> TreinoViz.Axon.anexar(a_cada: 10)

    Opções:
      * `:a_cada` — emite métricas a cada N iterações (padrão 10). Nunca a cada passo.
      * `:params` — emite os parâmetros no fim de cada época (padrão `true`).
      * `:execucao` — nome deste treino, posto em todos os eventos; widgets criados com a
        mesma `execucao:` só ouvem este treino.
      * `:hiperparametros` — mapa ou keyword com a configuração deste treino (taxa, camadas...),
        posto em todos os eventos; o `TreinoViz.Kino.Comparar` mostra na tabela e nas dicas.
      * `:gradientes` — também emite, no fim de cada época, os gradientes da perda calculados
        numa amostra fixa dos dados. Recebe `[modelo: m, perda: :binary_cross_entropy, amostra: {x, y}]`;
        `:perda` pode ser o nome de uma função de `Axon.Losses` ou uma função `(y, previsto) -> escalar`.
        Use uma amostra pequena (algumas centenas de linhas): o cálculo roda a cada época.
    """

    def anexar(%Axon.Loop{} = loop, opts \\ []) do
      a_cada = Keyword.get(opts, :a_cada, 10)
      execucao = Keyword.get(opts, :execucao)
      hiper = Map.new(Keyword.get(opts, :hiperparametros, %{}))
      execucao = {execucao, hiper}
      contador = :counters.new(1, [])

      loop =
        Axon.Loop.handle_event(loop, :iteration_completed, &passo(&1, contador, a_cada, execucao),
          every: a_cada
        )

      gradientes = preparar_gradientes(Keyword.get(opts, :gradientes))

      if Keyword.get(opts, :params, true) do
        Axon.Loop.handle_event(loop, :epoch_completed, &epoca(&1, gradientes, execucao))
      else
        loop
      end
    end

    # A primeira iteração do treino é pulada: nela o Axon ainda reporta a perda como 0,0.
    defp passo(%{epoch: 0, iteration: 0} = state, _, _, _), do: {:continue, state}

    defp passo(state, contador, a_cada, {execucao, hiper}) do
      :counters.add(contador, 1, a_cada)

      TreinoViz.emitir(TreinoViz.para_numeros(state.metrics), %{
        tipo: :passo,
        epoca: state.epoch,
        passo: :counters.get(contador, 1),
        execucao: execucao,
        hiperparametros: hiper
      })

      {:continue, state}
    end

    defp epoca(state, gradientes, {execucao, hiper}) do
      meta = %{
        tipo: :epoca,
        epoca: state.epoch,
        params: params(state.step_state),
        execucao: execucao,
        hiperparametros: hiper
      }

      meta =
        case gradientes do
          nil -> meta
          fun -> Map.put(meta, :gradientes, copiar(fun.(state.step_state)))
        end

      TreinoViz.emitir(TreinoViz.para_numeros(state.metrics), meta)
      {:continue, state}
    end

    # Monta uma função step_state -> gradientes da perda em relação aos parâmetros.
    defp preparar_gradientes(nil), do: nil

    defp preparar_gradientes(opts) do
      modelo = Keyword.fetch!(opts, :modelo)
      {x, y} = Keyword.fetch!(opts, :amostra)
      perda = funcao_perda(Keyword.fetch!(opts, :perda))
      {_init, prever} = Axon.build(modelo)

      fn
        %{model_state: %Axon.ModelState{} = estado} ->
          Nx.Defn.grad(estado.data, fn p -> perda.(y, prever.(%{estado | data: p}, x)) end)

        _ ->
          %{}
      end
    end

    defp funcao_perda(nome) when is_atom(nome),
      do: fn y, previsto -> apply(Axon.Losses, nome, [y, previsto, [reduction: :mean]]) end

    defp funcao_perda(fun) when is_function(fun, 2), do: fun

    # Axon >= 0.7 guarda um %Axon.ModelState{}; versões antigas, um mapa simples.
    defp params(%{model_state: %{data: data}}), do: copiar(data)
    defp params(%{model_state: data}) when is_map(data), do: copiar(data)
    defp params(_), do: %{}

    # Copia para a CPU para que o ouvinte não segure memória do dispositivo (EXLA/GPU).
    defp copiar(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)
    defp copiar(%{} = m), do: Map.new(m, fn {k, v} -> {k, copiar(v)} end)
    defp copiar(v), do: v
  end
end
