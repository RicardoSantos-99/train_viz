if Code.ensure_loaded?(Axon) do
  defmodule TreinoViz.Axon do
    @moduledoc """
    Adaptador para `Axon.Loop`: anexa handlers que emitem eventos do `TreinoViz`.

        loop |> TreinoViz.Axon.anexar(a_cada: 10)

    Opções:
      * `:a_cada` — emite métricas a cada N iterações (padrão 10). Nunca a cada passo.
      * `:params` — emite os parâmetros no fim de cada época (padrão `true`).
    """

    def anexar(%Axon.Loop{} = loop, opts \\ []) do
      a_cada = Keyword.get(opts, :a_cada, 10)
      contador = :counters.new(1, [])

      loop =
        Axon.Loop.handle_event(loop, :iteration_completed, &passo(&1, contador, a_cada),
          every: a_cada
        )

      if Keyword.get(opts, :params, true) do
        Axon.Loop.handle_event(loop, :epoch_completed, &epoca/1)
      else
        loop
      end
    end

    defp passo(state, contador, a_cada) do
      :counters.add(contador, 1, a_cada)

      TreinoViz.emitir(TreinoViz.para_numeros(state.metrics), %{
        tipo: :passo,
        epoca: state.epoch,
        passo: :counters.get(contador, 1)
      })

      {:continue, state}
    end

    defp epoca(state) do
      TreinoViz.emitir(TreinoViz.para_numeros(state.metrics), %{
        tipo: :epoca,
        epoca: state.epoch,
        params: params(state.step_state)
      })

      {:continue, state}
    end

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
