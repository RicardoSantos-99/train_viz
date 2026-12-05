if Code.ensure_loaded?(Axon) do
  defmodule TrainViz.Axon do
    @moduledoc """
    Adapter for `Axon.Loop`: attaches handlers that emit `TrainViz` events.

        loop |> TrainViz.Axon.attach(every: 10)

    Options:
      * `:every` — emit metrics every N iterations (default 10). Never on every step.
      * `:params` — emit the parameters at the end of each epoch (default `true`).
      * `:run` — name of this training run, added to every event; widgets created with
        the same `run:` only listen to this run.
      * `:hyperparams` — map or keyword list with this run's configuration (learning rate,
        layers...), added to every event; `TrainViz.Kino.Compare` shows it in its table
        and tooltips.
      * `:gradients` — also emit, at the end of each epoch, the loss gradients computed
        on a fixed sample of the data. Takes `[model: m, loss: :binary_cross_entropy, sample: {x, y}]`;
        `:loss` can be the name of an `Axon.Losses` function or a `(y, predicted) -> scalar`
        function. Use a small sample (a few hundred rows): it is computed every epoch.
    """

    def attach(%Axon.Loop{} = loop, opts \\ []) do
      every = Keyword.get(opts, :every, 10)
      run = Keyword.get(opts, :run)
      hyper = Map.new(Keyword.get(opts, :hyperparams, %{}))
      run = {run, hyper}
      counter = :counters.new(1, [])

      loop =
        Axon.Loop.handle_event(loop, :iteration_completed, &step(&1, counter, every, run),
          every: every
        )

      gradients = prepare_gradients(Keyword.get(opts, :gradients))

      if Keyword.get(opts, :params, true) do
        Axon.Loop.handle_event(loop, :epoch_completed, &epoch(&1, gradients, run))
      else
        loop
      end
    end

    # The first iteration of training is skipped: Axon still reports the loss as 0.0 there.
    defp step(%{epoch: 0, iteration: 0} = state, _, _, _), do: {:continue, state}

    defp step(state, counter, every, {run, hyper}) do
      :counters.add(counter, 1, every)

      TrainViz.emit(TrainViz.to_numbers(state.metrics), %{
        type: :step,
        epoch: state.epoch,
        step: :counters.get(counter, 1),
        run: run,
        hyperparams: hyper
      })

      {:continue, state}
    end

    defp epoch(state, gradients, {run, hyper}) do
      meta = %{
        type: :epoch,
        epoch: state.epoch,
        params: params(state.step_state),
        run: run,
        hyperparams: hyper
      }

      meta =
        case gradients do
          nil -> meta
          fun -> Map.put(meta, :gradients, copy(fun.(state.step_state)))
        end

      TrainViz.emit(TrainViz.to_numbers(state.metrics), meta)
      {:continue, state}
    end

    # Builds a step_state -> gradients-of-the-loss-with-respect-to-the-parameters function.
    defp prepare_gradients(nil), do: nil

    defp prepare_gradients(opts) do
      model = Keyword.fetch!(opts, :model)
      {x, y} = Keyword.fetch!(opts, :sample)
      loss = loss_function(Keyword.fetch!(opts, :loss))
      {_init, predict} = Axon.build(model)

      fn
        %{model_state: %Axon.ModelState{} = state} ->
          Nx.Defn.grad(state.data, fn p -> loss.(y, predict.(%{state | data: p}, x)) end)

        _ ->
          %{}
      end
    end

    defp loss_function(name) when is_atom(name),
      do: fn y, predicted -> apply(Axon.Losses, name, [y, predicted, [reduction: :mean]]) end

    defp loss_function(fun) when is_function(fun, 2), do: fun

    # Axon >= 0.7 keeps an %Axon.ModelState{}; older versions, a plain map.
    defp params(%{model_state: %{data: data}}), do: copy(data)
    defp params(%{model_state: data}) when is_map(data), do: copy(data)
    defp params(_), do: %{}

    # Copies to the CPU so the listener does not hold device memory (EXLA/GPU).
    defp copy(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)
    defp copy(%{} = m), do: Map.new(m, fn {k, v} -> {k, copy(v)} end)
    defp copy(v), do: v
  end
end
