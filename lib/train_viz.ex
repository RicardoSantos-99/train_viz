defmodule TrainViz do
  @moduledoc """
  Core of the visualizer: training only *emits* events and whatever draws only *listens*.

  Every event goes to `[:train_viz, :event]` through `:telemetry`, with:

    * measurements: a map of numbers (`%{loss: 0.3, accuracy: 0.9}`), possibly empty;
    * metadata: `%{type: :start | :step | :epoch | :generation | :done, ...}`. Epoch events carry
      `:params`, a nested map of tensors (layer => %{"kernel" => t, ...}), and their
      measurements may include `"validation_<metric>"` for the held-out set;
      generation events (see `TrainViz.Genetic`) carry `:fitness` and `:diversity`.

  This way the same visualizer works for a hand-written perceptron, an `Axon.Loop`
  or a genetic algorithm: each of them just calls `emit/2`.
  """

  @event [:train_viz, :event]

  def event, do: @event

  @doc "Emits a training event."
  def emit(measurements, metadata) when is_map(measurements) and is_map(metadata) do
    :telemetry.execute(@event, measurements, metadata)
  end

  @doc """
  Registers `fun.(measurements, metadata)` as a listener. Reusing the same `id`
  replaces the previous listener (handy when re-evaluating Livebook cells).

  With `run: name`, it only receives events whose `:run` metadata is `name`.
  That allows widgets for different training runs in the same notebook.
  """
  def listen(id, fun, opts \\ []) when is_function(fun, 2) do
    :telemetry.detach(id)
    filter = Keyword.get(opts, :run)
    :ok = :telemetry.attach(id, @event, &__MODULE__.__dispatch__/4, {fun, filter})
  end

  @doc "Removes the listener registered with `id`."
  def stop(id), do: :telemetry.detach(id)

  @doc false
  def __dispatch__(_event, measurements, metadata, {fun, nil}), do: fun.(measurements, metadata)

  def __dispatch__(_event, measurements, metadata, {fun, filter}) do
    if Map.get(metadata, :run) == filter, do: fun.(measurements, metadata), else: :ok
  end

  @doc """
  Whether `a` is better than `b` for the metric `name`: lower for losses and errors
  (`loss`, `error`, `mse`, `mae`...), higher for everything else.
  """
  def better?(name, a, b) do
    if lower_is_better?(name), do: a < b, else: a > b
  end

  @doc false
  def lower_is_better?(name) do
    name = to_string(name)
    Enum.any?(["loss", "error", "mse", "mae", "rmse", "perplexity"], &String.contains?(name, &1))
  end

  @doc "Records events to a file. See `TrainViz.Recorder.start/2`."
  defdelegate record(path, opts \\ []), to: TrainViz.Recorder, as: :start

  @doc "Plays recorded events back. See `TrainViz.Recorder.replay/2`."
  defdelegate replay(paths, opts \\ []), to: TrainViz.Recorder

  @doc "Converts scalar tensors into Elixir numbers."
  def to_numbers(map) do
    Map.new(map, fn
      {k, %Nx.Tensor{} = t} -> {k, Nx.to_number(t)}
      {k, v} -> {k, v}
    end)
  end
end
