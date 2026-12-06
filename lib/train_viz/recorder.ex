defmodule TrainViz.Recorder do
  @moduledoc """
  Saves training events to a file and plays them back later.

      rec = TrainViz.record("runs/adam.tvr", run: "adam", model: model)
      # ... train ...
      TrainViz.Recorder.stop(rec)

      # another day, in another notebook: the widgets redraw as if it were training
      TrainViz.Kino.Compare.new()
      TrainViz.replay("runs/*.tvr")

  The recorder is a listener like any widget: it saves whatever reaches it (steps,
  epochs with parameters and gradients, generations...), with the time of each event,
  so `replay/2` can reproduce the original pace.

  A file can hold several runs: recording to an existing file appends to it.

  ## Format

  A sequence of frames, each a 4-byte big-endian length followed by
  `:erlang.term_to_binary/2` of the frame. The first frame of each recording is a
  header `{:train_viz_recording, 1, info}`; the next ones are
  `{milliseconds_since_start, measurements, metadata}`. Tensors are stored on
  `Nx.BinaryBackend`.
  """

  use GenServer

  @version 1

  @doc """
  Starts recording to `path` (creating its directory). Returns the recorder pid.

  Options:
    * `:run` — only record events of this run;
    * `:params` — keep the parameters and gradients of epoch events (default `true`;
      `false` keeps only the metrics and makes the file much smaller);
    * `:model` — an Axon model or a topology, saved in the header so widgets can be
      built from the recording alone (see `info/1`);
    * `:until` — `:done` (default) stops by itself when the run ends (the `:done`
      event of `TrainViz.Axon.attach/2`); `:stop` waits for `stop/1`;
    * `:id` — listener id (default: one per path).
  """
  def start(path, opts \\ []) do
    TrainViz.Args.options!(opts, ~w(run params model until id)a, "TrainViz.record/2")
    {:ok, pid} = GenServer.start(__MODULE__, {path, opts})
    pid
  end

  @doc "Stops the recorder, after writing everything it received."
  def stop(recorder) do
    if Process.alive?(recorder), do: GenServer.stop(recorder)
    :ok
  catch
    :exit, _ -> :ok
  end

  @doc """
  Plays back the events of one or more recordings: a path, a wildcard
  (`"runs/*.tvr"`) or a list of them, one after the other.

  Options:
    * `:speed` — `:instant` (default) emits everything at once; a number reproduces
      the original pace that many times faster (`1` is real time);
    * `:max_gap` — longest pause between two events in milliseconds when replaying
      with `:speed` (default 1000), so a slow evaluation does not freeze the replay;
    * `:only` — only replay the run with this name;
    * `:as` — replay under another run name (e.g. `"adam (yesterday)"`).

  Returns the number of events emitted.
  """
  def replay(paths, opts \\ []) do
    TrainViz.Args.options!(opts, ~w(speed max_gap only as)a, "TrainViz.replay/2")
    speed = Keyword.get(opts, :speed, :instant)
    max_gap = Keyword.get(opts, :max_gap, 1000)
    only = Keyword.fetch(opts, :only)
    as = Keyword.fetch(opts, :as)

    paths
    |> expand()
    |> Enum.reduce(0, fn path, count ->
      path
      |> stream()
      |> Stream.filter(fn {_, _, meta} ->
        match?(:error, only) or {:ok, Map.get(meta, :run)} == only
      end)
      |> Enum.reduce({count, nil}, fn {t, measurements, meta}, {n, previous} ->
        pause(speed, previous, t, max_gap)
        meta = if match?({:ok, _}, as), do: Map.put(meta, :run, elem(as, 1)), else: meta
        TrainViz.emit(measurements, meta)
        {n + 1, t}
      end)
      |> elem(0)
    end)
  end

  @doc "All the events of a recording, as `%{t: ms, measurements: m, metadata: meta}`."
  def read(path) do
    path
    |> stream()
    |> Enum.map(fn {t, m, meta} -> %{t: t, measurements: m, metadata: meta} end)
  end

  @doc """
  The headers of a recording (one per recording session appended to the file):
  `%{started_at: DateTime, run: name | nil, topology: topology | nil}`.
  """
  def info(path) do
    for {:header, info} <- frames(path), do: info
  end

  @doc "The run names found in a recording, in order of appearance."
  def runs(path) do
    path |> stream() |> Stream.map(fn {_, _, meta} -> Map.get(meta, :run) end) |> Enum.uniq()
  end

  @doc "Events of a recording, lazily, as `{ms, measurements, metadata}`."
  def stream(path) do
    path
    |> frames()
    |> Stream.flat_map(fn
      {:header, _} -> []
      event -> [event]
    end)
  end

  defp frames(path) do
    Stream.resource(
      fn -> File.open!(path, [:read, :binary, :raw, :read_ahead]) end,
      fn file ->
        case IO.binread(file, 4) do
          <<size::32>> ->
            case IO.binread(file, size) do
              data when byte_size(data) == size -> {[decode(data)], file}
              _ -> {:halt, file}
            end

          _ ->
            {:halt, file}
        end
      end,
      &File.close/1
    )
  end

  defp decode(data) do
    case :erlang.binary_to_term(data) do
      {:train_viz_recording, version, info} when version <= @version ->
        {:header, info}

      {:train_viz_recording, version, _} ->
        raise "recording format #{version} is newer than this TrainViz"

      {t, m, meta} ->
        {t, m, meta}
    end
  end

  defp expand(paths) when is_list(paths), do: Enum.flat_map(paths, &expand/1)

  defp expand(path) do
    case Path.wildcard(path) do
      [] ->
        if File.exists?(path),
          do: [path],
          else: raise(File.Error, reason: :enoent, path: path, action: "read recording")

      list ->
        Enum.sort(list)
    end
  end

  defp pause(:instant, _, _, _), do: :ok
  defp pause(_, nil, _, _), do: :ok

  defp pause(speed, previous, t, max_gap) when is_number(speed) and speed > 0 do
    gap = min((t - previous) / speed, max_gap)
    if gap > 0, do: Process.sleep(round(gap))
  end

  ## Server

  @impl true
  def init({path, opts}) do
    File.mkdir_p!(Path.dirname(path))
    file = File.open!(path, [:append, :binary, :raw])
    run = Keyword.get(opts, :run)
    id = Keyword.get(opts, :id, {__MODULE__, Path.expand(path)})

    topology =
      case Keyword.get(opts, :model) do
        nil -> nil
        model -> TrainViz.Topology.from(model)
      end

    write(
      file,
      {:train_viz_recording, @version,
       %{started_at: DateTime.utc_now(), run: run, topology: topology}}
    )

    me = self()
    keep_params = Keyword.get(opts, :params, true)
    until = Keyword.get(opts, :until, :done)

    TrainViz.listen(
      id,
      fn measurements, meta ->
        meta = if keep_params, do: portable(meta), else: Map.drop(meta, [:params, :gradients])
        event = {measurements, meta}

        # The end of the run is synchronous: when training returns, the file is complete.
        if meta[:type] == :done and until == :done,
          do: call(me, {:event, event, :last}),
          else: GenServer.cast(me, {:event, event})
      end,
      if(run, do: [run: run], else: [])
    )

    {:ok, %{file: file, id: id, start: System.monotonic_time(:millisecond)}}
  end

  defp call(pid, msg) do
    GenServer.call(pid, msg, :infinity)
  catch
    :exit, _ -> :ok
  end

  @impl true
  def handle_cast({:event, event}, state) do
    record(state, event)
    {:noreply, state}
  end

  @impl true
  def handle_call({:event, event, :last}, _from, state) do
    record(state, event)
    {:stop, :normal, :ok, state}
  end

  @impl true
  def terminate(_reason, state) do
    TrainViz.stop(state.id)
    File.close(state.file)
  end

  defp record(state, {measurements, meta}) do
    t = System.monotonic_time(:millisecond) - state.start
    write(state.file, {t, measurements, meta})
  end

  defp write(file, term) do
    data = :erlang.term_to_binary(term, compressed: 6)
    IO.binwrite(file, [<<byte_size(data)::32>>, data])
  end

  # Tensors on the binary backend, so the file does not depend on EXLA or on a device.
  defp portable(%Nx.Tensor{data: %Nx.BinaryBackend{}} = t), do: t
  defp portable(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)
  defp portable(%_{} = struct), do: struct
  defp portable(%{} = map), do: Map.new(map, fn {k, v} -> {k, portable(v)} end)
  defp portable(list) when is_list(list), do: Enum.map(list, &portable/1)
  defp portable(other), do: other
end
