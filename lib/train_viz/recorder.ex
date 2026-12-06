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
  `:erlang.term_to_binary/2` of the frame:

    * `{:train_viz_recording, 2, info}` starts each recording session: its id, start
      time, run, the model's topology and what describes the run (hyperparameters,
      data, backend, versions, git commit, note, tags; see `TrainViz.Run`);
    * `{milliseconds_since_start, measurements, metadata}`, one per event;
    * `{:train_viz_summary, id, runs}` when the recorder stops: per run name, its status,
      counts, hyperparameters and history of metrics, so that `TrainViz.Runs` can list
      runs without reading their events;
    * `{:train_viz_annotation, {id, run}, changes}`, appended at any time by
      `TrainViz.Runs.annotate/2`.

  Tensors are stored on `Nx.BinaryBackend`. Recordings of format 1 (header only) are
  read as well; their summary is computed from the events.
  """

  use GenServer

  @version 2
  # Frames larger than this are events with weights: skipped when only listing runs.
  @small 65_536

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
    * `:id` — listener id (default: one per path);
    * `:hyperparams`, `:note`, `:tags` — describe the run (the hyperparameters given to
      `TrainViz.Axon.attach/2` are taken from its events as well);
    * `:data` — the training data (`x` or `{x, y}`): its shapes and a fingerprint are
      saved, to tell later which runs used the same data;
    * `:git` — save the commit of the current folder's git repository and whether it
      had uncommitted changes (default `true`; nothing is saved outside a repository).

  When the recorder stops, it writes a summary of each run (status, metrics by epoch,
  what the events hold), read by `TrainViz.Runs`.
  """
  def start(path, opts \\ []) do
    TrainViz.Args.options!(
      opts,
      ~w(run params model until id hyperparams note tags data git)a,
      "TrainViz.record/2"
    )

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
      events =
        Stream.filter(stream(path), fn {_, _, meta} ->
          match?(:error, only) or {:ok, Map.get(meta, :run)} == only
        end)

      count + play(events, speed, max_gap, as)
    end)
  end

  @doc false
  # The events of one run of one recording session, played back (`TrainViz.Runs`).
  def replay_session(path, session, name, opts) do
    path
    |> stream(session: session)
    |> Stream.filter(fn {_, _, meta} -> Map.get(meta, :run) == name end)
    |> play(
      Keyword.get(opts, :speed, :instant),
      Keyword.get(opts, :max_gap, 1000),
      Keyword.fetch(opts, :as)
    )
  end

  defp play(events, speed, max_gap, as) do
    events
    |> Enum.reduce({0, nil}, fn {t, measurements, meta}, {n, previous} ->
      pause(speed, previous, t, max_gap)
      meta = if match?({:ok, _}, as), do: Map.put(meta, :run, elem(as, 1)), else: meta
      TrainViz.emit(measurements, meta)
      {n + 1, t}
    end)
    |> elem(0)
  end

  @doc "All the events of a recording, as `%{t: ms, measurements: m, metadata: meta}`."
  def read(path) do
    path
    |> stream()
    |> Enum.map(fn {t, m, meta} -> %{t: t, measurements: m, metadata: meta} end)
  end

  @doc """
  The headers of a recording (one per recording session appended to the file):
  `%{id: id, started_at: DateTime, run: name | nil, topology: topology | nil, ...}`.
  """
  def info(path) do
    for {:header, info} <- scan(path), do: info
  end

  @doc "The run names found in a recording, in order of appearance."
  def runs(path) do
    path |> stream() |> Stream.map(fn {_, _, meta} -> Map.get(meta, :run) end) |> Enum.uniq()
  end

  @doc """
  Events of a recording, lazily, as `{ms, measurements, metadata}`. With
  `session: id`, only the events of that recording session (see `info/1`).
  """
  def stream(path, opts \\ []) do
    session = Keyword.get(opts, :session)

    path
    |> frames()
    |> Stream.transform(nil, fn
      {:header, info}, _ -> {[], info.id}
      {:summary, _, _}, current -> {[], current}
      {:annotation, _, _}, current -> {[], current}
      event, current -> {if(session in [nil, current], do: [event], else: []), current}
    end)
  end

  @doc false
  # Every frame, decoded; events larger than @small (weights) are left out as
  # `:skipped` when `skip: true`. Headers get an `:id` (format 1 had none: the index of
  # the session in the file).
  def scan(path, opts \\ []), do: frames(path, Keyword.get(opts, :skip, true))

  defp frames(path, skip \\ false) do
    Stream.resource(
      fn -> {File.open!(path, [:read, :binary, :raw, :read_ahead]), 0} end,
      fn {file, sessions} ->
        case IO.binread(file, 4) do
          <<size::32>> when skip and size > @small ->
            {:ok, _} = :file.position(file, {:cur, size})
            {[:skipped], {file, sessions}}

          <<size::32>> ->
            case IO.binread(file, size) do
              data when byte_size(data) == size ->
                case decode(data) do
                  {:header, info} ->
                    {[{:header, Map.put_new(info, :id, "#{sessions}")}], {file, sessions + 1}}

                  frame ->
                    {[frame], {file, sessions}}
                end

              _ ->
                {:halt, {file, sessions}}
            end

          _ ->
            {:halt, {file, sessions}}
        end
      end,
      fn {file, _} -> File.close(file) end
    )
  end

  defp decode(data) do
    case :erlang.binary_to_term(data) do
      {:train_viz_recording, version, info} when version <= @version ->
        {:header, info}

      {:train_viz_recording, version, _} ->
        raise "recording format #{version} is newer than this TrainViz"

      {:train_viz_summary, id, runs} ->
        {:summary, id, runs}

      {:train_viz_annotation, key, changes} ->
        {:annotation, key, changes}

      {t, m, meta} ->
        {t, m, meta}
    end
  end

  @doc false
  # Appends a frame to a recording (annotations).
  def append(path, term) do
    File.open!(path, [:append, :binary, :raw], &write(&1, term))
    :ok
  end

  @doc false
  # The recorder writing session `id`, if it is alive.
  def recording?(id) do
    case :persistent_term.get({__MODULE__, id}, nil) do
      pid when is_pid(pid) -> Process.alive?(pid)
      _ -> false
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

    session = 8 |> :crypto.strong_rand_bytes() |> Base.encode16(case: :lower)

    header = %{
      id: session,
      started_at: DateTime.utc_now(),
      run: run,
      topology: topology(Keyword.get(opts, :model)),
      hyperparams: Map.new(Keyword.get(opts, :hyperparams, %{})),
      note: Keyword.get(opts, :note),
      tags: opts |> Keyword.get(:tags, []) |> List.wrap() |> Enum.map(&to_string/1),
      data: data(Keyword.get(opts, :data)),
      backend: inspect(Nx.default_backend()),
      compiler: Nx.Defn.default_options() |> Keyword.get(:compiler) |> inspect(),
      versions: versions(),
      git: if(Keyword.get(opts, :git, true), do: git())
    }

    write(file, {:train_viz_recording, @version, header})
    :persistent_term.put({__MODULE__, session}, self())

    me = self()
    keep_params = Keyword.get(opts, :params, true)
    until = Keyword.get(opts, :until, :done)

    TrainViz.listen(
      id,
      fn measurements, meta ->
        # What the event holds and the size of the model, before the weights are dropped.
        has = TrainViz.Run.has(measurements, meta)
        has = if keep_params, do: has, else: has -- [:params, :gradients]

        meta =
          case meta do
            %{params: %{} = params} when not keep_params ->
              meta
              |> Map.drop([:params, :gradients])
              |> Map.put(:params_count, TrainViz.Run.count_params(params))

            _ when not keep_params ->
              Map.drop(meta, [:params, :gradients])

            _ ->
              portable(meta)
          end

        event = {measurements, meta, has}

        # The end of the run is synchronous: when training returns, the file is complete.
        if meta[:type] == :done and until == :done,
          do: call(me, {:event, event, :last}),
          else: GenServer.cast(me, {:event, event})
      end,
      if(run, do: [run: run], else: [])
    )

    {:ok,
     %{
       file: file,
       id: id,
       session: session,
       start: System.monotonic_time(:millisecond),
       summary: TrainViz.Run.summary_new()
     }}
  end

  defp call(pid, msg) do
    GenServer.call(pid, msg, :infinity)
  catch
    :exit, _ -> :ok
  end

  @impl true
  def handle_cast({:event, event}, state) do
    {:noreply, record(state, event)}
  end

  @impl true
  def handle_call({:event, event, :last}, _from, state) do
    {:stop, :normal, :ok, record(state, event)}
  end

  @impl true
  def terminate(_reason, state) do
    TrainViz.stop(state.id)

    write(
      state.file,
      {:train_viz_summary, state.session, TrainViz.Run.summary_finish(state.summary)}
    )

    File.close(state.file)
    :persistent_term.erase({__MODULE__, state.session})
  end

  defp record(state, {measurements, meta, has}) do
    t = System.monotonic_time(:millisecond) - state.start
    write(state.file, {t, measurements, meta})
    %{state | summary: TrainViz.Run.summary_add(state.summary, t, measurements, meta, has)}
  end

  defp topology(nil), do: nil

  # Only chains of dense layers have a topology; other models are recorded without it.
  defp topology(model) do
    TrainViz.Topology.from(model)
  rescue
    ArgumentError -> nil
  end

  defp data(nil), do: nil

  defp data(data) do
    tensors = if is_tuple(data), do: Tuple.to_list(data), else: [data]
    tensors = Enum.map(tensors, &TrainViz.Args.tensor!(&1, "data"))
    {:data, fingerprint} = TrainViz.Selection.link(hd(tensors), [])
    %{fingerprint: fingerprint, shapes: Enum.map(tensors, &Nx.shape/1)}
  end

  defp versions do
    apps =
      for app <- [:nx, :axon, :exla, :train_viz],
          vsn = Application.spec(app, :vsn),
          into: %{},
          do: {app, to_string(vsn)}

    Map.merge(apps, %{elixir: System.version(), otp: System.otp_release()})
  end

  defp git do
    with git when is_binary(git) <- System.find_executable("git"),
         {sha, 0} <- System.cmd(git, ["rev-parse", "HEAD"], stderr_to_stdout: true),
         {status, 0} <- System.cmd(git, ["status", "--porcelain"], stderr_to_stdout: true) do
      %{commit: String.trim(sha), dirty: String.trim(status) != ""}
    else
      _ -> nil
    end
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
