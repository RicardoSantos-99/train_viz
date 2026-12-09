defmodule TrainViz.Diagnosis do
  @moduledoc """
  Everything the analyses of a training found, in one list, most serious first.

      TrainViz.diagnose("runs/adam.tvr")     # a recorded run
      TrainViz.Kino.Diagnosis.new()          # live, in Livebook

  The findings come from two places:

    * computed here from the training's own events: `TrainViz.Health` (from the loss,
      the metrics, the weights and the gradients) and `TrainViz.Performance` (from
      their timing);
    * reported by the analyses that need the model and data to look at, as `:findings`
      events: `TrainViz.Calibration`, `TrainViz.Slices` and their widgets report theirs
      at every epoch, under the run of the epoch they looked at. Being events, they are
      recorded with the run (`TrainViz.record/2`) and follow it to another machine
      (`TrainViz.Remote`), so a diagnosis read weeks later still has them.

  Anything else can report findings too, with `report/3`: the checks of the data
  before training, your own.

      report = TrainViz.Data.check(x, y)
      TrainViz.Diagnosis.report(:data, report.findings, run: "adam")

  Each finding is a map with `:source` (`"health"`, `"calibration"`...), `:id`,
  `:level` (`"critical"`, `"warning"`, `"info"` or `"good"`), `:title`, `:detail`,
  `:hint` (what to try, when there is one), `:epoch` (as of which epoch it was found,
  when known), `:active` (`false` for a problem of the health checks that went away),
  and `:widget`, the module that shows it. A source that reports again replaces what it
  reported before: the list is the latest word of each.
  """

  alias TrainViz.{Health, Performance}

  @levels %{"critical" => 0, "warning" => 1, "info" => 2, "good" => 3}

  @widgets %{
    "health" => TrainViz.Kino.Health,
    "performance" => TrainViz.Kino.Performance,
    "calibration" => TrainViz.Kino.Calibration,
    "slices" => TrainViz.Kino.Slices,
    "data" => TrainViz.Kino.Data,
    "what_if" => TrainViz.Kino.WhatIf
  }

  @doc """
  A new diagnosis. Options: `:loss` (the name of the loss, for `TrainViz.Health`) and
  `:batch_size` (for `TrainViz.Performance`).
  """
  def new(opts \\ []) do
    TrainViz.Args.options!(opts, ~w(loss batch_size)a, "TrainViz.Diagnosis.new/1")

    %{
      health: Health.new(Keyword.take(opts, [:loss])),
      perf: Performance.new(Keyword.take(opts, [:batch_size])),
      opts: opts,
      reported: %{},
      order: 0,
      epoch: nil
    }
  end

  @doc "Updates the diagnosis with one event."
  def observe(state, measurements, meta) do
    case meta do
      %{type: :start} ->
        %{new(state.opts) | reported: drop_computed(state.reported)}

      %{type: :findings, findings: findings} ->
        source = to_string(Map.get(meta, :source, "other"))
        key = {source, Map.get(meta, :key)}

        entry = %{
          source: source,
          epoch: Map.get(meta, :epoch),
          findings: List.wrap(findings),
          order: Map.get(state.reported, key, %{order: state.order}).order
        }

        %{state | reported: Map.put(state.reported, key, entry), order: state.order + 1}

      %{type: type} when type in [:step, :epoch] ->
        %{
          state
          | health: Health.observe(state.health, measurements, meta),
            perf: Performance.observe(state.perf, meta),
            epoch: if(type == :epoch, do: Map.get(meta, :epoch), else: state.epoch)
        }

      _ ->
        state
    end
  end

  # A new training starts the computed findings over; what was reported before it (the
  # data checks) stays.
  defp drop_computed(reported),
    do: Map.reject(reported, fn {_, e} -> e.epoch != nil end)

  @doc "The findings, most serious first (see the moduledoc for their keys)."
  def findings(state) do
    health =
      for a <- Health.alerts(state.health) do
        normalize("health", a, nil, a.order)
        |> Map.merge(%{active: a.active, since: a.since, epoch: epoch_of(a.last)})
      end

    perf =
      case Performance.summary(state.perf) do
        %{findings: [_ | _] = fs} ->
          fs
          |> Enum.with_index()
          |> Enum.map(fn {f, i} -> normalize("performance", f, state.epoch, i) end)

        _ ->
          []
      end

    # Two reporters of the same source (two calibration widgets, say) may find the same
    # thing: it is listed once.
    reported =
      for(
        {_, e} <- state.reported,
        {f, i} <- Enum.with_index(e.findings),
        do: normalize(e.source, f, e.epoch, 1000 + e.order * 100 + i)
      )
      |> Enum.sort_by(& &1.order)
      |> Enum.uniq_by(&{&1.source, &1.id, &1.title, &1.detail})

    (health ++ perf ++ reported)
    |> Enum.sort_by(&{@levels[&1.level] || 2, not &1.active, &1.order})
    |> Enum.map(&Map.delete(&1, :order))
  end

  defp normalize(source, f, epoch, order) do
    %{
      source: source,
      id: to_string(get(f, :id) || "finding"),
      level: level(get(f, :level)),
      title: to_string(get(f, :title) || ""),
      detail: to_string(get(f, :detail) || ""),
      hint: get(f, :hint),
      epoch: epoch,
      active: true,
      widget: Map.get(@widgets, source),
      order: order
    }
  end

  defp get(f, key), do: Map.get(f, key, Map.get(f, to_string(key)))

  defp level(l) when is_atom(l) and l != nil, do: level(to_string(l))
  defp level(l) when is_map_key(@levels, l), do: l
  defp level(_), do: "info"

  defp epoch_of(where) when is_binary(where) do
    case Regex.run(~r/epoch (\d+)/, where) do
      [_, e] -> String.to_integer(e)
      _ -> nil
    end
  end

  defp epoch_of(_), do: nil

  @doc """
  The diagnosis in short: `%{headline, counts, epoch, findings}`. `counts` has the
  number of active findings of each level; `headline` says the most serious in a line.
  """
  def summary(state) do
    findings = findings(state)
    active = Enum.filter(findings, & &1.active)
    counts = Map.new(Map.keys(@levels), fn l -> {l, Enum.count(active, &(&1.level == l))} end)

    %{
      headline: headline(active, counts),
      counts: counts,
      epoch: state.epoch,
      findings: findings
    }
  end

  defp headline([], _), do: "Nothing found yet."

  defp headline(active, counts) do
    case Enum.find(active, &(&1.level in ["critical", "warning"])) do
      nil ->
        "Nothing serious found" <>
          if(counts["info"] > 0, do: " (#{plural(counts["info"], "note")}).", else: ".")

      top ->
        serious =
          [
            counts["critical"] > 0 && plural(counts["critical"], "critical problem"),
            counts["warning"] > 0 && plural(counts["warning"], "warning")
          ]
          |> Enum.filter(& &1)
          |> Enum.join(" and ")

        "#{String.capitalize(serious)}. First: #{top.title}."
    end
  end

  defp plural(1, word), do: "1 #{word}"
  defp plural(n, word), do: "#{n} #{word}s"

  @doc """
  The diagnosis of a recorded run (a `TrainViz.Run` or a recording's path): its events
  read again through `observe/3`. Options: `:run` (the name of the run, when a file
  holds several; default the last one), and those of `new/1`. Returns `summary/1`.
  """
  def run(run, opts \\ []) do
    TrainViz.Args.options!(opts, ~w(run loss batch_size)a, "TrainViz.diagnose/2")
    run = TrainViz.Report.resolve(run, opts[:run])

    state =
      run.path
      |> TrainViz.Recorder.stream(session: run.session)
      |> Stream.filter(fn {_, _, meta} -> Map.get(meta, :run) == run.name end)
      |> Enum.reduce(new(Keyword.drop(opts, [:run])), fn {_, m, meta}, acc ->
        observe(acc, m, meta)
      end)

    summary(state)
  end

  @doc """
  Reports `findings` (maps with `:id`, `:level`, `:title`, `:detail`, and optionally
  `:hint`) from `source` (an atom or a string), as a `:findings` event. Options: `:run`,
  `:epoch` (as of which epoch), `:key`, which tells apart two reporters of the same
  source (two calibration widgets on different sets): each replaces only its own, and
  `:wait` (`true`: for findings reported from the training process, the training waits
  for the actions of `act/2` on them, as it does at the end of an epoch).
  """
  def report(source, findings, opts \\ []) do
    TrainViz.Args.options!(opts, ~w(run epoch key wait)a, "TrainViz.Diagnosis.report/3")

    TrainViz.emit(%{}, %{
      type: :findings,
      source: to_string(source),
      key: opts[:key],
      findings: Enum.map(findings, &plain/1),
      run: opts[:run],
      epoch: opts[:epoch],
      wait: opts[:wait] == true
    })
  end

  ## Findings that act

  @doc """
  Acts when a finding appears in a training: keeps a checkpoint, lowers the learning
  rate, stops, breaks, asks what if. `on` maps a finding's id (or `{source, id}`) to an
  action, or to a list of them:

      TrainViz.Diagnosis.act(
        %{"overfitting" => :checkpoint, "plateau" => {:learning_rate_by, 0.5}, "nan" => :stop},
        run: "adam"
      )

  The actions: `:checkpoint` (the state now, with the finding's id as its reason: see
  `TrainViz.Checkpoint`), `{:learning_rate, x}`, `{:learning_rate_by, f}` (see
  `TrainViz.Control.change/2`), `:pause`, `:stop`, `:break`, `{:what_if, fork, change}`
  or `{:what_if, fork, change, opts}`, or `fun.(finding)`. Each acts once per finding
  and training, when the finding first shows up active (a "good" finding never acts).
  `TrainViz.Kino.Diagnosis` does the same with its `:on` option.

  ## Breakpoints

  A finding seen at the end of an epoch acts before the next epoch starts: the
  training waits for the decision. So `:break` stops the training *at the end of that
  epoch*: it keeps a checkpoint there (the finding's id as its reason), pauses, and says
  why (a `:change` event of kind `:break`, which `TrainViz.Kino.Progress` lists). While
  it is paused there, the widgets show that moment, the learning rate can be changed,
  and the forks and experiments asked start from that very state; Resume (or
  `TrainViz.Control.request(run, :resume)`) goes on. The training waits 5 seconds at
  most for a decision: a function given as an action should be quick, or hand its work
  to another process.

  Findings that the training reports itself, as it goes, are decided the same way: a
  `"loss_spike"` of `TrainViz.Flight` (`flight: true` in `TrainViz.Axon.attach/2`)
  with `:break` pauses the training right after the step whose loss jumped, with the
  weights it left. (A `:what_if` asked there starts at the end of that epoch.)

  `{:what_if, fork, change}` asks `TrainViz.WhatIf.ask/3` on `fork` (a
  `TrainViz.Fork` process following the run, or, for a training in Python that
  branches itself, a process of `TrainViz.WhatIf.follow/1`), from the run of the
  finding, at the end of that epoch: the change in a few branches, against as many
  placebo branches.
  `opts` are those of `TrainViz.WhatIf.ask/3` (`seeds:`, `epochs:`):

      TrainViz.Diagnosis.act(
        %{"overfitting" => [:break, {:what_if, fork, [dropout: 0.3], seeds: 5}]},
        run: "base"
      )

  stops the training at the first epoch it overfits, and tests more dropout against
  chance from there while it waits.

  Returns the pid of the process that listens; options: `:run` (only this run; otherwise
  every run is diagnosed on its own, a base and its forks too, and the actions go to the
  run of the finding), `:id` (listener id), and those of `new/1`.
  """
  def act(on, opts \\ []) do
    TrainViz.Args.options!(opts, ~w(run id loss batch_size)a, "TrainViz.Diagnosis.act/2")
    on = actions!(on)
    id = Keyword.get(opts, :id, {__MODULE__, :act, opts[:run]})
    TrainViz.stop(id)
    # Acting again with the same id replaces the previous one.
    with pid when is_pid(pid) <- :persistent_term.get({__MODULE__, id}, nil), do: send(pid, :stop)

    pid = spawn(fn -> acting(%{}, Keyword.take(opts, [:loss, :batch_size]), on, opts[:run]) end)

    :persistent_term.put({__MODULE__, id}, pid)

    TrainViz.listen(
      id,
      fn m, meta ->
        case meta[:type] do
          # The training waits for the decision on its epoch (see Breakpoints).
          :epoch -> decide(pid, m, meta)
          :findings when meta.wait == true -> decide(pid, m, meta)
          type when type in [:start, :step, :findings] -> send(pid, {:event, m, meta})
          _ -> :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    pid
  end

  # Sends the event to the process that acts, and waits (5 s at most) until it has.
  defp decide(pid, m, meta) do
    ref = Process.monitor(pid)
    send(pid, {:event, m, meta, {self(), ref}})

    receive do
      {^ref, :acted} -> Process.demonitor(ref, [:flush])
      {:DOWN, ^ref, :process, _, _} -> :ok
    after
      5_000 -> Process.demonitor(ref, [:flush])
    end

    :ok
  end

  # A diagnosis per run: without `run:`, several can train at once (a base and its
  # forks), and the start of one must not clear what was seen of the others.
  defp acting(runs, new_opts, on, run) do
    receive do
      {:event, m, meta} ->
        acting(act_on(runs, new_opts, on, run, m, meta), new_opts, on, run)

      {:event, m, meta, {from, ref}} ->
        runs = act_on(runs, new_opts, on, run, m, meta)
        send(from, {ref, :acted})
        acting(runs, new_opts, on, run)

      :stop ->
        :ok
    end
  end

  defp act_on(runs, new_opts, on, run, m, meta) do
    name = run || meta[:run]
    {state, acted} = Map.get_lazy(runs, name, fn -> {new(new_opts), MapSet.new()} end)
    {state, acted} = step_acting(state, acted, on, name, m, meta)
    Map.put(runs, name, {state, acted})
  end

  @doc false
  def step_acting(state, acted, on, run, measurements, meta) do
    acted = if meta[:type] == :start, do: MapSet.new(), else: acted
    state = observe(state, measurements, meta)
    {due, acted} = due(state, acted, on)

    for {actions, f} <- due,
        action <- List.wrap(actions),
        do: perform(run, action, Map.put(f, :epoch, meta[:epoch]))

    {state, acted}
  end

  @doc false
  def due(state, acted, on) do
    state
    |> findings()
    |> Enum.filter(&(&1.active and &1.level != "good"))
    |> Enum.reduce({[], acted}, fn f, {due, acted} ->
      action = Map.get(on, {f.source, f.id}) || Map.get(on, f.id)

      if action && not MapSet.member?(acted, {f.source, f.id}),
        do: {due ++ [{action, f}], MapSet.put(acted, {f.source, f.id})},
        else: {due, acted}
    end)
  end

  @doc false
  def actions!(on) when is_map(on) or is_list(on) do
    Map.new(on, fn {key, action} ->
      key =
        case key do
          {source, id} -> {to_string(source), to_string(id)}
          id when is_binary(id) or is_atom(id) -> to_string(id)
        end

      Enum.each(List.wrap(action), &check_action!/1)
      {key, action}
    end)
  end

  defp check_action!(action) when action in [:checkpoint, :pause, :stop, :break], do: :ok
  defp check_action!(fun) when is_function(fun, 1), do: :ok

  defp check_action!({:what_if, fork, change}), do: check_action!({:what_if, fork, change, []})

  defp check_action!({:what_if, fork, change, opts})
       when is_pid(fork) and (is_list(change) or is_map(change)) and is_list(opts) do
    if change == [] or change == %{},
      do: raise(ArgumentError, "a :what_if action needs a change, got: #{inspect(change)}")

    :ok
  end

  defp check_action!({kind, _} = change) when kind in [:learning_rate, :learning_rate_by],
    do: TrainViz.Control.check_change!(change)

  defp check_action!(other),
    do:
      raise(
        ArgumentError,
        "an action is :checkpoint, {:learning_rate, x}, {:learning_rate_by, f}, :pause, " <>
          ":stop, :break, {:what_if, fork, change}, {:what_if, fork, change, opts} or a " <>
          "function of the finding (or a list of these), got: #{inspect(other)}"
      )

  defp perform(run, :checkpoint, f), do: TrainViz.Control.change(run, {:checkpoint, f.id})

  defp perform(run, :break, f) do
    TrainViz.Control.change(run, {:checkpoint, f.id})
    TrainViz.Control.request(run, :pause)

    TrainViz.emit(%{}, %{
      type: :change,
      change: :break,
      run: run,
      epoch: f.epoch,
      finding: f.id,
      source: f.source,
      title: f.title
    })
  end

  defp perform(run, {:what_if, fork, change}, f),
    do: perform(run, {:what_if, fork, change, []}, f)

  defp perform(run, {:what_if, fork, change, opts}, _f) do
    # TrainViz.WhatIf needs Axon; a fork that is gone, or that does not follow this run,
    # leaves the training as it is.
    apply(TrainViz.WhatIf, :ask, [fork, change, Keyword.merge([from: run], opts)])
  rescue
    error ->
      require Logger

      Logger.warning(
        "TrainViz.Diagnosis: :what_if on #{inspect(run)}: #{Exception.message(error)}"
      )
  catch
    :exit, _ -> :ok
  end

  defp perform(run, action, _f) when action in [:pause, :stop],
    do: TrainViz.Control.request(run, action)

  defp perform(_run, fun, f) when is_function(fun, 1), do: fun.(f)
  defp perform(run, change, _f), do: TrainViz.Control.change(run, change)

  # Only what a finding says, so that the event is small and recordable.
  defp plain(f) do
    for key <- [:id, :level, :title, :detail, :hint],
        v = get(f, key),
        v != nil,
        into: %{},
        do: {key, if(key in [:id, :level], do: to_string(v), else: v)}
  end
end
