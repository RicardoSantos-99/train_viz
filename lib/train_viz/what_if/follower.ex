defmodule TrainViz.WhatIf.Follower do
  @moduledoc false
  # The experiments of TrainViz.WhatIf followed from events, wherever their branches
  # train (a TrainViz.Fork, or `Run.what_if` in Python): each branch says what it is in
  # its :start event (`forked_from.what_if`). The process answers :branches,
  # :experiments and {:await, names} as a TrainViz.Fork does, so that TrainViz.WhatIf
  # and TrainViz.Kino.WhatIf read either; it has no weights.

  use GenServer

  @separator " › "

  ## Process

  def start(opts) do
    TrainViz.Args.options!(opts, ~w(run id)a, "TrainViz.WhatIf.follow/1")

    base =
      case opts[:run] do
        nil -> raise ArgumentError, "TrainViz.WhatIf.follow/1 needs run: (the run branched)"
        run -> to_string(run)
      end

    id = Keyword.get(opts, :id, {__MODULE__, base})
    {:ok, pid} = GenServer.start(__MODULE__, {base, id})
    # Every run: the branches have their own names.
    TrainViz.listen(id, fn m, meta -> GenServer.cast(pid, {:event, m, meta}) end)
    pid
  end

  def stop(pid) do
    id = GenServer.call(pid, :id)
    TrainViz.stop(id)
    GenServer.stop(pid)
  catch
    :exit, _ -> :ok
  end

  def follower?(pid) when is_pid(pid),
    do: match?({__MODULE__, _, _}, :proc_lib.initial_call(pid))

  def follower?(_), do: false

  @impl true
  def init({base, id}), do: {:ok, %{core: new(base), id: id, reported: MapSet.new(), waiting: []}}

  @impl true
  def handle_cast({:event, m, meta}, state) do
    core = add(state.core, m, meta)
    {:noreply, state |> Map.put(:core, core) |> report() |> reply_waiting()}
  end

  @impl true
  def handle_call(:id, _from, state), do: {:reply, state.id, state}
  def handle_call(:branches, _from, state), do: {:reply, branches(state.core), state}
  def handle_call(:experiments, _from, state), do: {:reply, experiments(state.core), state}
  def handle_call({:model_states, _names}, _from, state), do: {:reply, :none, state}

  def handle_call({:await, names}, from, state) do
    {:noreply, reply_waiting(%{state | waiting: [{from, names} | state.waiting]})}
  end

  defp reply_waiting(state) do
    waiting =
      Enum.reject(state.waiting, fn {from, names} ->
        busy = busy?(state.core, names)
        unless busy, do: GenServer.reply(from, %{})
        not busy
      end)

    %{state | waiting: waiting}
  end

  defp busy?(core, :all), do: busy?(core, Map.keys(core.branches))

  defp busy?(core, names) do
    Enum.any?(names, fn n ->
      match?(%{status: s} when s in [:running, :starting], core.branches[n])
    end)
  end

  # Once every branch of an experiment has ended, its verdict goes to the diagnosis (as
  # TrainViz.Fork does for its own: the same key, so a finding is not doubled).
  defp report(state) do
    done =
      for e <- experiments(state.core),
          not MapSet.member?(state.reported, e.id),
          not busy?(state.core, e.treatment ++ e.placebo),
          do: e

    Enum.reduce(done, state, fn e, state ->
      report_experiment(e, branches(state.core))
      %{state | reported: MapSet.put(state.reported, e.id)}
    end)
  end

  # A result that cannot be read leaves the follower (and its widget) running.
  defp report_experiment(e, branches) do
    result = TrainViz.WhatIf.analyze(e, branches)

    if result.finding,
      do:
        TrainViz.Diagnosis.report(:what_if, [result.finding],
          run: e.from,
          key: {:what_if, e.id},
          epoch: e.epoch
        )
  rescue
    error ->
      require Logger
      Logger.warning("TrainViz.WhatIf.follow/1: experiment #{e.id}: #{Exception.message(error)}")
  end

  ## The experiments, from events

  def new(base) do
    %{
      base: base,
      hyper: %{},
      status: :waiting,
      epoch: nil,
      history: [],
      branches: %{},
      order: [],
      experiments: %{}
    }
  end

  # The base and the branches of it that an experiment started.
  def add(%{base: base} = core, m, %{type: type, run: run} = meta) do
    what_if = branch_of(meta, base)

    cond do
      run == base -> base_event(core, type, m, meta)
      what_if != nil and type == :start -> start_branch(core, run, meta, what_if)
      Map.has_key?(core.branches, run) -> branch_event(core, run, type, m, meta)
      true -> core
    end
  end

  def add(core, _m, _meta), do: core

  defp branch_of(%{type: :start, forked_from: %{run: from, what_if: %{} = w}}, base)
       when from == base,
       do: w

  defp branch_of(_meta, _base), do: nil

  # A new start of the base is another training: what was followed is forgotten.
  defp base_event(core, :start, _m, meta) do
    hyper = with_rate(Map.get(meta, :hyperparams) || %{}, meta)
    %{new(core.base) | hyper: hyper, status: :running}
  end

  defp base_event(core, :epoch, m, meta) do
    epoch = Map.get(meta, :epoch)
    %{core | epoch: epoch, history: core.history ++ [{epoch, m}]}
  end

  defp base_event(core, :done, _m, meta) do
    # The branches that never started will not start now.
    branches =
      Map.new(core.branches, fn
        {n, %{status: :starting} = b} -> {n, %{b | status: :missed}}
        other -> other
      end)

    %{core | status: Map.get(meta, :status) || :completed, branches: branches}
  end

  defp base_event(core, _type, _m, _meta), do: core

  # The learning rate the training had, when its hyperparameters do not say it: whether
  # a change lowers it decides a warning of TrainViz.WhatIf.
  defp with_rate(hyper, %{learning_rate: lr}) when is_number(lr) do
    if Map.has_key?(hyper, :learning_rate) or Map.has_key?(hyper, "learning_rate"),
      do: hyper,
      else: Map.put(hyper, :learning_rate, lr)
  end

  defp with_rate(hyper, _meta), do: hyper

  defp branch_event(core, run, :epoch, m, meta) do
    update(core, run, fn b ->
      epoch = Map.get(meta, :epoch)
      %{b | epoch: epoch, metrics: m, history: b.history ++ [{epoch, m}]}
    end)
  end

  defp branch_event(core, run, :done, _m, meta),
    do: update(core, run, &%{&1 | status: Map.get(meta, :status) || :completed})

  defp branch_event(core, _run, _type, _m, _meta), do: core

  defp update(core, name, fun), do: %{core | branches: Map.update!(core.branches, name, fun)}

  defp start_branch(core, name, meta, w) do
    forked_from = meta.forked_from
    id = w.experiment
    label = to_string(Map.get(w, :change, ""))
    seeds = Map.get(w, :seeds) || [w.seed]

    e =
      core.experiments[id] ||
        %{
          id: id,
          from: core.base,
          change: variant(Map.get(w, :variant, %{})),
          label: label,
          at: nil,
          epoch: forked_from.epoch,
          epochs: Map.get(w, :epochs),
          seeds: seeds,
          hyperparams: core.hyper,
          treatment: [],
          placebo: []
        }

    e = if w.seed in e.seeds, do: e, else: %{e | seeds: e.seeds ++ [w.seed]}

    # A placebo starts at the rate the training had at that point.
    e =
      case meta do
        %{learning_rate: lr} when w.role == :placebo and is_number(lr) ->
          %{
            e
            | hyperparams:
                e.hyperparams |> Map.delete("learning_rate") |> Map.put(:learning_rate, lr)
          }

        _ ->
          e
      end

    # The branches the experiment will start, by the names TrainViz.Fork and the
    # Python package give them: waiting until they do.
    planned =
      for role <- [:treatment, :placebo], seed <- e.seeds do
        {role, seed,
         branch_name(core.base, id, if(role == :treatment, do: label, else: "placebo"), seed)}
      end

    planned =
      if Enum.any?(planned, fn {_, _, n} -> n == name end),
        do: planned,
        else: planned ++ [{w.role, w.seed, name}]

    {core, e} =
      Enum.reduce(planned, {core, e}, fn {role, seed, n}, {core, e} ->
        status = if n == name, do: :running, else: :starting
        known = core.branches[n]

        core =
          if known != nil and n != name,
            do: core,
            else:
              put_branch(core, branch(n, core.base, role, seed, id, forked_from.epoch, status))

        key = if role == :treatment, do: :treatment, else: :placebo
        e = if n in Map.fetch!(e, key), do: e, else: Map.update!(e, key, &(&1 ++ [n]))
        {core, e}
      end)

    %{core | experiments: Map.put(core.experiments, id, e)}
  end

  defp branch(name, parent, role, seed, experiment, epoch, status),
    do: %{
      name: name,
      parent: parent,
      variant: %{},
      epoch: epoch,
      forked_at: epoch,
      status: status,
      metrics: %{},
      history: [],
      role: role,
      experiment: experiment,
      seed: seed
    }

  defp put_branch(core, b) do
    order = if b.name in core.order, do: core.order, else: core.order ++ [b.name]
    %{core | branches: Map.put(core.branches, b.name, b), order: order}
  end

  @doc false
  def branch_name(base, id, what, seed),
    do: "#{base}#{@separator}what if #{id}: #{what} · seed #{seed}"

  # The change as TrainViz.Fork keeps it: atom keys where TrainViz has the atom (a
  # learning rate), the others as they came.
  defp variant(v) when is_map(v) do
    Map.new(v, fn
      {k, val} when is_binary(k) ->
        key =
          try do
            String.to_existing_atom(k)
          rescue
            ArgumentError -> k
          end

        {key, val}

      other ->
        other
    end)
  end

  defp variant(_), do: %{}

  ## As TrainViz.Fork gives them

  def branches(core) do
    base = %{
      name: core.base,
      parent: nil,
      variant: %{},
      epoch: core.epoch,
      forked_at: nil,
      status: core.status,
      metrics: (List.last(core.history) || {nil, %{}}) |> elem(1),
      history: core.history,
      role: :base,
      experiment: nil,
      seed: nil
    }

    [base | Enum.map(core.order, &core.branches[&1])]
  end

  def experiments(core), do: core.experiments |> Map.values() |> Enum.sort_by(& &1.id)
end
