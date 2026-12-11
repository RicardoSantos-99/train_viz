defmodule Tycho.Search do
  @moduledoc """
  Hyperparameter search: sample configurations, train each one, keep the best.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      space = %{
        lr: {:log, 1.0e-4, 0.3},
        units: {:log_int, 4, 64},
        optimizer: [:adam, :sgd]
      }

      result =
        Tycho.Search.run(space, fn config, run ->
          model(config.units)
          |> Axon.Loop.trainer(:binary_cross_entropy, optimizer(config), log: 0)
          |> Tycho.Axon.attach(run: run, hyperparams: config, validation: {x_val, y_val}, ...)
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 30)
        end, trials: 30)

      result.best.config

  The function trains one configuration under the run name it receives; the search
  listens to that run's epoch events and keeps the best value of the metric. (It may also
  just return a number, for training that does not emit events.) `Tycho.Kino.Search`
  draws the trials as they finish, in 3D.

  ## The space

  A map or keyword list, `name => spec`:

    * `{:log, lo, hi}`: a float, uniform on a log scale (learning rates, decays);
    * `{:float, lo, hi}`: a float, uniform;
    * `{:int, lo, hi}`: an integer, uniform, both ends included;
    * `{:log_int, lo, hi}`: an integer, uniform on a log scale (units, batch sizes);
    * a list: one of its elements (`[:adam, :sgd]`);
    * anything else: a fixed value, passed as it is.

  The configuration reaches the function as a map with the same keys.

  ## Options

    * `:trials`: how many configurations (default 20);
    * `:sampler`: `:random` (Monte Carlo, the default), `:latin` (Latin hypercube:
      every range cut into `trials` slices, each slice used once) or `:halton` (a
      low-discrepancy sequence). The last two cover the space more evenly when there are
      few trials;
    * `:seed`: the samples depend only on it (default 0);
    * `:metric`: the measurement to optimize (default: `"validation_loss"` when the
      trial reports it, `"loss"` otherwise);
    * `:mode`: `:min` (lower is better) or `:max` (default: what the trials declare in
      `modes:` of `Tycho.Axon.attach/2`, or the metric's name, see `Tycho.better?/4`);
    * `:max_concurrency`: trials at the same time (default 1). On the CPU without EXLA,
      Nx is plain Elixir, so a few concurrent trials use a few cores;
    * `:prune`: `:median` stops a trial whose best value so far is worse than the
      median of the other trials at the same epoch (the median stopping rule), after
      `:prune_warmup` (default 0.25) of its epochs and once 4 trials got that far. It
      stops through `Tycho.Control`, which `Tycho.Axon.attach/2` honors; a hand-written
      training calls `Tycho.Control.check(run)` after each epoch event, and says how many
      epochs it has in its `:start` event, for `:prune_warmup` (a `Tycho.Loop` does both).
      Default `false`;
    * `:id`: a name for this search, in its events (default: a reference).

  ## Result

  `%{trials: [trial], best: trial, metric, mode, importance}`. Each trial is
  `%{trial, run, config, value, status, epochs, history}`: `status` is `:completed`,
  `:pruned` or `:failed` (with `:error`), `value` the best value of the metric (`nil`
  when it never was a finite number), `history` the value of each epoch. `importance`
  is a rough measure of how much each hyperparameter mattered (see `importance/3`).

  ## Events

  `%{type: :search_start}` (with the space), `:trial_start`, `:trial_done` and
  `:search_done`, so widgets draw the search and recordings keep it.
  """

  @doc "Runs the search (see the moduledoc)."
  def run(space, fun, opts \\ []) when is_function(fun, 2) do
    Tycho.Args.options!(
      opts,
      ~w(trials sampler seed metric mode max_concurrency prune prune_warmup id)a,
      "Tycho.Search.run/3"
    )

    space = normalize_space(space)
    trials = Keyword.get(opts, :trials, 20)
    metric = Keyword.get(opts, :metric, :auto)
    given = Tycho.Metric.mode!(opts[:mode], "Tycho.Search.run/3")
    mode = given || default_mode(metric)
    id = Keyword.get(opts, :id, make_ref())

    configs =
      sample(space, trials, Keyword.get(opts, :sampler, :random), Keyword.get(opts, :seed, 0))

    runs =
      configs
      |> Enum.with_index(1)
      |> Map.new(fn {config, i} -> {run_name(id, i), %{trial: i, config: config}} end)

    # Per run, what it reported; and the mode, which a trial may declare.
    {:ok, state} = Agent.start_link(fn -> %{mode: mode} end)
    listener = {__MODULE__, id}
    prune = prune_options(opts)
    Tycho.listen(listener, &observe(&1, &2, state, runs, metric, given, prune))

    Tycho.emit(%{}, %{
      type: :search_start,
      search: id,
      space: describe(space),
      spec: space,
      trials: trials,
      metric: metric_name(metric),
      mode: mode
    })

    {results, mode} =
      try do
        results =
          runs
          |> Enum.sort_by(fn {_, r} -> r.trial end)
          |> Task.async_stream(&trial(&1, fun, state, id),
            max_concurrency: Keyword.get(opts, :max_concurrency, 1),
            timeout: :infinity,
            ordered: true
          )
          |> Enum.map(fn {:ok, trial} -> trial end)

        {results, Agent.get(state, & &1.mode)}
      after
        Tycho.stop(listener)
        Agent.stop(state)
      end

    best = best(results, mode)
    importance = importance(results, space, mode)

    Tycho.emit(%{}, %{
      type: :search_done,
      search: id,
      best: best && best.run,
      importance: importance,
      mode: mode
    })

    %{
      trials: results,
      best: best,
      metric: metric_name(metric),
      mode: mode,
      importance: importance
    }
  end

  defp run_name(id, i) when is_reference(id), do: "trial #{i}"
  defp run_name(id, i), do: "#{id} #{i}"

  defp trial({run, %{trial: i, config: config}}, fun, state, id) do
    # The names repeat from a search to the next: a trial stopped in the last one would
    # stop this one, if the training does not say it starts.
    Tycho.Control.reset(run)
    Tycho.emit(%{}, %{type: :trial_start, search: id, run: run, trial: i, config: config})

    {returned, error} =
      try do
        {fun.(config, run), nil}
      rescue
        e -> {nil, Exception.message(e)}
      catch
        kind, reason -> {nil, Exception.format_banner(kind, reason)}
      end

    {seen, mode} =
      Agent.get(state, &{Map.get(&1, run, %{history: [], pruned: false}), &1.mode})

    history = Enum.reverse(seen.history)

    value =
      cond do
        is_number(returned) -> returned * 1.0
        true -> history |> Enum.filter(&is_number/1) |> pick(mode)
      end

    status =
      cond do
        error != nil -> :failed
        seen.pruned -> :pruned
        true -> :completed
      end

    result = %{
      trial: i,
      run: run,
      config: config,
      value: value,
      status: status,
      epochs: length(history),
      history: history
    }

    result = if error, do: Map.put(result, :error, error), else: result

    Tycho.emit(
      if(is_number(value), do: %{"value" => value}, else: %{}),
      Map.merge(Map.drop(result, [:history]), %{type: :trial_done, search: id, mode: mode})
    )

    result
  end

  defp pick([], _mode), do: nil
  defp pick(values, :min), do: Enum.min(values)
  defp pick(values, :max), do: Enum.max(values)

  @doc false
  # The value of the metric in an epoch's measurements (`:auto`: validation loss when
  # reported, else the loss); nil when missing or not finite.
  def metric_value(measurements, :auto),
    do: finite(measurements["validation_loss"] || measurements["loss"])

  def metric_value(measurements, metric), do: finite(measurements[to_string(metric)])

  defp finite(v) when is_float(v) or is_integer(v), do: v * 1.0
  defp finite(_), do: nil

  defp metric_name(:auto), do: "auto"
  defp metric_name(metric), do: to_string(metric)

  defp default_mode(:auto), do: :min
  defp default_mode(metric), do: Tycho.Metric.mode(metric)

  ## Listening and pruning

  defp prune_options(opts) do
    case Keyword.get(opts, :prune, false) do
      false -> nil
      :median -> %{warmup: Keyword.get(opts, :prune_warmup, 0.25), min_trials: 4}
      other -> raise ArgumentError, "prune must be false or :median, got: #{inspect(other)}"
    end
  end

  defp observe(measurements, meta, state, runs, metric, given, prune) do
    run = Map.get(meta, :run)

    case {Map.has_key?(runs, run), Map.get(meta, :type)} do
      {true, :start} ->
        Agent.update(state, fn all ->
          all
          |> Map.update!(:mode, &Tycho.Metric.adopt(&1, given, metric, meta))
          |> Map.put(run, %{history: [], pruned: false, epochs: meta[:epochs]})
        end)

      {true, :epoch} ->
        value = metric_value(measurements, metric)

        stop? =
          Agent.get_and_update(state, fn all ->
            all = Map.update!(all, :mode, &Tycho.Metric.adopt(&1, given, metric, meta))
            entry = Map.get(all, run, %{history: [], pruned: false, epochs: nil})
            entry = %{entry | history: [value | entry.history]}

            stop? =
              prune != nil and not entry.pruned and prune?(entry, run, all, all.mode, prune)

            entry = if stop?, do: %{entry | pruned: true}, else: entry
            {stop?, Map.put(all, run, entry)}
          end)

        if stop?, do: Tycho.Control.request(run, :stop)

      _ ->
        :ok
    end

    :ok
  end

  # The median stopping rule: worse than the median of the others' best values at the
  # same epoch.
  defp prune?(entry, run, all, mode, %{warmup: warmup, min_trials: min_trials}) do
    k = length(entry.history)
    warm = max(2, ceil(warmup * (entry.epochs || 0)))
    mine = entry.history |> Enum.filter(&is_number/1) |> pick(mode)

    others =
      for {other, %{history: h}} <- all,
          other != run,
          length(h) >= k,
          best = h |> Enum.reverse() |> Enum.take(k) |> Enum.filter(&is_number/1) |> pick(mode),
          best != nil,
          do: best

    cond do
      k < warm or length(others) + 1 < min_trials -> false
      mine == nil -> true
      true -> worse?(mine, median(others), mode)
    end
  end

  defp worse?(a, b, :min), do: a > b
  defp worse?(a, b, :max), do: a < b

  defp median(values) do
    sorted = Enum.sort(values)
    n = length(sorted)
    mid = div(n, 2)

    if rem(n, 2) == 1,
      do: Enum.at(sorted, mid),
      else: (Enum.at(sorted, mid - 1) + Enum.at(sorted, mid)) / 2
  end

  ## The space

  @doc false
  def normalize_space(space) when is_map(space) or is_list(space) do
    space
    |> Enum.map(fn {name, spec} -> {name, spec(name, spec)} end)
    |> Enum.sort_by(fn {name, _} -> to_string(name) end)
  end

  defp spec(_name, {:choice, [_ | _]} = spec), do: spec
  defp spec(_name, {:fixed, _} = spec), do: spec
  defp spec(_name, {:log, lo, hi}) when lo > 0 and hi > lo, do: {:log, lo * 1.0, hi * 1.0}
  defp spec(_name, {:float, lo, hi}) when hi > lo, do: {:float, lo * 1.0, hi * 1.0}

  defp spec(_name, {:int, lo, hi}) when is_integer(lo) and is_integer(hi) and hi >= lo,
    do: {:int, lo, hi}

  defp spec(_name, {:log_int, lo, hi})
       when is_integer(lo) and is_integer(hi) and lo > 0 and hi >= lo,
       do: {:log_int, lo, hi}

  defp spec(name, {kind, _, _} = spec) when kind in [:log, :float, :int, :log_int],
    do: raise(ArgumentError, "invalid range for #{inspect(name)}: #{inspect(spec)}")

  defp spec(_name, [_ | _] = choices), do: {:choice, choices}
  defp spec(_name, value), do: {:fixed, value}

  @doc false
  # The space for the browser: [%{name, kind, lo, hi, choices}].
  def describe(space) do
    for {name, spec} <- space do
      base = %{name: to_string(name), kind: Atom.to_string(elem(spec, 0))}

      case spec do
        {:choice, choices} -> Map.put(base, :choices, Enum.map(choices, &label/1))
        {:fixed, value} -> Map.put(base, :value, label(value))
        {_, lo, hi} -> Map.merge(base, %{lo: lo, hi: hi})
      end
    end
  end

  @doc false
  def label(v) when is_binary(v), do: v
  def label(v) when is_atom(v), do: Atom.to_string(v)
  def label(v) when is_number(v), do: v
  def label(v), do: inspect(v)

  @doc """
  `n` configurations from the space, with the given sampler (`:random`, `:latin` or
  `:halton`) and seed. The same arguments always give the same configurations.

      iex> space = %{layers: [1, 2, 3], activation: [:relu, :tanh]}
      iex> Tycho.Search.sample(space, 3, :halton)
      [
        %{layers: 2, activation: :tanh},
        %{layers: 3, activation: :relu},
        %{layers: 1, activation: :tanh}
      ]
  """
  def sample(space, n, sampler \\ :random, seed \\ 0) do
    space = normalize_space(space)
    dims = length(space)
    units = units(sampler, n, dims, seed)

    for u <- units do
      space
      |> Enum.zip(u)
      |> Map.new(fn {{name, spec}, x} -> {name, value(spec, x)} end)
    end
  end

  defp units(:random, n, dims, seed) do
    state = :rand.seed_s(:exsss, {seed, 7, 13})

    {points, _} =
      Enum.map_reduce(1..n//1, state, fn _, st ->
        Enum.map_reduce(1..dims//1, st, fn _, st -> :rand.uniform_s(st) end)
      end)

    points
  end

  defp units(:latin, n, dims, seed) do
    state = :rand.seed_s(:exsss, {seed, 17, 29})

    {columns, _} =
      Enum.map_reduce(1..dims//1, state, fn _, st ->
        {order, st} = shuffle(Enum.to_list(0..(n - 1)), st)

        Enum.map_reduce(order, st, fn slice, st ->
          {u, st} = :rand.uniform_s(st)
          {(slice + u) / n, st}
        end)
      end)

    if dims == 0,
      do: List.duplicate([], n),
      else: columns |> Enum.zip() |> Enum.map(&Tuple.to_list/1)
  end

  defp units(:halton, n, dims, seed) do
    primes = Enum.take([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47], dims)

    if length(primes) < dims,
      do: raise(ArgumentError, "the :halton sampler supports up to 15 hyperparameters")

    # The seed shifts every dimension (a Cranley-Patterson rotation), so different seeds
    # give different, equally even, points.
    {shifts, _} =
      Enum.map_reduce(primes, :rand.seed_s(:exsss, {seed, 3, 5}), fn _, st ->
        :rand.uniform_s(st)
      end)

    shifts = if seed == 0, do: List.duplicate(0.0, dims), else: shifts

    for i <- 1..n//1 do
      primes |> Enum.zip(shifts) |> Enum.map(fn {p, shift} -> frac(halton(i, p) + shift) end)
    end
  end

  defp units(other, _, _, _),
    do: raise(ArgumentError, "sampler must be :random, :latin or :halton, got: #{inspect(other)}")

  defp frac(x), do: x - Float.floor(x)

  defp halton(i, base), do: halton(i, base, 1 / base, 0.0)
  defp halton(0, _base, _f, acc), do: acc
  defp halton(i, base, f, acc), do: halton(div(i, base), base, f / base, acc + f * rem(i, base))

  defp shuffle(list, st) do
    {keyed, st} =
      Enum.map_reduce(list, st, fn x, st ->
        {u, st} = :rand.uniform_s(st)
        {{u, x}, st}
      end)

    {keyed |> Enum.sort() |> Enum.map(&elem(&1, 1)), st}
  end

  defp value({:log, lo, hi}, u),
    do: :math.exp(:math.log(lo) + u * (:math.log(hi) - :math.log(lo)))

  defp value({:float, lo, hi}, u), do: lo + u * (hi - lo)
  defp value({:int, lo, hi}, u), do: min(hi, lo + floor(u * (hi - lo + 1)))

  defp value({:log_int, lo, hi}, u) do
    x = :math.exp(:math.log(lo) + u * (:math.log(hi + 1) - :math.log(lo)))
    x |> floor() |> max(lo) |> min(hi)
  end

  defp value({:choice, choices}, u),
    do: Enum.at(choices, min(length(choices) - 1, floor(u * length(choices))))

  defp value({:fixed, value}, _u), do: value

  ## Results

  @doc """
  The best trial with a value (`nil` if none has one). `mode` is `:min` or `:max`.

      iex> trials = [%{run: "a", value: 0.3}, %{run: "b", value: 0.2}, %{run: "c", value: nil}]
      iex> Tycho.Search.best(trials, :min).run
      "b"
  """
  def best(trials, mode) do
    trials
    |> Enum.filter(&is_number(&1.value))
    |> case do
      [] -> nil
      ok -> if mode == :min, do: Enum.min_by(ok, & &1.value), else: Enum.max_by(ok, & &1.value)
    end
  end

  @doc """
  How much each hyperparameter seems to matter, from 0 to 1, over the completed and
  pruned trials (at least 5; a pruned trial counts with its value when it stopped, which
  is why it stopped): the multiple correlation between the hyperparameter and the rank of
  the result, for numbers with a curve through their ranks (a learning rate is often best in
  the middle of its range), for choices with the mean of each one. It is adjusted for what
  chance explains, which is a lot when there are few trials or many choices, so one that does
  nothing is mostly at 0. A trial without a value counts as the worst. Rough, and blind to
  interactions: a hint of where to look, not a verdict.
  """
  def importance(trials, space, mode) do
    done = Enum.filter(trials, &(&1.status in [:completed, :pruned]))

    if length(done) < 5 do
      %{}
    else
      worst = if mode == :min, do: :infinity, else: :neg_infinity
      scores = done |> Enum.map(&(&1.value || worst)) |> ranks(mode)

      for {name, spec} <- normalize_space(space), elem(spec, 0) != :fixed, into: %{} do
        values = Enum.map(done, &Map.fetch!(&1.config, name))
        {to_string(name), score(spec, values, scores)}
      end
    end
  end

  # 0 for the best result, rising toward the worst; ties share their mean rank.
  defp ranks(values, mode) do
    key = fn
      :infinity -> {1, 0}
      :neg_infinity -> {1, 0}
      v -> {0, if(mode == :min, do: v, else: -v)}
    end

    numeric_ranks(Enum.map(values, key))
  end

  defp numeric_ranks(keys) do
    keys
    |> Enum.with_index()
    |> Enum.sort()
    |> Enum.chunk_by(&elem(&1, 0))
    |> Enum.reduce({[], 0}, fn group, {acc, start} ->
      mean = start + (length(group) - 1) / 2
      {acc ++ Enum.map(group, fn {_, i} -> {i, mean} end), start + length(group)}
    end)
    |> elem(0)
    |> Enum.sort()
    |> Enum.map(&elem(&1, 1))
  end

  defp score({:choice, _}, values, scores) do
    mean = Enum.sum(scores) / length(scores)
    total = scores |> Enum.map(&((&1 - mean) ** 2)) |> Enum.sum()
    terms = length(Enum.uniq(values)) - 1

    between =
      values
      |> Enum.zip(scores)
      |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
      |> Enum.map(fn {_, group} ->
        length(group) * (Enum.sum(group) / length(group) - mean) ** 2
      end)
      |> Enum.sum()

    if total > 0, do: beyond_chance(between / total, length(scores), terms), else: 0.0
  end

  # The logs have the same ranks, so the scale makes no difference here.
  defp score(_, values, scores) do
    x = values |> Enum.map(&{0, &1}) |> numeric_ranks() |> centered()
    x2 = x |> Enum.map(&(&1 * &1)) |> centered()
    y = centered(scores)

    # What the square adds to the line: what is left of it without the line.
    lean = if dot(x, x) > 0, do: dot(x, x2) / dot(x, x), else: 0.0
    bend = Enum.zip_with(x, x2, &(&2 - lean * &1))

    # With two values the square is a line too.
    terms = Enum.filter([x, bend], &(dot(&1, &1) > 1.0e-9 * (1 + dot(x2, x2))))

    if dot(y, y) > 0 do
      terms
      |> Enum.map(&(dot(&1, y) ** 2 / dot(&1, &1) / dot(y, y)))
      |> Enum.sum()
      |> beyond_chance(length(y), length(terms))
    else
      0.0
    end
  end

  # The adjusted multiple correlation, from the share of the variance that `terms` explain of
  # `n` trials: with nothing left to judge by, 0.
  defp beyond_chance(_share, n, terms) when terms == 0 or n - terms - 1 <= 0, do: 0.0

  defp beyond_chance(share, n, terms) do
    adjusted = 1 - (1 - share) * (n - 1) / (n - terms - 1)
    adjusted |> max(0.0) |> min(1.0) |> :math.sqrt() |> Float.round(6)
  end

  defp centered(values) do
    mean = Enum.sum(values) / length(values)
    Enum.map(values, &(&1 - mean))
  end

  defp dot(a, b), do: a |> Enum.zip_with(b, &(&1 * &2)) |> Enum.sum()

  @doc """
  The trials as plain rows (one map per trial, hyperparameters as columns, best first),
  for `Kino.DataTable.new/1` or a CSV.
  """
  def rows(%{trials: trials, mode: mode}) do
    trials
    |> Enum.sort_by(&{&1.value == nil, if(mode == :min, do: &1.value, else: -(&1.value || 0))})
    |> Enum.map(fn t ->
      t.config
      |> Map.new(fn {k, v} -> {to_string(k), label(v)} end)
      |> Map.merge(%{
        "trial" => t.trial,
        "value" => t.value,
        "status" => Atom.to_string(t.status),
        "epochs" => t.epochs
      })
    end)
  end
end
