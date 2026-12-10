defmodule Tycho.Versus do
  @moduledoc """
  Two models on the same examples: which one errs less, by how much, how sure that is,
  and where each of them beats the other.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      v =
        Tycho.Versus.models(
          [old: {model, old_params}, new: {model, new_params}],
          x_test, y_test,
          group: {"game", game_ids}, features: feature_names
        )

      IO.puts(v.text)
      Tycho.Kino.Versus.new(v)

  Two averages hide most of it. The same examples went through both models, so the errors
  are compared one by one, and what is hard for both cancels out: a difference far smaller
  than the spread of the errors can be told from chance. And a model that does better on
  average can still lose where it matters.

  With errors you already have, one per example and in the same order for both, the larger
  the worse (a regret, a loss, 0 and 1 for right and wrong):

      Tycho.Versus.compare([old: regrets_a, new: regrets_b], x: x, group: {"game", game_ids})

  The first is the one to beat: a difference is the second's error less the first's,
  negative when the second does better.

  ## How sure

  The margin is the 95% interval of the mean difference. The positions of a game, the visits
  of a patient, the frames of a video are alike: **say which rows go together with
  `:group`**, as in `Tycho.Slices`, and each group counts as one. Without it 40 positions of
  a game count as 40 proofs: in simulations with games that are alike, the interval
  "of 95%" held the truth 47 times in 100, and 95 with `:group`. When neighboring rows look
  alike and no group was given, the result says so.

  It is Student's t over the groups (or the rows) with the spread measured by leaving each
  one out in turn, which holds with few groups and, nearly, with groups of very different
  sizes (91 times in 100 with half of the rows in one game of twelve). A model is said to do
  better when the interval leaves out 0 and, besides, the difference would not come from
  flipping at random which model each group favors: six groups that differ are the least that
  can prove anything.

  ## Where

    * `:by`: groups you give, as in `Tycho.Slices` (by class or by the target's range by
      default when the truth is known), each with its own difference and interval;
    * slices found: searched as `Tycho.Slices` does, for where the difference departs from
      its average, both ways. Each says who does better in it. That is claimed only when it
      would pass for all the slices tried together or, with `confirm: 0.5`, on the rows kept
      aside, which the search did not see.

  ## Options

  Of both functions: `:group`, `:by`, `:features` (the names of `x`'s columns), `:discover`
  (`false` to search nothing), `:confirm`, `:min_size`, `:top` and `:metric` (the name of
  the error), all as in `Tycho.Slices`; and `:limit`, how many examples to list for each
  model (default 20). `compare/2` takes `:x` too, for the search; `models/4`, `:classes`,
  `:task`, `:error`, `:output` and `:inverse`.

  ## Result

    * `:names`, `:metric`, `:n`, `:group` (`%{name, count}` or `nil`);
    * `:errors`: the mean error of each, in the order given;
    * `:diff`, the second's less the first's, and `:interval`, `{low, high}` (`nil` with a
      single example);
    * `:better`: the name of the one that does better, `nil` when it is not clear;
    * `:wins`: `%{rows: [first, even, second], groups: the same or nil}`: on how many each
      errs less;
    * `:groupings`: per `:by`, its `name` and `groups`: `%{label, count, units, errors, diff,
      interval, better}`;
    * `:found`: the slices: the same, with `text`, `conditions`, `share`, `rows` and
      `confirm` (the same measures on the rows kept aside, and `held`);
    * `:examples`: for each model, those it beats the other by most: `%{row, errors, diff}`;
    * `:findings`, as those of `Tycho.Diagnosis`, and `:text`, the same in words.
  """

  alias Tycho.{Seeds, Slices}

  @level 0.05

  @doc """
  Compares errors you have: `[first_name: errors, second_name: errors]` (or
  `[{"name", errors}, ...]`), one per example, the larger the worse. See the moduledoc.
  """
  def compare(pair, opts \\ []) do
    Tycho.Args.options!(
      opts,
      ~w(x by features discover group confirm metric min_size top limit)a,
      "Tycho.Versus.compare/2"
    )

    [{_, errors}, _] = pair = pair!(pair, "errors", "Tycho.Versus.compare/2")
    n = if is_struct(errors, Nx.Tensor), do: Nx.size(errors), else: length(List.wrap(errors))
    if n == 0, do: raise(ArgumentError, "Tycho.Versus.compare/2: there are no errors to compare")
    x = rows!(opts[:x], n, opts)

    [a, b] = errors = for {_, e} <- pair, do: Slices.given_errors!(e, Nx.axis_size(x, 0))
    setup = Slices.setup!(x, {:errors, a ++ b}, setup_options(opts), "Tycho.Versus.compare/2")
    analyze(names(pair), errors, setup, opts)
  end

  @doc """
  Compares two models on `x` and `y`: `[first_name: {model, params}, second_name: {model,
  params}]`. Each model is an `Axon` model, a `Tycho.Topology` or a prediction function
  (see "When the model is not the whole prediction" in the Getting started guide), and they
  need not be alike. See the moduledoc.
  """
  def models(pair, x, y, opts \\ []) do
    Tycho.Args.options!(
      opts,
      ~w(by features classes task discover group confirm error metric min_size top output
         inverse limit)a,
      "Tycho.Versus.models/4"
    )

    pair = pair!(pair, "{model, params}", "Tycho.Versus.models/4")
    x = Tycho.Args.tensor!(x, "x")
    setup = Slices.setup!(x, y, setup_options(opts), "Tycho.Versus.models/4")

    errors =
      for {name, given} <- pair do
        {model, params} = model!(name, given)
        Tycho.Predict.check_input!(model, x)
        errors = params |> Slices.predictor(model, setup, opts).(x) |> Slices.measure(setup)
        missing = Enum.count(errors, &is_nil/1)

        if missing > 0,
          do:
            raise(
              ArgumentError,
              "#{name} has no error on #{missing} of the #{setup.n} rows: its prediction there " <>
                "is not a finite number"
            )

        errors
      end

    analyze(names(pair), errors, setup, opts)
  end

  defp setup_options(opts), do: Keyword.drop(opts, [:x, :limit])

  defp names(pair), do: Enum.map(pair, &elem(&1, 0))

  defp pair!([{a, x}, {b, y}], what, who) do
    [a, b] = names = Enum.map([a, b], &to_string/1)

    if a == b,
      do: raise(ArgumentError, "#{who}: the two #{what} need different names, got: #{a} twice")

    Enum.zip(names, [x, y])
  end

  defp pair!(other, what, who),
    do:
      raise(
        ArgumentError,
        "#{who} expects two names with their #{what}, [old: ..., new: ...], got: " <>
          inspect(other, limit: 5)
      )

  defp model!(_name, {model, params}), do: {model, params}

  defp model!(name, other),
    do:
      raise(
        ArgumentError,
        "#{name}: expected {model, params}, got: #{inspect(other, limit: 5)}"
      )

  # Without x only what is given per row can be used.
  defp rows!(nil, n, opts) do
    by = for {_, f} <- List.wrap(opts[:by]), is_function(f), do: f
    features = for t <- List.wrap(opts[:by]), is_tuple(t), elem(t, 0) == :feature, do: t

    group =
      case opts[:group] do
        {_, f} when is_function(f) -> [f]
        f when is_function(f) -> [f]
        {:feature, _} = f -> [f]
        _ -> []
      end

    if by ++ features ++ group != [] or opts[:features],
      do: raise(ArgumentError, "Tycho.Versus.compare/2: features and functions of a row need x:")

    Nx.broadcast(0, {n, 1})
  end

  defp rows!(x, _n, _opts), do: Tycho.Args.tensor!(x, "x")

  ## The comparison

  defp analyze([first, second] = names, [a, b], setup, opts) do
    limit = Keyword.get(opts, :limit, 20)

    unless is_integer(limit) and limit >= 0,
      do: raise(ArgumentError, "limit: must be a count, got: #{inspect(limit)}")

    rate? = setup.rate?
    diffs = Enum.zip_with(b, a, &(&1 - &2))

    # What is searched is a difference: it has no rate, and goes both ways.
    search = Map.merge(setup, %{rate?: false, sides: 2})

    ctx = %{
      names: names,
      a: List.to_tuple(a),
      b: List.to_tuple(b),
      d: List.to_tuple(diffs),
      units: setup.units,
      rate?: rate?
    }

    all = Enum.to_list(0..(setup.n - 1)//1)
    overall = margin(all, ctx)
    groupings = groupings(setup, ctx)

    result = %{
      names: names,
      task: setup.task,
      metric: setup.metric,
      rate: rate?,
      n: setup.n,
      group: Slices.group(setup),
      errors: errors(all, ctx),
      diff: overall.mean,
      interval: interval(overall, @level),
      better: better(overall, @level, ctx),
      wins: %{rows: wins(diffs), groups: setup.units && wins(overall.totals)},
      groupings: groupings,
      searched: setup.searched,
      conditions: length(setup.candidates),
      confirm: setup.confirm && length(setup.confirm.rows),
      found: found(diffs, overall, search, ctx),
      examples: %{
        first => examples(all, ctx, 1, limit),
        second => examples(all, ctx, -1, limit)
      }
    }

    alike = if Slices.alike?(seen = Slices.observe(diffs, search)), do: seen.alike
    findings = findings(result, overall, alike, search)

    result
    |> Map.put(:findings, findings)
    |> Map.put(:text, Enum.map_join(findings, "\n", &"#{&1.title}. #{&1.detail}"))
  end

  defp errors(rows, ctx) do
    n = max(1, length(rows))
    for e <- [ctx.a, ctx.b], do: rows |> Enum.reduce(0.0, &(elem(e, &1) + &2)) |> Kernel./(n)
  end

  # [the first errs less, even, the second does], of some differences or sums of them.
  defp wins(diffs) do
    Enum.reduce(diffs, [0, 0, 0], fn
      d, [first, even, second] when d > 0 -> [first + 1, even, second]
      d, [first, even, second] when d < 0 -> [first, even, second + 1]
      _, [first, even, second] -> [first, even + 1, second]
    end)
  end

  defp examples(rows, ctx, sign, limit) do
    rows
    |> Enum.filter(&(elem(ctx.d, &1) * sign > 0))
    |> Enum.sort_by(&{-elem(ctx.d, &1) * sign, &1})
    |> Enum.take(limit)
    |> Enum.map(&%{row: &1, errors: [elem(ctx.a, &1), elem(ctx.b, &1)], diff: elem(ctx.d, &1)})
  end

  defp groupings(setup, ctx) do
    count = setup.groupings |> Enum.map(&length(&1.labels)) |> Enum.sum()

    for g <- setup.groupings do
      rows =
        g.of |> Tuple.to_list() |> Enum.with_index() |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))

      groups =
        for {label, j} <- Enum.with_index(g.labels) do
          rows |> Map.get(j, []) |> measured(@level / count, ctx) |> Map.put(:label, label)
        end

      %{name: g.name, groups: groups}
    end
  end

  # The two on some rows. Who does better is said at `level`, which is shared by all the
  # groups asked about; the interval is of 95% for each.
  defp measured([], _level, _ctx),
    do: %{count: 0, units: nil, errors: nil, diff: nil, interval: nil, better: nil}

  defp measured(rows, level, ctx) do
    m = margin(rows, ctx)

    %{
      count: m.n,
      units: ctx.units && length(m.totals),
      errors: errors(rows, ctx),
      diff: m.mean,
      interval: interval(m, @level),
      better: better(m, level, ctx)
    }
  end

  ## The slices

  # Where the difference is above its average (the first does better than it usually does)
  # and where it is below.
  defp found(diffs, overall, search, ctx) do
    found =
      for sign <- [1, -1],
          s <- diffs |> Enum.map(&(&1 * sign)) |> Slices.discover(search),
          do: s

    checked = max(1, length(found))

    found
    |> Enum.sort_by(&(-&1.count * (&1.error - &1.overall)))
    |> Enum.take(search.top)
    |> Enum.map(fn s ->
      here = measured(s.rows, @level / Slices.tried(search), ctx)

      {confirm, better} =
        case s.confirm do
          nil ->
            {nil, here.better}

          c ->
            there = measured(c.rows, @level / checked, ctx)
            better = if c.held, do: there.better
            {Map.merge(there, %{held: c.held, rows: c.rows, better: better}), better}
        end

      Map.merge(here, %{
        better: better,
        text: s.text,
        conditions: s.conditions,
        share: s.share,
        rows: s.rows,
        # Whose way it departs from the average.
        towards: Enum.at(ctx.names, if(here.diff > overall.mean, do: 0, else: 1)),
        confirm: confirm
      })
    end)
  end

  ## The margin

  # The mean difference over some rows, the sum of each group of rows that go together (each
  # row, without :group), and the standard error of the mean: how much it moves when each
  # group is left out in turn (the jackknife, which also holds with groups of unequal size).
  defp margin(rows, ctx) do
    sums =
      case ctx.units do
        nil ->
          for i <- rows, do: {elem(ctx.d, i), 1}

        %{of: of} ->
          rows
          |> Enum.reduce(%{}, fn i, acc ->
            d = elem(ctx.d, i)
            Map.update(acc, elem(of, i), {d, 1}, fn {s, c} -> {s + d, c + 1} end)
          end)
          |> Map.values()
      end

    n = length(rows)
    k = length(sums)
    total = sums |> Enum.map(&elem(&1, 0)) |> Enum.sum()
    mean = total / n

    se =
      if k > 1 do
        squares =
          for {s, c} <- sums, reduce: 0.0, do: (acc -> acc + ((total - s) / (n - c) - mean) ** 2)

        :math.sqrt((k - 1) / k * squares)
      end

    %{n: n, mean: mean, se: se, totals: Enum.map(sums, &elem(&1, 0))}
  end

  defp interval(%{se: nil}, _level), do: nil

  defp interval(%{mean: mean, se: se, totals: totals}, level) do
    half = if se > 0, do: Seeds.t_quantile(1 - level / 2, length(totals) - 1) * se, else: 0.0
    {mean - half, mean + half}
  end

  defp better(m, level, ctx) do
    case interval(m, level) do
      {low, _} when low > 0 -> if sure?(m, level), do: Enum.at(ctx.names, 0)
      {_, high} when high < 0 -> if sure?(m, level), do: Enum.at(ctx.names, 1)
      _ -> nil
    end
  end

  defp sure?(m, level), do: by_flips(m.totals) < level

  # If neither were better, each group could as well have favored the other: how often a sum
  # this far from 0 comes from flipping their signs at random. The dozen largest are flipped
  # every way, one by one; the rest, many and smaller, add up close to a normal. (The normal
  # alone is too generous when a handful of groups hold most of the difference.)
  defp by_flips(totals) do
    sizes = for(t <- totals, t != 0, do: abs(t)) |> Enum.sort(:desc)
    seen = totals |> Enum.sum() |> abs()

    case Enum.split(sizes, 12) do
      {[], []} ->
        1.0

      {[first | largest], rest} ->
        # The first sign is fixed: the other half is the same, mirrored.
        sums =
          Enum.reduce(largest, [first], fn t, sums ->
            Enum.flat_map(sums, &[&1 + t, &1 - t])
          end)

        sums |> Enum.map(&beyond(&1, rest, seen)) |> Enum.sum() |> Kernel./(length(sums))
    end
  end

  defp beyond(sum, [], seen), do: if(abs(sum) >= seen * (1 - 1.0e-9), do: 1.0, else: 0.0)

  defp beyond(sum, rest, seen) do
    # Differences that go by steps (right and wrong) reach `seen` from half a step before.
    seen = seen - List.last(rest)
    spread = :math.sqrt(2 * Enum.reduce(rest, 0.0, &(&1 * &1 + &2)))
    (:math.erfc((seen - sum) / spread) + :math.erfc((seen + sum) / spread)) / 2
  end

  ## In words

  defp findings(r, overall, alike, search) do
    [main(r, overall)] ++
      groups_findings(r) ++ found_findings(r, search) ++ alike_finding(alike)
  end

  defp main(%{names: [first, second]} = r, overall) do
    [wins_first, even, wins_second] = r.wins.rows

    size =
      "#{examples_text(r.n)}#{if r.group, do: " (#{r.group.name}: #{r.group.count})", else: ""}"

    [a, b] = Enum.map(r.errors, &value(r, &1))

    cond do
      even == r.n ->
        %{
          id: "same",
          level: "info",
          title: "The two are the same",
          detail: "Same error on every one of the #{size}: #{r.metric} #{a}."
        }

      r.better ->
        {winner, loser, ahead, behind} =
          if r.better == second,
            do: {b, a, wins_second, wins_first},
            else: {a, b, wins_first, wins_second}

        other = if r.better == second, do: first, else: second

        %{
          id: "better",
          level: "good",
          title: "#{r.better} does better than #{other}",
          detail:
            "Its #{r.metric} is #{amount(r, r.diff)} lower (95% interval: " <>
              "#{range(r, r.interval)}): #{winner} against #{loser}, on #{size}. " <>
              ahead_text(r, ahead, even, behind)
        }

      true ->
        %{
          id: "unclear",
          level: "info",
          title: "Neither is clearly better",
          detail:
            "The #{r.metric} of #{second} is #{change(r, r.diff)}: #{b} against #{a}, on " <>
              "#{size}. " <> unclear_text(r, overall),
          hint: more_text(r, overall)
        }
    end
  end

  # On how many of the groups the winner is ahead, or of the examples without any.
  defp ahead_text(%{group: nil}, ahead, even, behind),
    do: "It errs less on #{ahead} examples and more on #{behind}#{even_text(even)}."

  defp ahead_text(r, _, _, _) do
    [first, even, second] = r.wins.groups
    {ahead, behind} = if r.better == hd(r.names), do: {first, second}, else: {second, first}

    "By #{r.group.name}, it is ahead in #{ahead} and behind in #{behind}#{even_text(even)}." <>
      if(behind > ahead,
        do: " It loses more of them than it wins: the mean rests on a few.",
        else: ""
      )
  end

  defp examples_text(1), do: "1 example"
  defp examples_text(n), do: "#{n} examples"

  defp even_text(0), do: ""
  defp even_text(n), do: " (even in #{n})"

  defp unclear_text(%{interval: nil}, _), do: "One example proves nothing."

  defp unclear_text(%{interval: {low, high}} = r, _) when low <= 0 and high >= 0,
    do:
      "Chance alone could do it: the 95% interval goes from #{amount(r, low)} lower to " <>
        "#{amount(r, high)} higher."

  defp unclear_text(r, overall) do
    differ = Enum.count(overall.totals, &(&1 != 0))
    what = if r.group, do: "by #{r.group.name}, only #{differ}", else: "only #{differ} examples"

    "The 95% interval leaves out 0 (#{range(r, r.interval)}), but " <>
      if(differ <= 12,
        do: "#{what} differ, too few to tell from chance.",
        else: "it rests on a few large differences, and chance alone could do it."
      )
  end

  # How much more data the difference seen would take, if it is the real one.
  defp more_text(%{interval: {low, high}, diff: diff} = r, _) when diff != 0 do
    times = ((high - low) / 2 / abs(diff)) ** 2

    cond do
      times <= 1 ->
        nil

      times > 100 ->
        "The two are about as good here: more data would hardly settle it."

      true ->
        "If the difference is real, it takes about #{times(times)} as much data to show#{games(r)}."
    end
  end

  defp more_text(_, _), do: nil

  defp times(t) when t < 1.95, do: "#{:erlang.float_to_binary(t, decimals: 1)} times"
  defp times(t), do: "#{ceil(t)} times"

  defp games(%{group: nil}), do: ""
  defp games(%{group: g}), do: ", counted by #{g.name}"

  # The groups given where the one that loses, or neither, on the whole does better.
  defp groups_findings(r) do
    against =
      for g <- r.groupings,
          x <- g.groups,
          x.better != nil and x.better != r.better,
          do: Map.put(x, :text, group_text(g, x.label))

    for {name, list} <- Enum.group_by(against, & &1.better) do
      [x | rest] = Enum.sort_by(list, &(-abs(&1.diff)))

      %{
        id: "group_#{if name == hd(r.names), do: "first", else: "second"}",
        level: if(r.better, do: "warning", else: "info"),
        title: "#{name} does better where #{x.text}",
        detail: side_by_side(r, x, name) <> more(rest)
      }
    end
  end

  # The ranges and values of a feature already say its name.
  defp group_text(%{name: name}, label),
    do: if(String.contains?(label, name), do: label, else: "#{name} = #{label}")

  defp more([]), do: ""

  defp more(rest),
    do: " Also where #{rest |> Enum.take(4) |> Enum.map_join("; where ", & &1.text)}."

  defp found_findings(%{searched: false}, _search), do: []

  defp found_findings(%{found: []} = r, search) do
    cond do
      r.conditions == 0 or Enum.at(r.wins.rows, 1) == r.n ->
        []

      Slices.too_few_units?(search) ->
        [
          %{
            id: "few",
            level: "info",
            title: "Too few groups to say where",
            detail:
              "With #{r.group.count} of them (#{r.group.name}), no slice of the data could be " <>
                "told from chance."
          }
        ]

      true ->
        [
          %{
            id: "even",
            level: "info",
            title: "The difference is about the same everywhere",
            detail:
              "None of the #{r.conditions} conditions searched, alone or in pairs, departs from " <>
                "it by more than chance."
          }
        ]
    end
  end

  defp found_findings(r, _search) do
    {kept, failed} = Enum.split_with(r.found, &(&1.confirm == nil or &1.confirm.held))
    # A group given is told once, as such.
    kept = Enum.reject(kept, &(&1.confirm == nil and {&1.text, &1.better} in given(r)))

    told =
      kept
      |> Enum.group_by(&{&1.better, &1.towards})
      |> Enum.sort_by(fn {{better, _}, _} -> {better == nil, better == r.better} end)
      |> Enum.map(fn {{better, towards}, [s | rest]} ->
        at = s.confirm || s

        %{
          id:
            "slice_#{if better, do: "wins", else: "varies"}_#{if towards == hd(r.names), do: "first", else: "second"}",
          level: if(better && r.better && better != r.better, do: "warning", else: "info"),
          title: slice_title(r, s),
          detail:
            side_by_side(r, at, better || towards) <>
              if(s.confirm, do: " That is on the rows kept to check.", else: "") <>
              more(rest)
        }
      end)

    lost =
      if failed == [],
        do: [],
        else: [
          %{
            id: "not_confirmed",
            level: "info",
            title: "Not all the slices found held",
            detail:
              "On the #{r.confirm} rows kept to check, the difference does not depart from its " <>
                "average where #{Enum.map_join(failed, "; where ", & &1.text)}."
          }
        ]

    told ++ lost
  end

  defp given(r) do
    for g <- r.groupings,
        x <- g.groups,
        x.better not in [nil, r.better],
        do: {group_text(g, x.label), x.better}
  end

  defp slice_title(r, %{better: nil, towards: towards, text: text}) do
    cond do
      r.better == nil -> "The difference leans to #{towards} where #{text}"
      towards == r.better -> "#{r.better} looks further ahead where #{text}"
      true -> "#{r.better} is not clearly ahead where #{text}"
    end
  end

  defp slice_title(%{better: better}, %{better: better, towards: better, text: text})
       when better != nil,
       do: "#{better} is further ahead where #{text}"

  defp slice_title(%{better: better}, %{better: better, text: text}) when better != nil,
    do: "#{better} is ahead by less where #{text}"

  defp slice_title(_r, %{better: better, text: text}), do: "#{better} does better where #{text}"

  # The one named in the title comes first.
  defp side_by_side(_r, %{count: 0}, _name), do: "No example of it."

  defp side_by_side(%{names: [first, second]} = r, x, name) do
    [a, b] = Enum.map(x.errors, &value(r, &1))

    {mine, theirs, other, diff} =
      if name == first, do: {a, b, second, -x.diff}, else: {b, a, first, x.diff}

    "#{capital(r.metric)} #{mine} for #{name} against #{theirs} for #{other}, " <>
      "#{change(r, diff)}#{interval_text(r, x.interval)}, on #{examples_text(x.count)}" <>
      "#{units_text(r, x)}."
  end

  defp capital(<<c::utf8, rest::binary>>), do: String.upcase(<<c::utf8>>) <> rest

  defp change(_r, diff) when diff == 0, do: "the same"
  defp change(r, diff), do: "#{amount(r, diff)} #{if diff < 0, do: "lower", else: "higher"}"

  defp interval_text(_r, nil), do: ""
  # Where the two are even on every row.
  defp interval_text(_r, {low, high}) when low == high, do: ""

  defp interval_text(r, {low, high} = i) when low > 0 or high < 0,
    do: " (95% interval: #{range(r, i)})"

  defp interval_text(r, {low, high}),
    do: " (95% interval: ± #{amount(r, (high - low) / 2)})"

  defp units_text(%{group: nil}, _), do: ""
  defp units_text(%{group: g}, x), do: " (#{g.name}: #{x.units} of #{g.count})"

  defp alike_finding(nil), do: []

  defp alike_finding(r) do
    [
      %{
        id: "alike",
        level: "warning",
        title: "Rows next to each other are alike",
        detail:
          "Their differences go together (correlation #{:erlang.float_to_binary(r, decimals: 2)}): " <>
            "if they are of the same game, patient or video, the margins here are narrower than " <>
            "they should be.",
        hint: "Say which rows go together with group:."
      }
    ]
  end

  defp value(%{rate: true} = r, v), do: percent(r, v) <> "%"
  defp value(_, v), do: Slices.num(v)

  # The size of a difference: points between two rates.
  defp amount(%{rate: true} = r, v), do: percent(r, abs(v)) <> " points"
  defp amount(_, v), do: Slices.num(abs(v * 1.0))

  # As many decimals as the examples give.
  defp percent(r, v),
    do: :erlang.float_to_binary(v * 100.0, decimals: if(r.n >= 1000, do: 2, else: 1))

  # An interval that leaves out 0, as sizes, the smaller first.
  defp range(r, {low, high}) do
    [a, b] = Enum.sort([abs(low), abs(high)])

    if r.rate,
      do: "#{percent(r, a)} to #{percent(r, b)} points",
      else: "#{Slices.num(a)} to #{Slices.num(b)}"
  end
end
