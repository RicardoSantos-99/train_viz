defmodule Tycho.Slices do
  @moduledoc """
  For whom does the model fail? The error measured on groups of examples (a slice of
  the data) instead of on all of them: by class, by range of a feature, by any group
  you give, and on the slices it finds by itself where the errors concentrate.

      tracker = Tycho.Slices.track(model, x_val, y_val,
        by: [:class, {:feature, "income"}, {"region", regions}],
        features: feature_names
      )
      # ... train, with Tycho.Axon.attach/2 ...
      Tycho.Slices.result(tracker).findings

      # after training, on predictions you have
      Tycho.Slices.find(Axon.predict(model, state, x_test), y_test, x_test)

  An average hides who pays for it: a model 95% right can be 70% right on the class
  with the fewest examples, on the oldest houses, on one hospital's scans, and an
  improvement of the average can be bought by getting worse on one of them.
  `Tycho.Kino.Slices` draws the same, live.

  ## The error

  For a classifier, the share of examples it gets wrong (the error rate); for a
  regression, the mean absolute error. The task is guessed from `y` (class indices or
  one-hot rows: classification; other numbers: regression); `task:` says it.

  ## Groups given (`:by`)

    * `:class`: by the true class (classification; the default there);
    * `:target`: by quartile of the target (regression; the default there);
    * `{:feature, f}`: by quartile of a feature (`f` its index, or its name in
      `:features`), or by value when it has 8 values or fewer;
    * `{:feature, f, cuts}`: by the ranges between the given cut points;
    * `{name, labels}`: a group label per row of `x` (a list or a tensor);
    * `{name, fun}`: `fun.(row)` gives the group of a row (its values, as a list).

  ## Slices found

  Without being told the groups, it searches where the errors concentrate: every
  feature cut at its quartiles (or taken by value, when it has few; a column of 0 and
  1, such as a one-hot one, as its name or "not" its name), every group
  given (but the target's ranges), and every pair of them on different features ("income < 2.5 and
  INLAND = 1"). A slice is kept when it holds at least `:min_size` examples and at
  most half of them, its error is at least 1.25 times the average, it stands above
  the average by more than chance would put the worst of all the slices tried (a
  Bonferroni bound at 5%: about 4.3 standard errors for 7000 slices, never under 3), and, for a pair, when it is clearly worse than each of its
  two conditions alone. They are ranked by the errors they account for beyond the
  average (size × excess), and each is judged again without the examples of the
  slices listed before it: one that is bad only through their examples is left out. It is a pointer to where to look, not a proof: on a small set some of what it
  finds is chance.

  Only for tabular data (a 2-D `x` with up to 200 columns): on images the given groups
  are measured, and nothing is searched.

  ## Rows that go together (`:group`)

  The positions of one game, the visits of one patient, the frames of one video are
  alike: 40 of them are not 40 independent examples, and a few hard games are enough to
  make a feature those games share look like the cause. Say which rows go together, and
  each group counts as one:

      Tycho.Slices.find(predictions, y, x, group: {"game", game_ids})

  `:group` takes a label per row of `x` (a list or a tensor), or a function of the row, or
  `{name, either}` to name it in the text, or `{:feature, f}` for a column of `x`; a row
  labeled `nil` is on its own. What is measured is the same (the error of each slice and
  each group of `:by`); what changes is what is told from chance: the bound of the slices found, the
  groups served worst and the uncertainty drawn. Each slice gets a permutation test over the
  groups: if they were dealt to the slice at random, how often would it be this bad? One
  game that went wrong proves nothing alone, however many positions it has. It holds with
  few groups and with groups of very different sizes, where the usual cluster-robust error
  does not. Below some 15 groups hardly anything can stand out of a search over many
  slices, and the findings say so.

  Without `:group`, when errors next to each other in the data are alike, the finding of a
  slice says that it may be that.

  ## Findings

    * a group that got worse while the average held or improved (`got_worse`);
    * groups served much worse than the average at the last epoch (`served_worst`);
    * the slices found (`concentrated`);
    * nothing that stands out (`even`).

  ## Options

  Of `track/4`, `find/4` and `Tycho.Kino.Slices.new/4`: `:by`, `:features` (the
  names of `x`'s columns), `:classes` (class names), `:task`, `:discover` (`false` to
  search nothing), `:group` (the rows that go together), `:min_size` (default 2% of the
  examples, at least 20), `:top` (how many slices found, default 5); for a regression, `:output` and `:inverse` as in
  `Tycho.Regression`; and of `track/4` and the widget, `:samples` (rows followed,
  default 4000, evenly spaced), `:run` and `:id`.
  """

  defmodule Tracker do
    @moduledoc false
    defstruct [:agent, :id, :setup]
  end

  alias Tycho.Permutation

  @setup_options ~w(by features classes task discover group min_size top output inverse)a
  @max_columns 200
  @distinct 8

  ## Setup

  @doc false
  # x, y and the options, checked: the task, the truth per row, the groups, the
  # conditions searched. `indices` are the rows of the original data (for labels given
  # per row).
  def setup!(x, y, opts, who, indices \\ nil) do
    x = Tycho.Args.tensor!(x, "x")
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(x, y)
    n = Nx.axis_size(x, 0)
    task = task!(y, Keyword.get(opts, :task, :auto))

    truth =
      case task do
        :classification -> Tycho.Examples.labels!(y, who)
        :regression -> Tycho.Regression.targets!(y, opts)
      end

    flat = Nx.reshape(x, {n, :auto})
    columns = Nx.axis_size(flat, 1)
    names = feature_names(opts[:features], columns)
    classes = opts[:classes] && Enum.map(opts[:classes], &to_string/1)

    ctx = %{
      x: flat,
      truth: truth,
      task: task,
      names: names,
      classes: classes,
      indices: indices,
      n: n
    }

    by = Keyword.get(opts, :by, if(task == :classification, do: [:class], else: [:target]))
    units = units!(opts[:group], ctx)
    groupings = Enum.map(List.wrap(by), &(&1 |> grouping!(ctx) |> count_units(units)))

    min_size = min_size!(opts[:min_size], n)
    top = Keyword.get(opts, :top, 5)

    unless is_integer(top) and top >= 0,
      do: raise(ArgumentError, "top: must be a count, got: #{inspect(top)}")

    searchable =
      Keyword.get(opts, :discover, true) and Nx.rank(x) == 2 and columns <= @max_columns

    candidates =
      if searchable,
        do: candidates(groupings, ctx, min_size),
        else: []

    %{
      task: task,
      metric: metric(task),
      n: n,
      truth: truth,
      groupings: groupings,
      units: units,
      candidates: candidates,
      searched: searchable,
      min_size: min_size,
      top: top,
      indices: indices || Enum.to_list(0..(n - 1))
    }
  end

  defp metric(:classification), do: "error rate"
  defp metric(:regression), do: "mean absolute error"

  defp task!(y, :auto) do
    case Nx.shape(y) do
      {_, k} when k > 1 ->
        :classification

      _ ->
        values = y |> Nx.flatten() |> Nx.to_list()

        if Enum.all?(values, &(is_number(&1) and &1 >= 0 and &1 == round(&1))) and
             length(Enum.uniq(values)) <= 50,
           do: :classification,
           else: :regression
    end
  end

  defp task!(_y, task) when task in [:classification, :regression], do: task

  defp task!(_y, task),
    do:
      raise(
        ArgumentError,
        "task must be :auto, :classification or :regression, got: #{inspect(task)}"
      )

  defp min_size!(nil, n), do: max(20, round(n * 0.02))
  defp min_size!(m, _n) when is_integer(m) and m >= 1, do: m

  defp min_size!(m, _n),
    do: raise(ArgumentError, "min_size: must be a count of examples, got: #{inspect(m)}")

  defp feature_names(nil, columns), do: for(c <- 0..(columns - 1)//1, do: "feature #{c}")

  defp feature_names(names, columns) do
    names = Enum.map(names, &to_string/1)

    unless length(names) == columns,
      do:
        raise(
          ArgumentError,
          "features: has #{length(names)} names, but x has #{columns} columns"
        )

    names
  end

  ## Groupings

  # %{name, labels, of: a tuple with each row's group (an index) or nil, counts}
  defp grouping!(:class, %{task: :regression}),
    do: raise(ArgumentError, "by: :class needs a classification; this target is a number")

  defp grouping!(:class, ctx) do
    k = max(Enum.max(ctx.truth, fn -> 0 end) + 1, length(ctx.classes || []))
    labels = for c <- 0..(k - 1), do: class_name(ctx, c)
    finish("class", "class", labels, ctx.truth)
  end

  defp grouping!(:target, %{task: :classification}),
    do: raise(ArgumentError, "by: :target needs a regression; use :class for classes")

  defp grouping!(:target, ctx), do: by_values("target", "target", ctx.truth, nil)

  defp grouping!({:feature, f}, ctx), do: grouping!({:feature, f, nil}, ctx)

  defp grouping!({:feature, f, cuts}, ctx) do
    c = column!(f, ctx)
    name = Enum.at(ctx.names, c)
    values = ctx.x[[.., c]] |> Nx.to_flat_list()

    if cuts != nil and not (is_list(cuts) and cuts != [] and Enum.all?(cuts, &is_number/1)),
      do:
        raise(
          ArgumentError,
          "the cuts of #{name} must be a list of numbers, got: #{inspect(cuts)}"
        )

    by_values(name, {:feature, c}, values, cuts && Enum.sort(cuts))
  end

  defp grouping!({name, spec}, ctx)
       when is_function(spec, 1) or is_list(spec) or is_struct(spec, Nx.Tensor),
       do: from_labels(to_string(name), row_labels!(name, spec, ctx))

  defp grouping!(spec, _ctx),
    do:
      raise(
        ArgumentError,
        "by: expects :class, :target, {:feature, f}, {:feature, f, cuts}, " <>
          "{name, labels} or {name, fun}, got: #{inspect(spec)}"
      )

  defp check_length!(name, labels, n) do
    unless length(labels) == n,
      do:
        raise(
          ArgumentError,
          "the labels of #{inspect(name)} have #{length(labels)} entries, one per row is #{n}"
        )

    labels
  end

  defp column!(f, ctx) when is_integer(f) do
    unless f >= 0 and f < length(ctx.names),
      do: raise(ArgumentError, "x has #{length(ctx.names)} columns, there is no feature #{f}")

    f
  end

  defp column!(f, ctx) do
    Enum.find_index(ctx.names, &(&1 == to_string(f))) ||
      raise ArgumentError,
            "no feature named #{inspect(f)}" <>
              if(ctx.names |> hd() |> String.starts_with?("feature "),
                do: " (give the names with features:)",
                else: "; the features are #{Enum.join(ctx.names, ", ")}"
              )
  end

  defp class_name(%{classes: classes}, c) when is_list(classes) and c < length(classes),
    do: Enum.at(classes, c)

  defp class_name(_, c), do: "class #{c}"

  defp from_labels(name, labels) do
    distinct = labels |> Enum.reject(&is_nil/1) |> Enum.uniq() |> Enum.sort()
    index = distinct |> Enum.with_index() |> Map.new()
    finish(name, name, Enum.map(distinct, &label_text/1), Enum.map(labels, &index[&1]))
  end

  defp label_text(v) when is_float(v) and v == trunc(v), do: Integer.to_string(trunc(v))
  defp label_text(v) when is_binary(v), do: v
  defp label_text(v) when is_atom(v), do: Atom.to_string(v)
  defp label_text(v), do: inspect(v)

  defp by_values(name, var, values, cuts) do
    distinct = values |> Enum.uniq() |> Enum.sort()

    if cuts == nil and length(distinct) <= @distinct do
      index = distinct |> Enum.with_index() |> Map.new()
      labels = Enum.map(distinct, &"#{name} = #{num(&1)}")
      finish(name, var, labels, Enum.map(values, &index[&1]))
    else
      cuts = cuts || quartiles(values)
      labels = range_labels(name, cuts)
      finish(name, var, labels, Enum.map(values, &bin(&1, cuts)))
    end
  end

  defp quartiles(values) do
    sorted = values |> Enum.filter(&is_number/1) |> Enum.sort() |> List.to_tuple()
    n = tuple_size(sorted)
    low = elem(sorted, 0)

    for q <- [0.25, 0.5, 0.75], uniq: true do
      elem(sorted, min(n - 1, round(q * (n - 1))))
    end
    |> Enum.reject(&(&1 <= low))
  end

  defp range_labels(name, []), do: ["all #{name}"]

  defp range_labels(name, cuts) do
    pairs = Enum.zip(cuts, tl(cuts))

    ["#{name} < #{num(hd(cuts))}"] ++
      Enum.map(pairs, fn {a, b} -> "#{num(a)} ≤ #{name} < #{num(b)}" end) ++
      ["#{name} ≥ #{num(List.last(cuts))}"]
  end

  defp bin(v, cuts) when is_number(v), do: Enum.count(cuts, &(v >= &1))
  defp bin(_, _), do: nil

  defp finish(name, var, labels, of) do
    counts = Enum.frequencies(of)

    %{
      name: name,
      var: var,
      labels: labels,
      of: List.to_tuple(of),
      counts: for(j <- 0..(length(labels) - 1)//1, do: Map.get(counts, j, 0))
    }
  end

  ## The rows that go together

  # `group:` as %{name, of: a tuple with each row's unit (an index), count}, or nil.
  defp units!(nil, _ctx), do: nil

  defp units!(spec, ctx) do
    {name, labels} = unit_labels!(spec, ctx)

    # A row without a label is a unit of its own.
    {of, index} =
      Enum.map_reduce(labels, %{}, fn label, index ->
        key = if label == nil, do: {:alone, map_size(index)}, else: {:label, label}
        index = Map.put_new(index, key, map_size(index))
        {index[key], index}
      end)

    if map_size(index) < 2,
      do: raise(ArgumentError, "group: every row has the same label: there is nothing to compare")

    %{name: name, of: List.to_tuple(of), count: map_size(index)}
  end

  defp unit_labels!({:feature, f}, ctx) do
    c = column!(f, ctx)
    {Enum.at(ctx.names, c), ctx.x[[.., c]] |> Nx.to_flat_list()}
  end

  defp unit_labels!({name, spec}, ctx) when is_binary(name) or is_atom(name),
    do: {to_string(name), row_labels!(name, spec, ctx)}

  defp unit_labels!(spec, ctx), do: {"group", row_labels!("group", spec, ctx)}

  defp row_labels!(_name, fun, ctx) when is_function(fun, 1),
    do: ctx.x |> Nx.to_list() |> Enum.map(fun)

  defp row_labels!(name, %Nx.Tensor{} = t, ctx),
    do: row_labels!(name, Nx.to_flat_list(t), ctx)

  defp row_labels!(name, labels, ctx) when is_list(labels) do
    case ctx.indices do
      nil ->
        check_length!(name, labels, ctx.n)

      idx ->
        # The sample's rows are evenly spaced and include the last one.
        check_length!(name, labels, Enum.max(idx) + 1)
        tuple = List.to_tuple(labels)
        Enum.map(idx, &elem(tuple, &1))
    end
  end

  defp row_labels!(_name, other, _ctx),
    do:
      raise(
        ArgumentError,
        "group: expects a label per row (a list or a tensor), a function of a row, " <>
          "{name, either} or {:feature, f}, got: #{inspect(other)}"
      )

  # How many units each group of a grouping has rows from.
  defp count_units(grouping, nil), do: Map.put(grouping, :units, nil)

  defp count_units(grouping, units) do
    by_group =
      grouping.of
      |> Tuple.to_list()
      |> Enum.zip(Tuple.to_list(units.of))
      |> Enum.uniq()
      |> Enum.frequencies_by(&elem(&1, 0))

    Map.put(
      grouping,
      :units,
      for(j <- 0..(length(grouping.labels) - 1)//1, do: Map.get(by_group, j, 0))
    )
  end

  ## Conditions searched

  # Each condition: %{var, text, rows (row indices), member (a tuple of booleans)}.
  defp candidates(groupings, ctx, min_size) do
    given_columns = for %{var: {:feature, c}} <- groupings, do: c

    # The target's own ranges are left out: the errors of a regression grow with the
    # target, so they would always come first and say nothing new.
    from_groupings =
      for g <- groupings, g.var != "target", {label, j} <- Enum.with_index(g.labels) do
        {g.var, condition_text(g, label), rows_where(g.of, &(&1 == j))}
      end

    from_features =
      for c <- 0..(length(ctx.names) - 1)//1,
          c not in given_columns,
          cond <- feature_conditions(ctx, c),
          do: cond

    (from_groupings ++ from_features)
    |> Enum.filter(fn {_, _, rows} -> length(rows) >= min_size and length(rows) < ctx.n end)
    |> Enum.uniq_by(fn {_, _, rows} -> rows end)
    |> Enum.map(fn {var, text, rows} ->
      %{var: var, text: text, rows: rows, member: member(rows, ctx.n)}
    end)
  end

  defp condition_text(%{var: "class", name: name}, label), do: "#{name} = #{label}"
  defp condition_text(%{var: {:feature, _}}, label), do: label
  defp condition_text(%{var: "target"}, label), do: label
  defp condition_text(%{name: name}, label), do: "#{name} = #{label}"

  defp feature_conditions(ctx, c) do
    name = Enum.at(ctx.names, c)
    values = ctx.x[[.., c]] |> Nx.to_flat_list() |> Enum.map(&if(is_number(&1), do: &1))
    distinct = values |> Enum.reject(&is_nil/1) |> Enum.uniq() |> Enum.sort()

    cond do
      length(distinct) < 2 ->
        []

      # A yes/no column (a one-hot one): its name, or "not" its name.
      distinct == [0.0, 1.0] or distinct == [0, 1] ->
        [
          {{:feature, c}, name, rows_where(values, &(&1 == 1))},
          {{:feature, c}, "not #{name}", rows_where(values, &(&1 == 0))}
        ]

      length(distinct) <= @distinct ->
        for v <- distinct,
            do: {{:feature, c}, "#{name} = #{num(v)}", rows_where(values, &(&1 == v))}

      true ->
        cuts = quartiles(values)
        labels = range_labels(name, cuts)
        bins = Enum.map(values, &bin(&1, cuts))

        ranges =
          for {label, j} <- Enum.with_index(labels),
              do: {{:feature, c}, label, rows_where(bins, &(&1 == j))}

        halves =
          case cuts do
            [_, median, _] ->
              [
                {{:feature, c}, "#{name} < #{num(median)}", rows_where(values, &(&1 < median))},
                {{:feature, c}, "#{name} ≥ #{num(median)}", rows_where(values, &(&1 >= median))}
              ]

            _ ->
              []
          end

        ranges ++ halves
    end
  end

  defp rows_where(values, fun) when is_tuple(values), do: rows_where(Tuple.to_list(values), fun)

  defp rows_where(values, fun) do
    for {v, i} <- Enum.with_index(values), v != nil and fun.(v), do: i
  end

  defp member(rows, n) do
    set = MapSet.new(rows)
    List.to_tuple(for i <- 0..(n - 1), do: MapSet.member?(set, i))
  end

  ## Errors

  @doc """
  The error of each example: for a classification, `predictions` are the model's
  probabilities (`{n, classes}`) or the predicted classes (a list), `truth` the class
  of each example, and the error is 0 or 1; for a regression, two lists of numbers,
  and the error is the absolute difference (`nil` where the prediction is not a
  finite number).
  """
  def errors(:classification, %Nx.Tensor{} = probs, truth),
    do: errors(:classification, probs |> Nx.argmax(axis: 1) |> Nx.to_list(), truth)

  def errors(:classification, predicted, truth),
    do: Enum.zip_with(predicted, truth, fn p, t -> if p == t, do: 0.0, else: 1.0 end)

  def errors(:regression, predictions, truth) do
    Enum.zip_with(predictions, truth, fn
      p, t when is_number(p) -> abs(p - t)
      _, _ -> nil
    end)
  end

  @doc false
  def predictor(model, :classification, _opts), do: Tycho.Predict.build(model)
  def predictor(model, :regression, opts), do: Tycho.Regression.predictor(model, opts)

  ## Measuring

  @doc """
  The error overall and in each group of each grouping, from the error of each example
  (see `errors/3`) and the setup's groupings: `%{n, error, groups}`, `groups` one list
  per grouping of `[count, mean error, standard deviation]` per group (`nil` for an
  empty group). `error` is `nil` when an error is.

  Also `uncertainty`, one list per grouping of `[standard error, z]` per group: the
  standard error of its mean, and how far it stands above the average in standard
  deviations; with `group:`, both over the rows that go together (see the moduledoc), the
  standard error `nil` for a group of `:by` with rows from one only. And `alike`: how
  alike the errors of neighboring rows are (their correlation), without `group:`.
  """
  def observe(errors, %{groupings: groupings} = setup) do
    if Enum.any?(errors, &is_nil/1) do
      none = Enum.map(groupings, fn _ -> nil end)
      %{n: length(errors), error: nil, groups: none, uncertainty: none, alike: nil}
    else
      errs = List.to_tuple(errors)
      scale = scale(errs, setup)
      stats = Enum.map(groupings, &group_stats(&1, errs))

      %{
        n: tuple_size(errs),
        error: scale.mu,
        groups: stats,
        uncertainty:
          for({g, s} <- Enum.zip(groupings, stats), do: group_uncertainty(g, s, errs, scale)),
        alike: if(setup[:units] == nil, do: alike(errors, scale))
      }
    end
  end

  # The correlation between the error of a row and the next one's.
  defp alike([_, _ | _] = errors, %{mu: mu, sigma: sigma, n: n}) when sigma > 0 do
    errors
    |> Enum.zip(tl(errors))
    |> Enum.reduce(0.0, fn {a, b}, acc -> acc + (a - mu) * (b - mu) end)
    |> Kernel./((n - 1) * sigma * sigma)
  end

  defp alike(_, _), do: nil

  defp group_uncertainty(_g, stats, _errs, %{units: nil} = scale) do
    for s <- stats do
      with [c, mean, sd] <- s, do: [sd / :math.sqrt(c), z(c, mean, nil, scale)]
    end
  end

  defp group_uncertainty(g, stats, errs, scale) do
    rows =
      g.of |> Tuple.to_list() |> Enum.with_index() |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))

    for {s, j} <- Enum.with_index(stats) do
      with [c, mean, _sd] <- s do
        rows = fn -> rows[j] |> Enum.map(&{&1, elem(errs, &1)}) end
        [unit_error(rows.(), mean, scale.units), z(c, mean, rows, scale)]
      end
    end
  end

  # The standard error of a mean when the rows of a unit vary together.
  defp unit_error(rows, mean, units) do
    sums = unit_sums(rows, mean, units)
    k = map_size(sums)

    if k > 1 do
      squares = for {_, {d, _}} <- sums, reduce: 0.0, do: (acc -> acc + d * d)
      :math.sqrt(squares * k / (k - 1)) / length(rows)
    end
  end

  # Per unit, the sum of its errors less the mean, and its rows.
  defp unit_sums(rows, mean, units) do
    Enum.reduce(rows, %{}, fn {i, e}, acc ->
      Map.update(acc, elem(units.of, i), {e - mean, 1}, fn {d, c} -> {d + e - mean, c + 1} end)
    end)
  end

  ## Telling a slice from chance

  # What the mean of any slice is measured against: the mean and deviation of all the
  # errors and, with units, what each one adds to the total.
  defp scale(errs, %{task: task} = setup) do
    units = setup[:units]
    n = tuple_size(errs)
    list = Tuple.to_list(errs)
    mu = Enum.sum(list) / max(1, n)
    sigma = :math.sqrt(max(0.0, Enum.sum(for e <- list, do: (e - mu) ** 2) / max(1, n)))
    scale = %{n: n, mu: mu, sigma: sigma, units: units}

    if units do
      totals = list |> Enum.with_index(fn e, i -> {i, e} end) |> unit_sums(mu, units)
      # A count of errors goes one by one.
      step = if task == :classification, do: 1.0, else: 0.0
      Map.merge(scale, %{totals: totals, step: step})
    else
      scale
    end
  end

  # How far the mean of `c` errors stands above the average of all, in standard
  # deviations. `rows` gives them, as {row, error}, when there are units.
  defp z(c, mean, _rows, %{units: nil} = scale) do
    %{n: n, mu: mu, sigma: sigma} = scale
    se = sigma / :math.sqrt(c) * :math.sqrt(max(0.0, (n - c) / max(1, n - 1)))
    if se > 0, do: (mean - mu) / se, else: 0.0
  end

  # With units, what each one has in the slice is tested (Tycho.Permutation).
  defp z(_c, _mean, rows, scale) do
    inside = unit_sums(rows.(), scale.mu, scale.units)

    for {unit, {total, size}} <- scale.totals do
      {sum, count} = Map.get(inside, unit, {0.0, 0})
      {sum, total, count / size}
    end
    |> Permutation.z(scale.step)
  end

  # The bound a slice must pass: the z that chance reaches in one search out of twenty
  # when it tries this many slices (Bonferroni), and never under 3.
  defp bound(setup) do
    vars = setup.candidates |> Enum.frequencies_by(& &1.var) |> Map.values()
    m = length(setup.candidates)
    tried = m + div(m * m - Enum.sum(for(f <- vars, do: f * f)), 2)
    max(3.0, Permutation.normal_quantile(-:math.log(0.05 / max(1, tried))))
  end

  # With this few units, not even a slice of the worst half of them passes the bound.
  defp too_few_units?(%{units: nil}), do: false

  defp too_few_units?(setup),
    do:
      setup.candidates != [] and
        Permutation.one_deal(setup.units.count) < bound(setup)

  defp group_stats(g, errs) do
    k = length(g.labels)
    zero = List.to_tuple(List.duplicate({0, 0.0, 0.0}, k))

    acc =
      Enum.reduce(0..(tuple_size(errs) - 1)//1, zero, fn i, acc ->
        case elem(g.of, i) do
          nil ->
            acc

          j ->
            e = elem(errs, i)
            {c, s, q} = elem(acc, j)
            put_elem(acc, j, {c + 1, s + e, q + e * e})
        end
      end)

    for {c, s, q} <- Tuple.to_list(acc) do
      if c == 0, do: nil, else: [c, s / c, :math.sqrt(max(0.0, q / c - (s / c) ** 2))]
    end
  end

  ## Searching

  @doc """
  Searches where the errors concentrate (see "Slices found" in the moduledoc), from the
  error of each example and the setup: a list of `%{text, conditions, count, share,
  error, overall, lift, z, units, rows}`, `rows` being the rows of the original data, and
  `units`, with `group:`, how many of its groups those come from.
  """
  def discover(errors, setup) do
    if setup.candidates == [] or Enum.any?(errors, &is_nil/1) or errors == [],
      do: [],
      else: search(List.to_tuple(errors), setup)
  end

  defp search(errs, setup) do
    scale = scale(errs, setup)
    %{n: n, mu: mu} = scale

    if scale.sigma == 0.0 do
      []
    else
      stats = fn rows ->
        {c, s} = Enum.reduce(rows, {0, 0.0}, fn i, {c, s} -> {c + 1, s + elem(errs, i)} end)
        %{count: c, error: s / c, rows: rows}
      end

      original = List.to_tuple(setup.indices)
      singles = Enum.map(setup.candidates, &Map.merge(&1, stats.(&1.rows)))
      bound = bound(setup)

      # The slice with its z, or nil when it is not one to keep. The z comes last: with
      # units it costs more than the rest.
      judge = fn s ->
        with true <- worth_telling?(s, mu, n, setup),
             z = z(s.count, s.error, fn -> Enum.map(s.rows, &{&1, elem(errs, &1)}) end, scale),
             true <- z >= bound do
          Map.put(s, :z, z)
        else
          _ -> nil
        end
      end

      pairs =
        for {a, i} <- Enum.with_index(singles),
            b <- Enum.drop(singles, i + 1),
            a.var != b.var,
            max(a.error, b.error) > mu,
            {small, big} = if(a.count <= b.count, do: {a, b}, else: {b, a}),
            rows = Enum.filter(small.rows, &elem(big.member, &1)),
            length(rows) >= setup.min_size,
            s = stats.(rows),
            s.error - mu >= 1.25 * (max(a.error, b.error) - mu),
            do: Map.put(s, :conditions, [a.text, b.text])

      singles = Enum.map(singles, &Map.put(&1, :conditions, [&1.text]))

      (singles ++ pairs)
      |> Enum.map(judge)
      |> Enum.reject(&is_nil/1)
      |> Enum.sort_by(&(-&1.count * (&1.error - mu)))
      |> pick(setup.top, [], MapSet.new(), &(&1 |> stats.() |> judge.()))
      |> Enum.map(fn s ->
        %{
          text: Enum.join(s.conditions, " and "),
          conditions: s.conditions,
          count: s.count,
          units: setup.units && s.rows |> Enum.uniq_by(&elem(setup.units.of, &1)) |> length(),
          share: s.count / n,
          error: s.error,
          overall: mu,
          lift: if(mu > 0, do: s.error / mu),
          z: s.z,
          rows: Enum.map(s.rows, &elem(original, &1))
        }
      end)
    end
  end

  defp worth_telling?(s, mu, n, setup) do
    s.count >= setup.min_size and s.count * 2 <= n and s.error >= 1.25 * mu and
      (setup.task == :regression or s.error - mu >= 0.02)
  end

  # The best slices, each judged without the rows of those picked before it: a slice
  # that is bad only through the rows of a better one says nothing more.
  defp pick(_, 0, picked, _, _), do: Enum.reverse(picked)
  defp pick([], _, picked, _, _), do: Enum.reverse(picked)

  defp pick([s | rest], left, picked, covered, still_bad?) do
    others = Enum.reject(s.rows, &MapSet.member?(covered, &1))

    if others != [] and still_bad?.(others),
      do:
        pick(rest, left - 1, [s | picked], MapSet.union(covered, MapSet.new(s.rows)), still_bad?),
      else: pick(rest, left, picked, covered, still_bad?)
  end

  @doc false
  # The errors of an epoch kept small (4 bytes each), or nil when one is missing.
  def pack(errors) do
    if Enum.any?(errors, &is_nil/1),
      do: nil,
      else: for(e <- errors, into: <<>>, do: <<e::float-32-native>>)
  end

  @doc false
  # The error of a slice found (its rows in the original data) at each epoch, from the
  # packed errors by epoch: [[epoch, mean], ...].
  def history(slice, setup, by_epoch) do
    position = setup.indices |> Enum.with_index() |> Map.new()
    rows = Enum.map(slice.rows, &position[&1])

    for {epoch, packed} <- by_epoch, packed != nil do
      sum =
        Enum.reduce(rows, 0.0, fn i, acc ->
          <<_::binary-size(i * 4), e::float-32-native, _::binary>> = packed
          acc + e
        end)

      [epoch, sum / max(1, length(rows))]
    end
  end

  ## Analysis

  @doc """
  The analysis of the observations so far (each one `observe/2`'s with its `:epoch`),
  with the slices found at the last one: `%{epochs, last, found, findings}`.
  """
  def analyze(observations, setup, found \\ []) do
    observations = Enum.filter(observations, &is_number(&1.error))
    last = List.last(observations)

    %{
      epochs: Enum.map(observations, & &1.epoch),
      last: last,
      found: found,
      findings: findings(observations, setup, found)
    }
  end

  @doc false
  def findings([], _setup, _found), do: []

  def findings(observations, setup, found) do
    last = List.last(observations)

    worse = worse_findings(observations, setup)
    worst = worst_findings(last, setup)
    concentrated = found_findings(found, setup, last)

    case worse ++ worst ++ concentrated do
      [] -> [even_finding(last, setup)]
      list -> list
    end
  end

  defp worse_findings(observations, setup) when length(observations) >= 5 do
    window = 3
    last = List.last(observations)
    overall = Enum.map(observations, & &1.error)
    {o_best, _} = best(overall, window)
    o_last = mean(Enum.take(overall, -window))
    o_rise = o_last - o_best

    for {g, gi} <- Enum.with_index(setup.groupings),
        hits =
          for(
            j <- 0..(length(g.labels) - 1)//1,
            series = Enum.map(observations, &stat(&1, gi, j)),
            Enum.all?(series, & &1),
            [count, _, _] = List.last(series),
            count >= 10,
            se = standard_error(last, gi, j, g),
            se != nil,
            errors = Enum.map(series, &Enum.at(&1, 1)),
            {g_best, at} = best(errors, window),
            g_last = mean(Enum.take(errors, -window)),
            rise = g_last - g_best,
            rise > 2 * se,
            rise > threshold(setup, g_best),
            rise > 2 * max(o_rise, 0.0),
            do: %{
              label: Enum.at(g.labels, j),
              best: g_best,
              at: Enum.at(observations, at).epoch,
              now: g_last,
              rise: rise
            }
          ),
        hits != [] do
      top = hits |> Enum.sort_by(&(-&1.rise)) |> Enum.take(3)
      h = hd(top)

      others =
        case tl(top) do
          [] ->
            ""

          more ->
            " Also: " <>
              Enum.map_join(
                more,
                ", ",
                &"#{&1.label} (#{value(setup, &1.best)} → #{value(setup, &1.now)})"
              ) <> "."
        end

      %{
        id: "got_worse",
        level: "warning",
        title:
          "#{h.label} got worse while the average #{if o_rise <= 0, do: "improved", else: "held"}",
        detail:
          "Its #{setup.metric} rose to #{value(setup, h.now)} from #{value(setup, h.best)} at " <>
            "epoch #{h.at}; overall #{value(setup, o_last)} (best #{value(setup, o_best)})." <>
            others,
        hint:
          "The average improves at its expense: more examples of it, a weight in the loss, " <>
            "or stopping at the epoch it was best."
      }
    end
  end

  defp worse_findings(_, _), do: []

  defp best(values, window) do
    values
    |> Enum.chunk_every(min(window, length(values)), 1, :discard)
    |> Enum.with_index()
    |> Enum.map(fn {chunk, i} -> {mean(chunk), i + length(chunk) - 1} end)
    |> Enum.min_by(&elem(&1, 0))
  end

  defp threshold(%{task: :classification}, _best), do: 0.02
  defp threshold(%{task: :regression}, best), do: 0.1 * best

  defp stat(obs, gi, j), do: obs.groups |> Enum.at(gi) |> then(&(&1 && Enum.at(&1, j)))

  # The standard error of a group's mean at an epoch. With units, only from 5 of them:
  # with fewer it says too little.
  defp standard_error(obs, gi, j, g) do
    if g.units == nil or Enum.at(g.units, j) >= 5,
      do: obs.uncertainty |> Enum.at(gi) |> Enum.at(j) |> hd()
  end

  # Above the average by more than two standard errors of the group (its own spread). With
  # units, by the permutation test, and not from one of them alone.
  defp stands_out?(last, gi, j, g, [count, e, sd]) do
    if g.units == nil,
      do: e - last.error >= 2 * sd / :math.sqrt(count),
      else:
        Enum.at(g.units, j) > 1 and
          last.uncertainty |> Enum.at(gi) |> Enum.at(j) |> List.last() >= 2
  end

  defp worst_findings(last, setup) do
    overall = last.error

    for {g, gi} <- Enum.with_index(setup.groupings),
        hits =
          for(
            {label, j} <- Enum.with_index(g.labels),
            [count, e, _] = stat <- [stat(last, gi, j)],
            count >= 10,
            overall > 0,
            e >= 1.5 * overall,
            setup.task == :regression or e - overall >= 0.02,
            stands_out?(last, gi, j, g, stat),
            do: %{label: label, count: count, error: e, units: g.units && Enum.at(g.units, j)}
          ),
        hits != [] do
      top = Enum.sort_by(hits, &(-&1.error))
      h = hd(top)

      %{
        id: "served_worst",
        level: if(h.error >= 2 * overall, do: "warning", else: "info"),
        title:
          "Served worst by #{g.name}: " <>
            (top |> Enum.take(3) |> Enum.map_join(", ", & &1.label)),
        detail:
          Enum.map_join(Enum.take(top, 3), "; ", fn h ->
            "#{h.label}: #{value(setup, h.error)} (#{h.count} examples#{units_text(h, setup)})"
          end) <>
            " against #{value(setup, overall)} overall" <>
            if(length(top) > 3, do: ", and #{length(top) - 3} more.", else: ".")
      }
    end
  end

  defp found_findings([], _setup, _last), do: []

  defp found_findings([s | rest], setup, last) do
    more =
      case rest do
        [] -> ""
        _ -> " #{length(rest)} more slice#{if length(rest) > 1, do: "s"} below."
      end

    [
      %{
        id: "concentrated",
        level: if(s.lift && s.lift >= 2, do: "warning", else: "info"),
        title: "The errors concentrate where #{s.text}",
        detail:
          "#{s.count} examples (#{pct(s.share)}#{units_text(s, setup)}): #{setup.metric} " <>
            "#{value(setup, s.error)} against " <>
            "#{value(setup, s.overall)} overall#{lift_text(s.lift)}." <> more <> alike_text(last),
        hint:
          "Look at these examples: too few of them in training, a feature the model cannot " <>
            "use there, or labels noisier there."
      }
    ]
  end

  defp units_text(%{units: units}, %{units: %{name: name, count: count}}),
    do: "; #{name}: #{units} of #{count}"

  defp units_text(_, _), do: ""

  # Nobody said which rows go together, and the errors look as if some did.
  defp alike_text(%{alike: r, n: n}) when is_float(r) do
    if r >= 0.1 and r * :math.sqrt(n) >= 5,
      do:
        " Errors next to each other in the data are alike (correlation " <>
          "#{:erlang.float_to_binary(r, decimals: 2)}): if those rows go together (a game, a " <>
          "patient), say it with group:, or this may be chance.",
      else: ""
  end

  defp alike_text(_), do: ""

  defp even_finding(last, setup) do
    searched =
      if setup.searched,
        do: " nor among the #{length(setup.candidates)} conditions searched",
        else: ""

    few? = setup.searched and too_few_units?(setup)

    %{
      id: "even",
      level: if(few?, do: "info", else: "good"),
      title: "No group stands out",
      detail:
        "No group given is served much worse than the average#{searched} " <>
          "(#{setup.metric} #{value(setup, last.error)} overall)." <>
          if(few?,
            do:
              " But with rows from #{setup.units.count} groups only (#{setup.units.name}), no " <>
                "slice searched could be told from chance.",
            else: ""
          )
    }
  end

  defp lift_text(nil), do: ""
  defp lift_text(l), do: " (#{:erlang.float_to_binary(l, decimals: 1)}×)"

  defp value(%{task: :classification}, v), do: pct(v)
  defp value(%{task: :regression}, v), do: num(v)

  defp pct(v), do: "#{:erlang.float_to_binary(v * 100.0, decimals: 1)}%"

  defp mean([]), do: 0.0
  defp mean(list), do: Enum.sum(list) / length(list)

  @doc false
  def num(v) when is_integer(v), do: Integer.to_string(v)

  def num(v) when is_float(v) do
    cond do
      v == trunc(v) and abs(v) < 1.0e6 ->
        Integer.to_string(trunc(v))

      v == 0.0 ->
        "0"

      abs(v) >= 1.0e6 or abs(v) < 1.0e-3 ->
        :erlang.float_to_binary(v, [{:scientific, 2}])

      true ->
        digits = max(0, 2 - floor(:math.log10(abs(v))))
        v |> Float.round(digits) |> :erlang.float_to_binary(decimals: digits) |> trim()
    end
  end

  def num(v), do: inspect(v)

  defp trim(s) do
    if String.contains?(s, "."),
      do: s |> String.trim_trailing("0") |> String.trim_trailing("."),
      else: s
  end

  ## After training

  @doc """
  Measures predictions you already have: `predictions` as in `errors/3` (for a
  classification, the probabilities; for a regression, the model's output, a tensor or
  a list), against `y`, with `x` for the groups and the search. Returns
  `%{task, metric, n, error, group, groupings, found, findings}`, `groupings` each with its
  `name`, `labels`, `counts` and `errors` (the mean error per group), and `group` the
  `%{name, count}` of the rows that go together (`nil` without `group:`).
  """
  def find(predictions, y, x, opts \\ []) do
    Tycho.Args.options!(opts, @setup_options, "Tycho.Slices.find/4")
    setup = setup!(x, y, opts, "Tycho.Slices")
    errors = errors(setup.task, prediction_values(predictions, setup, opts), setup.truth)
    obs = errors |> observe(setup) |> Map.put(:epoch, nil)
    found = discover(errors, setup)
    analysis = analyze([obs], setup, found)

    %{
      task: setup.task,
      metric: setup.metric,
      n: setup.n,
      error: obs.error,
      group: group(setup),
      groupings:
        for {g, stats} <- Enum.zip(setup.groupings, obs.groups) do
          %{
            name: g.name,
            labels: g.labels,
            counts: g.counts,
            errors: Enum.map(stats || [], &(&1 && Enum.at(&1, 1)))
          }
        end,
      found: found,
      findings: analysis.findings
    }
  end

  @doc false
  def group(%{units: nil}), do: nil
  def group(%{units: units}), do: Map.take(units, [:name, :count])

  defp prediction_values(p, %{task: :classification}, _opts) when is_list(p), do: p
  defp prediction_values(%Nx.Tensor{} = p, %{task: :classification}, _opts), do: p

  defp prediction_values(p, %{task: :regression}, opts) do
    t = if is_list(p), do: Nx.tensor(p), else: p
    n = Nx.axis_size(t, 0)
    t = t |> Nx.as_type(:f32) |> Nx.reshape({n, :auto})
    t = t[[.., Keyword.get(opts, :output, 0)]]
    t = if f = opts[:inverse], do: Nx.as_type(f.(t), :f32), else: t
    Nx.to_flat_list(t)
  end

  ## Following a training without Kino

  @doc """
  Starts following the errors on `x` against `y` during training: every epoch event
  with weights (see `Tycho.Axon.attach/2`) adds an observation, and its findings
  are reported to `Tycho.Diagnosis`; a `:start` event starts over. The search for
  slices runs in `result/1`, on the last epoch. Options: see the moduledoc.
  """
  def track(model, x, y, opts \\ []) do
    Tycho.Args.options!(
      opts,
      @setup_options ++ ~w(samples id run)a,
      "Tycho.Slices.track/4"
    )

    {setup, xs} = prepare!(model, x, y, opts, "Tycho.Slices")
    predict = predictor(model, setup.task, opts)
    id = Keyword.get(opts, :id, {__MODULE__, make_ref()})
    {:ok, agent} = Agent.start(fn -> [] end)

    Tycho.listen(
      id,
      fn _measurements, meta ->
        case meta do
          %{type: :start} ->
            Agent.update(agent, fn _ -> [] end)

          %{type: :epoch, params: params} ->
            errors = errors(setup.task, predict.(params, xs), setup.truth)
            obs = errors |> observe(setup) |> Map.put(:epoch, meta[:epoch])
            entry = {obs, errors, pack(errors)}
            # Only the last epoch keeps its errors as a list, for the search.
            all =
              Agent.get_and_update(agent, fn entries ->
                entries = [entry | Enum.map(entries, &put_elem(&1, 1, nil))]
                {Enum.reverse(entries), entries}
              end)

            Tycho.Diagnosis.report(
              :slices,
              all |> Enum.map(&elem(&1, 0)) |> analyze(setup) |> Map.get(:findings),
              run: meta[:run],
              epoch: meta[:epoch],
              key: id
            )

          _ ->
            :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    %Tracker{agent: agent, id: id, setup: setup}
  end

  @doc false
  def prepare!(model, x, y, opts, who) do
    x = Tycho.Args.tensor!(x, "x")
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(x, y)
    Tycho.Predict.check_input!(model, x)
    {[xs, ys], indices} = Tycho.Args.sample([x, y], Keyword.get(opts, :samples, 4000))
    {setup!(xs, ys, opts, who, indices), xs}
  end

  @doc """
  The analysis so far (see `analyze/3`), with the slices found at the last epoch, each
  with its `history` (`[[epoch, error], ...]`).
  """
  def result(%Tracker{} = tracker) do
    entries = tracker.agent |> Agent.get(& &1) |> Enum.reverse()
    setup = tracker.setup
    observations = Enum.map(entries, &elem(&1, 0))

    found =
      case List.last(entries) do
        nil ->
          []

        {_, errors, _} ->
          by_epoch = for {obs, _, packed} <- entries, do: {obs.epoch, packed}

          errors
          |> discover(setup)
          |> Enum.map(&Map.put(&1, :history, history(&1, setup, by_epoch)))
      end

    observations
    |> analyze(setup, found)
    |> Map.merge(%{
      task: setup.task,
      metric: setup.metric,
      group: group(setup),
      groupings: Enum.map(setup.groupings, &Map.take(&1, [:name, :labels, :counts]))
    })
  end

  @doc "Stops following."
  def stop(%Tracker{} = tracker) do
    Tycho.stop(tracker.id)
    Agent.stop(tracker.agent)
  end
end
