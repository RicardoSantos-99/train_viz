defmodule TrainViz.Data do
  @moduledoc """
  A look at the data before training: what is in it, and what would make a training go
  wrong or a test score lie.

      report = TrainViz.Data.check(x, y, test: {x_test, y_test})
      report.findings   # what deserves attention, most serious first

  `TrainViz.Kino.Data` shows the same in a notebook.

  ## What is checked

    * **classes** (when `y` holds one-hot rows or class indices): rows per class, in
      train and test; a class far rarer than another, or missing from one side;
    * **features** (each value of a row; for images, the pixels as a whole): minimum,
      maximum, mean, standard deviation, a 20-bin histogram, NaN and infinite values,
      constant features, values more than 6 standard deviations from the mean, and
      features whose scales differ by more than 1000 times;
    * **duplicates**: identical rows in the training set, and those whose labels
      disagree;
    * **leakage**: test rows identical to a training row;
    * **drift**: features whose mean moves by more than half a standard deviation
      between train and test;
    * **outliers**: the rows furthest from the others (for tables, the largest |z| of
      their values; for images, the distance to the mean image of their class);
    * **images**: the mean image per class, and pixels outside 0–1;
    * **a numeric target** (regression: `y` holds numbers that are not a few class
      indices, or `task: :regression`): its distribution in train and test (statistics,
      histogram, the largest gap between the two: Kolmogorov–Smirnov), values far from
      the others (robust z above 3.5, from the median and the median absolute
      deviation), many rows at exactly the largest (or smallest) value (a capped
      target), a long tail, and each feature's correlation with it (Pearson and
      Spearman): one near ±1 gives the target away.

  Rows are compared byte for byte: a duplicate is an exact copy.

  ## Options

    * `:test` — `{x_test, y_test}` or `x_test`, for the leakage, drift and test balance;
    * `:features` (or `:inputs`) — names for the features of tabular data;
    * `:classes` — names for the classes;
    * `:task` — `:classification` or `:regression`, when the guess from `y` is wrong (a
      target with few integer values, such as a rating from 1 to 5, looks like
      classes);
    * `:image` — the layout of images (see `TrainViz.Image`), `false` for tables;
      guessed from the shape by default;
    * `:samples` — how many rows the statistics, histograms, outliers and mean images
      are computed on (evenly spaced through `x`), or `:all`. By default, as many as
      hold a million values (1275 MNIST digits), at least 500. Class counts, NaN,
      duplicates and leakage always cover every row.
  """

  alias TrainViz.Embeddings

  @bins 20
  @far 6.0
  @values 1_000_000

  @doc false
  # The arguments of check/3, checked and normalized: tensors, `y` optional (the
  # options can come second), `:test` as `{x_test, y_test}`, synonyms resolved.
  def args!(x, y, opts) do
    {y, opts} = if is_list(y) and Keyword.keyword?(y) and y != [], do: {nil, y}, else: {y, opts}

    TrainViz.Args.options!(
      opts,
      [:test, :features, :inputs, :classes, :image, :samples, :sample, :task],
      "TrainViz.Data.check/3"
    )

    x = TrainViz.Args.tensor!(x, "x")
    y = y && TrainViz.Args.tensor!(y, "y")

    if Nx.rank(x) == 0 or Nx.axis_size(x, 0) < 2,
      do: raise(ArgumentError, "x needs at least 2 rows")

    TrainViz.Args.same_rows!(x, y)

    test =
      case opts[:test] do
        nil ->
          nil

        {xt, nil} ->
          {TrainViz.Args.tensor!(xt, "the test x"), nil}

        {xt, yt} ->
          {TrainViz.Args.tensor!(xt, "the test x"), TrainViz.Args.tensor!(yt, "the test y")}

        xt ->
          {TrainViz.Args.tensor!(xt, "the test x"), nil}
      end

    if test,
      do: TrainViz.Args.same_rows!(elem(test, 0), elem(test, 1), {"the test x", "the test y"})

    task = Keyword.get(opts, :task, :auto)

    unless task in [:auto, :classification, :regression],
      do:
        raise(
          ArgumentError,
          "task must be :auto, :classification or :regression, got: #{inspect(task)}"
        )

    opts =
      opts
      |> Keyword.put(:test, test)
      |> Keyword.put(:task, task)
      |> Keyword.put(:features, opts[:features] || opts[:inputs])
      |> Keyword.put(:samples, Keyword.get(opts, :samples, opts[:sample]))

    {x, y, opts}
  end

  @doc "The report for `x` (and `y`); see the moduledoc."
  def check(x, y \\ nil, opts \\ []) do
    {x, y, opts} = args!(x, y, opts)
    n = Nx.axis_size(x, 0)

    {x_test, y_test} =
      case opts[:test] do
        nil -> {nil, nil}
        {xt, yt} -> {xt, yt}
        %Nx.Tensor{} = xt -> {xt, nil}
      end

    image = image_layout(x, opts[:image])
    raw = Nx.reshape(x, {n, :auto})
    width = Nx.axis_size(raw, 1)

    raw_test =
      x_test && x_test |> Nx.as_type(Nx.type(x)) |> Nx.reshape({Nx.axis_size(x_test, 0), :auto})

    if raw_test && Nx.axis_size(raw_test, 1) != width,
      do: raise(ArgumentError, "x and the test set have rows of different sizes")

    {labels, targets} = labels_or_targets(y, opts[:task])
    {test_labels, test_targets} = labels_or_targets(y_test, opts[:task])
    names = feature_names(opts[:features], width, image)

    # Statistics come from a sample of the rows; counts of NaN, duplicates and leakage
    # from all of them.
    picked = sample(n, width, opts[:samples])
    flat = flatten(raw, picked)
    stats = flat |> feature_stats(image == nil) |> Map.put(:bad, bad_counts(raw))

    test_stats =
      raw_test &&
        feature_stats(
          flatten(raw_test, sample(Nx.axis_size(raw_test, 0), width, opts[:samples])),
          false
        )

    rows = rows(raw)
    sample_labels = labels && picked && Enum.map(picked, &Enum.at(labels, &1))

    report = %{
      rows: n,
      sampled: if(picked, do: length(picked), else: n),
      test_rows: x_test && Nx.axis_size(x_test, 0),
      shape: x |> Nx.shape() |> Tuple.delete_at(0),
      type: Nx.type(x),
      image: image,
      names: names,
      classes: classes(labels, test_labels, opts[:classes]),
      features: features(stats, test_stats, names, image),
      pixels: image && pixels(flat, stats),
      duplicates: duplicates(rows, labels),
      leakage: raw_test && leakage(rows, rows(raw_test)),
      drift: test_stats && drift(stats, test_stats, names, image),
      outliers: outliers(flat, stats, sample_labels || labels, image, picked),
      means: image && class_means(flat, sample_labels || labels),
      target: targets && target(targets, test_targets, flat, picked, names, image)
    }

    Map.put(report, :findings, findings(report))
  end

  ## Labels and classes

  defp labels(nil), do: nil

  defp labels(y) do
    case Embeddings.labels(y) do
      {:classes, labels} -> labels
      _ -> nil
    end
  end

  defp classes(nil, _, _), do: nil

  defp classes(labels, test_labels, names) do
    train = Enum.frequencies(labels)
    test = test_labels && Enum.frequencies(test_labels)
    ids = (Map.keys(train) ++ Map.keys(test || %{})) |> Enum.uniq() |> Enum.sort()
    ids = if names, do: Enum.uniq(Enum.to_list(0..(length(names) - 1)) ++ ids), else: ids

    for c <- ids do
      %{
        class: c,
        name:
          if(names && Enum.at(names, c), do: to_string(Enum.at(names, c)), else: to_string(c)),
        train: Map.get(train, c, 0),
        test: test && Map.get(test, c, 0)
      }
    end
  end

  defp labels_or_targets(nil, _task), do: {nil, nil}

  defp labels_or_targets(y, :regression), do: {nil, target_values(y)}

  defp labels_or_targets(y, task) do
    case {Embeddings.labels(y), task} do
      {{:classes, labels}, _} -> {labels, nil}
      {_, :classification} -> {labels(y), nil}
      {{:values, _}, :auto} -> {nil, target_values(y)}
    end
  end

  defp target_values(y) do
    n = Nx.axis_size(y, 0)

    case Nx.reshape(y, {n, :auto}) |> Nx.shape() do
      {_, 1} ->
        y |> Nx.as_type(:f32) |> Nx.to_flat_list() |> Enum.map(&number/1)

      {_, k} ->
        raise ArgumentError,
              "a regression target must have one value per row, got #{k} per row"
    end
  end

  ## A numeric target

  @target_bins 30
  @robust_z 3.5
  @leak 0.95

  defp target(values, test_values, flat, picked, names, image) do
    finite = Enum.filter(values, &is_number/1)
    test_finite = test_values && Enum.filter(test_values, &is_number/1)
    all = finite ++ (test_finite || [])
    {lo, hi} = if all == [], do: {0.0, 1.0}, else: Enum.min_max(all)

    %{
      train: target_stats(finite),
      test: test_finite && target_stats(test_finite),
      missing: length(values) - length(finite),
      histogram: %{
        lo: lo,
        hi: hi,
        train: counts(finite, lo, hi),
        test: test_finite && counts(test_finite, lo, hi)
      },
      ks: test_finite && finite != [] && test_finite != [] && ks(finite, test_finite),
      outliers: target_outliers(values),
      capped: capped(finite),
      correlations: if(image == nil, do: correlations(flat, values, picked, names), else: [])
    }
  end

  defp target_stats([]), do: nil

  defp target_stats(values) do
    sorted = Enum.sort(values)
    n = length(sorted)
    mean = Enum.sum(sorted) / n
    std = :math.sqrt(Enum.sum(Enum.map(sorted, &((&1 - mean) ** 2))) / n)

    %{
      n: n,
      mean: mean,
      std: std,
      min: hd(sorted),
      q1: quantile(sorted, 0.25),
      median: quantile(sorted, 0.5),
      q3: quantile(sorted, 0.75),
      max: List.last(sorted),
      skew:
        if(std > 0,
          do: Enum.sum(Enum.map(sorted, &((&1 - mean) ** 3))) / n / std ** 3,
          else: 0.0
        )
    }
  end

  defp quantile(sorted, q) do
    pos = q * (length(sorted) - 1)
    i = floor(pos)
    a = Enum.at(sorted, i)
    b = Enum.at(sorted, min(i + 1, length(sorted) - 1))
    a + (b - a) * (pos - i)
  end

  defp counts(values, lo, hi) do
    span = if hi > lo, do: hi - lo, else: 1.0
    zero = List.duplicate(0, @target_bins)

    values
    |> Enum.reduce(zero |> List.to_tuple(), fn v, acc ->
      b = min(@target_bins - 1, trunc((v - lo) / span * @target_bins))
      put_elem(acc, b, elem(acc, b) + 1)
    end)
    |> Tuple.to_list()
  end

  # The largest gap between the two empirical distributions (Kolmogorov–Smirnov),
  # measured at each distinct value once both sides have passed all its copies: in the
  # middle of a run of equal values (a cap, an integer target) the gap means nothing.
  defp ks(a, b) do
    a = Enum.sort(a)
    b = Enum.sort(b)
    ks(a, b, length(a), length(b), 0, 0, 0.0)
  end

  defp ks([], [], _, _, _, _, d), do: d

  defp ks(a, b, na, nb, i, j, d) do
    v =
      case {a, b} do
        {[x | _], [y | _]} -> min(x, y)
        {[x | _], []} -> x
        {[], [y | _]} -> y
      end

    {a, i} = drop_upto(a, v, i)
    {b, j} = drop_upto(b, v, j)
    ks(a, b, na, nb, i, j, max(d, abs(i / na - j / nb)))
  end

  defp drop_upto([x | xs], v, i) when x <= v, do: drop_upto(xs, v, i + 1)
  defp drop_upto(xs, _v, i), do: {xs, i}

  # Far from the median, in median absolute deviations (scaled to a standard deviation).
  defp target_outliers(values) do
    finite = values |> Enum.with_index() |> Enum.filter(&is_number(elem(&1, 0)))
    sorted = finite |> Enum.map(&elem(&1, 0)) |> Enum.sort()

    if length(sorted) < 10 do
      %{count: 0, rows: []}
    else
      median = quantile(sorted, 0.5)
      mad = sorted |> Enum.map(&abs(&1 - median)) |> Enum.sort() |> quantile(0.5)

      if mad == 0 do
        %{count: 0, rows: []}
      else
        far =
          for {v, row} <- finite,
              z = 0.6745 * (v - median) / mad,
              abs(z) > @robust_z,
              do: %{row: row, value: v, z: Float.round(z, 1)}

        %{count: length(far), rows: far |> Enum.sort_by(&(-abs(&1.z))) |> Enum.take(10)}
      end
    end
  end

  # Many rows at exactly the largest (or smallest) value, in a target with many values.
  defp capped(values) do
    n = length(values)
    frequencies = Enum.frequencies(values)

    if n < 50 or map_size(frequencies) < 20 do
      nil
    else
      {lo, hi} = Enum.min_max(values)

      [{:max, hi}, {:min, lo}]
      |> Enum.map(fn {side, v} -> %{side: side, value: v, rows: frequencies[v]} end)
      |> Enum.filter(&(&1.rows >= 5 and &1.rows / n >= 0.005))
      |> Enum.max_by(& &1.rows, fn -> nil end)
      |> case do
        nil -> nil
        c -> Map.put(c, :share, c.rows / n)
      end
    end
  end

  # Each feature's correlation with the target, on the sampled rows: Pearson, and
  # Spearman (Pearson on the ranks: any monotonic relation).
  defp correlations(flat, values, picked, names) do
    y =
      if picked do
        values = List.to_tuple(values)
        Enum.map(picked, &elem(values, &1))
      else
        values
      end

    {keep, kept} =
      y
      |> Enum.with_index()
      |> Enum.filter(&is_number(elem(&1, 0)))
      |> Enum.map(fn {v, i} -> {i, v} end)
      |> Enum.unzip()

    if length(keep) < 10 do
      []
    else
      x = Nx.take(flat, Nx.tensor(keep))
      y = Nx.tensor(kept, type: :f32)

      ok =
        x
        |> Nx.is_nan()
        |> Nx.logical_or(Nx.is_infinity(x))
        |> Nx.any(axes: [0])
        |> Nx.to_flat_list()

      pearson = x |> pearson(y) |> Nx.to_flat_list()
      spearman = x |> ranks() |> pearson(ranks(y)) |> Nx.to_flat_list()

      [names, pearson, spearman, ok]
      |> Enum.zip_with(fn [name, p, s, bad] ->
        %{name: name, pearson: corr(p, bad), spearman: corr(s, bad)}
      end)
      |> Enum.with_index(fn c, i -> Map.put(c, :index, i) end)
      |> Enum.sort_by(&(-max(abs(&1.pearson || 0), abs(&1.spearman || 0))))
    end
  end

  defp corr(v, 0) when is_float(v), do: Float.round(v, 3)
  defp corr(_, _), do: nil

  # Columns of x against y; a constant column gives NaN.
  defp pearson(x, y) do
    x = Nx.subtract(x, Nx.mean(x, axes: [0]))
    y = Nx.subtract(y, Nx.mean(y))
    num = Nx.dot(Nx.transpose(x), y)

    den =
      Nx.multiply(
        Nx.sqrt(Nx.sum(Nx.multiply(x, x), axes: [0])),
        Nx.sqrt(Nx.sum(Nx.multiply(y, y)))
      )

    Nx.divide(num, den)
  end

  # Ranks along the first axis; equal values share the mean of their ranks (a 0/1
  # column ranked by position would correlate with the row order, not the target).
  defp ranks(t) do
    shape = Nx.shape(t)
    m = elem(shape, 0)
    t = Nx.reshape(t, {m, :auto})
    order = Nx.argsort(t, axis: 0)
    sorted = Nx.take_along_axis(t, order, axis: 0)
    pos = Nx.iota(Nx.shape(sorted), axis: 0, type: :f32)
    edge = Nx.broadcast(0, {1, Nx.axis_size(t, 1)}) |> Nx.as_type(:u8)
    same = Nx.equal(sorted[1..-1//1], sorted[0..-2//1])
    same_before = Nx.concatenate([edge, same])
    same_after = Nx.concatenate([same, edge])
    # The first and last position of each run of equal values.
    first = same_before |> Nx.select(0.0, pos) |> Nx.cumulative_max(axis: 0)
    last = same_after |> Nx.select(m * 1.0, pos) |> Nx.cumulative_min(axis: 0, reverse: true)
    mean = Nx.divide(Nx.add(first, last), 2)

    mean
    |> Nx.take_along_axis(Nx.argsort(order, axis: 0), axis: 0)
    |> Nx.reshape(shape)
  end

  ## Features

  defp image_layout(_x, false), do: nil

  defp image_layout(x, nil) do
    if Nx.rank(x) >= 3 do
      try do
        TrainViz.Image.layout(x)
      rescue
        ArgumentError -> nil
      end
    end
  end

  defp image_layout(x, layout),
    do: TrainViz.Image.layout(x, if(layout == true, do: nil, else: layout))

  # Rows to compute the statistics on: nil for all of them, else evenly spaced indices.
  defp sample(n, _width, :all), do: if(n > 0, do: nil)

  defp sample(n, width, nil), do: sample(n, width, max(500, div(@values, width)))

  defp sample(n, _width, k) when is_integer(k) and k > 0 do
    if k >= n, do: nil, else: for(i <- 0..(k - 1), do: div(i * n, k))
  end

  defp flatten(raw, nil), do: Nx.as_type(raw, :f32)
  defp flatten(raw, picked), do: raw |> Nx.take(Nx.tensor(picked)) |> Nx.as_type(:f32)

  # NaN and infinities per feature, over all rows (x - x is NaN for both).
  defp bad_counts(raw) do
    width = Nx.axis_size(raw, 1)

    if Nx.Type.float?(Nx.type(raw)) do
      counts =
        raw
        |> Nx.subtract(raw)
        |> Nx.is_nan()
        |> Nx.backend_copy(Nx.BinaryBackend)
        |> Nx.to_binary()
        |> :binary.matches(<<1>>)
        |> Enum.frequencies_by(fn {pos, _} -> rem(pos, width) end)

      for i <- 0..(width - 1), do: Map.get(counts, i, 0)
    else
      List.duplicate(0, width)
    end
  end

  defp feature_names(nil, width, _), do: Enum.map(0..(width - 1), &"feature #{&1}")

  defp feature_names(names, width, _) do
    names = Enum.map(names, &to_string/1)

    if length(names) != width,
      do: raise(ArgumentError, "features: needs #{width} names, got #{length(names)}")

    names
  end

  # Per feature, ignoring NaN and infinities: lists of count, min, max, mean, std, far,
  # zmax and histogram (histograms only when asked). Computed in Elixir, one column at a
  # time: on the binary backend this is far faster than a dozen tensor operations.
  defp feature_stats(flat, histograms?) do
    {k, width} = Nx.shape(flat)
    bin = flat |> Nx.transpose() |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    size = k * 4

    columns =
      for i <- 0..(width - 1), do: column(binary_part(bin, i * size, size), histograms?)

    for key <- [:count, :min, :max, :mean, :std, :far, :zmax, :histogram],
        into: %{},
        do: {key, Enum.map(columns, &Map.fetch!(&1, key))}
  end

  defp column(bin, histograms?) do
    case welford(bin, 0, 0.0, 0.0, 1.0e300, -1.0e300) do
      {0, _, _, _, _} ->
        %{
          count: 0,
          min: nil,
          max: nil,
          mean: nil,
          std: nil,
          far: 0,
          zmax: 0.0,
          histogram: histograms? && List.duplicate(0, @bins)
        }

      {n, mean, m2, lo, hi} ->
        std = :math.sqrt(m2 / n)
        scale = if hi > lo, do: @bins / (hi - lo), else: 0.0
        hist = if histograms?, do: Tuple.duplicate(0, @bins)
        {hist, far, zmax} = spread(bin, lo, scale, mean, std, hist, 0, 0.0)

        %{
          count: n,
          min: lo,
          max: hi,
          mean: mean,
          std: std,
          far: far,
          zmax: zmax,
          histogram: hist && Tuple.to_list(hist)
        }
    end
  end

  # Count, mean, sum of squared deviations, minimum and maximum. NaN and infinities do
  # not match a float pattern and are skipped.
  defp welford(<<v::float-32-native, rest::binary>>, n, mean, m2, lo, hi) do
    n = n + 1
    d = v - mean
    mean = mean + d / n
    welford(rest, n, mean, m2 + d * (v - mean), min(lo, v), max(hi, v))
  end

  defp welford(<<_::32, rest::binary>>, n, mean, m2, lo, hi),
    do: welford(rest, n, mean, m2, lo, hi)

  defp welford(<<>>, n, mean, m2, lo, hi), do: {n, mean, m2, lo, hi}

  # The histogram, how many values lie more than @far standard deviations from the
  # mean, and the largest distance in standard deviations.
  defp spread(<<v::float-32-native, rest::binary>>, lo, scale, mean, std, hist, far, zmax) do
    hist =
      if hist do
        b = ((v - lo) * scale) |> trunc() |> min(@bins - 1)
        put_elem(hist, b, elem(hist, b) + 1)
      end

    {far, zmax} =
      if std > 0 do
        z = abs(v - mean) / std
        {if(z > @far, do: far + 1, else: far), max(zmax, z)}
      else
        {far, zmax}
      end

    spread(rest, lo, scale, mean, std, hist, far, zmax)
  end

  defp spread(<<_::32, rest::binary>>, lo, scale, mean, std, hist, far, zmax),
    do: spread(rest, lo, scale, mean, std, hist, far, zmax)

  defp spread(<<>>, _lo, _scale, _mean, _std, hist, far, zmax), do: {hist, far, zmax}

  defp list(t),
    do: t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list() |> Enum.map(&number/1)

  defp number(v) when is_float(v), do: v
  defp number(v) when is_integer(v), do: v
  defp number(:infinity), do: nil
  defp number(:neg_infinity), do: nil
  defp number(:nan), do: nil

  # One entry per feature; images get none (the pixels are summarized as a whole).
  defp features(_stats, _test, _names, image) when image != nil, do: []

  defp features(stats, test, names, nil) do
    for {name, i} <- Enum.with_index(names) do
      %{
        index: i,
        name: name,
        min: Enum.at(stats.min, i),
        max: Enum.at(stats.max, i),
        mean: Enum.at(stats.mean, i),
        std: Enum.at(stats.std, i),
        bad: Enum.at(stats.bad, i),
        far: Enum.at(stats.far, i),
        zmax: Enum.at(stats.zmax, i),
        constant: Enum.at(stats.std, i) == 0.0 and Enum.at(stats.min, i) != nil,
        histogram: Enum.at(stats.histogram, i),
        test_mean: test && Enum.at(test.mean, i)
      }
    end
  end

  # All the pixels together: range, mean, NaN, and a histogram of their values.
  defp pixels(flat, stats) do
    lo = stats.min |> Enum.reject(&is_nil/1) |> Enum.min(fn -> 0.0 end)
    hi = stats.max |> Enum.reject(&is_nil/1) |> Enum.max(fn -> 0.0 end)
    scale = if hi > lo, do: @bins / (hi - lo), else: 0.0
    bin = flat |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    {hist, _, _} = spread(bin, lo, scale, 0.0, 0.0, Tuple.duplicate(0, @bins), 0, 0.0)
    count = Enum.sum(stats.count)

    mean =
      if count > 0,
        do:
          Enum.zip_with(stats.mean, stats.count, &((&1 || 0.0) * &2))
          |> Enum.sum()
          |> Kernel./(count)

    %{
      min: lo,
      max: hi,
      mean: mean,
      bad: Enum.sum(stats.bad),
      constant: Enum.count(stats.std, &(&1 == 0.0)),
      histogram: Tuple.to_list(hist)
    }
  end

  ## Rows

  # Each row's bytes, in x's own type.
  defp rows(raw) do
    {n, width} = Nx.shape(raw)
    {_, bits} = Nx.type(raw)
    bin = raw |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    size = div(width * bits, 8)
    for i <- 0..(n - 1), do: binary_part(bin, i * size, size)
  end

  defp duplicates(rows, labels) do
    groups =
      rows
      |> Enum.with_index()
      |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
      |> Map.values()
      |> Enum.filter(&(length(&1) > 1))
      |> Enum.sort_by(&{-length(&1), hd(&1)})

    conflicting =
      if labels do
        labels = List.to_tuple(labels)

        Enum.filter(groups, fn g ->
          g |> Enum.map(&elem(labels, &1)) |> Enum.uniq() |> length() > 1
        end)
      else
        []
      end

    %{
      rows: groups |> Enum.map(&(length(&1) - 1)) |> Enum.sum(),
      groups: length(groups),
      examples: Enum.take(groups, 20),
      conflicting: length(conflicting),
      conflicting_examples: Enum.take(conflicting, 20)
    }
  end

  defp leakage(train_rows, test_rows) do
    index = train_rows |> Enum.with_index() |> Map.new()

    pairs =
      for {row, j} <- Enum.with_index(test_rows), i = Map.get(index, row), i != nil, do: [j, i]

    %{rows: length(pairs), pairs: Enum.take(pairs, 50)}
  end

  ## Drift between train and test

  defp drift(stats, test, names, image) do
    if image do
      []
    else
      for {name, i} <- Enum.with_index(names),
          m = Enum.at(stats.mean, i),
          t = Enum.at(test.mean, i),
          s = Enum.at(stats.std, i),
          is_number(m) and is_number(t) and is_number(s) and s > 0,
          shift = (t - m) / s,
          abs(shift) > 0.5 do
        %{index: i, name: name, train: m, test: t, shift: Float.round(shift, 2)}
      end
      |> Enum.sort_by(&(-abs(&1.shift)))
    end
  end

  ## Outliers

  defp outliers(flat, stats, labels, image, picked) do
    picked = picked && List.to_tuple(picked)

    scores =
      if image,
        do: image_scores(flat, labels),
        else: table_scores(flat, stats)

    scores
    |> Enum.with_index()
    |> Enum.reject(fn {s, _} -> is_nil(s) end)
    |> Enum.sort_by(fn {s, _} -> -s end)
    |> Enum.take(12)
    |> Enum.map(fn {s, i} ->
      %{row: if(picked, do: elem(picked, i), else: i), score: Float.round(s, 2)}
    end)
  end

  # The largest |z| of each row's values.
  defp table_scores(flat, stats) do
    {k, width} = Nx.shape(flat)
    bin = flat |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    means = stats.mean |> Enum.map(&(&1 || 0.0)) |> List.to_tuple()
    stds = stats.std |> Enum.map(&if(is_number(&1) and &1 > 0, do: &1)) |> List.to_tuple()
    size = width * 4
    for i <- 0..(k - 1), do: row_z(binary_part(bin, i * size, size), 0, means, stds, 0.0)
  end

  defp row_z(<<v::float-32-native, rest::binary>>, j, means, stds, acc) do
    acc =
      case elem(stds, j) do
        nil -> acc
        s -> max(acc, abs(v - elem(means, j)) / s)
      end

    row_z(rest, j + 1, means, stds, acc)
  end

  defp row_z(<<_::32, rest::binary>>, j, means, stds, acc),
    do: row_z(rest, j + 1, means, stds, acc)

  defp row_z(<<>>, _j, _means, _stds, acc), do: acc

  # Distance to the mean image of the row's class (of all rows without labels), in
  # standard deviations of those distances within the class.
  defp image_scores(flat, labels) do
    n = Nx.axis_size(flat, 0)
    labels = labels || List.duplicate(0, n)
    groups = labels |> Enum.with_index() |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    scores = :array.new(n, default: nil)

    groups
    |> Enum.reduce(scores, fn {_class, idx}, acc ->
      rows = Nx.take(flat, Nx.tensor(idx))
      mean = Nx.mean(rows, axes: [0])
      d = rows |> Nx.subtract(mean) |> Nx.pow(2) |> Nx.sum(axes: [1]) |> Nx.sqrt()
      mu = d |> Nx.mean() |> Nx.to_number()
      sd = d |> Nx.standard_deviation() |> Nx.to_number()
      sd = if is_number(sd) and sd > 0, do: sd, else: 1.0

      d
      |> list()
      |> Enum.zip(idx)
      |> Enum.reduce(acc, fn {v, i}, a -> :array.set(i, if(v, do: (v - mu) / sd), a) end)
    end)
    |> :array.to_list()
  end

  # The mean image of each class (of all rows without labels), as rows of floats.
  defp class_means(flat, labels) do
    n = Nx.axis_size(flat, 0)
    labels = labels || List.duplicate(0, n)

    labels
    |> Enum.with_index()
    |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    |> Enum.sort()
    |> Enum.map(fn {class, idx} ->
      %{class: class, mean: flat |> Nx.take(Nx.tensor(idx)) |> Nx.mean(axes: [0])}
    end)
  end

  ## Findings

  defp findings(r) do
    [
      &leakage_findings/1,
      &target_leak_findings/1,
      &bad_findings/1,
      &conflict_findings/1,
      &class_findings/1,
      &duplicate_findings/1,
      &drift_findings/1,
      &far_findings/1,
      &scale_findings/1,
      &constant_findings/1,
      &pixel_findings/1,
      &target_capped_findings/1,
      &target_outlier_findings/1,
      &target_shift_findings/1,
      &target_skew_findings/1
    ]
    |> Enum.flat_map(& &1.(r))
    |> Enum.sort_by(&level_order(&1.level))
  end

  defp level_order("critical"), do: 0
  defp level_order("warning"), do: 1
  defp level_order(_), do: 2

  defp finding(id, level, title, detail, hint),
    do: %{id: id, level: level, title: title, detail: detail, hint: hint}

  defp leakage_findings(%{leakage: %{rows: k}, test_rows: t}) when k > 0 do
    [
      finding(
        "leakage",
        "critical",
        "Test rows also in the training set",
        "#{k} of the #{t} test rows (#{pct(k, t)}) are exact copies of a training row.",
        "The test score counts them as new data and overstates how the model does on unseen rows. Remove them from one side."
      )
    ]
  end

  defp leakage_findings(_), do: []

  defp bad_findings(%{image: nil, features: features}) do
    bad = Enum.filter(features, &(&1.bad > 0))

    if bad == [] do
      []
    else
      [
        finding(
          "nan",
          "critical",
          "NaN or infinite values",
          "In #{names_text(bad)}: #{bad |> Enum.map(& &1.bad) |> Enum.sum()} values in all.",
          "One NaN in a batch makes the loss NaN. Fill them (the mean, a flag column) or drop those rows."
        )
      ]
    end
  end

  defp bad_findings(%{pixels: %{bad: k}}) when k > 0 do
    [
      finding(
        "nan",
        "critical",
        "NaN or infinite pixels",
        "#{k} pixel values are NaN or infinite.",
        "One NaN in a batch makes the loss NaN."
      )
    ]
  end

  defp bad_findings(_), do: []

  defp conflict_findings(%{duplicates: %{conflicting: k}}) when k > 0 do
    [
      finding(
        "conflicting",
        "warning",
        "Identical rows with different labels",
        "#{k} groups of identical training rows do not agree on their label.",
        "No model can get all of them right. Some are probably mislabeled; TrainViz.Kino.Examples finds more of those during training."
      )
    ]
  end

  defp conflict_findings(_), do: []

  defp class_findings(%{classes: nil}), do: []

  defp class_findings(%{classes: classes}) do
    present = Enum.filter(classes, &(&1.train > 0))

    imbalance =
      case present do
        [_, _ | _] ->
          big = Enum.max_by(present, & &1.train)
          small = Enum.min_by(present, & &1.train)
          ratio = big.train / small.train

          cond do
            ratio >= 3 ->
              [
                finding(
                  "imbalance",
                  if(ratio >= 10, do: "warning", else: "info"),
                  "Unbalanced classes",
                  "Class #{big.name} has #{big.train} rows, class #{small.name} only #{small.train} (#{round_ratio(ratio)} times fewer).",
                  "Accuracy can look good while the rare classes are ignored: watch their recall (TrainViz.Kino.Confusion), and consider class weights or resampling."
                )
              ]

            true ->
              []
          end

        _ ->
          []
      end

    missing_train = Enum.filter(classes, &(&1.train == 0 and (&1.test || 0) > 0))
    missing_test = Enum.filter(classes, &(&1.test == 0 and &1.train > 0))

    imbalance ++
      if(missing_train != [],
        do: [
          finding(
            "missing_train",
            "warning",
            "Classes only in the test set",
            "#{class_names(missing_train)} #{verb(missing_train, "appears", "appear")} in the test set but not in training.",
            "The model cannot learn them."
          )
        ],
        else: []
      ) ++
      if(missing_test != [],
        do: [
          finding(
            "missing_test",
            "info",
            "Classes missing from the test set",
            "#{class_names(missing_test)} #{verb(missing_test, "has", "have")} no test rows.",
            "The test score says nothing about them."
          )
        ],
        else: []
      )
  end

  defp duplicate_findings(%{duplicates: %{rows: k}, rows: n}) when k > 0 do
    [
      finding(
        "duplicates",
        if(k / n > 0.05, do: "warning", else: "info"),
        "Duplicated rows",
        "#{k} training rows (#{pct(k, n)}) are copies of another one.",
        "Copies weigh more in the loss than other rows. Usually harmless in small numbers; many of them often mean a join or an append went wrong."
      )
    ]
  end

  defp duplicate_findings(_), do: []

  defp drift_findings(%{drift: [_ | _] = drift}) do
    top = Enum.take(drift, 3)

    [
      finding(
        "drift",
        "warning",
        "Train and test differ",
        "#{length(drift)} features have a mean that moves by more than half a standard deviation from train to test: " <>
          Enum.map_join(top, ", ", &"#{&1.name} (#{signed(&1.shift)} sd)") <>
          if(length(drift) > 3, do: "…", else: "."),
        "The test set does not look like the training set: check how it was split (by time? by source?)."
      )
    ]
  end

  defp drift_findings(_), do: []

  defp far_findings(%{image: nil, features: features}) do
    far = features |> Enum.filter(&(&1.far > 0)) |> Enum.sort_by(&(-&1.zmax))

    if far == [] do
      []
    else
      top = hd(far)

      [
        finding(
          "outliers",
          "warning",
          "Extreme values",
          "#{names_text(far)} #{verb(far, "has", "have")} values more than #{trunc(@far)} standard deviations from their mean (#{top.name}: up to #{round_ratio(top.zmax)} sd).",
          "A typo, a unit error or a long tail. Look at the rows (below); clip, fix or take a log."
        )
      ]
    end
  end

  defp far_findings(_), do: []

  defp scale_findings(%{image: nil, features: features}) do
    stds = features |> Enum.map(& &1.std) |> Enum.filter(&(is_number(&1) and &1 > 0))

    case stds do
      [_, _ | _] ->
        big = Enum.max_by(features, &(&1.std || 0))

        small =
          features |> Enum.filter(&(is_number(&1.std) and &1.std > 0)) |> Enum.min_by(& &1.std)

        if big.std / small.std > 1000 do
          [
            finding(
              "scale",
              "warning",
              "Features on very different scales",
              "#{big.name} has a standard deviation of #{fmt(big.std)}, #{small.name} of #{fmt(small.std)}.",
              "Gradient descent struggles with that: standardize each feature (subtract the mean, divide by the standard deviation)."
            )
          ]
        else
          []
        end

      _ ->
        []
    end
  end

  defp scale_findings(_), do: []

  defp constant_findings(%{image: nil, features: features}) do
    constant = Enum.filter(features, & &1.constant)

    if constant == [],
      do: [],
      else: [
        finding(
          "constant",
          "info",
          "Constant features",
          "#{names_text(constant)} always #{verb(constant, "has", "have")} the same value.",
          "They carry no information; they can be dropped."
        )
      ]
  end

  defp constant_findings(_), do: []

  defp pixel_findings(%{pixels: %{max: max, min: min}}) when max > 1.5 or min < -1.5 do
    [
      finding(
        "pixel_range",
        "info",
        "Pixels not scaled",
        "Pixel values go from #{fmt(min)} to #{fmt(max)}.",
        "Networks usually train better on inputs around 0–1: divide by #{fmt(max)}."
      )
    ]
  end

  defp pixel_findings(_), do: []

  defp target_leak_findings(%{target: %{correlations: [_ | _] = cs}}) do
    leaks =
      Enum.filter(cs, &(abs(&1.pearson || 0) >= @leak or abs(&1.spearman || 0) >= @leak))

    if leaks == [] do
      []
    else
      [
        finding(
          "target_leak",
          "critical",
          "Features that give the target away",
          Enum.map_join(Enum.take(leaks, 5), ", ", fn c ->
            "#{c.name} (Pearson #{c.pearson}, Spearman #{c.spearman})"
          end) <> " follow the target almost exactly.",
          "A feature computed from the target, or measured after it, will not be there when predicting, and the test score will lie. Check how it was made; drop it if it is the target in disguise."
        )
      ]
    end
  end

  defp target_leak_findings(_), do: []

  # Many zeros at the bottom are rarely a cut: no sale, no rain, nothing bought.
  defp target_capped_findings(%{target: %{capped: %{side: :min, value: zero} = c}})
       when zero == 0 do
    [
      finding(
        "target_capped",
        "info",
        "Many targets are exactly zero",
        "#{c.rows} rows (#{pct(c.rows, round(c.rows / c.share))}) have a target of 0, its smallest value.",
        "A mass at zero is often real (nothing happened), and a squared loss pulls every prediction toward it. Consider predicting whether it is zero apart from how much it is when it is not."
      )
    ]
  end

  defp target_capped_findings(%{target: %{capped: %{} = c}}) do
    [
      finding(
        "target_capped",
        "warning",
        "The target is capped",
        "#{c.rows} rows (#{pct(c.rows, round(c.rows / c.share))}) have exactly the #{if c.side == :max, do: "largest", else: "smallest"} value, #{fmt(c.value)}.",
        "Values beyond a limit were cut to it: the model cannot learn past it, and those rows will carry large errors. Drop them, or keep in mind that their true value is unknown."
      )
    ]
  end

  defp target_capped_findings(_), do: []

  defp target_outlier_findings(%{target: %{outliers: %{count: k, rows: [top | _]}, train: t}})
       when k > 0 do
    [
      finding(
        "target_outliers",
        "warning",
        "Target values far from the others",
        "#{k} rows (#{pct(k, t.n)}) have a target more than #{@robust_z} robust standard deviations from the median (row #{top.row}: #{fmt(top.value)}).",
        "A squared loss weighs them heavily. Check them for typos or unit errors; a log of the target or a robust loss (Huber) tames a genuine long tail."
      )
    ]
  end

  defp target_outlier_findings(_), do: []

  defp target_shift_findings(%{target: %{ks: ks, train: t, test: u}})
       when is_float(ks) and ks > 0.1 do
    [
      finding(
        "target_shift",
        "warning",
        "The target differs between train and test",
        "Mean #{fmt(t.mean)} in train, #{fmt(u.mean)} in test; the largest gap between their distributions is #{round(ks * 100)}% of the rows (Kolmogorov–Smirnov).",
        "The test set does not measure what the model was trained on: check how it was split (by time, by place?)."
      )
    ]
  end

  defp target_shift_findings(_), do: []

  defp target_skew_findings(%{target: %{train: %{skew: skew, min: min}}})
       when skew > 1.5 and min > 0 do
    [
      finding(
        "target_skew",
        "info",
        "The target has a long tail",
        "Its skewness is #{Float.round(skew, 1)}: a few large values, many small ones.",
        "Predicting its log often trains better and spreads the error evenly; give TrainViz.Kino.Regression `inverse: &Nx.exp/1` to see the errors in the target's own units."
      )
    ]
  end

  defp target_skew_findings(_), do: []

  defp names_text(features) do
    names = Enum.map(features, & &1.name)
    shown = Enum.take(names, 5)

    Enum.join(shown, ", ") <>
      if(length(names) > 5, do: " and #{length(names) - 5} more", else: "")
  end

  defp class_names([one]), do: "Class #{one.name}"
  defp class_names(classes), do: "Classes " <> Enum.map_join(classes, ", ", & &1.name)

  defp verb([_], one, _many), do: one
  defp verb(_, _one, many), do: many

  defp pct(k, n), do: "#{Float.round(100 * k / n, 1)}%"
  defp round_ratio(r) when r >= 10, do: round(r)
  defp round_ratio(r), do: Float.round(r, 1)
  defp signed(v) when v > 0, do: "+#{v}"
  defp signed(v), do: "#{v}"

  defp fmt(v) when is_number(v) do
    a = abs(v)

    cond do
      a == 0 -> "0"
      a >= 1.0e4 or a < 1.0e-3 -> :erlang.float_to_binary(v * 1.0, scientific: 1)
      a >= 100 -> "#{round(v)}"
      true -> "#{Float.round(v * 1.0, 3)}"
    end
  end
end
