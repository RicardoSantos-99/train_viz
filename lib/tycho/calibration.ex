defmodule Tycho.Calibration do
  @moduledoc """
  Whether a classifier's confidence can be taken at its word: among the predictions it
  makes with 90% confidence, are 90% right?

      tracker = Tycho.Calibration.track(model, x_val, y_val)
      # ... train, with Tycho.Axon.attach/2 ...
      result = Tycho.Calibration.result(tracker)
      result.metrics       # accuracy, mean confidence, ECE, NLL, Brier, per epoch
      result.temperature   # the temperature that would fix it, at the last epoch
      result.findings      # what stands out, in words

      # after training, on predictions you have
      Tycho.Calibration.observe(Axon.predict(model, state, x_test), y_test).findings

  `Tycho.Kino.Calibration` draws the same, live.

  ## Measures

    * **Reliability**: the predictions grouped by confidence (bins of equal width, 15 by
      default); in each bin, the mean confidence against the share that is right. A
      calibrated model has them equal: its bars reach the diagonal.
    * **ECE** (expected calibration error): the gap between confidence and accuracy in
      each bin, weighted by how many predictions the bin holds. 0.08 means that the
      confidence is off by 8 points, on average over the predictions. **MCE**: the
      largest gap of a bin.
    * **Gap**: the mean confidence minus the accuracy. Above zero, the model is
      *overconfident*: it says more than it knows (the usual case for deep networks
      trained long). Below zero, underconfident.
    * **NLL** (the cross-entropy of the true class, the validation loss of a
      classifier) and **Brier** (the squared distance between the probabilities and the
      one-hot label): both punish confident mistakes; NLL much more.

  ## With few examples

  A bin of 10 predictions at 90% has 8 or 10 right as often as 9, so the ECE of a perfectly
  calibrated model is not 0: about 0.05 on 300 examples. `chance` says how large it is for
  these very probabilities when they are all true, and `findings` only call a model
  overconfident, underconfident or off when it is beyond what chance does. When it is not,
  and the ECE is not small either, they say that there are too few examples to tell
  (`within_chance`).

  By default the confidence is the probability of the predicted class ("top label").
  With `class:` in `measure/3`, the reliability of one class's probability is measured
  instead: the share of examples of that class among those given each probability (for
  a binary classifier, class 1 is the usual reliability diagram).

  ## Overconfidence over the epochs

  A network trained long keeps lowering its training loss by making its probabilities
  more extreme, even when no more predictions become right. On the validation set, the
  accuracy holds while the NLL climbs back: the confidence has outgrown the
  correctness. `findings` points out the epoch where it starts.

  ## A model with one answer

  With unbalanced classes, a network that has learned nothing is right as often as the
  commonest class is common, and it can even be calibrated: one that says "healthy" to
  everyone, with a confidence of 90%, where 90% are. `findings` tells it apart: when
  every example gets the same answer (`one_answer`), when some classes are never the
  answer though there are examples of them (`never_answered`), and when the answers are
  right no more often than always giving the commonest would be (`no_better`).

  ## Temperature scaling

  The classic fix (Guo et al., 2017): divide the logits by one number `T`, fitted on a
  validation set to minimize the NLL. It changes no prediction (the order of the classes
  stays) and only the confidence: `T > 1` softens an overconfident model, `T < 1`
  sharpens an underconfident one. `temperature/3` fits it and says how much ECE and NLL
  it would gain; apply it with `scale/2`. Fit it on one set and judge it on another: on
  the set it was fitted to, it looks a little better than it is.

  ## Options

  Of `track/4` and `Tycho.Kino.Calibration.new/4`:

    * `:samples`: how many rows of `x` are followed (default 2000), evenly spaced;
    * `:bins`: how many confidence bins (default 15);
    * `:classes`: the names of the classes, for the findings;
    * `:run`: only follow this run; `:id`: the listener id.

  `y` holds class indices (`{n}` or `{n, 1}`) or one-hot rows; the model outputs one
  probability (binary) or one score per class, as for `Tycho.Kino.Confusion`.
  """

  defmodule Tracker do
    @moduledoc false
    defstruct [:agent, :id, :labels, :indices, :bins]
  end

  @bins 15
  @floor 1.0e-12
  @max_classes 20

  ## One set of predictions

  @doc """
  The calibration of probabilities (`{n, classes}`, rows summing to 1, or one column with
  the probability of class 1, as a sigmoid gives) against labels (class indices, a list or
  a tensor, or one-hot rows). Logits are told apart, by not adding up to 1, and turned into
  probabilities:

      %{n, accuracy, confidence, gap, ece, mce, nll, brier, bins, classes, answers, chance}

  `bins` is one map per bin, `%{from, to, count, right, confidence, accuracy}`
  (`confidence` and `accuracy` are `nil` in an empty bin); `classes` the ECE of each
  class's probability (`nil` past #{@max_classes} classes); `answers` one map per class,
  `%{class, examples, given, right, said}`: how many examples are of it, how many times it
  is the answer (the class with the highest probability), how many of those are right, and
  the mean confidence of those (`nil` when it is never the answer). `chance` is
  `%{ece, ece_sd, gap}`: the ECE of a perfectly calibrated model that gave these same
  probabilities, its standard deviation, and how often it would have a gap as large as this.

  Options: `:bins` (default #{@bins}); `:class` to measure one class's probability
  instead of the top label (see the moduledoc); `:classes`, the names of the classes.
  """
  def measure(probs, labels, opts \\ []) do
    {probs, labels} = given!(probs, labels)
    {n, k} = Nx.shape(probs)

    unless length(labels) == n,
      do: raise(ArgumentError, "expected #{n} labels, got #{length(labels)}")

    if k < 2, do: raise(ArgumentError, "expected probabilities with one column per class")

    Tycho.Predict.check_classes!(labels, k, "Tycho.Calibration")

    if probs |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 1,
      do:
        raise(
          ArgumentError,
          "the probabilities are not all numbers (NaN): did the training diverge?"
        )

    count = bins!(opts)
    names = names(opts[:classes], k)
    label = labels |> Nx.tensor(type: :s32) |> Nx.new_axis(1)
    onehot = Nx.equal(Nx.iota({n, k}, axis: 1), label)
    own = probs |> Nx.take_along_axis(label, axis: 1) |> Nx.reshape({n})
    answer = Nx.argmax(probs, axis: 1)
    right = Nx.equal(answer, Nx.reshape(label, {n}))
    confidence = Nx.reduce_max(probs, axes: [1])

    {values, hits} =
      case Keyword.get(opts, :class) do
        nil ->
          {confidence, right}

        c when is_integer(c) and c >= 0 and c < k ->
          {probs[[.., c]], Nx.equal(Nx.reshape(label, {n}), c)}

        c ->
          raise ArgumentError, "class: must be a class index below #{k}, got: #{inspect(c)}"
      end

    bins = bins(Nx.to_flat_list(values), Nx.to_flat_list(hits), count)
    {ece, mce} = errors(bins, n)
    mean_value = values |> Nx.mean() |> Nx.to_number()

    %{
      n: n,
      accuracy: right |> Nx.mean() |> Nx.to_number(),
      confidence: mean_value,
      gap: mean_value - (hits |> Nx.mean() |> Nx.to_number()),
      ece: ece,
      mce: mce,
      nll: own |> Nx.max(@floor) |> Nx.log() |> Nx.negate() |> Nx.mean() |> Nx.to_number(),
      brier:
        probs
        |> Nx.subtract(onehot)
        |> Nx.pow(2)
        |> Nx.sum(axes: [1])
        |> Nx.mean()
        |> Nx.to_number(),
      bins: bins,
      chance: chance(Nx.to_flat_list(values), Nx.to_flat_list(hits), count),
      classes:
        if(k <= @max_classes and opts[:class] == nil and not Keyword.get(opts, :scaled, false),
          do: class_errors(probs, labels, count)
        ),
      answers:
        answers(
          labels,
          Enum.zip(Nx.to_flat_list(answer), Nx.to_flat_list(confidence)),
          names
        )
    }
  end

  defp names(names, k), do: for(c <- 0..(k - 1), do: name(names && Enum.at(names, c), c))

  defp name(nil, c), do: "class #{c}"
  defp name(name, _c), do: to_string(name)

  defp answers(labels, answers, names) do
    examples = Enum.frequencies(labels)

    given =
      labels
      |> Enum.zip(answers)
      |> Enum.group_by(fn {_, {c, _}} -> c end, fn {label, {c, said}} -> {label == c, said} end)

    for {name, c} <- Enum.with_index(names) do
      mine = Map.get(given, c, [])
      count = length(mine)
      said = mine |> Enum.map(&elem(&1, 1)) |> Enum.sum()

      %{
        class: name,
        examples: Map.get(examples, c, 0),
        given: count,
        right: Enum.count(mine, &elem(&1, 0)),
        said: if(count > 0, do: said / count)
      }
    end
  end

  # What was given, as one column per class and a list of class indices.
  defp given!(probs, labels) do
    probs = Tycho.Args.tensor!(probs, "probs")

    unless Nx.rank(probs) in [1, 2],
      do:
        raise(
          ArgumentError,
          "expected probabilities as {n, classes}, got: #{inspect(Nx.shape(probs))}"
        )

    labels =
      if is_list(labels) and Enum.all?(labels, &is_integer/1),
        do: labels,
        else:
          labels |> Tycho.Args.tensor!("labels") |> Tycho.Examples.labels!("Tycho.Calibration")

    {Tycho.Predict.probabilities(probs), labels}
  end

  defp bins!(opts) do
    case Keyword.get(opts, :bins, @bins) do
      b when is_integer(b) and b >= 2 -> b
      b -> raise ArgumentError, "bins: must be an integer of at least 2, got: #{inspect(b)}"
    end
  end

  # Equal-width bins over [0, 1]: count, right answers, mean value in each.
  defp bins(values, hits, count) do
    empty = List.duplicate({0, 0, 0.0}, count) |> List.to_tuple()

    filled =
      values
      |> Enum.zip(hits)
      |> Enum.reduce(empty, fn {v, hit}, acc ->
        b = v |> Kernel.*(count) |> floor() |> max(0) |> min(count - 1)
        {c, r, s} = elem(acc, b)
        put_elem(acc, b, {c + 1, r + hit, s + v})
      end)

    for b <- 0..(count - 1) do
      {c, r, s} = elem(filled, b)

      %{
        from: b / count,
        to: (b + 1) / count,
        count: c,
        right: r,
        confidence: if(c > 0, do: s / c),
        accuracy: if(c > 0, do: r / c)
      }
    end
  end

  # Were each of these values the true probability of a hit: the sum of the hits of a bin is
  # about normal, of variance Σ v(1 - v), and the mean of its distance to what was expected
  # is √(2/π) of a standard deviation.
  defp chance(values, hits, count) do
    n = length(values)

    bins =
      values
      |> Enum.group_by(&(&1 |> Kernel.*(count) |> floor() |> max(0) |> min(count - 1)))
      |> Enum.map(fn {_, in_bin} ->
        spread = in_bin |> Enum.map(&(&1 * (1 - &1))) |> Enum.sum()
        mean = if match?([_], in_bin), do: 2 * spread, else: :math.sqrt(2 * spread / :math.pi())
        {spread, mean}
      end)

    spread = bins |> Enum.map(&elem(&1, 0)) |> Enum.sum()
    left = bins |> Enum.map(fn {s, m} -> max(s - m * m, 0.0) end) |> Enum.sum()
    misses = n - Enum.sum(hits)
    expected = n - Enum.sum(values)

    %{
      ece: (bins |> Enum.map(&elem(&1, 1)) |> Enum.sum()) / n,
      # With hardly a miss expected, nothing is normal: one of them says nothing.
      ece_sd: if(spread >= 3, do: :math.sqrt(left) / n),
      gap: min(1.0, 2 * min(by_chance(misses, expected), by_chance(n - misses, n - expected)))
    }
  end

  defp errors(bins, n) do
    gaps = for %{count: c} = b <- bins, c > 0, do: {c, abs(b.confidence - b.accuracy)}
    ece = gaps |> Enum.map(fn {c, g} -> c * g end) |> Enum.sum() |> Kernel./(max(n, 1))
    {ece, gaps |> Enum.map(&elem(&1, 1)) |> Enum.max(fn -> 0.0 end)}
  end

  defp class_errors(probs, labels, count) do
    n = Nx.axis_size(probs, 0)
    for bins <- class_bins(probs, labels, count), do: bins |> errors(n) |> elem(0)
  end

  @doc false
  def class_bins(probs, labels, count \\ @bins) do
    columns = probs |> Nx.transpose() |> Nx.to_list()

    for {column, c} <- Enum.with_index(columns) do
      bins(column, Enum.map(labels, &if(&1 == c, do: 1, else: 0)), count)
    end
  end

  ## Temperature

  @doc """
  The temperature `T` that minimizes the NLL of the probabilities divided by it (in
  logits), and what it changes:

      %{t, nll, nll_scaled, ece, ece_scaled, said}

  `said` is the mean confidence of each answer with it. Options: `:bins`. See "Temperature scaling" in the moduledoc.
  """
  def temperature(probs, labels, opts \\ []) do
    {probs, labels} = given!(probs, labels)
    fit(probs, labels, opts, measure(probs, labels, opts))
  end

  defp fit(probs, labels, opts, before) do
    n = Nx.axis_size(probs, 0)
    logits = probs |> Nx.max(@floor) |> Nx.log() |> Nx.to_list()
    rows = Enum.zip(logits, labels)

    # NLL is convex in 1/T: a golden-section search over log(1/T) finds its minimum.
    nll = fn u -> nll(rows, :math.exp(u)) / n end
    beta = :math.exp(golden(nll, :math.log(0.02), :math.log(50.0)))
    scaled = measure(scale(probs, 1 / beta), labels, [scaled: true] ++ opts)

    %{
      t: 1 / beta,
      nll: before.nll,
      nll_scaled: scaled.nll,
      ece: before.ece,
      ece_scaled: scaled.ece,
      said: Enum.map(scaled.answers, & &1.said)
    }
  end

  @doc """
  Probabilities (`{n, classes}`, or one column with that of class 1) with their logits
  divided by `t`: what a model would output after temperature scaling.
  """
  def scale(%Nx.Tensor{} = probs, t) do
    case Nx.shape(probs) do
      {_, k} when k > 1 ->
        scaled(probs, t)

      shape ->
        probs |> Tycho.Predict.columns() |> scaled(t) |> then(& &1[[.., 1]]) |> Nx.reshape(shape)
    end
  end

  defp scaled(probs, t) do
    probs
    |> Nx.max(@floor)
    |> Nx.log()
    |> Nx.divide(t)
    |> Tycho.Topology.activate("softmax")
  end

  defp nll(rows, beta) do
    Enum.reduce(rows, 0.0, fn {row, label}, acc ->
      top = Enum.max(row) * beta
      sum = Enum.reduce(row, 0.0, fn l, s -> s + :math.exp(l * beta - top) end)
      acc + top + :math.log(sum) - Enum.at(row, label) * beta
    end)
  end

  @golden (:math.sqrt(5) - 1) / 2

  defp golden(f, a, b) do
    c = b - @golden * (b - a)
    d = a + @golden * (b - a)
    golden(f, a, b, c, d, f.(c), f.(d), 40)
  end

  defp golden(_f, a, b, _c, _d, _fc, _fd, 0), do: (a + b) / 2

  defp golden(f, a, _b, c, d, fc, fd, steps) when fc <= fd do
    c2 = d - @golden * (d - a)
    golden(f, a, d, c2, c, f.(c2), fc, steps - 1)
  end

  defp golden(f, _a, b, c, d, _fc, fd, steps) do
    d2 = c + @golden * (b - c)
    golden(f, c, b, d, d2, fd, f.(d2), steps - 1)
  end

  ## Over the epochs

  @doc """
  One epoch's observation, or that of a model already trained: `measure/3` of the
  probabilities, with the temperature that would fix it (`:temperature`, see
  `temperature/3`) and what they say in words (`:findings`, as in `analyze/1`).

      Tycho.Calibration.observe(Axon.predict(model, state, x_test), y_test).findings
  """
  def observe(probs, labels, opts \\ []) do
    {probs, labels} = given!(probs, labels)
    probs = Nx.backend_copy(probs, Nx.BinaryBackend)
    measured = measure(probs, labels, opts)
    observed = Map.put(measured, :temperature, fit(probs, labels, opts, measured))
    Map.put(observed, :findings, findings([], observed))
  end

  @doc """
  The analysis of observations (oldest first, each `observe/3`'s result with an
  `:epoch`): `%{epochs, metrics, last, temperature, findings}`. `metrics` is one map per
  epoch (`epoch, accuracy, confidence, gap, ece, mce, nll, brier`, and `nll_scaled`,
  `ece_scaled` after temperature scaling); `last` the last
  observation; `findings` what stands out, most serious first, each
  `%{id, level, title, detail}` (`level`: `"warning"`, `"info"` or `"good"`).
  """
  def analyze(observations) do
    metrics =
      Enum.map(observations, fn obs ->
        t = Map.get(obs, :temperature) || %{}

        obs
        |> Map.take([:accuracy, :confidence, :gap, :ece, :mce, :nll, :brier])
        |> Map.merge(%{
          epoch: Map.get(obs, :epoch),
          nll_scaled: t[:nll_scaled],
          ece_scaled: t[:ece_scaled]
        })
      end)

    last = List.last(observations)

    %{
      epochs: Enum.map(metrics, & &1.epoch),
      metrics: metrics,
      last: last,
      temperature: last && last.temperature,
      findings: findings(metrics, last)
    }
  end

  @levels %{"warning" => 0, "info" => 1, "good" => 2}

  @doc false
  def findings(_metrics, nil), do: []

  def findings(metrics, last) do
    case answer_finding(last) do
      # Of a model that says the same of everyone, how sure it says it tells nothing. That
      # hardly any of them was of another class does.
      %{id: "one_answer"} = one ->
        Enum.reject([one, few_finding(last)], &is_nil/1)

      answers ->
        off = answers_off(last)
        gap = gap_finding(last)
        # What is well calibrated has nothing to fix.
        sound? = match?(%{level: "good"}, gap)

        [
          answers,
          answers_off_finding(off, last, sound?),
          # Not at its word, then: the answers it is off on would be taken at it as well.
          if(off == [] or not sound?, do: gap),
          rising_finding(metrics),
          few_finding(last),
          if(not worse?(off, last), do: temperature_finding(last, sound?))
        ]
        |> Enum.reject(&is_nil/1)
        |> Enum.sort_by(&@levels[&1.level])
    end
  end

  # With so few examples, a class without an answer is no surprise.
  @few 10

  defp answer_finding(%{answers: answers, n: n, accuracy: accuracy}) when n >= 2 * @few do
    common = Enum.max_by(answers, & &1.examples)
    base = common.examples / n
    never = Enum.filter(answers, &(&1.given == 0 and &1.examples >= @few))
    always = "always saying #{common.class} would be right #{pct(base)} of the time"

    cond do
      # All of one class: nothing to tell apart.
      common.examples == n ->
        nil

      one = Enum.find(answers, &(&1.given == n)) ->
        "one_answer"
        |> finding(
          "warning",
          "The same answer to every example: #{one.class}",
          "All #{n} got it, and #{one.examples} are of it: the accuracy (#{pct(accuracy)}) is " <>
            "its share of the examples" <>
            if(one.examples == common.examples, do: ", the largest", else: "") <>
            ". The answers tell no example from another."
        )
        |> Map.put(
          :hint,
          "At the start of a training it is common. If it stays: inputs that are not " <>
            "standardized, a learning rate too high (dead units) or too low, or rows and " <>
            "labels out of step. Then the balance of the classes: a weight in the loss, or " <>
            "resampling." <>
            if(length(answers) == 2,
              do:
                " With two classes the probabilities may still tell them apart: another " <>
                  "threshold than 0.5 is then enough (Tycho.Kino.Threshold).",
              else: ""
            )
        )

      never != [] ->
        rows = never |> Enum.map(& &1.examples) |> Enum.sum()

        "never_answered"
        |> finding(
          "warning",
          "Never its answer: #{few_names(never)}",
          "#{rows} examples (#{pct(rows / n)}) are of #{those(never)}, all of them wrong. The " <>
            "accuracy hides it: #{pct(accuracy)}, and #{always}."
        )
        |> Map.put(
          :hint,
          "Usually too few of them in training: a weight in the loss, resampling, or more " <>
            "training. It trades errors: more of the common classes will be wrong."
        )

      accuracy <= base ->
        finding(
          "no_better",
          "info",
          "Right no more often than always saying #{common.class}",
          "The accuracy is #{pct(accuracy)}, and #{always}. Its probabilities may still " <>
            "tell the examples apart: look at them, not at the answers."
        )

      true ->
        nil
    end
  end

  defp answer_finding(_), do: nil

  defp few_names(list) do
    names =
      list |> Enum.sort_by(&(-&1.examples)) |> Enum.take(3) |> Enum.map_join(", ", & &1.class)

    if length(list) > 3, do: "#{names} and #{length(list) - 3} more", else: names
  end

  defp those([_]), do: "this class"
  defp those(list), do: "these #{length(list)} classes"

  # The answers whose confidence is off by much more than that of the rest. An average over
  # all the examples does not see them when the class is rare: with 1 fraud in 600 payments,
  # a model that says 71% when it answers fraud, and is right 10% of the time, has an ECE of
  # 0.02.
  @off 0.05

  defp answers_off(%{answers: answers, gap: gap}) do
    for %{said: said} = a when is_number(said) <- answers,
        a.given >= @few,
        by = said - a.right / a.given,
        abs(by) >= @off and abs(by - gap) >= @off,
        2 * length(answers) * by_chance(a.given - a.right, a.given * (1 - said)) < 0.01,
        do: Map.put(a, :off, by)
  end

  defp answers_off(_), do: []

  # At most how often a model as right as it says would be wrong this many times or more (or
  # less), when it expects `expected` (Chernoff, for a sum of independent trials).
  defp by_chance(wrong, expected) do
    expected = max(expected, 1.0e-9)
    more = if wrong > 0, do: wrong * :math.log(wrong / expected), else: 0.0
    :math.exp(max(wrong - expected - more, -700.0))
  end

  # A rare class is hardly in an even sample of the rows.
  defp few_finding(%{few: %{rows: rows, classes: [rarest | _] = classes}, n: n}) do
    enough = min(rows, ceil(rows * 3 * @few / rarest.of / 100) * 100)

    "few_followed"
    |> finding(
      "info",
      "Too few followed to judge: #{Enum.map_join(Enum.take(classes, 3), ", ", & &1.class)}",
      "#{rarest.examples} of the #{n} examples followed #{if rarest.examples == 1, do: "is", else: "are"} " <>
        "of #{rarest.class}, and there are #{rarest.of} in the #{rows} given. What is said " <>
        "here hardly looks at #{if length(classes) == 1, do: "it", else: "them"}."
    )
    |> Map.put(:hint, "samples: #{enough} follows about #{round(rarest.of * enough / rows)}.")
  end

  defp few_finding(_), do: nil

  defp answers_off_finding([], _, _), do: nil

  defp answers_off_finding(off, last, sound?) do
    worst = Enum.max_by(off, &abs(&1.off))
    {over, under} = Enum.split_with(off, &(&1.off > 0))

    each =
      off
      |> Enum.sort_by(&(-abs(&1.off)))
      |> Enum.take(3)
      |> Enum.map_join(", ", fn a ->
        "#{if length(off) > 1, do: "#{a.class}: "}#{pct(a.said)} on average, and it is right " <>
          "#{pct(a.right / a.given)} of the #{a.given} times"
      end)

    average =
      if sound?,
        do: " The average over all #{last.n} examples hides it (ECE #{num(last.ece)}).",
        else: ""

    # Of a class with less than a third of its even share of the examples.
    rare? = Enum.any?(over, &(&1.examples * 3 * length(last.answers) < last.n))

    "answer_confidence"
    |> finding(
      if(abs(worst.off) >= 0.1, do: "warning", else: "info"),
      cond do
        under == [] ->
          "Too sure when it answers #{few_names(over)}"

        over == [] ->
          "Less sure than it could be when it answers #{few_names(under)}"

        true ->
          "Too sure when it answers #{few_names(over)}, and not enough for #{few_names(under)}"
      end,
      "It says #{each}.#{average}"
    )
    |> Map.put(:hint, answers_off_hint(rare?))
  end

  defp answers_off_hint(true),
    do:
      "With a weight in the loss for the rare classes, or resampling, this is expected: the " <>
        "probabilities are those of the weighted data. For two classes, with the weight w on " <>
        "class 1, p / (p + w * (1 - p)) takes that back. A temperature does not: it moves all " <>
        "the answers alike."

  defp answers_off_hint(false),
    do:
      "It takes some classes for others, and mostly one way: see which in Tycho.Kino.Confusion. " <>
        "More training or more examples of them may settle it. Until then, trust those " <>
        "answers by how often they are right, and not by what it says. A temperature does " <>
        "not fix it: it moves all the answers alike."

  # A temperature that brings the average closer can leave those answers further off.
  defp worse?([], _), do: false

  defp worse?(off, %{answers: answers, temperature: %{said: said}}) do
    then = Map.new(Enum.zip(Enum.map(answers, & &1.class), said))
    Enum.any?(off, &(abs(then[&1.class] - &1.right / &1.given) > abs(&1.off)))
  end

  defp worse?(_, _), do: false

  defp gap_finding(%{ece: ece, gap: gap, confidence: conf, accuracy: acc} = last) do
    said = "It says #{pct(conf)} on average, and is right #{pct(acc)} of the time"
    chance = Map.get(last, :chance, %{ece: 0.0, ece_sd: 0.0, gap: 0.0})
    # A temperature that makes the labels far more likely sees it before the averages do.
    t = if beyond_chance?(last), do: last.temperature.t, else: 1.0
    over? = gap > 0.02 and (chance.gap < 0.01 or t > 1)
    under? = gap < -0.02 and (chance.gap < 0.01 or t < 1)
    in_bins? = t != 1.0 or (chance.ece_sd != nil and ece > chance.ece + 3 * chance.ece_sd)

    cond do
      ece < 0.03 ->
        finding(
          "calibrated",
          "good",
          "Well calibrated",
          "ECE #{num(ece)}: its confidence can be taken at its word. #{said}."
        )

      not (over? or under? or in_bins?) ->
        "within_chance"
        |> finding(
          "info",
          "Too few examples to tell if it is calibrated",
          "#{said} (ECE #{num(ece)}). With #{last.n} examples, a model that is right exactly " <>
            "as often as it says shows an ECE of about #{num(chance.ece)}: nothing here is " <>
            "beyond chance."
        )
        |> Map.put(:hint, "Measure it on more examples: on four times as many, chance does half.")

      over? ->
        finding(
          "overconfident",
          if(ece >= 0.05, do: "warning", else: "info"),
          "Overconfident",
          "#{said} (ECE #{num(ece)}). Its probabilities are more extreme than its answers " <>
            "deserve: a threshold or a decision built on them trusts it too much."
        )

      under? ->
        finding(
          "underconfident",
          "info",
          "Underconfident",
          "#{said} (ECE #{num(ece)}): it is right more often than it says. Common with " <>
            "strong regularization, label smoothing or mixup."
        )

      true ->
        finding(
          "miscalibrated",
          "info",
          "Off in places",
          "On average its confidence matches its accuracy, but not bin by bin (ECE " <>
            "#{num(ece)}): overconfident at some levels, underconfident at others."
        )
    end
  end

  # The NLL at its lowest before the end, then up by over 10%, and mostly from the
  # confidence: the accuracy held, or temperature scaling takes back half of the rise.
  defp rising_finding(metrics) when length(metrics) >= 3 do
    {best, at} = metrics |> Enum.with_index() |> Enum.min_by(fn {m, _} -> m.nll end)
    last = List.last(metrics)
    rise = last.nll - best.nll

    held = last.accuracy >= best.accuracy - 0.01
    recovered = is_number(last[:nll_scaled]) and last.nll - last.nll_scaled >= rise / 2

    if at < length(metrics) - 1 and last.nll > best.nll * 1.1 and (held or recovered) do
      scaled =
        if is_number(last[:nll_scaled]),
          do: " With temperature scaling it would be #{num(last.nll_scaled)}.",
          else: ""

      finding(
        "confidence_outgrew",
        "warning",
        "Confidence outgrew correctness from #{epoch_name(best.epoch)}",
        "The validation NLL was lowest at #{epoch_name(best.epoch)} (#{num(best.nll)}) and " <>
          "is #{num(last.nll)} now, while the accuracy went from #{pct(best.accuracy)} " <>
          "to #{pct(last.accuracy)}: the training made the probabilities more extreme " <>
          "more than it made the answers wrong.#{scaled} " <>
          if(last.accuracy > best.accuracy + 0.005,
            do:
              "Temperature scaling keeps the answers with more honest probabilities; " <>
                "stopping there would give up the accuracy won since.",
            else:
              "Stopping there, or temperature scaling, keeps the answers with more honest " <>
                "probabilities."
          )
      )
    end
  end

  defp rising_finding(_metrics), do: nil

  # It is fitted to lower the NLL, and the ECE does not always follow: a model can be
  # calibrated on average and still pay for a few mistakes it was sure of.
  defp temperature_finding(%{temperature: %{t: t}} = last, sound?) when t > 1.2 or t < 0.83,
    do: if(beyond_chance?(last), do: temperature_finding(last.temperature, sound?))

  defp temperature_finding(%{temperature: _}, _), do: nil

  defp temperature_finding(%{t: t} = s, sound?) do
    by = "Dividing the logits by #{Float.round(t, 2)}"
    nll = "NLL from #{num(s.nll)} to #{num(s.nll_scaled)}"
    same = "without changing any prediction (fitted on these examples: check it on others)"
    name = "Temperature #{Float.round(t, 2)}"

    cond do
      s.ece_scaled <= 0.8 * s.ece ->
        finding(
          "temperature",
          "info",
          cond do
            sound? -> "#{name} would bring it closer still"
            s.ece_scaled <= s.ece / 2 -> "#{name} would fix most of it"
            true -> "#{name} would fix part of it"
          end,
          "#{by} brings ECE from #{num(s.ece)} to #{num(s.ece_scaled)} and #{nll}, #{same}."
        )

      s.nll_scaled <= 0.95 * s.nll ->
        finding(
          "temperature",
          "info",
          "#{name} would make its mistakes cost less",
          "#{by} brings #{nll}, #{same}. It does not calibrate it: the ECE goes from " <>
            "#{num(s.ece)} to #{num(s.ece_scaled)}."
        )

      true ->
        nil
    end
  end

  defp temperature_finding(_, _), do: nil

  # With few examples some temperature always lowers the NLL a little: 2n times what it
  # lowers goes beyond 9 by chance three times in a thousand (a likelihood ratio).
  defp beyond_chance?(%{temperature: %{} = s, n: n}),
    do: 2 * n * (s.nll - s.nll_scaled) > 9

  defp beyond_chance?(_), do: false

  defp finding(id, level, title, detail),
    do: %{id: id, level: level, title: title, detail: detail}

  defp epoch_name(nil), do: "the start"
  defp epoch_name(e), do: "epoch #{e}"

  # 99.96% is not 100.0%: with a rare class, all that matters is in what is left.
  defp pct(v) when v > 0.999 and v < 1, do: "#{min(Float.round(v * 100, 2), 99.99)}%"
  defp pct(v), do: "#{Float.round(v * 100.0, 1)}%"

  defp num(v) when v > 0 and v < 0.01, do: :erlang.float_to_binary(v * 1.0, decimals: 4)
  defp num(v), do: :erlang.float_to_binary(v * 1.0, decimals: 3)

  ## Following a training without Kino

  @doc """
  Starts following the calibration on `x` against `y` during training: every epoch
  event with weights (see `Tycho.Axon.attach/2`) adds an observation, and its
  findings are reported to `Tycho.Diagnosis`; a `:start` event starts over. Returns a tracker for `result/1` and `stop/1`. Options: see the
  moduledoc.
  """
  def track(model, x, y, opts \\ []) do
    Tycho.Args.options!(opts, ~w(samples bins classes id run)a, "Tycho.Calibration.track/4")
    {x, labels, indices, few} = prepare!(model, x, y, opts, "Tycho.Calibration")
    predict = Tycho.Predict.build(model, indices)
    measure_opts = Keyword.take(opts, [:bins, :classes])
    id = Keyword.get(opts, :id, {__MODULE__, make_ref()})
    {:ok, agent} = Agent.start(fn -> [] end)

    Tycho.listen(
      id,
      fn _measurements, meta ->
        case meta do
          %{type: :start} ->
            Agent.update(agent, fn _ -> [] end)

          %{type: :epoch, params: params} ->
            obs =
              params
              |> predict.(x)
              |> observe(labels, measure_opts)
              |> Map.merge(%{epoch: meta[:epoch], few: few})

            all = Agent.get_and_update(agent, &{Enum.reverse([obs | &1]), [obs | &1]})

            Tycho.Diagnosis.report(:calibration, analyze(all).findings,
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

    %Tracker{agent: agent, id: id, labels: labels, indices: indices, bins: opts[:bins]}
  end

  @doc false
  def prepare!(model, x, y, opts, who) do
    x = Tycho.Args.tensor!(x, "x")
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(x, y)
    Tycho.Predict.check_input!(model, x)
    bins!(opts)

    {[x, taken], indices} = Tycho.Args.sample([x, y], Keyword.get(opts, :samples, 2000))
    labels = Tycho.Examples.labels!(taken, who)
    Tycho.Predict.check_classes!(labels, Tycho.Predict.outputs(model, x), who)
    {x, labels, indices, few(Tycho.Examples.labels!(y, who), labels, opts[:classes])}
  end

  # The classes with enough examples to judge, of which too few are followed.
  defp few(all, labels, _names) when length(all) == length(labels), do: nil

  defp few(all, labels, names) do
    followed = Enum.frequencies(labels)

    classes =
      for {c, count} <- Enum.frequencies(all),
          count >= @few,
          here = Map.get(followed, c, 0),
          here < @few,
          do: %{class: name(names && Enum.at(names, c), c), examples: here, of: count}

    if classes != [], do: %{rows: length(all), classes: Enum.sort_by(classes, & &1.of)}
  end

  @doc "The analysis so far (see `analyze/1`)."
  def result(%Tracker{} = tracker) do
    tracker.agent |> Agent.get(& &1) |> Enum.reverse() |> analyze()
  end

  @doc "Stops following."
  def stop(%Tracker{} = tracker) do
    Tycho.stop(tracker.id)
    Agent.stop(tracker.agent)
  end
end
