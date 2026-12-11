defmodule Tycho.Health do
  @moduledoc """
  Watches training events and points out the usual problems, with when they started and
  what to try. `Tycho.Kino.Health` shows them in Livebook; this module is the logic,
  usable anywhere (`new/1`, `observe/3`, `alerts/1`).

  | id            | level    | when                                                          |
  | ------------- | -------- | ------------------------------------------------------------- |
  | `nan`         | critical | the loss is NaN or infinite                                   |
  | `nan_weights` | critical | some parameter is NaN or infinite                             |
  | `diverging`   | critical | the last losses are more than 5× its starting value, or one is 100× that of the first batch |
  | `exploding`   | critical | a layer's gradient norm is huge for this loss, or 100× the largest it had at first |
  | `last_step_only` | critical | a recurrent layer learns from the last step of the sequence alone: Nx before 1.0 gets its gradient wrong, unless it has `unroll: :static` (with the `:model` of `Tycho.Axon.attach/2`) |
  | `spikes`      | warning  | the loss jumps far above its recent values, again and again (3 times in 500 readings) |
  | `noisy`       | warning  | the loss bounces a lot and is not going down (and is not yet near 0); `info` once less than half of it is left |
  | `overfitting` | warning  | validation got worse for 3+ epochs while training improved    |
  | `dead`        | warning  | half or more of a ReLU layer outputs zero for every input     |
  | `big_updates` | warning  | an epoch changed a layer's weights by more than 50%, and the loss did not fall |
  | `one_class`   | warning  | the validation answers are hardly better than always saying the most common class (needs the share of it, which `Tycho.Axon.attach/2` sends with `:validation`) |
  | `vanishing`   | warning  | a layer's gradient norm is practically zero, or 10⁴× below the largest (not one frozen on purpose) |
  | `nan_metric`  | warning  | the validation loss is NaN or infinite and that of training is not; `info` for any other metric |
  | `plateau`     | info     | the training loss improved less than 0.5% in 5 epochs (and is not yet near 0); `warning` when after 6 epochs or more it is still where it started |
  | `frozen`      | info     | a layer's weights stopped changing for 3 epochs (not one frozen on purpose) |
  | `some_dead`   | info     | a quarter or more of a ReLU layer does (`:dead` moves both)   |

  ## Losses that go below zero

  "5× its starting value" says nothing of a loss with no floor at 0, such as the
  log-likelihood of a density or minus a similarity: it can start at 0.1 and go down to -3.
  Once a loss has been negative, every rule above that compares two of its values does it
  with how far it has come since the start.

  ## What the events can carry

  Two keys of `meta`, which `Tycho.Axon.attach/2` sends (`Tycho.emit/2` from a loop of your
  own can too), make the alerts surer:

    * `:first_loss` (step events): the loss of the first batch, before any update. The first
      reading is the mean of many steps, and a learning rate far too high has already blown
      the loss up by then: without it, that is where the training seems to have started;
    * `:frozen` (epoch events): the names of the layers that are frozen on purpose.

  Alerts stay listed after the condition goes away, marked as no longer active, so a
  problem that happened and passed is not lost.
  """

  @window 60
  # Loss spikes are counted over this many readings: in 15,000 of a healthy training with
  # batches of 4, some always jump.
  @span 500
  @levels %{"critical" => 0, "warning" => 1, "info" => 2}

  @doc """
  A new state. Options:
    * `:loss`: name of the loss measurement (default `"loss"`);
    * `:model` and `:inputs`: a dense-chain model (or topology) and an `{n, features}`
      tensor of inputs to check dead ReLU neurons on every epoch. All its rows are used,
      and the alert says how many: on few, a neuron that rarely fires looks dead;
    * `:dead`: the share of a layer that must be dead for the `dead` warning (default
      0.5). From half of that share, a lighter `some_dead` note;
    * `:group`: how alerts name many layers: `:auto` (default: by block beyond 16
      layers), `false` or a function, as in `Tycho.Blocks.group/3`.
  """
  def new(opts \\ []) do
    topology =
      case opts[:model] && Tycho.Topology.try_from(opts[:model]) do
        {:ok, t} -> t
        _ -> nil
      end

    dead = Keyword.get(opts, :dead, 0.5)

    unless is_number(dead) and dead > 0 and dead <= 1,
      do:
        raise(
          ArgumentError,
          "dead: must be a share of a layer's neurons, above 0 and up to 1, got: #{inspect(dead)}"
        )

    %{
      loss: to_string(Keyword.get(opts, :loss, "loss")),
      dead: dead,
      group: Keyword.get(opts, :group, :auto),
      topology: topology,
      samples: topology && opts[:inputs],
      window: [],
      first: [],
      start: nil,
      lowest: nil,
      readings: 0,
      nan_metrics: [],
      calm: [],
      high: 0,
      spikes: [],
      epochs: [],
      accuracy: %{},
      grad_first: %{},
      previous: %{},
      still: %{},
      alerts: %{},
      checks: 0
    }
  end

  @doc "Updates the state with one event."
  def observe(state, measurements, meta) do
    state = %{state | checks: state.checks + 1}

    case meta do
      %{type: :step} -> step(state, measurements, meta, where(meta))
      %{type: :epoch} -> epoch(state, measurements, meta, where(meta))
      _ -> state
    end
  end

  @doc "The alerts, most severe and then oldest first."
  def alerts(state) do
    state.alerts
    |> Map.values()
    |> Enum.sort_by(&{not &1.active, @levels[&1.level], &1.order})
  end

  defp where(%{type: :step} = m),
    do: "step #{m[:step]}" <> if(m[:epoch], do: " (epoch #{m[:epoch]})", else: "")

  defp where(m), do: "epoch #{m[:epoch]}"

  ## Steps

  defp step(state, measurements, meta, where) do
    m = stringify(measurements)
    state = %{state | start: state.start || num(meta[:first_loss])}
    state = not_finite(state, m, where)

    case Map.get(m, state.loss) do
      v when is_number(v) -> state |> resolve("nan") |> loss_step(v, where)
      _ -> state
    end
  end

  # A loss that is not a number is the end of the training; a precision of 0/0 or a
  # perplexity too large for a float is nothing to it.
  defp not_finite(state, m, where) do
    bad = for {k, v} <- m, not finite?(v), do: k
    {losses, metrics} = Enum.split_with(bad, &training_loss?(state, m, &1))

    cond do
      losses != [] -> nan_loss(state, losses, where)
      match?(%{"nan" => %{active: true}}, state.alerts) and not is_map_key(m, state.loss) -> state
      true -> nan_metrics(state, m, metrics, where)
    end
  end

  # The validation loss comes once an epoch: the steps in between, without it, do not say
  # that it is fine again.
  defp nan_metrics(state, m, bad, where) do
    names = Enum.uniq(Enum.reject(state.nan_metrics, &is_map_key(m, &1)) ++ bad)
    state = %{state | nan_metrics: names}

    cond do
      names == [] -> resolve(state, "nan_metric")
      bad == [] -> state
      true -> nan_metric(state, names, where)
    end
  end

  # Without the loss by its name, any training loss: a GAN has two.
  defp training_loss?(%{loss: loss}, m, name) do
    name == loss or
      (not is_map_key(m, loss) and name =~ "loss" and not String.starts_with?(name, "validation"))
  end

  defp nan_loss(state, names, where) do
    {before, hint} = before_nan(state)

    raise_alert(
      state,
      "nan",
      "critical",
      where,
      "#{Enum.join(names, ", ")} became NaN or infinite",
      before <> "Weights updated with it are NaN too, and a training does not recover from that.",
      hint
    )
  end

  # A learning rate too high makes the loss climb first; a NaN in a row of the data comes
  # out of nowhere.
  defp before_nan(%{window: [last | _]} = state) do
    from = started(state)

    if last > from + 0.05 * abs(from) do
      {"It had climbed to #{fmt(last)}, from #{fmt(from)} at the start. ",
       "Lower the learning rate (3 to 10 times), or clip the gradients (Polaris.Updates.clip_by_global_norm). Normalized inputs help too."}
    else
      {"It was #{fmt(last)} just before. ",
       "The loss was not climbing, so look at the data first: Tycho.Data.check/3 counts the NaN and infinite values. Then for a logarithm or a division by 0 in the loss or in a layer of yours. If there is none, lower the learning rate or clip the gradients (Polaris.Updates.clip_by_global_norm)."}
    end
  end

  defp before_nan(_state),
    do:
      {"",
       "Check the data for NaN and infinite values (Tycho.Data.check/3 counts them). If there are none, lower the learning rate, normalize the inputs, or clip the gradients (Polaris.Updates.clip_by_global_norm)."}

  defp nan_metric(state, names, where) do
    of_loss = "validation_" <> state.loss
    many? = length(names) > 1
    title = "#{Enum.join(names, ", ")} #{if many?, do: "are", else: "is"} NaN or infinite"

    if of_loss in names do
      raise_alert(
        state,
        "nan_metric",
        "warning",
        where,
        title,
        "The training loss is still a number.",
        "Look for NaN in the validation rows (Tycho.Data.check/3 with test: counts them), and for a right answer given a probability of exactly 0. If the weights are NaN as well, it was the last steps that broke them: lower the learning rate."
      )
    else
      raise_alert(
        state,
        "nan_metric",
        "info",
        where,
        title,
        "The loss is still a number, so the training goes on.",
        "Usually a metric with nothing to divide by (a precision when no row is answered yes, an AUC with a single class), or too large for a float (a perplexity at the start)."
      )
    end
  end

  defp loss_step(state, v, where) do
    window = Enum.take([v | state.window], @window)
    first = if length(state.first) < 10, do: state.first ++ [v], else: state.first

    state = %{
      state
      | window: window,
        first: first,
        lowest: min(state.lowest || v, v),
        readings: state.readings + 1
    }

    state |> diverging(v, where) |> spikes(v, where) |> noisy(where)
  end

  # How far above `from` a loss is, where 1 is as high as it: their ratio, or, once the loss
  # has been negative (when a ratio means nothing), against how far it has come.
  defp times(state, v, from) do
    case scale(state, from) do
      s when s > 0 -> 1 + (v - from) / s
      _ -> 1.0
    end
  end

  defp scale(%{lowest: lowest} = state, from) when is_number(lowest) and lowest < 0,
    do: Enum.max([abs(from), from - lowest, spread(Enum.take(state.first, 5))])

  defp scale(state, from), do: if(from > 0, do: from, else: spread(Enum.take(state.first, 5)))

  defp spread([]), do: 0.0
  defp spread(list), do: Enum.max(list) - Enum.min(list)

  defp signed?(state), do: is_number(state.lowest) and state.lowest < 0

  # Where the loss started: that of the first batch when the events say it, or the middle of
  # the first readings.
  defp started(%{start: start}) when is_number(start), do: start
  defp started(%{first: [_ | _] = first}), do: median(Enum.take(first, 5))
  defp started(_), do: nil

  # One high reading is a spike; three in a row are not. The loss of a single batch can be
  # low by chance, and takes far more.
  defp diverging(state, v, where) do
    from = median(Enum.take(state.first, 5))
    last = Enum.take(state.window, 3)

    cond do
      state.start != nil and times(state, v, state.start) > 100 ->
        diverged(state, v, state.start, "100", where)

      length(state.first) >= 5 and Enum.all?(last, &(times(state, &1, from) > 5)) ->
        diverged(state, v, from, "5", where)

      true ->
        resolve(state, "diverging")
    end
  end

  defp diverged(state, v, from, times, where) do
    detail =
      if signed?(state),
        do:
          "It is #{fmt(v)}: it started at #{fmt(from)} and has been as low as #{fmt(state.lowest)}.",
        else: "It is #{fmt(v)}, more than #{times}× the #{fmt(from)} it started at."

    raise_alert(
      state,
      "diverging",
      "critical",
      where,
      "The loss is diverging",
      detail,
      "The learning rate is probably too high: try 3 to 10 times lower."
    )
  end

  # Far above: beyond the highest of the last calm readings by as much as they spread.
  # Counting standard deviations, the batches of a healthy training get there every day.
  defp spikes(%{calm: calm} = state, v, where) when length(calm) >= 20 do
    {low, high} = Enum.min_max(calm)

    cond do
      v <= high + (high - low) or times(state, v, mean(calm)) < 1.2 ->
        %{calm(state, v) | high: 0} |> spiked(nil, where)

      # It stays up there: the loss is at another level now.
      state.high >= 2 ->
        %{state | calm: [v], high: 0}

      state.high > 0 ->
        %{state | high: state.high + 1}

      true ->
        %{state | high: 1, spikes: [state.readings | state.spikes]} |> spiked(v, where)
    end
  end

  defp spikes(state, v, _), do: calm(state, v)

  defp calm(state, v), do: %{state | calm: Enum.take([v | state.calm], @window)}

  defp spiked(state, v, where) do
    recent = Enum.filter(state.spikes, &(&1 > state.readings - @span))
    state = %{state | spikes: recent}

    cond do
      length(recent) < 3 ->
        resolve(state, "spikes")

      v == nil ->
        state

      true ->
        raise_alert(
          state,
          "spikes",
          "warning",
          where,
          "Loss spikes",
          "#{length(recent)} times the loss jumped far above its recent values (last one: #{fmt(v)} against a mean of #{fmt(mean(state.calm))}).",
          "Usually a learning rate a bit too high or a few bad batches (outliers, wrong labels). Try a lower rate, a learning-rate warmup, or gradient clipping."
        )
    end
  end

  # Of the readings that are no spikes: one of those is not a loss that bounces.
  defp noisy(%{calm: window} = state, where) when length(window) >= @window do
    {recent, older} = window |> Enum.split(div(@window, 2))
    {mean, sd} = mean_sd(window)
    scale = scale(state, if(signed?(state), do: started(state), else: mean))

    # Near 0 the few examples still wrong decide the loss of a batch: it always bounces.
    if scale > 0 and sd / scale > 0.25 and mean(recent) >= mean(older) - 0.02 * scale and
         not learned?(state, mean) do
      varies =
        if signed?(state), do: fmt(sd), else: "#{round(sd / mean * 100)}%"

      {level, hint} =
        if mean > 0.5 * started(state),
          do: {"warning", "Try a lower learning rate or bigger batches."},
          else:
            {"info",
             "More than half of the loss it started with is gone, and with small batches some of this is only which rows fall in each. To go lower: a learning rate that goes down along the training, or bigger batches."}

      raise_alert(
        state,
        "noisy",
        level,
        where,
        "The loss bounces and does not go down",
        "Over the last #{@window} steps it varies ±#{varies} around #{fmt(mean)} with no downward trend.",
        hint
      )
    else
      resolve(state, "noisy")
    end
  end

  defp noisy(state, _), do: state

  ## Epochs

  defp epoch(state, measurements, meta, where) do
    m = stringify(measurements)
    train = m[state.loss]
    val = m["validation_" <> state.loss]
    e = meta[:epoch] || length(state.epochs)

    state =
      if is_number(train) or is_number(val),
        do: %{
          state
          | epochs: state.epochs ++ [{e, num(train), num(val)}],
            lowest: Enum.min(Enum.filter([state.lowest, train, val], &is_number/1))
        },
        else: state

    state =
      case m["validation_accuracy"] do
        a when is_number(a) -> put_in(state.accuracy[e], a)
        _ -> state
      end

    # A training that reports steps has said at which of them it was.
    state =
      cond do
        is_number(train) -> state |> resolve("nan") |> not_finite(m, where)
        train != nil and is_map_key(state.alerts, "nan") -> state
        true -> not_finite(state, m, where)
      end

    state
    |> last_step_only(meta[:last_step_only], where)
    |> one_class(m["validation_accuracy"], meta[:baseline], where)
    |> plateau(where)
    |> overfitting(where)
    |> gradients(meta[:gradients], train, on_purpose(meta), where)
    |> weights(meta[:params], on_purpose(meta), where)
    |> dead(meta[:params], where)
  end

  # Not the training's fault, and nothing in its curves says it: the loss goes down, on what
  # the last step tells.
  defp last_step_only(state, %{layers: [_ | _] = layers, nx: nx}, where) do
    many? = length(layers) > 1

    raise_alert(
      state,
      "last_step_only",
      "critical",
      where,
      "#{Enum.join(layers, ", ")} #{if many?, do: "learn", else: "learns"} from the last step alone",
      "Nx #{nx} gets the gradient of a recurrent layer wrong: it is that of the last step of " <>
        "the sequence, and what came before it teaches nothing, neither to the layer nor to " <>
        "those before it.",
      "Give #{if many?, do: "each of them", else: "it"} unroll: :static, as in Axon.lstm(x, 32, unroll: :static): the gradient is then right. Or update: it is also right with Nx 1.0 or later (Axon 0.9)."
    )
  end

  defp last_step_only(state, _, _), do: state

  # With 1 fraud in 600 payments, a network that finds one in eight of them is right 99.9% of
  # the time. Its errors say it: as many as those of always giving the same answer. Every
  # training starts there, so it is only said from the third epoch on, and forgotten when
  # it is over.
  defp one_class(state, accuracy, %{rows: n, accuracy: base}, where)
       when is_number(accuracy) and map_size(state.accuracy) >= 3 do
    wrong = round((1 - accuracy) * n)
    always = round((1 - base) * n)

    if always >= 10 and wrong > 0.8 * always do
      raise_alert(
        state,
        "one_class",
        if(wrong > 0.95 * always or base >= 0.9, do: "warning", else: "info"),
        where,
        "The answers are hardly better than always saying the most common class",
        "On validation it is wrong #{wrong} times in #{n} (accuracy #{pct(accuracy)}), and " <>
          "always saying the most common class would be #{always} times (#{pct(base)}).",
        "Look at what it answers for the rare classes (Tycho.Kino.Confusion). If it hardly finds them: train longer or with a higher learning rate, then give them a weight in the loss or resample. The probabilities may already tell them apart, and then another threshold is enough (Tycho.Kino.Threshold)."
      )
    else
      %{state | alerts: Map.delete(state.alerts, "one_class")}
    end
  end

  defp one_class(state, _, _, _), do: state

  # Almost all of the loss it started with is gone.
  defp learned?(state, loss) do
    from =
      case {started(state), state.epochs} do
        {nil, [{_, first, _} | _]} -> first
        {from, _} -> from
      end

    not signed?(state) and is_number(from) and loss < 0.03 * from
  end

  defp plateau(state, where) do
    series = for {_, t, _} <- state.epochs, is_number(t), do: t
    from = started(state)

    with true <- length(series) >= 6,
         [last | _] = rev = Enum.reverse(series),
         before = Enum.at(rev, 5) do
      scale = if signed?(state), do: max(abs(before), hd(series) - before), else: before

      cond do
        from != nil and last > from - 0.05 * abs(from) ->
          raise_alert(
            state,
            "plateau",
            "warning",
            where,
            "The training loss is still where it started",
            "It is #{fmt(last)} after #{length(series)} epochs, and it was #{fmt(from)} at the start.",
            unmoved_advice(state)
          )

        scale > 0 and (from != nil or last > 0.02 or signed?(state)) and
          not learned?(state, min(before, last)) and (before - last) / scale < 0.005 ->
          raise_alert(
            state,
            "plateau",
            "info",
            where,
            "The training loss stopped improving",
            "It went from #{fmt(before)} to #{fmt(last)} in the last 5 epochs.",
            "If it is still high: a higher learning rate, a schedule that lowers it later, a bigger model or better features. If validation is fine, it may simply have converged."
          )

        true ->
          resolve(state, "plateau")
      end
    else
      _ -> resolve(state, "plateau")
    end
  end

  defp unmoved_advice(%{alerts: %{"diverging" => %{since: since}}}),
    do:
      "It had blown up at #{since}, and what that left of the network no longer learns. Start again with a learning rate 3 to 10 times lower."

  defp unmoved_advice(_),
    do:
      "The learning rate may be far too low, or so high that it undid the network in its first steps: Tycho.LRFinder shows which. If it is neither, see that each row still goes with its own answer (that x and y were shuffled together), and that the inputs are normalized."

  defp overfitting(state, where) do
    rows = for {e, t, v} <- state.epochs, is_number(v), do: {e, t, v}

    case rows do
      [{_, _, first} | _] = rows when length(rows) >= 4 ->
        {be, bt, bv} = Enum.min_by(rows, &elem(&1, 2))
        {e, t, v} = List.last(rows)
        scale = if signed?(state), do: max(abs(bv), (started(state) || first) - bv), else: bv

        if e - be >= 3 and v > bv + 0.02 * scale and is_number(t) and is_number(bt) and t < bt do
          worse = if signed?(state), do: "", else: " (+#{round((v / bv - 1) * 100)}%)"

          raise_alert(
            state,
            "overfitting",
            "warning",
            where,
            "Overfitting",
            "Validation loss was best at epoch #{be} (#{fmt(bv)}) and is #{fmt(v)} now#{worse}, while the training loss kept falling (#{fmt(bt)} → #{fmt(t)})." <>
              accuracy_text(state.accuracy[be], state.accuracy[e], be),
            overfitting_advice(state.accuracy[be], state.accuracy[e])
          )
        else
          resolve(state, "overfitting")
        end

      _ ->
        state
    end
  end

  # The loss of a classifier can climb with its answers still improving: it is sure of its
  # mistakes, and the cross-entropy charges for that. Stopping at the lowest loss would
  # then throw away answers.
  defp overfitting_advice(before, now) do
    stop =
      "Stop earlier (Axon.Loop.early_stop(\"validation_loss\")), get more data, add dropout or weight decay, or use a smaller model."

    cond do
      not is_number(before) or not is_number(now) ->
        stop <>
          " For a classifier, look at the validation accuracy first: it can still be improving."

      now > before + 0.005 ->
        "If the answers are what matters, do not stop there: the probabilities got worse, not the answers. Temperature scaling fixes those (Tycho.Kino.Calibration). If the probabilities matter, stop earlier (Axon.Loop.early_stop(\"validation_loss\")), or add dropout or weight decay."

      true ->
        stop
    end
  end

  defp accuracy_text(before, now, epoch) when is_number(before) and is_number(now),
    do: " The validation accuracy was #{pct(before)} at epoch #{epoch} and is #{pct(now)} now."

  defp accuracy_text(_, _, _), do: ""

  # Layers frozen on purpose get no gradient and do not change: that is the idea.
  defp on_purpose(meta), do: meta |> Map.get(:frozen, []) |> List.wrap() |> Enum.map(&to_string/1)

  defp gradients(state, nil, _, _, _), do: state
  # With a NaN loss every gradient is NaN or nothing: that is said already.
  defp gradients(%{alerts: %{"nan" => %{active: true}}} = state, _, _, _, _), do: state

  defp gradients(state, grads, loss, on_purpose, where) do
    layers =
      for {name, _} = layer <- Tycho.Topology.kernel_layers(grads),
          name not in on_purpose,
          do: layer

    names = Enum.map(layers, &elem(&1, 0))
    norms = for {name, p} <- layers, into: %{}, do: {name, norm(p["kernel"])}

    first = Map.merge(norms, state.grad_first)
    state = %{state | grad_first: first}

    # 100 times the largest that any layer had at first, and not from nothing: in a deep
    # network, the gradient of the first layers goes from 10⁻⁶ to 10⁻³ when it starts to
    # learn. Or huge by itself, for this loss: with a target in the thousands it always is.
    size = if is_number(loss), do: abs(loss), else: 0.0
    largest = largest(first)

    exploding =
      for n <- names,
          g = norms[n],
          not finite?(g) or g > 1.0e3 * max(1.0, size) or
            (largest > 0 and g > 100 * largest and g > min(1.0, size)),
          do: n

    # Practically zero, or 10⁴ times below the layer that gets the most: the error
    # barely reaches these layers, whatever the scale of the loss.
    largest = largest(norms)
    top = Enum.find(names, &(norms[&1] == largest))

    vanishing =
      for n <- names,
          g = norms[n],
          finite?(g) and (g < 1.0e-7 or g < largest * 1.0e-4),
          do: n

    state =
      if exploding != [] do
        raise_alert(
          state,
          "exploding",
          "critical",
          where,
          "Exploding gradients",
          "In #{layers_text(state, exploding, names)}: norm #{values_text(exploding, norms, &fmt/1)}.",
          "Clip the gradients (Polaris.Updates.clip_by_global_norm), lower the learning rate, or check the initialization and the input scale."
        )
      else
        resolve(state, "exploding")
      end

    if vanishing != [] do
      raise_alert(
        state,
        "vanishing",
        "warning",
        where,
        "Vanishing gradients",
        vanishing_text(state, vanishing, names, norms, top),
        vanishing_advice(state)
      )
    else
      resolve(state, "vanishing")
    end
  end

  defp largest(norms),
    do: norms |> Map.values() |> Enum.filter(&finite?/1) |> Enum.max(fn -> 0.0 end)

  defp vanishing_advice(%{alerts: %{"diverging" => %{since: since}}}),
    do:
      "The loss had blown up at #{since}: the learning rate was too high, and the weights it left give every input the same answer. Start again with one 3 to 10 times lower."

  defp vanishing_advice(_),
    do:
      "Common with saturated sigmoid/tanh or dead ReLUs in deep networks, and after a learning rate too high for them. Try ReLU-family activations, normalization layers, a different initialization, or a lower learning rate."

  defp vanishing_text(state, vanishing, names, norms, top) do
    where = layers_text(state, vanishing, names)
    smallest = vanishing |> Enum.map(&norms[&1]) |> Enum.min()

    if norms[top] * 1.0e-4 > max(smallest, 1.0e-30) and norms[top] > 1.0e-7 do
      "In #{where} the gradient norm is over 10,000 times smaller than in #{top} " <>
        "(#{fmt(smallest)} against #{fmt(norms[top])}): the error barely reaches these layers."
    else
      "In #{where} the gradient norm is practically zero: these layers no longer learn."
    end
  end

  defp weights(state, nil, _, _), do: state

  defp weights(state, params, on_purpose, where) do
    layers = Tycho.Topology.kernel_layers(params)
    names = Enum.map(layers, &elem(&1, 0))
    kernels = for {n, p} <- layers, into: %{}, do: {n, p["kernel"]}
    norms = Map.new(kernels, fn {n, k} -> {n, norm(k)} end)
    broken = for n <- names, not finite?(norms[n]), do: n

    state =
      if broken != [] do
        raise_alert(
          state,
          "nan_weights",
          "critical",
          where,
          "Weights became NaN or infinite",
          "In #{layers_text(state, broken, names)}.",
          "Lower the learning rate and clip the gradients; check the data for NaN or huge values."
        )
      else
        # A training taken back to before it.
        resolve(state, "nan_weights")
      end

    ratios =
      for {n, k} <- kernels,
          n not in broken,
          prev = state.previous[n],
          prev && prev.shape == k.shape,
          # NaN when the epoch before was the broken one: a training taken back to before it.
          change = Tycho.Linalg.distance(k, prev),
          is_number(change),
          into: %{} do
        {n, change / max(norms[n], 1.0e-12)}
      end

    still =
      Map.new(kernels, fn {n, _} ->
        {n,
         if(ratios[n] != nil and ratios[n] < 1.0e-6, do: Map.get(state.still, n, 0) + 1, else: 0)}
      end)

    state = %{state | previous: kernels, still: still}
    big = for n <- names, r = ratios[n], is_number(r) and r > 0.5, do: n
    frozen = for n <- names, still[n] >= 3, n not in on_purpose, do: n

    state =
      if big != [] and not falling?(state) do
        raise_alert(
          state,
          "big_updates",
          "warning",
          where,
          "Very large updates",
          "In one epoch the weights of #{layers_text(state, big, names)} changed by #{values_text(big, ratios, &"#{round(&1 * 100)}%")}.",
          "A healthy layer usually changes around 0.1% per step. The learning rate is probably too high."
        )
      else
        resolve(state, "big_updates")
      end

    if frozen != [] do
      raise_alert(
        state,
        "frozen",
        "info",
        where,
        "Layers stopped changing",
        "#{layers_text(state, frozen, names)}: no visible change for #{Enum.max(Enum.map(frozen, &still[&1]))} epochs.",
        "Fine if training converged. If not: the learning rate may be too low, or the gradients vanished (dead ReLUs, saturated activations)."
      )
    else
      resolve(state, "frozen")
    end
  end

  # Did the training loss go down in this epoch? Weights that start small (those of an
  # embedding) multiply in the first epochs of a training that goes well.
  defp falling?(%{epochs: epochs}) do
    case epochs |> Enum.take(-2) |> Enum.map(&elem(&1, 1)) do
      [before, last] when is_number(before) and is_number(last) -> last < 0.98 * before
      _ -> false
    end
  end

  defp dead(%{topology: nil} = state, _, _), do: state
  defp dead(%{samples: nil} = state, _, _), do: state
  defp dead(state, nil, _), do: state

  defp dead(state, params, where) do
    found =
      state.topology
      |> Tycho.Activations.summarize(params, state.samples)
      |> Enum.zip(state.topology.layers)
      |> Enum.map(fn {a, %{name: name}} -> {length(a.dead) / a.units, name, a} end)
      |> Enum.filter(fn {share, _, _} -> share > 0 and share >= state.dead / 2 end)

    detail =
      Enum.map_join(found, ", ", fn {share, name, a} ->
        "#{name} #{length(a.dead)}/#{a.units} (#{round(100 * share)}%)"
      end)

    rows = Nx.axis_size(state.samples, 0)

    zero =
      "output zero on every one of the #{rows} rows of inputs, and no longer learn from them."

    cond do
      found == [] ->
        state |> resolve("dead") |> resolve("some_dead")

      Enum.any?(found, fn {share, _, _} -> share >= state.dead end) ->
        state
        |> resolve("some_dead")
        |> raise_alert(
          "dead",
          "warning",
          where,
          "Dead ReLU neurons",
          "#{detail} #{zero}",
          "Usually a learning rate that is too high pushed them there. Lower it, or use leaky_relu / gelu, or a different initialization."
        )

      true ->
        state
        |> resolve("dead")
        |> raise_alert(
          "some_dead",
          "info",
          where,
          "Some ReLU neurons are dead",
          "#{detail} #{zero}",
          "Fine if the count stays there: the layer works as a narrower one. If it keeps going up, lower the learning rate, or use leaky_relu / gelu."
        )
    end
  rescue
    ArgumentError -> state
  end

  ## Alerts

  defp raise_alert(state, id, level, where, title, detail, hint) do
    alert =
      case state.alerts[id] do
        nil ->
          %{
            id: id,
            level: level,
            title: title,
            detail: detail,
            hint: hint,
            since: where,
            last: where,
            count: 1,
            active: true,
            order: map_size(state.alerts)
          }

        a ->
          %{
            a
            | level: level,
              title: title,
              detail: detail,
              hint: hint,
              last: where,
              count: a.count + 1,
              active: true
          }
      end

    %{state | alerts: Map.put(state.alerts, id, alert)}
  end

  defp resolve(state, id) do
    case state.alerts[id] do
      %{active: true} = a -> %{state | alerts: Map.put(state.alerts, id, %{a | active: false})}
      _ -> state
    end
  end

  ## Helpers

  defp layers_text(state, hit, names),
    do: Tycho.Blocks.describe(hit, Tycho.Blocks.group(names, state.group))

  defp values_text(hit, values, format) when length(hit) <= 6,
    do: hit |> Enum.map(&format.(values[&1])) |> Enum.join(", ")

  defp values_text(hit, values, format) do
    finite = hit |> Enum.map(&values[&1]) |> Enum.filter(&finite?/1)
    if finite == [], do: "not finite", else: "up to #{format.(Enum.max(finite))}"
  end

  defp stringify(m), do: Map.new(m, fn {k, v} -> {to_string(k), v} end)

  defp finite?(v) when is_number(v), do: true
  defp finite?(_), do: false

  defp num(v) when is_number(v), do: v
  defp num(_), do: nil

  defp norm(%Nx.Tensor{} = t), do: Tycho.Linalg.norm(t)

  defp median(list) do
    sorted = Enum.sort(list)
    Enum.at(sorted, div(length(sorted), 2))
  end

  defp mean(list), do: Enum.sum(list) / length(list)

  defp mean_sd(list) do
    mean = mean(list)
    sd = :math.sqrt(Enum.reduce(list, 0.0, &(&2 + (&1 - mean) ** 2)) / length(list))
    {mean, sd}
  end

  # 99.96% is not 100.0%.
  defp pct(v) when v > 0.99 and v < 1, do: "#{min(Float.round(v * 100.0, 2), 99.99)}%"
  defp pct(v), do: "#{Float.round(v * 100.0, 1)}%"

  defp fmt(v) when is_float(v) and abs(v) >= 1000,
    do: :erlang.float_to_binary(v, [{:scientific, 2}])

  defp fmt(v) when is_float(v) and abs(v) < 0.001 and v != 0,
    do: :erlang.float_to_binary(v, [{:scientific, 2}])

  defp fmt(v) when is_float(v), do: :erlang.float_to_binary(v, decimals: 4)
  defp fmt(v), do: to_string(v)
end
