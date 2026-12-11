defmodule Tycho.Health do
  @moduledoc """
  Watches training events and points out the usual problems, with when they started and
  what to try. `Tycho.Kino.Health` shows them in Livebook; this module is the logic,
  usable anywhere (`new/1`, `observe/3`, `alerts/1`).

  | id            | level    | when                                                          |
  | ------------- | -------- | ------------------------------------------------------------- |
  | `nan`         | critical | the loss (or a metric) is NaN or infinite                     |
  | `nan_weights` | critical | some parameter is NaN or infinite                             |
  | `diverging`   | critical | the loss is more than 5× its starting value                  |
  | `exploding`   | critical | a layer's gradient norm is huge or 100× its first value       |
  | `last_step_only` | critical | a recurrent layer learns from the last step of the sequence alone: Nx before 1.0 gets its gradient wrong, unless it has `unroll: :static` (with the `:model` of `Tycho.Axon.attach/2`) |
  | `spikes`      | warning  | the loss jumps far above its recent values, again and again   |
  | `noisy`       | warning  | the loss bounces a lot and is not going down (and is not yet near 0) |
  | `overfitting` | warning  | validation got worse for 3+ epochs while training improved    |
  | `dead`        | warning  | half or more of a ReLU layer outputs zero for every input     |
  | `big_updates` | warning  | an epoch changed a layer's weights by more than 50%, and the loss did not fall |
  | `one_class`   | warning  | the validation answers are hardly better than always saying the most common class (needs the share of it, which `Tycho.Axon.attach/2` sends with `:validation`) |
  | `vanishing`   | warning  | a layer's gradient norm is practically zero, or 10⁴× below the largest |
  | `plateau`     | info     | the training loss improved less than 0.5% in 5 epochs (and is not yet near 0) |
  | `frozen`      | info     | a layer's weights stopped changing for 3 epochs               |
  | `some_dead`   | info     | a quarter or more of a ReLU layer does (`:dead` moves both)   |

  Alerts stay listed after the condition goes away, marked as no longer active, so a
  problem that happened and passed is not lost.
  """

  @window 60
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
      spikes: 0,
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
      %{type: :step} -> step(state, measurements, where(meta))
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

  defp step(state, measurements, where) do
    bad = for {k, v} <- measurements, not finite?(v), do: to_string(k)
    state = if bad != [], do: not_finite(state, bad, where), else: state

    case Map.get(stringify(measurements), state.loss) do
      v when is_number(v) -> loss_step(state, v, where)
      _ -> state
    end
  end

  defp not_finite(state, bad, where) do
    raise_alert(
      state,
      "nan",
      "critical",
      where,
      "#{Enum.join(bad, ", ")} became NaN or infinite",
      "From here on the weights are garbage and training cannot recover.",
      "Lower the learning rate, normalize the inputs, check the data for NaN, or clip the gradients (Polaris.Updates.clip_by_global_norm)."
    )
  end

  defp loss_step(state, v, where) do
    previous = state.window
    window = Enum.take([v | previous], @window)
    first = if length(state.first) < 10, do: state.first ++ [v], else: state.first
    state = %{state | window: window, first: first}

    state |> diverging(v, where) |> spikes(v, previous, where) |> noisy(window, where)
  end

  defp diverging(%{first: first} = state, v, where) when length(first) >= 5 do
    start = median(first)

    if v > 5 * start and v > 3 * Enum.min(state.window) do
      raise_alert(
        state,
        "diverging",
        "critical",
        where,
        "The loss is diverging",
        "It is #{fmt(v)}, more than 5× the #{fmt(start)} it started at.",
        "The learning rate is probably too high: try 3 to 10 times lower."
      )
    else
      resolve(state, "diverging")
    end
  end

  defp diverging(state, _, _), do: state

  defp spikes(state, v, previous, where) when length(previous) >= 20 do
    {mean, sd} = mean_sd(previous)

    if sd > 1.0e-12 and v > mean + 4 * sd and v > mean * 1.2 do
      state = %{state | spikes: state.spikes + 1}

      if state.spikes >= 3 do
        raise_alert(
          state,
          "spikes",
          "warning",
          where,
          "Loss spikes",
          "#{state.spikes} times the loss jumped far above its recent values (last one: #{fmt(v)} against a mean of #{fmt(mean)}).",
          "Usually a learning rate a bit too high or a few bad batches (outliers, wrong labels). Try a lower rate, a learning-rate warmup, or gradient clipping."
        )
      else
        state
      end
    else
      state
    end
  end

  defp spikes(state, _, _, _), do: state

  defp noisy(state, window, where) when length(window) >= @window do
    {recent, older} = window |> Enum.split(div(@window, 2))
    {mean, sd} = mean_sd(window)
    {recent_mean, _} = mean_sd(recent)
    {older_mean, _} = mean_sd(older)

    # Near 0 the few examples still wrong decide the loss of a batch: it always bounces.
    if mean > 0 and sd / mean > 0.25 and recent_mean >= older_mean * 0.98 and
         not learned?(state, mean) do
      raise_alert(
        state,
        "noisy",
        "warning",
        where,
        "The loss bounces and does not go down",
        "Over the last #{@window} steps it varies ±#{round(sd / mean * 100)}% around #{fmt(mean)} with no downward trend.",
        "Try a lower learning rate or bigger batches."
      )
    else
      resolve(state, "noisy")
    end
  end

  defp noisy(state, _, _), do: state

  ## Epochs

  defp epoch(state, measurements, meta, where) do
    m = stringify(measurements)
    train = m[state.loss]
    val = m["validation_" <> state.loss]
    e = meta[:epoch] || length(state.epochs)

    state =
      if is_number(train) or is_number(val),
        do: %{state | epochs: state.epochs ++ [{e, num(train), num(val)}]},
        else: state

    state =
      case m["validation_accuracy"] do
        a when is_number(a) -> put_in(state.accuracy[e], a)
        _ -> state
      end

    # A training that reports no steps; one that does has said at which it was.
    state =
      if train != nil and not finite?(train) and not is_map_key(state.alerts, "nan"),
        do: not_finite(state, [state.loss], where),
        else: state

    state
    |> last_step_only(meta[:last_step_only], where)
    |> one_class(m["validation_accuracy"], meta[:baseline], where)
    |> plateau(where)
    |> overfitting(where)
    |> gradients(meta[:gradients], where)
    |> weights(meta[:params], where)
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
  defp learned?(%{first: [_ | _] = first}, loss), do: loss < 0.03 * median(first)

  defp learned?(%{epochs: [{_, first, _} | _]}, loss) when is_number(first),
    do: loss < 0.03 * first

  defp learned?(_, _), do: false

  defp plateau(state, where) do
    series = for {_, t, _} <- state.epochs, is_number(t), do: t

    with true <- length(series) >= 6,
         [last | _] = rev = Enum.reverse(series),
         before = Enum.at(rev, 5),
         true <- before > 0 and last > 0.02 and not learned?(state, min(before, last)),
         true <- (before - last) / before < 0.005 do
      raise_alert(
        state,
        "plateau",
        "info",
        where,
        "The training loss stopped improving",
        "It went from #{fmt(before)} to #{fmt(last)} in the last 5 epochs.",
        "If it is still high: a higher learning rate, a schedule that lowers it later, a bigger model or better features. If validation is fine, it may simply have converged."
      )
    else
      _ -> resolve(state, "plateau")
    end
  end

  defp overfitting(state, where) do
    rows = for {e, t, v} <- state.epochs, is_number(v), do: {e, t, v}

    case rows do
      [_, _, _, _ | _] ->
        {be, bt, bv} = Enum.min_by(rows, &elem(&1, 2))
        {e, t, v} = List.last(rows)

        if e - be >= 3 and v > bv * 1.02 and is_number(t) and is_number(bt) and t < bt do
          raise_alert(
            state,
            "overfitting",
            "warning",
            where,
            "Overfitting",
            "Validation loss was best at epoch #{be} (#{fmt(bv)}) and is #{fmt(v)} now (+#{round((v / bv - 1) * 100)}%), while the training loss kept falling (#{fmt(bt)} → #{fmt(t)})." <>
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

  defp gradients(state, nil, _), do: state

  defp gradients(state, grads, where) do
    layers = Tycho.Topology.kernel_layers(grads)
    names = Enum.map(layers, &elem(&1, 0))
    norms = for {name, p} <- layers, into: %{}, do: {name, norm(p["kernel"])}

    first = Map.merge(norms, state.grad_first)
    state = %{state | grad_first: first}

    exploding =
      for n <- names,
          g = norms[n],
          not finite?(g) or g > 1.0e3 or
            (is_number(first[n]) and first[n] > 0 and g > 100 * first[n]),
          do: n

    # Practically zero, or 10⁴ times below the layer that gets the most: the error
    # barely reaches these layers, whatever the scale of the loss.
    largest = names |> Enum.map(&norms[&1]) |> Enum.filter(&finite?/1) |> Enum.max(fn -> 0.0 end)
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
        "Common with saturated sigmoid/tanh or dead ReLUs in deep networks. Try ReLU-family activations, normalization layers or a different initialization."
      )
    else
      resolve(state, "vanishing")
    end
  end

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

  defp weights(state, nil, _), do: state

  defp weights(state, params, where) do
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
        state
      end

    ratios =
      for {n, k} <- kernels,
          n not in broken,
          prev = state.previous[n],
          prev && prev.shape == k.shape,
          into: %{} do
        {n, Tycho.Linalg.distance(k, prev) / max(norms[n], 1.0e-12)}
      end

    still =
      Map.new(kernels, fn {n, _} ->
        {n,
         if(ratios[n] != nil and ratios[n] < 1.0e-6, do: Map.get(state.still, n, 0) + 1, else: 0)}
      end)

    state = %{state | previous: kernels, still: still}
    big = for n <- names, r = ratios[n], is_number(r) and r > 0.5, do: n
    frozen = for n <- names, still[n] >= 3, do: n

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

  defp mean_sd(list) do
    n = length(list)
    mean = Enum.sum(list) / n
    sd = :math.sqrt(Enum.reduce(list, 0.0, &(&2 + (&1 - mean) ** 2)) / n)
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
