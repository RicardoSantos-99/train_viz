defmodule TrainViz.LRFinder do
  @moduledoc """
  The learning-rate range test (Leslie Smith; the "LR finder" of fastai): train for a
  few hundred steps while the learning rate grows exponentially from tiny to huge, and
  look at the loss. Too small, nothing happens; too big, it explodes; the good rates are
  where the loss falls fastest.

      TrainViz.Kino.lr_finder()          # the chart, before running
      result = TrainViz.LRFinder.run(model, data, loss: :binary_cross_entropy, optimizer: :adam)
      result.suggestion                  #=> 0.0123

  The model starts from fresh weights and nothing is kept: it only measures. Every step
  emits a `%{type: :lr_range}` event (`"lr"`, `"loss"` and the smoothed `"smooth"`) and
  the end a `%{type: :lr_range_done}` with the result, so the chart draws live.

  ## Options

    * `:loss` — as in `Axon.Loop.trainer/3` (required);
    * `:optimizer` — a `Polaris.Optimizers` name (default `:adam`) or a function that takes
      the learning-rate schedule and returns an optimizer, e.g.
      `&Polaris.Optimizers.sgd(learning_rate: &1, momentum: 0.9)`;
    * `:min` and `:max` — the range of learning rates (default `1.0e-6` and `10.0`);
    * `:steps` — how many steps (default 100); the data is cycled if it is shorter;
    * `:stop_factor` — stop when the smoothed loss passes this multiple of the best
      (default 4);
    * `:run` — run name added to the events.

  ## Result

  `%{points: [%{lr, loss, smooth}], steepest: lr, min_loss: lr, suggestion: lr}`:
  `steepest` is where the loss falls fastest, `min_loss` is the rate of the lowest loss
  divided by 10 (a common, more conservative rule). Both are measured on a centered
  moving average of the raw loss, which, unlike the live curve, does not lag.
  `suggestion` is the smaller of the two: the steepest descent alone sometimes lands
  right before the loss explodes. `steepest` is `nil` when the loss never fell.
  """

  if Code.ensure_loaded?(Axon) do
    @beta 0.98

    def run(model, data, opts) do
      TrainViz.Args.options!(
        opts,
        ~w(loss optimizer min max steps stop_factor run)a,
        "TrainViz.LRFinder.run/3"
      )

      loss =
        opts[:loss] ||
          raise(ArgumentError, "TrainViz.LRFinder.run/3 needs loss: (as in Axon.Loop.trainer/3)")

      min = Keyword.get(opts, :min, 1.0e-6)
      max = Keyword.get(opts, :max, 10.0)
      steps = Keyword.get(opts, :steps, 100)
      stop_factor = Keyword.get(opts, :stop_factor, 4)
      run = Keyword.get(opts, :run)

      unless min > 0 and max > min and steps >= 10,
        do: raise(ArgumentError, "need 0 < :min < :max and :steps >= 10")

      ratio = max / min
      lr_at = fn count -> min * :math.pow(ratio, count / (steps - 1)) end
      schedule = fn count -> Nx.multiply(min, Nx.pow(ratio, Nx.divide(count, steps - 1))) end
      optimizer = optimizer(Keyword.get(opts, :optimizer, :adam), schedule)

      {:ok, acc} = Agent.start_link(fn -> %{points: [], avg: 0.0, best: nil, prev: {0, 0.0}} end)

      record = fn state ->
        %{i: i, loss: running} = state.step_state
        i = Nx.to_number(i)
        total = Nx.to_number(running) * i

        result =
          Agent.get_and_update(acc, fn a ->
            {i0, total0} = a.prev
            batch = if is_number(total) and i > i0, do: (total - total0) / (i - i0), else: :nan
            n = length(a.points)
            lr = lr_at.(n)

            if is_number(batch) do
              avg = @beta * a.avg + (1 - @beta) * batch
              smooth = avg / (1 - :math.pow(@beta, n + 1))
              best = if a.best == nil or smooth < a.best, do: smooth, else: a.best
              point = %{lr: lr, loss: batch, smooth: smooth}
              stop = n + 1 >= steps or (n >= 10 and smooth > stop_factor * best)

              {{point, stop},
               %{a | points: [point | a.points], avg: avg, best: best, prev: {i, total}}}
            else
              {{nil, true}, a}
            end
          end)

        case result do
          {nil, _} ->
            {:halt_loop, state}

          {point, stop} ->
            first = acc |> Agent.get(& &1.points) |> List.last() |> Map.fetch!(:smooth)

            measurements = %{
              "lr" => point.lr,
              "loss" => point.loss,
              "smooth" => point.smooth,
              # for the chart: a spike should not squash the interesting part
              "shown" => min(point.loss, stop_factor * first)
            }

            TrainViz.emit(measurements, %{
              type: :lr_range,
              step: length(Agent.get(acc, & &1.points)),
              run: run
            })

            if stop, do: {:halt_loop, state}, else: {:continue, state}
        end
      end

      TrainViz.emit(%{}, %{type: :lr_range_start, run: run, min: min, max: max})

      model
      |> Axon.Loop.trainer(loss, optimizer, log: 0)
      |> Axon.Loop.handle_event(:iteration_completed, record)
      |> Axon.Loop.run(Stream.cycle(data), Axon.ModelState.empty(), epochs: 1, iterations: steps)

      points = acc |> Agent.get(& &1.points) |> Enum.reverse()
      Agent.stop(acc)

      result = suggest(points)
      TrainViz.emit(%{}, %{type: :lr_range_done, run: run, result: result})
      result
    end

    defp optimizer(name, schedule) when is_atom(name),
      do: apply(Polaris.Optimizers, name, [[learning_rate: schedule]])

    defp optimizer(fun, schedule) when is_function(fun, 1), do: fun.(schedule)
  end

  @doc """
  The suggestions for a list of `%{lr, smooth}` points (see the moduledoc). Works on
  points from anywhere, e.g. a range test you ran yourself.
  """
  def suggest(points) do
    # The live curve is an exponential moving average, which lags: on it the fall seems
    # to happen at higher rates than it really does. The suggestions use a centered
    # moving average of the raw loss instead, which has no lag.
    centered = centered(points)

    # Skip the first 10%: the first values are just a few noisy batches.
    skip = max(1, div(length(centered), 10))
    usable = if length(centered) > skip + 1, do: Enum.drop(centered, skip), else: centered
    min_point = if usable == [], do: nil, else: Enum.min_by(usable, & &1.smooth)

    # Only up to the minimum: after it the loss is already climbing.
    upto =
      case min_point do
        nil -> []
        m -> Enum.take_while(usable, &(&1 != m)) ++ [m]
      end

    steepest =
      upto
      |> Enum.chunk_every(2, 1, :discard)
      |> Enum.map(fn [a, b] ->
        {(b.smooth - a.smooth) / (:math.log10(b.lr) - :math.log10(a.lr)), a, b}
      end)
      |> Enum.filter(fn {slope, _, _} -> slope < 0 end)
      |> case do
        [] ->
          nil

        slopes ->
          slopes |> Enum.min_by(&elem(&1, 0)) |> then(fn {_, a, b} -> :math.sqrt(a.lr * b.lr) end)
      end

    min_loss = min_point && min_point.lr / 10

    # The smaller of the two: the steepest descent sometimes sits right before the
    # explosion, when the loss only falls for good at the last moment.
    suggestion =
      case Enum.reject([steepest, min_loss], &is_nil/1) do
        [] -> nil
        values -> Enum.min(values)
      end

    %{points: points, steepest: steepest, min_loss: min_loss, suggestion: suggestion}
  end

  defp centered(points) do
    values = Enum.map(points, &Map.get(&1, :loss, &1.smooth)) |> List.to_tuple()
    n = tuple_size(values)
    half = max(1, div(n, 30))

    points
    |> Enum.with_index()
    |> Enum.map(fn {p, i} ->
      window = for j <- max(0, i - half)..min(n - 1, i + half), do: elem(values, j)
      %{lr: p.lr, smooth: Enum.sum(window) / length(window)}
    end)
  end
end
