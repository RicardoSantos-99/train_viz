defmodule Tycho.LRFinder do
  @moduledoc """
  The learning-rate range test (Leslie Smith; the "LR finder" of fastai): train for a
  few hundred steps while the learning rate grows exponentially from tiny to huge, and
  look at the loss. Too small, nothing happens; too big, it explodes; the good rates are
  where the loss falls fastest.

      Tycho.Kino.LRFinder.new()          # the chart, before running
      result = Tycho.LRFinder.run(model, data, loss: :binary_cross_entropy, optimizer: :adam)
      result.suggestion                  #=> 0.0123

  The model starts from fresh weights and nothing is kept: it only measures. Every step
  emits a `%{type: :lr_range}` event (`"lr"`, `"loss"` and the smoothed `"smooth"`) and
  the end a `%{type: :lr_range_done}` with the result, so the chart draws live.

  ## Options

    * `:loss`: as in `Axon.Loop.trainer/3` (required);
    * `:optimizer`: a `Polaris.Optimizers` name (default `:adam`) or a function that takes
      the learning-rate schedule and returns an optimizer, e.g.
      `&Polaris.Optimizers.sgd(learning_rate: &1, momentum: 0.9)`;
    * `:min` and `:max`: the range of learning rates (default `1.0e-6` and `10.0`);
    * `:steps`: how many steps (default 100); the data is cycled if it is shorter;
    * `:stop_factor`: stop when the smoothed loss passes this multiple of the best
      (default 4). Of a loss that goes below zero, such as a log-likelihood, multiples mean
      nothing: there it stops when the loss is above the best by 3 times (one less than this)
      all that it had fallen;
    * `:run`: run name added to the events.

  ## Result

  `%{points: [%{lr, loss, smooth}], suggestion: lr, clear: boolean, steepest: lr,
  min_loss: lr}`:

    * `suggestion`: the rate of the lowest loss divided by 10 (also under `min_loss`). The
      lowest loss is right before the explosion, and a training needs a margin;
    * `clear`: whether the loss fell by more than the noise from batch to batch. When it is
      `false` the test learned nothing, and the suggestion is chance: give it more `:steps`,
      or a larger `:max`;
    * `steepest`: where the loss falls fastest, a common rule too, by the slope of a fifth
      of the test. `nil` when the loss never fell.

  They are measured on a centered moving average of the raw loss, which, unlike the live
  curve, does not lag.
  """

  if Code.ensure_loaded?(Axon) do
    @beta 0.98

    def run(model, data, opts) do
      Tycho.Args.options!(
        opts,
        ~w(loss optimizer min max steps stop_factor run)a,
        "Tycho.LRFinder.run/3"
      )

      loss =
        opts[:loss] ||
          raise(ArgumentError, "Tycho.LRFinder.run/3 needs loss: (as in Axon.Loop.trainer/3)")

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
              points = [point | a.points]
              first = List.last(points).smooth
              above = &(&1 + (stop_factor - 1) * unit(points, first, &1))
              stop = n + 1 >= steps or (n >= 10 and smooth > above.(best))

              # A spike would squash the rest of the chart.
              shown = min(batch, above.(first))

              {{point, shown, stop},
               %{a | points: points, avg: avg, best: best, prev: {i, total}}}
            else
              {{nil, nil, true}, a}
            end
          end)

        case result do
          {nil, _, _} ->
            {:halt_loop, state}

          {point, shown, stop} ->
            measurements = %{
              "lr" => point.lr,
              "loss" => point.loss,
              "smooth" => point.smooth,
              "shown" => shown
            }

            Tycho.emit(measurements, %{
              type: :lr_range,
              step: length(Agent.get(acc, & &1.points)),
              run: run
            })

            if stop, do: {:halt_loop, state}, else: {:continue, state}
        end
      end

      Tycho.emit(%{}, %{type: :lr_range_start, run: run, min: min, max: max})

      model
      |> Axon.Loop.trainer(loss, optimizer, log: 0)
      |> Axon.Loop.handle_event(:iteration_completed, record)
      |> Axon.Loop.run(Stream.cycle(data), Axon.ModelState.empty(), epochs: 1, iterations: steps)

      points = acc |> Agent.get(& &1.points) |> Enum.reverse()
      Agent.stop(acc)

      result = suggest(points)
      Tycho.emit(%{}, %{type: :lr_range_done, run: run, result: result})
      result
    end

    # What a multiple of the loss is measured in: the loss itself, or, when it is close to
    # 0, what the first batches differ by, as 4 times almost nothing is reached by chance.
    # Once it has been below zero, how far it has moved.
    defp unit(points, first, value) do
      losses = Enum.map(points, & &1.loss)

      if value > 0 and Enum.min(losses) >= 0 do
        # The newest come first.
        {low, high} = losses |> Enum.take(-10) |> Enum.min_max()
        max(value, high - low)
      else
        {low, high} = losses |> Enum.take(-10) |> Enum.min_max()
        Enum.max([abs(first), abs(first - value), high - low])
      end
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

    min_loss = min_point && min_point.lr / 10

    %{
      points: points,
      steepest: steepest(upto, max(5, div(length(points), 5))),
      min_loss: min_loss,
      suggestion: min_loss,
      clear: min_point != nil and clear?(points, min_point.lr)
    }
  end

  # The slope between two neighbors is mostly noise, and the steepest of them the largest
  # noise: the line goes through `size` points.
  defp steepest(upto, size) do
    upto
    |> Enum.chunk_every(size, 1, :discard)
    |> Enum.map(&{slope(&1), :math.sqrt(hd(&1).lr * List.last(&1).lr)})
    |> Enum.filter(&(elem(&1, 0) < 0))
    |> Enum.min_by(&elem(&1, 0), fn -> {nil, nil} end)
    |> elem(1)
  end

  defp slope(points) do
    xs = Enum.map(points, &:math.log10(&1.lr))
    mx = mean(xs)
    my = points |> Enum.map(& &1.smooth) |> mean()
    xy = Enum.zip_with(xs, points, &((&1 - mx) * (&2.smooth - my))) |> Enum.sum()
    xy / (xs |> Enum.map(&((&1 - mx) ** 2)) |> Enum.sum())
  end

  # The lowest mean against that of the first quarter, whose rates are too small to do
  # anything, in standard errors. It is the lowest of many, hence more than the usual 2: of
  # 900 tests of 50 to 300 steps with a rate that does nothing, none got there.
  @clear 3.5

  defp clear?(points, at) do
    losses = Enum.map(points, &Map.get(&1, :loss, &1.smooth))
    first = Enum.take(losses, max(5, div(length(losses), 4)))
    half = half(length(losses))
    i = Enum.find_index(points, &(&1.lr == at))
    around = Enum.slice(losses, max(0, i - half)..(i + half))

    if i - half < length(first) or length(around) < 2 do
      false
    else
      noise = variance(first)
      error = :math.sqrt(noise / length(first) + max(noise, variance(around)) / length(around))
      mean(first) - mean(around) > @clear * error
    end
  end

  defp mean(list), do: Enum.sum(list) / length(list)

  defp variance(list) do
    m = mean(list)
    (list |> Enum.map(&((&1 - m) ** 2)) |> Enum.sum()) / (length(list) - 1)
  end

  defp half(n), do: max(1, div(n, 30))

  defp centered(points) do
    values = Enum.map(points, &Map.get(&1, :loss, &1.smooth)) |> List.to_tuple()
    n = tuple_size(values)
    half = half(n)

    points
    |> Enum.with_index()
    |> Enum.map(fn {p, i} ->
      window = for j <- max(0, i - half)..min(n - 1, i + half), do: elem(values, j)
      %{lr: p.lr, smooth: Enum.sum(window) / length(window)}
    end)
  end
end
