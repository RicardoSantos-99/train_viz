defmodule TrainViz.Regression do
  @moduledoc """
  When the target is a number: how far the predictions are, where, and which examples
  the model gets most wrong.

      tracker = TrainViz.Regression.track(model, x_val, y_val)
      # ... train, with TrainViz.Axon.attach/2 ...
      result = TrainViz.Regression.result(tracker)
      result.metrics        # R², RMSE, MAE, bias, max error, per epoch
      result.worst          # the largest errors at the end
      result.growing        # errors that grew across the epochs

  `TrainViz.Kino.Regression` draws the same, live: predicted × actual, the residuals
  against the prediction and against each feature, their histogram, by epoch.

  ## Residuals

  A residual is the prediction minus the target: positive when the model says too
  much. Good residuals are small, centered on zero (no bias) and without structure: no
  trend against the prediction (a model too simple, or a target that should have been
  transformed), no funnel (an error that grows with the value: a log of the target
  often helps), no pattern against a feature (something the model has not captured).

  ## Examples

    * **worst**: the largest errors at the last epoch;
    * **growing**: examples whose error grew across the epochs while the model trained:
      their mean error over the last fifth of the epochs is above the lowest it had over
      as many epochs before, by more than a fifth of the target's standard deviation and
      by half again (means, so that the jitter from one epoch to the next does not
      count). Many of them while the training loss still falls is
      what overfitting looks like, example by example.

  ## Options

  Of `track/4` and `TrainViz.Kino.Regression.new/4`:

    * `:samples` — how many rows of `x` are followed (default 1000), evenly spaced;
    * `:output` — which column of the model's output (and of `y`) is the target, when
      there are several (default 0);
    * `:inverse` — a function applied to the predictions and the targets before
      anything is measured, to undo a transformation of the target
      (`&Nx.exp/1` for a log, `&Nx.add(Nx.multiply(&1, sd), mean)` for a standardized
      target): the residuals are then in the target's own units;
    * `:run` — only follow this run; `:id` — the listener id.
  """

  defmodule Tracker do
    @moduledoc false
    defstruct [:agent, :id, :targets, :indices, :std]
  end

  @growth_share 0.2
  @growth_ratio 1.5
  @listed 25

  @doc false
  # fn params, x -> a list of predictions (the `output` column, through `inverse`)
  def predictor(model, opts \\ []) do
    raw = TrainViz.Predict.raw(model)
    output = Keyword.get(opts, :output, 0)
    inverse = Keyword.get(opts, :inverse)

    fn params, x ->
      x
      |> TrainViz.Predict.batched(&raw.(params, &1))
      |> column(output, "the model's output")
      |> transform(inverse)
      |> Nx.to_flat_list()
    end
  end

  @doc false
  # The target as a list of floats: the `output` column of `y`, through `inverse`.
  def targets!(y, opts \\ []) do
    y
    |> column(Keyword.get(opts, :output, 0), "y")
    |> transform(Keyword.get(opts, :inverse))
    |> Nx.to_flat_list()
    |> Enum.map(fn
      v when is_number(v) ->
        v * 1.0

      v ->
        raise ArgumentError, "the target must be finite numbers, got: #{inspect(v)}"
    end)
  end

  defp column(t, output, what) do
    t = Nx.as_type(t, :f32)
    n = Nx.axis_size(t, 0)
    t = Nx.reshape(t, {n, :auto})
    k = Nx.axis_size(t, 1)

    unless is_integer(output) and output >= 0 and output < k,
      do:
        raise(
          ArgumentError,
          "#{what} has #{k} column#{if k == 1, do: "", else: "s"}, there is no output #{inspect(output)}"
        )

    t[[.., output]]
  end

  defp transform(t, nil), do: t
  defp transform(t, fun) when is_function(fun, 1), do: t |> fun.() |> Nx.as_type(:f32)

  @doc """
  The metrics of predictions against targets (two lists of numbers):
  `%{n, mse, rmse, mae, r2, bias, max_error}`. `bias` is the mean residual (prediction
  minus target); `r2` is 1 minus the squared error over the target's variance (`nil`
  when the target is constant). Predictions that are not finite numbers count as
  `:nan` and make every metric `nil`.
  """
  def metrics(predictions, targets) do
    n = length(targets)

    if n == 0 or Enum.any?(predictions, &(not is_number(&1))) do
      %{n: n, mse: nil, rmse: nil, mae: nil, r2: nil, bias: nil, max_error: nil}
    else
      residuals = Enum.zip_with(predictions, targets, &(&1 - &2))
      sse = residuals |> Enum.map(&(&1 * &1)) |> Enum.sum()
      mean = Enum.sum(targets) / n
      sst = targets |> Enum.map(&((&1 - mean) ** 2)) |> Enum.sum()
      mse = sse / n

      %{
        n: n,
        mse: mse,
        rmse: :math.sqrt(mse),
        mae: (residuals |> Enum.map(&abs/1) |> Enum.sum()) / n,
        r2: if(sst > 0, do: 1 - sse / sst),
        bias: Enum.sum(residuals) / n,
        max_error: residuals |> Enum.map(&abs/1) |> Enum.max()
      }
    end
  end

  @doc """
  One epoch's observation: the predictions (a list) and their metrics against the
  targets, as `%{predictions, metrics}`.
  """
  def observe(predictions, targets),
    do: %{predictions: predictions, metrics: metrics(predictions, targets)}

  @doc """
  The analysis of observations (oldest first, each `observe/2`'s result with an
  `:epoch`), for the examples with these targets and original row indices:

      %{epochs, metrics, examples, worst, growing}

  `metrics` is one map per epoch (with its `:epoch`); each example is
  `%{index, target, prediction, residual, error, best_error, best_epoch, growth,
  grown_from, history}` (`error` is the absolute residual at the last epoch,
  `best_error` the smallest over the epochs, `growth` how much the error rose, from
  `grown_from` (see the moduledoc; `nil` with fewer than three epochs), `history` the
  prediction epoch by epoch). `worst` and `growing` are the original row indices of the examples
  in those lists, most telling first (see the moduledoc).
  """
  def analyze(observations, targets, indices, opts \\ []) do
    listed = Keyword.get(opts, :listed, @listed)
    epochs = Enum.map(observations, &Map.get(&1, :epoch))
    metrics = Enum.map(observations, &Map.put(&1.metrics, :epoch, Map.get(&1, :epoch)))

    examples =
      case observations do
        [] ->
          []

        _ ->
          by_example =
            observations |> Enum.map(& &1.predictions) |> Enum.zip_with(& &1)

          [targets, indices, by_example]
          |> Enum.zip_with(fn [t, index, history] -> example(t, index, history, epochs) end)
      end

    std = spread(targets)
    finite = Enum.filter(examples, &is_number(&1.error))

    growing =
      finite
      |> Enum.filter(
        &(is_number(&1.growth) and &1.growth > @growth_share * std and
            &1.growth + &1.grown_from > @growth_ratio * &1.grown_from)
      )
      |> Enum.sort_by(&(-&1.growth))

    %{
      epochs: epochs,
      metrics: metrics,
      examples: examples,
      worst: finite |> Enum.sort_by(&(-&1.error)) |> Enum.take(listed) |> Enum.map(& &1.index),
      growing: growing |> Enum.take(listed) |> Enum.map(& &1.index),
      growing_count: length(growing)
    }
  end

  defp example(target, index, history, epochs) do
    errors = Enum.map(history, &if(is_number(&1), do: abs(&1 - target)))
    last = List.last(history)

    {best_error, best_epoch} =
      errors
      |> Enum.zip(epochs)
      |> Enum.filter(&is_number(elem(&1, 0)))
      |> Enum.min_by(&elem(&1, 0), fn -> {nil, nil} end)

    error = List.last(errors)
    {growth, from} = growth(errors)

    %{
      index: index,
      target: target,
      prediction: last,
      residual: if(is_number(last), do: last - target),
      error: error,
      best_error: best_error,
      best_epoch: best_epoch,
      growth: growth,
      grown_from: from,
      history: history
    }
  end

  # How much the error rose: its mean over the last fifth of the epochs against the
  # lowest mean over as many epochs before them. Means, so that the jitter from epoch to
  # epoch does not count as growth. {growth, that lowest mean}, or {nil, nil}.
  defp growth(errors) do
    t = length(errors)
    k = max(1, div(t, 5))

    if t < 2 * k + 1 or Enum.any?(errors, &(not is_number(&1))) do
      {nil, nil}
    else
      {before, tail} = Enum.split(errors, t - k)
      recent = Enum.sum(tail) / k

      # The rolling sums of k epochs, each from the one before: one pass, not t·k.
      {first, rest} = Enum.split(before, k)
      sum = Enum.sum(first)

      {_, lowest} =
        rest
        |> Enum.zip(before)
        |> Enum.reduce({sum, sum}, fn {entering, leaving}, {s, low} ->
          s = s + entering - leaving
          {s, min(low, s)}
        end)

      {recent - lowest / k, lowest / k}
    end
  end

  @doc false
  # The standard deviation of a list (population).
  def spread([]), do: 0.0

  def spread(values) do
    n = length(values)
    mean = Enum.sum(values) / n
    :math.sqrt(Enum.sum(Enum.map(values, &((&1 - mean) ** 2))) / n)
  end

  ## Following a training without Kino

  @doc """
  Starts following the predictions on `x` against `y` during training: every epoch
  event with weights (see `TrainViz.Axon.attach/2`) adds an observation; a `:start`
  event starts over. Returns a tracker for `result/1` and `stop/1`. Options: see the
  moduledoc.
  """
  def track(model, x, y, opts \\ []) do
    TrainViz.Args.options!(
      opts,
      ~w(samples output inverse id run)a,
      "TrainViz.Regression.track/4"
    )

    {x, targets, indices} = prepare!(model, x, y, opts)
    predict = predictor(model, opts)
    id = Keyword.get(opts, :id, {__MODULE__, make_ref()})
    {:ok, agent} = Agent.start(fn -> [] end)

    TrainViz.listen(
      id,
      fn _measurements, meta ->
        case meta do
          %{type: :start} ->
            Agent.update(agent, fn _ -> [] end)

          %{type: :epoch, params: params} ->
            obs = params |> predict.(x) |> observe(targets) |> Map.put(:epoch, meta[:epoch])
            Agent.update(agent, &[obs | &1])

          _ ->
            :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    %Tracker{agent: agent, id: id, targets: targets, indices: indices}
  end

  @doc false
  # x and y checked and sampled, the targets as floats.
  def prepare!(model, x, y, opts) do
    x = TrainViz.Args.tensor!(x, "x")
    y = TrainViz.Args.tensor!(y, "y")
    TrainViz.Args.same_rows!(x, y)
    TrainViz.Predict.check_input!(model, x)
    {[x, y], indices} = TrainViz.Args.sample([x, y], Keyword.get(opts, :samples, 1000))
    {x, targets!(y, opts), indices}
  end

  @doc "The analysis so far (see `analyze/4`)."
  def result(%Tracker{} = tracker) do
    observations = tracker.agent |> Agent.get(& &1) |> Enum.reverse()
    analyze(observations, tracker.targets, tracker.indices)
  end

  @doc "Stops following."
  def stop(%Tracker{} = tracker) do
    TrainViz.stop(tracker.id)
    Agent.stop(tracker.agent)
  end

  @doc """
  The examples as plain rows (for `Kino.DataTable.new/1`), largest error first:
  `index`, `target`, `prediction`, `residual`, `best error` and its epoch.
  """
  def rows(%{examples: examples}) do
    examples
    |> Enum.filter(&is_number(&1.error))
    |> Enum.sort_by(&(-&1.error))
    |> Enum.map(fn e ->
      %{
        "index" => e.index,
        "target" => e.target,
        "prediction" => e.prediction,
        "residual" => e.residual,
        "best error" => e.best_error,
        "best epoch" => e.best_epoch
      }
    end)
  end
end
