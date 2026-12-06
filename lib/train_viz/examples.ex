defmodule TrainViz.Examples do
  @moduledoc """
  Which training examples the network finds hard, and why: every example of a sample is
  followed epoch by epoch, and sorted into what happened to it.

      tracker = TrainViz.Examples.track(model, x, y)
      # ... train with TrainViz.Axon.attach/2 (it sends the weights each epoch) ...
      result = TrainViz.Examples.result(tracker)
      TrainViz.Examples.indices(result, :mislabeled)

  `TrainViz.Kino.Examples` shows the same live.

  ## What is measured

  At the end of each epoch, for each example: the probability the model gives to the
  example's label, the class it predicts, and the **margin**, how much more the model
  believes the label than the strongest other class (the difference of their logits;
  negative when it predicts another class). Over the epochs:

    * **AUM**, the area under the margin: the mean margin (Pleiss et al., 2020). A
      mislabeled example keeps being pulled toward its true class by its similar
      neighbors, so its margin stays negative for most of the training, even if the
      network memorizes it in the end;
    * **forgetting events**: how many times the example went from right to wrong
      (Toneva et al., 2019);
    * **confidence** and **variability**, the mean and the standard deviation of the
      probability of the label (the "data map" of Swayamdipta et al., 2020).

  ## Categories

  Each example gets the first that applies:

    * `:mislabeled` — probably mislabeled: a negative AUM, and at the end the model
      either predicts another class with confidence (at least `:confident`, default 0.5:
      a majority; with two classes every wrong prediction is) or got it right only by
      memorizing it after a long time wrong. On spirals with 10% of the labels flipped,
      eight or nine in ten of the examples it flags were flipped;
    * `:never_learned` — never right in any epoch;
    * `:forgotten` — right at some epoch, wrong at the end;
    * `:unstable` — right at the end, but forgotten at least once on the way;
    * `:easy` — right from the first epochs (the first `:easy` fraction, default 0.1)
      and never forgotten: candidates for pruning the dataset;
    * `:learned` — the rest.

  Classification only: `y` holds one-hot rows or class indices, as in
  `TrainViz.Embeddings.labels/1`.
  """

  defmodule Tracker do
    @moduledoc false
    @derive {Inspect, only: [:id]}
    defstruct [:agent, :id, :labels, :indices]
  end

  @categories [:mislabeled, :never_learned, :forgotten, :unstable, :easy, :learned]

  @doc "The categories, in order of priority."
  def categories, do: @categories

  @doc false
  # Rows of x and y evenly spaced, with their indices in the original data.
  def sample(x, y, samples) do
    {[x, y], idx} = TrainViz.Args.sample([x, y], samples)
    {x, y, idx}
  end

  @doc false
  # The class of each row of y (one-hot rows or class indices), or an error naming `who`
  # for anything else (continuous targets, NaN, negative values).
  def labels!(y, who \\ "TrainViz.Examples")

  def labels!(%Nx.Tensor{shape: {_, k}} = y, _who) when k > 1,
    do: y |> Nx.argmax(axis: 1) |> Nx.to_list()

  def labels!(%Nx.Tensor{} = y, who) do
    values = y |> Nx.flatten() |> Nx.to_list()

    case Enum.find(values, &(not (is_number(&1) and &1 >= 0 and &1 == round(&1)))) do
      nil ->
        Enum.map(values, &round/1)

      bad ->
        raise ArgumentError,
              "#{who} needs class labels (class indices or one-hot rows), " <>
                "got a value such as #{inspect(bad)}"
    end
  end

  @doc """
  One epoch's observation of the examples, from the model's probabilities (`{n, classes}`,
  rows summing to 1) and the labels (class indices): `%{p, margin, predicted,
  confidence}`, lists with one value per example.
  """
  def observe(probs, labels) do
    {n, k} = Nx.shape(probs)

    if k < 2 do
      raise ArgumentError, "expected probabilities with one column per class"
    end

    label = labels |> Nx.tensor(type: :s32) |> Nx.new_axis(1)
    logp = probs |> Nx.max(1.0e-7) |> Nx.log()
    p = probs |> Nx.take_along_axis(label, axis: 1) |> Nx.reshape({n})
    own = logp |> Nx.take_along_axis(label, axis: 1) |> Nx.reshape({n})
    is_label = Nx.equal(Nx.iota({n, k}, axis: 1), label)

    other =
      is_label
      |> Nx.select(Nx.Constants.neg_infinity(:f32), logp)
      |> Nx.reduce_max(axes: [1])

    %{
      p: Nx.to_flat_list(p),
      margin: own |> Nx.subtract(other) |> Nx.to_flat_list(),
      predicted: probs |> Nx.argmax(axis: 1) |> Nx.to_flat_list(),
      confidence: probs |> Nx.reduce_max(axes: [1]) |> Nx.to_flat_list()
    }
  end

  @doc """
  The analysis of a list of observations (oldest first, each `observe/2`'s result with
  an `:epoch`), for the examples with these labels and original indices. Returns
  `%{epochs, examples, counts}`; each example is

      %{index, label, category, aum, forgets, learned_at, first_right, right,
        predicted, confidence, mean, variability, correctness, p, history}

  `learned_at` is the epoch from which it stayed right to the end (nil if wrong at the
  end), `first_right` the first epoch it was right, `right` whether it is right at the
  end, `predicted` and `confidence` the last prediction, `mean` and `variability` the
  mean and standard deviation of the probability of its label, `correctness` the share of
  epochs it was right, `p` that probability epoch by epoch and `history` the predicted
  class epoch by epoch.

  Options: `:confident` (0.5) and `:easy` (0.1), see the moduledoc.
  """
  def analyze(observations, labels, indices, opts \\ []) do
    confident = Keyword.get(opts, :confident, 0.5)
    easy = Keyword.get(opts, :easy, 0.1)
    epochs = Enum.map(observations, & &1.epoch)
    count = length(epochs)
    easy_by = Enum.at(epochs, max(0, ceil(easy * count) - 1))

    columns = fn key ->
      observations |> Enum.map(&Map.fetch!(&1, key)) |> transpose(length(labels))
    end

    examples =
      [
        indices,
        labels,
        columns.(:p),
        columns.(:margin),
        columns.(:predicted),
        columns.(:confidence)
      ]
      |> Enum.zip_with(fn [index, label, p, margin, predicted, confidence] ->
        example(index, label, epochs, p, margin, predicted, confidence, confident, easy_by)
      end)

    counts = Map.new(@categories, fn c -> {c, Enum.count(examples, &(&1.category == c))} end)
    %{epochs: epochs, examples: examples, counts: counts}
  end

  defp transpose([], n), do: List.duplicate([], n)
  defp transpose(rows, _n), do: rows |> Enum.zip() |> Enum.map(&Tuple.to_list/1)

  defp example(index, label, epochs, p, margin, predicted, confidence, confident, easy_by) do
    right = Enum.map(predicted, &(&1 == label))
    n = length(epochs)
    last_right = List.last(right) || false
    forgets = right |> Enum.chunk_every(2, 1, :discard) |> Enum.count(&(&1 == [true, false]))

    first_right =
      case Enum.find_index(right, & &1) do
        nil -> nil
        i -> Enum.at(epochs, i)
      end

    learned_at =
      if last_right do
        k = right |> Enum.reverse() |> Enum.take_while(& &1) |> length()
        Enum.at(epochs, n - k)
      end

    aum = mean(margin)
    mean_p = mean(p)
    final_confidence = List.last(confidence)

    category =
      cond do
        n == 0 ->
          :learned

        aum < 0 and (last_right or final_confidence >= confident) ->
          :mislabeled

        first_right == nil ->
          :never_learned

        not last_right ->
          :forgotten

        forgets > 0 ->
          :unstable

        learned_at <= easy_by ->
          :easy

        true ->
          :learned
      end

    %{
      index: index,
      label: label,
      category: category,
      aum: aum,
      forgets: forgets,
      learned_at: learned_at,
      first_right: first_right,
      right: last_right,
      predicted: List.last(predicted),
      confidence: final_confidence,
      mean: mean_p,
      variability: std(p, mean_p),
      correctness: if(n > 0, do: Enum.count(right, & &1) / n, else: 0.0),
      p: p,
      history: predicted
    }
  end

  defp mean([]), do: 0.0
  defp mean(values), do: Enum.sum(values) / length(values)

  defp std([], _), do: 0.0

  defp std(values, m),
    do: :math.sqrt(Enum.sum(Enum.map(values, &((&1 - m) ** 2))) / length(values))

  ## Following a training without Kino

  @doc """
  Starts following the examples of `x` and `y` during training: every epoch event with
  weights (see `TrainViz.Axon.attach/2`) adds an observation; a `:start` event starts
  over. Returns a tracker for `result/2` and `stop/1`.

  Options: `:samples` (how many rows, evenly spaced; default 1000), `:run` (only follow
  this run), `:id` (the listener id).
  """
  def track(model, x, y, opts \\ []) do
    TrainViz.Args.options!(opts, ~w(samples id run)a, "TrainViz.Examples.track/4")
    x = TrainViz.Args.tensor!(x, "x")
    y = TrainViz.Args.tensor!(y, "y")
    TrainViz.Args.same_rows!(x, y)
    TrainViz.Predict.check_input!(model, x)
    {x, y, indices} = sample(x, y, Keyword.get(opts, :samples, 1000))
    labels = labels!(y)
    predict = TrainViz.Predict.build(model)
    id = Keyword.get(opts, :id, {__MODULE__, make_ref()})
    {:ok, agent} = Agent.start(fn -> [] end)

    TrainViz.listen(
      id,
      fn _measurements, meta ->
        case meta do
          %{type: :start} ->
            Agent.update(agent, fn _ -> [] end)

          %{type: :epoch, params: params} ->
            obs = predict.(params, x) |> observe(labels) |> Map.put(:epoch, Map.get(meta, :epoch))
            Agent.update(agent, &[obs | &1])

          _ ->
            :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    %Tracker{agent: agent, id: id, labels: labels, indices: indices}
  end

  @doc "The analysis so far (see `analyze/4`), with its options."
  def result(tracker, opts \\ []) do
    observations = tracker.agent |> Agent.get(& &1) |> Enum.reverse()
    analyze(observations, tracker.labels, tracker.indices, opts)
  end

  @doc "Stops following."
  def stop(tracker) do
    TrainViz.stop(tracker.id)
    Agent.stop(tracker.agent)
  end

  ## Using the result

  @doc """
  The original row indices of the examples in a category (or a list of categories), most
  telling first: by AUM for the problems, by the epoch learned for the easy ones. Use
  them with `Nx.take/2` to look at those rows, or to drop them and train again.
  """
  def indices(result, categories) do
    categories = List.wrap(categories)

    result.examples
    |> Enum.filter(&(&1.category in categories))
    |> Enum.sort_by(&{&1.aum, &1.index})
    |> Enum.map(& &1.index)
  end

  @doc """
  The examples as plain rows, for `Kino.DataTable.new/1`: one map per example, the most
  suspicious (lowest AUM) first. Pass `:category` to keep one category.
  """
  def rows(result, opts \\ []) do
    category = Keyword.get(opts, :category)

    result.examples
    |> Enum.filter(&(category == nil or &1.category == category))
    |> Enum.sort_by(&{&1.aum, &1.index})
    |> Enum.map(fn e ->
      %{
        "index" => e.index,
        "label" => e.label,
        "category" => Atom.to_string(e.category),
        "predicted" => e.predicted,
        "confidence" => round3(e.confidence),
        "aum" => round3(e.aum),
        "forgets" => e.forgets,
        "learned at" => e.learned_at
      }
    end)
  end

  defp round3(v) when is_float(v), do: Float.round(v, 3)
  defp round3(v), do: v
end
