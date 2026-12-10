defmodule Tycho.Attribution do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {Tycho.Topology, :named_nodes, 1},
              {Tycho.Topology, :from_axon, 1}
            ]}

  @moduledoc """
  Which inputs pushed one prediction: an attribution per input value, for one example
  and one class.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      explain = Tycho.Attribution.explainer(model)
      result = explain.(params, x[3..3], class: 7, method: :integrated)
      result.attribution   # the shape of the example: above 0 where it pushed toward 7

  Methods:

    * `:gradient`: `∂f/∂x`, the saliency map (Simonyan et al., 2014): how much the class
      score would change if one input moved a little. Cheap, noisy, and blind to inputs
      that matter but sit where the network is flat.
    * `:gradient_x_input`: the gradient times the input: the first-order share of each
      input in the score, relative to an input of zero.
    * `:integrated` (default): integrated gradients (Sundararajan et al., 2017): the
      gradient averaged along the straight path from a baseline to the example, times
      the difference. The attributions add up to `f(x) − f(baseline)` (*completeness*),
      which `result.check` reports, so they can be read as a split of the change in the
      score among the inputs.

  `f` is the score of the class *before* the final softmax or sigmoid (the logits), when
  the model ends with one: probabilities saturate near 0 and 1, and their gradient
  vanishes there even when the inputs matter. `output: :probabilities` uses the model's
  output as it is.

  Works with Axon models (anything `Nx.Defn.grad` can go through: dense, convolutions,
  normalization...) and `Tycho.Topology`. Not with an embedding of ids (the words of a
  text): between word 12 and word 13 there is nothing, so no gradient either, and it raises.
  There, replace one word at a time by the padding and see how much the prediction moves.

  ## Options of the explainer's function

    * `:class`: the class to explain (default: the predicted one); for a single output,
      0 or 1;
    * `:method`: as above;
    * `:baseline`: `:zeros` (default), a number, or a tensor of the example's shape. It
      should be an example with nothing to say: a black image is one, and so are zeros when
      the features are standardized, but nobody has an age and an income of 0. For features
      in their own units, give the mean of each (`Nx.mean(x, axes: [0])`);
    * `:steps`: points along the path for `:integrated` (default 32).

  ## Result

  `%{attribution, class, method, score, baseline_score, check, probabilities}`:
  `attribution` has the shape of the example (without the batch axis), `score` and
  `baseline_score` are `f(x)` and `f(baseline)`, `check` is the sum of the attributions
  for `:integrated` (close to `score − baseline_score`; `nil` otherwise), and
  `probabilities` is the model's prediction for the example.
  """

  alias Tycho.Predict

  @squash [:softmax, :sigmoid, :log_softmax, :hard_sigmoid]

  @doc """
  `fn params, example, opts -> result end` for `model` (see the moduledoc). `example` is
  one row with its batch axis (`x[i..i]`). Options: `output: :logits` (default) or
  `:probabilities`.

  `model` can also be a function, `fn params, x -> scores end`, of what Nx can derive
  (`Axon.predict/3` is). What it returns is what is explained, so have it return scores
  rather than probabilities, with `-infinity` for an answer that is not allowed. A function
  that takes the index of each row, `fn params, x, rows -> scores end`, needs `row: i` among
  the options of each call.
  """
  def explainer(model, opts \\ []) do
    differentiable!(model)
    compiled = compiled(model, Keyword.get(opts, :output, :logits))

    prepare =
      if is_struct(model, Axon), do: &Predict.model_state/1, else: &Tycho.Landscape.data/1

    fn params, example, opts ->
      params = prepare.(params)
      x = Nx.as_type(example, :f32)
      {score, gradient, probabilities} = compiled.(opts[:row])
      probs = params |> probabilities.(x) |> Nx.to_flat_list()
      own = score.(params, x)
      single = Nx.axis_size(own, 1) == 1

      class =
        case Keyword.get(opts, :class) do
          nil -> probs |> Enum.with_index() |> Enum.max_by(&elem(&1, 0)) |> elem(1)
          c -> c
        end

      # A single output is the score of class 1; class 0 is its opposite.
      {column, sign} = if single, do: {0, if(class == 0, do: -1.0, else: 1.0)}, else: {class, 1.0}
      onehot = Nx.multiply(Nx.equal(Nx.iota({1, Nx.axis_size(own, 1)}), column), sign)
      method = Keyword.get(opts, :method, :integrated)
      base = baseline(x, Keyword.get(opts, :baseline, :zeros))
      value = fn t -> t |> chosen(onehot) |> Nx.sum() end

      {attribution, check} =
        case method do
          :gradient ->
            {gradient.(params, x, onehot), nil}

          :gradient_x_input ->
            {Nx.multiply(gradient.(params, x, onehot), x), nil}

          :integrated ->
            steps = Keyword.get(opts, :steps, 32)
            # Midpoints of `steps` equal segments of the path: one batch, one gradient.
            alphas = Nx.divide(Nx.add(Nx.iota({steps}), 0.5), steps)
            shape = Tuple.duplicate(1, Nx.rank(x) - 1)
            alphas = Nx.reshape(alphas, Tuple.insert_at(shape, 0, steps))
            path = Nx.add(base, Nx.multiply(alphas, Nx.subtract(x, base)))
            grads = gradient.(params, path, onehot)
            average = Nx.mean(grads, axes: [0], keep_axes: true)
            ig = Nx.multiply(average, Nx.subtract(x, base))
            {ig, ig |> Nx.sum() |> Nx.to_number()}

          other ->
            raise ArgumentError,
                  "unknown method #{inspect(other)}, use :gradient, :gradient_x_input or :integrated"
        end

      %{
        attribution: Nx.squeeze(attribution, axes: [0]),
        class: class,
        method: method,
        score: own |> value.() |> Nx.to_number(),
        baseline_score: params |> score.(base) |> value.() |> Nx.to_number(),
        check: check,
        probabilities: probs
      }
    end
  end

  defp differentiable!(%{__struct__: Axon, nodes: nodes}) do
    if Enum.any?(nodes, fn {_id, node} -> node.op_name == :embedding end) do
      raise ArgumentError,
            "this model looks its input up in an embedding: x holds ids, and the gradient by " <>
              "an id does not exist. To see which ones a prediction depends on, replace one at " <>
              "a time by the padding id and predict again"
    end
  end

  defp differentiable!(_), do: :ok

  # ∂/∂x of Σ (scores(x) · onehot), summed over the batch: each row's own gradient.
  defp gradient(scores, params, x, onehot) do
    Nx.Defn.grad(x, fn x -> params |> scores.(x) |> chosen(onehot) |> Nx.sum() end)
  end

  # The score explained, the others left out: one of them may be infinite (an answer that
  # is not allowed), and infinity times 0 is not 0.
  defp chosen(t, onehot) do
    asked = onehot |> Nx.not_equal(0) |> Nx.broadcast(Nx.shape(t))
    Nx.select(asked, t, 0.0) |> Nx.multiply(onehot)
  end

  # `fn row -> {score, gradient, probabilities} end`. Compiled once, but for a function that
  # asks for the index of the row: it looks things up with it (what is allowed there), which
  # Nx does with a tensor at hand and not with a symbol of what is being compiled, as any
  # tensor made here would be without saying its backend.
  defp compiled(fun, _output) when is_function(fun, 3) do
    raw = Predict.raw(fun)

    fn
      nil ->
        raise ArgumentError, "the function takes the index of the row: say it with row:"

      row ->
        at = fn params, x ->
          rows = List.duplicate(row, Nx.axis_size(x, 0))
          raw.(params, x, Nx.tensor(rows, type: :s64, backend: Nx.BinaryBackend))
        end

        compiled(at, :logits).(row)
    end
  end

  defp compiled(model, output) do
    scores = scores(model, output)

    parts =
      {Nx.Defn.jit(fn params, x -> scores.(params, x) end),
       Nx.Defn.jit(&gradient(scores, &1, &2, &3)), Predict.build(model)}

    fn _row -> parts end
  end

  defp baseline(x, :zeros), do: Nx.broadcast(0.0, Nx.shape(x))
  defp baseline(x, n) when is_number(n), do: Nx.broadcast(n * 1.0, Nx.shape(x))

  defp baseline(x, %Nx.Tensor{} = t) do
    t = Nx.as_type(t, :f32)
    t = if Nx.rank(t) == Nx.rank(x) - 1, do: Nx.new_axis(t, 0), else: t
    Nx.broadcast(t, Nx.shape(x))
  end

  @doc false
  # Returns `fn params, x -> scores end`, traceable by Nx.Defn. With `output: :logits`
  # the scores are taken before a final softmax or sigmoid.
  def scores(fun, _output) when is_function(fun, 2),
    do: fn params, x -> params |> fun.(x) |> flat() end

  def scores(%{input: %{units: _}, layers: layers} = topology, output) do
    last = List.last(layers)

    topology =
      if output == :logits and last.activation in ~w(softmax sigmoid),
        do: %{topology | layers: List.replace_at(layers, -1, %{last | activation: "linear"})},
        else: topology

    fn params, x -> topology |> Tycho.Topology.forward(params, x) |> List.last() end
  end

  def scores(%{__struct__: Axon} = model, output) do
    model = if output == :logits, do: logits(model), else: model
    {_init, predict} = Axon.build(model, mode: :inference)

    fn params, x -> params |> predict.(x) |> flat() end
  end

  defp flat(out), do: Nx.reshape(out, {Nx.axis_size(out, 0), :auto})

  # The node before a final squashing activation (a separate node in Axon, also when
  # given as `activation:` to a layer).
  defp logits(%{__struct__: Axon, output: id, nodes: nodes} = model) do
    case nodes[id] do
      %{op_name: op, parent: [parent]} when op in @squash -> %{model | output: parent}
      _ -> model
    end
  end
end
