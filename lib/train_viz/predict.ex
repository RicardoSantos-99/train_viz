defmodule TrainViz.Predict do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {TrainViz.Topology, :named_nodes, 1},
              {TrainViz.Topology, :from_axon, 1}
            ]}

  @moduledoc false
  # Turns a model into `fn params, x -> probabilities end`, computed with Nx on the server,
  # so widgets work with any Axon model (convolutions, dropout, normalization...) and do
  # not ship the weights to the browser.
  #
  # The result is always `{samples, classes}` with rows that sum to 1: a single output is
  # read as P(class 1) (sigmoid applied if it is not already in [0, 1]); several outputs
  # get a softmax unless they already are probabilities.

  @batch 1024

  def build(model) do
    raw = raw(model)
    kind = output_kind(model)

    fn params, x ->
      x
      |> batched(&raw.(params, &1))
      |> probabilities(kind)
    end
  end

  # Whether the model already outputs probabilities (:probs), scores to be squashed
  # (:logits) or we cannot tell (:auto, decided by the values).
  @probs ~w(sigmoid hard_sigmoid softmax)

  defp output_kind(%{layers: layers}),
    do: if(List.last(layers).activation in @probs, do: :probs, else: :logits)

  defp output_kind(%{__struct__: Axon, output: id, nodes: nodes}) do
    case nodes[id] do
      %{op_name: op} when op in [:sigmoid, :hard_sigmoid, :softmax] -> :probs
      %{op_name: op} when op in [:dense, :linear, :bias, :conv] -> :logits
      _ -> :auto
    end
  end

  defp output_kind(_), do: :auto

  @doc false
  # Raises if `x` does not fit the model's input (ignoring the batch axis).
  def check_input!(%{input: %{units: n}}, x) do
    unless match?({_, ^n}, Nx.shape(x)),
      do: raise(ArgumentError, "x must have shape {samples, #{n}}, got: #{inspect(Nx.shape(x))}")

    :ok
  end

  def check_input!(model, x) do
    with true <- Code.ensure_loaded?(Axon) and is_struct(model, Axon),
         [{_name, shape}] when is_tuple(shape) <- Map.to_list(Axon.get_inputs(model)),
         expected = shape |> Tuple.to_list() |> tl(),
         false <- Enum.any?(expected, &is_nil/1) do
      actual = x |> Nx.shape() |> Tuple.to_list() |> tl()

      if actual != expected do
        raise ArgumentError,
              "x must have shape #{inspect(List.to_tuple([:samples | expected]))}, got: #{inspect(Nx.shape(x))}"
      end

      :ok
    else
      _ -> :ok
    end
  end

  @doc false
  # fn params, x -> the model's raw output end
  def raw(%{input: %{units: _}, layers: _} = topology) do
    fn params, x -> topology |> TrainViz.Topology.forward(params, x) |> List.last() end
  end

  def raw(model) do
    if Code.ensure_loaded?(Axon) and is_struct(model, Axon) do
      {_init, predict} = Axon.build(model, mode: :inference)
      axon = fn params, x -> predict.(model_state(params), x) end

      # A chain of dense layers on the binary backend: the same computation through
      # TrainViz.Topology, whose products are several times faster there.
      case dense_chain(model) do
        nil ->
          axon

        topology ->
          fn params, x ->
            if TrainViz.Linalg.binary?(x) do
              topology |> TrainViz.Topology.forward(data(params), x) |> List.last()
            else
              axon.(params, x)
            end
          end
      end
    else
      raise ArgumentError, "expected an Axon model or a topology, got: #{inspect(model)}"
    end
  end

  defp dense_chain(model) do
    TrainViz.Topology.from_axon(model)
  rescue
    _ -> nil
  end

  defp data(%{__struct__: Axon.ModelState, data: data}), do: data
  defp data(params), do: params

  @doc false
  def model_state(%{__struct__: Axon.ModelState} = state), do: state

  def model_state(params) do
    if function_exported?(Axon.ModelState, :new, 1),
      do: apply(Axon.ModelState, :new, [params]),
      else: params
  end

  @doc false
  def batched(x, fun) do
    n = Nx.axis_size(x, 0)

    if n <= @batch do
      fun.(x)
    else
      x
      |> Nx.to_batched(@batch, leftover: :repeat)
      |> Enum.map(fun)
      |> Nx.concatenate()
      |> Nx.slice_along_axis(0, n)
    end
  end

  @doc false
  def probabilities(out, kind \\ :auto) do
    out = out |> Nx.as_type(:f32) |> Nx.reshape({Nx.axis_size(out, 0), :auto})

    case Nx.axis_size(out, 1) do
      1 ->
        p = if probs?(kind, out, false), do: out, else: Nx.sigmoid(out)
        Nx.concatenate([Nx.subtract(1, p), p], axis: 1)

      _ ->
        if probs?(kind, out, true), do: out, else: TrainViz.Topology.activate(out, "softmax")
    end
  end

  defp probs?(:probs, _, _), do: true
  defp probs?(:logits, _, _), do: false
  defp probs?(:auto, out, false), do: in_unit?(out)

  defp probs?(:auto, out, true),
    do:
      in_unit?(out) and Nx.to_number(Nx.all_close(Nx.sum(out, axes: [1]), 1.0, atol: 1.0e-3)) == 1

  defp in_unit?(t),
    do: Nx.to_number(Nx.reduce_min(t)) >= 0 and Nx.to_number(Nx.reduce_max(t)) <= 1
end
