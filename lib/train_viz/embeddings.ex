defmodule TrainViz.Embeddings do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {TrainViz.Topology, :named_nodes, 1},
              {TrainViz.Topology, :from_axon, 1}
            ]}

  @moduledoc """
  What each layer does with the data: the activations of a layer for a sample of inputs,
  projected to 2D or 3D with PCA, epoch by epoch. At the start the classes are mixed in
  every layer; as the network learns, the layers pull them apart, the later ones more.

      fun = TrainViz.Embeddings.activations(model, ["tanh_0", "tanh_1"])
      acts = fun.(params, x)                         # %{"tanh_0" => {n, units}, ...}
      frame = TrainViz.Embeddings.frame(acts, TrainViz.Embeddings.labels(y))

  `TrainViz.Kino.Embeddings` does this on every epoch and draws it; this module is the
  computation.

  Each frame is a PCA of that epoch's activations, turned to match the previous frame
  (orthogonal Procrustes) so the points move smoothly instead of flipping, and scaled to
  a fixed size: what changes is the shape of the cloud, not its scale. With each frame
  comes the share of the layer's variance carried by the components shown and how well
  a straight cut separates the classes in that layer (`linear/2`).
  """

  alias TrainViz.{Linalg, PCA, Predict, Topology}

  # Layers that give the same values as their input at inference time.
  @same ~w(dropout alpha_dropout feature_alpha_dropout)a
  @activations ~w(celu elu exp gelu hard_sigmoid hard_silu hard_tanh leaky_relu linear
                  log_sigmoid log_softmax mish relu relu6 selu sigmoid silu softmax softplus
                  softsign tanh)a

  @doc """
  The layers worth projecting, in order: `[%{name, units, dims, op, output}]`, the input
  first (named `"input"`); `dims` is the shape of one example's output (`[units]` for a
  dense layer, `[h, w, channels]` for a convolution). Left out: layers with a single unit, dropout (the same as its input when
  predicting) and a layer whose only use is an activation right after it (the activation
  is shown instead). `x` gives the input shape.
  """
  def layers(model, x) do
    input = %{name: "input", units: units(x), dims: dims(x), op: :input, output: false}
    [input | hidden(model, x)] |> Enum.filter(&(&1.units >= 2))
  end

  defp hidden(%{input: _, layers: layers}, _x) do
    last = length(layers) - 1

    for {%{name: name, units: units, activation: activation}, i} <- Enum.with_index(layers),
        do: %{
          name: name,
          units: units,
          dims: [units],
          op: String.to_atom(activation),
          output: i == last
        }
  end

  defp hidden(model, x) do
    nodes = Topology.named_nodes(model)

    children =
      Enum.reduce(nodes, %{}, fn n, acc ->
        Enum.reduce(n.parents, acc, &Map.update(&2, &1, [n], fn l -> [n | l] end))
      end)

    candidates =
      Enum.reject(nodes, fn n ->
        n.op == :input or n.op in @same or
          match?([%{op: op}] when op in @activations, children[n.id])
      end)

    template = Nx.template(put_elem(Nx.shape(x), 0, 1), Nx.type(x))
    shapes = model |> container(candidates) |> Axon.get_output_shape(template)

    for n <- candidates,
        do: %{
          name: n.name,
          units: units(shapes[n.name]),
          dims: dims(shapes[n.name]),
          op: n.op,
          output: n.id == model.output
        }
  end

  defp units(%Nx.Tensor{} = t), do: units(Nx.shape(t))
  defp units(shape), do: shape |> Tuple.delete_at(0) |> Tuple.product()

  defp dims(%Nx.Tensor{} = t), do: dims(Nx.shape(t))
  defp dims(shape), do: shape |> Tuple.delete_at(0) |> Tuple.to_list()

  defp container(model, nodes),
    do: Axon.container(Map.new(nodes, &{&1.name, %{model | output: &1.id}}))

  @doc """
  `fn params, x -> %{layer => activations} end` for the given layer names (as in
  `layers/2`); each tensor is `{samples, units}`.
  """
  def activations(%{input: _, layers: layers} = topology, names) do
    fn params, x ->
      outputs = topology |> Topology.forward(params, x) |> Enum.zip(layers)
      by_name = Map.new(outputs, fn {t, %{name: name}} -> {name, t} end)
      by_name |> Map.put("input", x) |> Map.take(names) |> Map.new(fn {k, t} -> {k, flat(t)} end)
    end
  end

  def activations(model, names) do
    outputs = outputs(model, names)
    fn params, x -> params |> outputs.(x) |> Map.new(fn {k, t} -> {k, flat(t)} end) end
  end

  @doc false
  # As activations/2 for an Axon model, with each output in its own shape.
  def outputs(model, names) do
    nodes = model |> Topology.named_nodes() |> Enum.filter(&(&1.name in names))

    inner =
      if nodes == [],
        do: nil,
        else: elem(Axon.build(container(model, nodes), mode: :inference), 1)

    input? = "input" in names

    fn params, x ->
      outputs = if inner, do: inner.(Predict.model_state(params), x), else: %{}
      if input?, do: Map.put(outputs, "input", x), else: outputs
    end
  end

  defp flat(t), do: t |> Nx.as_type(:f32) |> Nx.reshape({Nx.axis_size(t, 0), :auto})

  @doc """
  How points are colored: `{:classes, [index]}` for one-hot or integer labels (up to 20
  distinct), `{:values, [number]}` otherwise.
  """
  def labels(%Nx.Tensor{shape: {_, k}} = y) when k > 1,
    do: {:classes, y |> Nx.argmax(axis: 1) |> Nx.to_list()}

  def labels(%Nx.Tensor{} = y) do
    values = y |> Nx.flatten() |> Nx.to_list()

    if Enum.all?(values, &(&1 == round(&1))) and length(Enum.uniq(values)) <= 20,
      do: {:classes, Enum.map(values, &round/1)},
      else: {:values, Enum.map(values, &(&1 * 1.0))}
  end

  @doc """
  One frame: for each layer, the 2D and 3D projections (`p2`, `p3`, aligned with the
  same layer in `previous`), the share of variance they carry (`explained2`,
  `explained3`) and `linear` (see `linear/2`).
  """
  def frame(activations, labels, previous \\ %{}) do
    Map.new(activations, fn {name, acts} ->
      {scores, explained} = PCA.fit(acts, 3)
      before = Map.get(previous || %{}, name, %{})
      p2 = scores[[.., 0..1]] |> PCA.normalize() |> PCA.align(before[:p2])
      p3 = scores |> PCA.normalize() |> PCA.align(before[:p3])

      {name,
       %{
         p2: p2,
         p3: p3,
         explained2: Enum.sum(Enum.take(explained, 2)),
         explained3: Enum.sum(explained),
         linear: linear(acts, labels)
       }}
    end)
  end

  @doc """
  How well a straight cut separates the classes in this layer: the accuracy of a linear
  classifier (ridge least squares on the standardized activations) trained on the same
  samples. For continuous targets, the R² of a linear fit. This is what a layer is for:
  the input of a spiral is not linearly separable, the last hidden layer must be, since
  the output layer is linear on top of it.

  Layers wider than #{128} units are first reduced by a fixed random projection (a very
  sparse one, Li et al., 2006), so the probe cannot simply memorize the samples.
  """
  def linear(acts, {:classes, classes}) do
    ids = classes |> Enum.uniq() |> Enum.sort()
    index = ids |> Enum.with_index() |> Map.new()

    targets =
      Nx.equal(
        Nx.new_axis(Nx.tensor(Enum.map(classes, &index[&1])), 1),
        Nx.iota({1, length(ids)})
      )

    predicted = acts |> ridge(Nx.as_type(targets, :f32)) |> Nx.argmax(axis: 1)
    predicted |> Nx.equal(Nx.tensor(Enum.map(classes, &index[&1]))) |> Nx.mean() |> Nx.to_number()
  end

  def linear(acts, {:values, values}) do
    y = values |> Nx.tensor(type: :f32) |> Nx.new_axis(1)
    predicted = ridge(acts, y)
    total = y |> Nx.subtract(Nx.mean(y)) |> Nx.pow(2) |> Nx.sum() |> Nx.to_number()
    residual = y |> Nx.subtract(predicted) |> Nx.pow(2) |> Nx.sum() |> Nx.to_number()
    if total > 0, do: max(1 - residual / total, 0.0), else: 0.0
  end

  @wide 128

  defp ridge(acts, targets) do
    n = Nx.axis_size(acts, 0)
    a = acts |> Nx.as_type(:f32) |> standardize() |> narrow()
    a = Nx.concatenate([a, Nx.broadcast(1.0, {n, 1})], axis: 1)
    m = Nx.axis_size(a, 1)
    # A little ridge, never on the bias (the last column).
    penalty = Nx.multiply(1.0e-3 * n, Nx.select(Nx.equal(Nx.iota({m}), m - 1), 0.0, 1.0))

    gram =
      a
      |> Linalg.tdot(a)
      |> Nx.add(Nx.make_diagonal(penalty))
      |> Nx.add(Nx.multiply(1.0e-6, Nx.eye(m)))

    rhs = Linalg.tdot(a, targets)
    w = solve(Nx.to_list(gram), Nx.to_list(rhs))
    Linalg.dot(a, Nx.tensor(w, type: :f32))
  end

  defp standardize(a) do
    centered = Nx.subtract(a, Nx.mean(a, axes: [0]))
    sd = centered |> Nx.pow(2) |> Nx.mean(axes: [0]) |> Nx.sqrt()
    Nx.divide(centered, Nx.select(Nx.greater(sd, 1.0e-8), sd, 1.0))
  end

  defp narrow(a) do
    d = Nx.axis_size(a, 1)
    if d <= @wide, do: a, else: project(a, projection(d))
  end

  # A very sparse random projection (Li, Hastie and Church, 2006): each of the @wide
  # outputs sums about √d inputs with random signs. It keeps distances like a dense
  # Gaussian projection, at a √d-th of the cost on the binary backend. Fixed for a given
  # width (so frames compare), built once and kept.
  defp projection(d) do
    key = {__MODULE__, :projection, d}

    case :persistent_term.get(key, nil) do
      nil ->
        s = :math.sqrt(d)
        scale = :math.sqrt(s / d)
        state = :rand.seed_s(:exsss, {11, d, 2006})

        {columns, _} =
          Enum.map_reduce(1..@wide, state, fn _, state ->
            {picked, state} =
              Enum.reduce(0..(d - 1), {[], state}, fn i, {acc, state} ->
                {u, state} = :rand.uniform_s(state)

                cond do
                  u < 0.5 / s -> {[{i, scale} | acc], state}
                  u < 1 / s -> {[{i, -scale} | acc], state}
                  true -> {acc, state}
                end
              end)

            {Enum.reverse(picked), state}
          end)

        dense =
          Nx.tensor(
            for(
              col <- columns,
              do:
                Enum.reduce(col, List.duplicate(0.0, d), fn {i, w}, l ->
                  List.replace_at(l, i, w)
                end)
            ),
            type: :f32
          )
          |> Nx.transpose()

        projection = %{columns: columns, dense: dense}
        :persistent_term.put(key, projection)
        projection

      projection ->
        projection
    end
  end

  defp project(a, %{columns: columns, dense: dense} = projection) do
    project(a, columns, dense, Linalg.binary?(a))
  rescue
    # Non-finite values come out of Nx.to_list/1 as atoms.
    ArithmeticError -> Nx.dot(a, Nx.backend_copy(projection.dense, Nx.default_backend()))
  end

  defp project(a, columns, dense, binary?) do
    if binary? do
      a
      |> Nx.to_list()
      |> Enum.map(fn row ->
        row = List.to_tuple(row)

        for col <- columns,
            do: Enum.reduce(col, 0.0, fn {i, w}, acc -> acc + w * elem(row, i) end)
      end)
      |> Nx.tensor(type: :f32)
    else
      Nx.dot(a, Nx.backend_copy(dense, Nx.default_backend()))
    end
  end

  # Solves G·W = B for a symmetric positive definite G (Cholesky), as lists of rows.
  defp solve(g, b) do
    l = cholesky(g)
    lt = l |> Enum.zip() |> Enum.map(&Tuple.to_list/1)
    columns = b |> Enum.zip() |> Enum.map(&Tuple.to_list/1)

    columns
    |> Enum.map(fn col -> col |> forward(l) |> Enum.reverse() |> forward_upper(lt) end)
    |> Enum.zip()
    |> Enum.map(&Tuple.to_list/1)
  end

  defp cholesky(g) do
    g
    |> Enum.with_index()
    |> Enum.reduce([], fn {row, i}, done ->
      # done: the rows of L so far, in order; build row i.
      li =
        Enum.reduce(0..i, [], fn j, acc ->
          prefix = Enum.reverse(acc)
          gij = Enum.at(row, j)

          if j == i do
            sum = Enum.reduce(prefix, 0.0, &(&1 * &1 + &2))
            [:math.sqrt(max(gij - sum, 1.0e-12)) | acc]
          else
            lj = Enum.at(done, j)
            sum = prefix |> Enum.zip(lj) |> Enum.reduce(0.0, fn {x, y}, s -> s + x * y end)
            [(gij - sum) / List.last(lj) | acc]
          end
        end)
        |> Enum.reverse()

      done ++ [li]
    end)
    |> Enum.map(fn row -> row ++ List.duplicate(0.0, length(g) - length(row)) end)
  end

  # L·z = b, L lower triangular.
  defp forward(b, l) do
    l
    |> Enum.zip(b)
    |> Enum.with_index()
    |> Enum.reduce([], fn {{row, bi}, i}, z ->
      zs = Enum.reverse(z)
      sum = row |> Enum.take(i) |> Enum.zip(zs) |> Enum.reduce(0.0, fn {x, y}, s -> s + x * y end)
      [(bi - sum) / Enum.at(row, i) | z]
    end)
    |> Enum.reverse()
  end

  # Lᵀ·w = z, solved from the last row up; `z` comes reversed.
  defp forward_upper(z_reversed, lt) do
    n = length(lt)

    lt
    |> Enum.reverse()
    |> Enum.zip(z_reversed)
    |> Enum.with_index()
    |> Enum.reduce([], fn {{row, zi}, k}, w ->
      i = n - 1 - k
      tail = Enum.drop(row, i + 1)
      sum = tail |> Enum.zip(w) |> Enum.reduce(0.0, fn {x, y}, s -> s + x * y end)
      [(zi - sum) / Enum.at(row, i) | w]
    end)
  end
end
