defmodule TrainViz.Genetic do
  @moduledoc """
  Emitter for genetic algorithms and neuroevolution.

  The algorithm is yours: selection, crossover and mutation live in your code. On every
  generation, call `generation/3` with the population's fitness:

      TrainViz.Genetic.generation(g, fitness,
        population: population,
        topology: model,
        run: "xor"
      )

  It emits three events, so every widget works unchanged:

    * `type: :generation` — the fitness of every individual and the population's
      diversity, for `TrainViz.Kino.Generations`;
    * `type: :step` (with `step` = generation) — `"best"`, `"mean"` and `"worst"`, for
      `TrainViz.Kino.curves/1` and `TrainViz.Kino.Compare`;
    * `type: :epoch` (with `epoch` = generation) — the weights of the best individual, for
      `TrainViz.Kino.Graph`, `Decision`, `Confusion` and `Histograms`. Only when there is
      a `:topology` and a genome (`:best` or `:population`).

  ## Genome

  In neuroevolution an individual is a vector of weights. `size/1` tells how many genes
  the network needs, `to_params/2` turns a genome into the network parameters (with
  Axon's names) and `predict/3` runs the whole population at once. Genes are laid out
  layer by layer: the `{inputs, units}` kernel row by row, then the bias.

  The topology can be an Axon model or `TrainViz.Topology.new/2`.
  """

  alias TrainViz.Topology

  @doc "How many genes (weights and biases) the network has."
  def size(topology) do
    topology
    |> Topology.from()
    |> shapes()
    |> Enum.reduce(0, fn {_, i, u, _}, acc -> acc + i * u + u end)
  end

  @doc """
  Turns a genome (a `{genes}` tensor or a list) into the network parameters:
  `%{"dense_0" => %{"kernel" => ..., "bias" => ...}, ...}`.
  """
  def to_params(genome, topology) do
    genome = Nx.as_type(Nx.tensor(genome), :f32)
    topology = Topology.from(topology)
    expected = size(topology)

    unless Nx.shape(genome) == {expected} do
      raise ArgumentError,
            "the genome must have shape {#{expected}} for this network, got: #{inspect(Nx.shape(genome))}"
    end

    topology
    |> shapes()
    |> Enum.map_reduce(0, fn {name, i, u, _}, start ->
      kernel = genome |> Nx.slice([start], [i * u]) |> Nx.reshape({i, u})
      bias = Nx.slice(genome, [start + i * u], [u])
      {{name, %{"kernel" => kernel, "bias" => bias}}, start + i * u + u}
    end)
    |> elem(0)
    |> Map.new()
  end

  @doc """
  The network output for every individual: `population` is `{individuals, genes}`, `x` is
  `{samples, inputs}` and the result is `{individuals, samples, outputs}`.
  """
  def predict(population, topology, x) do
    topology = Topology.from(topology)
    {p, g} = Nx.shape(population)
    expected = size(topology)

    if g != expected do
      raise ArgumentError, "the population must have #{expected} genes per individual, got: #{g}"
    end

    {n, _} = Nx.shape(x)
    h = Nx.broadcast(Nx.as_type(x, :f32), {p, n, topology.input.units})

    topology
    |> shapes()
    |> Enum.reduce({h, 0}, fn {_, i, u, activation}, {h, start} ->
      w = population |> Nx.slice_along_axis(start, i * u, axis: 1) |> Nx.reshape({p, i, u})
      b = population |> Nx.slice_along_axis(start + i * u, u, axis: 1) |> Nx.reshape({p, 1, u})
      z = h |> Nx.dot([2], [0], w, [1], [0]) |> Nx.add(b)
      {activate(z, activation), start + i * u + u}
    end)
    |> elem(0)
  end

  @doc """
  Emits the events of one generation. `fitness` is an `{individuals}` tensor or a list;
  higher is better.

  Options:
    * `:population` — an `{individuals, genes}` tensor: gives the diversity (mean standard
      deviation of the genes) and, together with `:topology`, the best individual's weights;
    * `:best` — the genome to show in the network widgets (default: the fittest one);
    * `:topology` — an Axon model or `TrainViz.Topology.new/2`;
    * `:metrics` — other metrics of the generation, e.g. `%{"best accuracy" => 0.9}`;
    * `:run`, `:hyperparams` — as in `TrainViz.Axon.attach/2`.
  """
  def generation(n, fitness, opts \\ []) when is_integer(n) do
    fit =
      case fitness do
        %Nx.Tensor{} = t -> t |> Nx.as_type(:f64) |> Nx.flatten()
        list -> list |> Nx.tensor(type: :f64) |> Nx.flatten()
      end

    list = Nx.to_flat_list(fit)
    if list == [], do: raise(ArgumentError, "the population is empty")

    population = opts[:population]

    if population && elem(Nx.shape(population), 0) != length(list) do
      raise ArgumentError,
            "the population has #{elem(Nx.shape(population), 0)} individuals but there are #{length(list)} fitness values"
    end

    measurements =
      Map.merge(
        %{
          "best" => Enum.max(list),
          "mean" => Enum.sum(list) / length(list),
          "worst" => Enum.min(list)
        },
        TrainViz.to_numbers(Map.new(Keyword.get(opts, :metrics, %{})))
      )

    base = %{
      run: Keyword.get(opts, :run),
      hyperparams: Map.new(Keyword.get(opts, :hyperparams, %{}))
    }

    TrainViz.emit(
      measurements,
      Map.merge(base, %{
        type: :generation,
        generation: n,
        fitness: list,
        diversity: population && diversity(population)
      })
    )

    TrainViz.emit(measurements, Map.merge(base, %{type: :step, step: n, epoch: n}))

    best =
      Keyword.get_lazy(opts, :best, fn ->
        population && population[Nx.to_number(Nx.argmax(fit))]
      end)

    with %{} = topology <- opts[:topology] && Topology.from(opts[:topology]),
         %Nx.Tensor{} = genome <- best && Nx.tensor(best) do
      params = genome |> to_params(topology) |> copy()
      TrainViz.emit(measurements, Map.merge(base, %{type: :epoch, epoch: n, params: params}))
    end

    :ok
  end

  @doc "Population diversity: the standard deviation of each gene, averaged."
  def diversity(population) do
    population
    |> Nx.as_type(:f32)
    |> Nx.standard_deviation(axes: [0])
    |> Nx.mean()
    |> Nx.to_number()
  end

  defp shapes(%{input: %{units: n}, layers: layers}) do
    layers
    |> Enum.map_reduce(n, fn l, inputs -> {{l.name, inputs, l.units, l.activation}, l.units} end)
    |> elem(0)
  end

  defp activate(z, "linear"), do: z
  defp activate(z, "tanh"), do: Nx.tanh(z)
  defp activate(z, "sigmoid"), do: Nx.sigmoid(z)
  defp activate(z, "relu"), do: Nx.max(z, 0)
  defp activate(z, "leaky_relu"), do: Nx.select(Nx.greater(z, 0), z, Nx.multiply(z, 0.01))

  defp activate(z, "softmax") do
    e = Nx.exp(Nx.subtract(z, Nx.reduce_max(z, axes: [-1], keep_axes: true)))
    Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
  end

  defp activate(z, name) do
    if Code.ensure_loaded?(Axon.Activations) do
      apply(Axon.Activations, String.to_existing_atom(name), [z])
    else
      raise ArgumentError, "activation #{name} requires Axon to be installed"
    end
  end

  defp copy(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)
  defp copy(%{} = m), do: Map.new(m, fn {k, v} -> {k, copy(v)} end)
end
