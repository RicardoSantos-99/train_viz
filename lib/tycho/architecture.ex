defmodule Tycho.Architecture do
  @moduledoc """
  The map of a network: its layers, how they connect, the shape each one outputs and the
  parameters it holds. `Tycho.Kino.Graph` draws it for any Axon model, chained or not
  (convolutions, residual connections, attention, several inputs).

      Tycho.Architecture.from_axon(model)
      #=> %{
      #     nodes: [
      #       %{id: "1", name: "x", op: "input", ops: ["input"], parents: [], shape: [nil, 784], ...},
      #       %{id: "2", name: "dense_0", op: "dense", ops: ["dense", "relu"], parents: ["1"],
      #         shape: [nil, 128], params: [%{name: "kernel", shape: [784, 128], size: 100352}, ...],
      #         size: 100480, ...},
      #       ...
      #     ],
      #     size: 101770
      #   }

  A recurrent layer gives its sequence and its last state; when only one of them is used,
  the layer is that one, and the state it starts from is left out. An activation or a dropout right after a layer is folded into it (`ops` lists them),
  as a reader thinks of "a dense layer with relu". Shapes come from tracing the model,
  without running it: `nil` stands for a size the inputs leave open (the batch, a
  sequence length). When the model cannot be traced from its inputs' shapes, nodes
  have no `:shape`.

  `layer_stats/3` summarizes each layer's parameters at an epoch, to color the map.
  """

  if Code.ensure_loaded?(Axon) do
    @fold ~w(celu elu exp gelu hard_sigmoid hard_silu hard_tanh leaky_relu linear log_sigmoid
             log_softmax mish relu relu6 selu sigmoid silu softmax softplus softsign tanh
             dropout alpha_dropout feature_alpha_dropout spatial_dropout)a
    @recurrent ~w(lstm gru conv_lstm)a

    @doc """
    The map of an Axon model: `%{nodes: [node], size: parameters}`, nodes in the order
    Axon runs them (parents first). Each node has `:id`, `:name`, `:op` (its main
    operation), `:ops` (with the ones folded into it), `:parents`, `:shape`, `:params`
    (`[%{name, shape, size}]`), `:size` and `:layer`, the name its parameters have in the
    model state.
    """
    def from_axon(%Axon{nodes: nodes} = model) do
      named = model |> Tycho.Topology.named_nodes() |> dissolve() |> without_starts()
      {shapes, params} = trace(model)
      children = children(named)

      # A node folds into its parent when it is an activation or a dropout, its parent is
      # a layer (not an input) and nothing else reads that parent.
      host =
        Enum.reduce(named, %{}, fn n, acc ->
          case n.parents do
            [p] when n.op in @fold ->
              parent = Enum.find(named, &(&1.id == p))

              if parent.op != :input and length(Map.get(children, p, [])) == 1,
                do: Map.put(acc, n.id, Map.get(acc, p, p)),
                else: acc

            # The sequence or the state of a recurrent layer, when it is all that is used.
            [p] when n.op == :elem ->
              parent = Enum.find(named, &(&1.id == p))

              if parent.op in @recurrent and length(Map.get(children, p, [])) == 1,
                do: Map.put(acc, n.id, p),
                else: acc

            _ ->
              acc
          end
        end)

      kept = Enum.reject(named, &Map.has_key?(host, &1.id))
      folded = Enum.group_by(Map.keys(host), &host[&1])
      by_id = Map.new(named, &{&1.id, &1})

      list =
        for n <- kept do
          extra = folded |> Map.get(n.id, []) |> Enum.sort() |> Enum.map(&by_id[&1])
          last = List.last(extra) || n
          node_params = if param_names(nodes[n.id]) == [], do: nil, else: params[n.name]

          ps =
            for {pname, t} <- Tycho.Topology.tensors(node_params || %{}),
                do: %{name: pname, shape: Tuple.to_list(t.shape), size: Nx.size(t)}

          %{
            id: Integer.to_string(n.id),
            name: n.name,
            op: Atom.to_string(n.op),
            ops:
              for(%{op: op} <- [n | extra], op != :elem or n.op == :elem, do: Atom.to_string(op)),
            parents: Enum.map(n.parents, &Integer.to_string(Map.get(host, &1, &1))),
            shape: shapes[last.id],
            params: ps,
            size: Enum.sum(Enum.map(ps, & &1.size)),
            layer: if(ps == [], do: nil, else: n.name)
          }
        end

      %{nodes: list, size: Enum.sum(Enum.map(list, & &1.size))}
    end

    # The state a recurrent layer starts from (zeros, or drawn from a key) and its other
    # constants are part of it.
    defp without_starts(named) do
      children = children(named)
      ops = Map.new(named, &{&1.id, &1.op})

      starts =
        for n <- named,
            n.op in [:recurrent_state, :constant],
            readers = Map.get(children, n.id, []),
            readers != [] and Enum.all?(readers, &(ops[&1] in @recurrent)),
            into: MapSet.new(),
            do: n.id

      for n <- named,
          n.id not in starts,
          do: %{n | parents: Enum.reject(n.parents, &(&1 in starts))}
    end

    defp children(named) do
      Enum.reduce(named, %{}, fn n, acc ->
        Enum.reduce(n.parents, acc, &Map.update(&2, &1, [n.id], fn c -> [n.id | c] end))
      end)
    end

    # Axon gathers the inputs of an add or a concatenate in a container node: the map
    # draws the edges straight from those inputs.
    defp dissolve(named) do
      children = children(named)

      gone =
        for n <- named,
            n.op == :container,
            length(Map.get(children, n.id, [])) == 1,
            into: %{},
            do: {n.id, n.parents}

      resolve = fn resolve, id ->
        case gone do
          %{^id => parents} -> Enum.flat_map(parents, &resolve.(resolve, &1))
          _ -> [id]
        end
      end

      for n <- named,
          not Map.has_key?(gone, n.id),
          do: %{n | parents: Enum.flat_map(n.parents, &resolve.(resolve, &1))}
    end

    defp param_names(%{parameters: ps}) when is_list(ps), do: Enum.map(ps, & &1.name)
    defp param_names(_), do: []

    # Shapes of every node and of the parameters, from one trace of the whole model
    # (Axon's shape compiler: nothing runs). Inputs' open sizes (nil) are traced as 1 and
    # as 3: a size that changes between the two stays open.
    defp trace(%Axon{output: _, nodes: nodes} = model) do
      inputs =
        for {_, %{op_name: :input} = n} <- nodes, do: {n.name.(:input, %{}), n.opts[:shape]}

      if inputs == [] or Enum.any?(inputs, fn {_, s} -> not is_tuple(s) end) do
        {%{}, %{}}
      else
        with {:ok, a, params} <- trace(model, inputs, 1),
             {:ok, b, _} <- trace(model, inputs, 3) do
          shapes =
            Map.new(a, fn {id, s} ->
              {id, open(s, Map.get(b, id))}
            end)

          {shapes, params}
        else
          _ -> {%{}, %{}}
        end
      end
    end

    defp trace(%Axon{nodes: nodes}, inputs, fill) do
      container = Axon.container(Map.new(Map.keys(nodes), &{&1, %Axon{output: &1, nodes: nodes}}))

      Enum.find_value([{:f, 32}, {:s, 64}], {:error, :untraceable}, fn type ->
        try do
          templates =
            Map.new(inputs, fn {name, shape} ->
              dims = shape |> Tuple.to_list() |> Enum.map(&(&1 || fill)) |> List.to_tuple()
              {name, Nx.template(dims, type)}
            end)

          {init, predict} = Axon.build(container, raise_on_none: false)

          fun = fn inputs ->
            state = init.(inputs, Axon.ModelState.empty())
            {state.data, predict.(state, inputs)}
          end

          {params, outputs} = Nx.Defn.jit(fun, compiler: Axon.Defn).(templates)
          {:ok, Map.new(outputs, fn {id, out} -> {id, dims(out)} end), params}
        rescue
          _ -> nil
        end
      end)
    end

    defp dims(%Nx.Tensor{shape: s}), do: Tuple.to_list(s)
    defp dims(%Axon.None{}), do: nil
    defp dims(t) when is_tuple(t), do: t |> Tuple.to_list() |> Enum.map(&dims/1)

    defp dims(%{} = m) when not is_struct(m),
      do: Map.new(m, fn {k, v} -> {to_string(k), dims(v)} end)

    defp dims(_), do: nil

    defp open(a, b) when is_list(a) and is_list(b) and length(a) == length(b) do
      if Enum.all?(a, &is_integer/1),
        do: Enum.zip_with(a, b, fn x, y -> if x == y, do: x, else: nil end),
        else: Enum.zip_with(a, b, &open/2)
    end

    defp open(a, _), do: a
  end

  @doc """
  The map of a chain of dense layers (`Tycho.Topology`), for networks built without
  Axon.

      iex> map = Tycho.Architecture.from_topology(Tycho.Topology.new(2, [{3, :relu}, {1, :sigmoid}]))
      iex> Enum.map(map.nodes, &{&1.name, &1.ops, &1.shape, &1.size})
      [{"input", ["input"], [nil, 2], 0}, {"dense_0", ["dense", "relu"], [nil, 3], 9}, {"dense_1", ["dense", "sigmoid"], [nil, 1], 4}]
      iex> map.size
      13
  """
  def from_topology(%{input: input, layers: layers}) do
    first = %{
      id: "0",
      name: input.name,
      op: "input",
      ops: ["input"],
      parents: [],
      shape: [nil | Map.get(input, :image) || [input.units]],
      params: [],
      size: 0,
      layer: nil
    }

    {nodes, _} =
      layers
      |> Enum.with_index(1)
      |> Enum.map_reduce(input.units, fn {l, i}, fan_in ->
        ps = [
          %{name: "bias", shape: [l.units], size: l.units},
          %{name: "kernel", shape: [fan_in, l.units], size: fan_in * l.units}
        ]

        node = %{
          id: Integer.to_string(i),
          name: l.name,
          op: "dense",
          ops: if(l.activation in ["linear", nil], do: ["dense"], else: ["dense", l.activation]),
          parents: [Integer.to_string(i - 1)],
          shape: [nil, l.units],
          params: ps,
          size: fan_in * l.units + l.units,
          layer: l.name
        }

        {node, l.units}
      end)

    nodes = [first | nodes]
    %{nodes: nodes, size: Enum.sum(Enum.map(nodes, & &1.size))}
  end

  @bins 24
  @sample 50_000

  @doc """
  Statistics of each layer's parameters, from the model state's `params`
  (`%{"dense_0" => %{"kernel" => t, "bias" => t}}`): for each layer, the norm of all its
  parameters, the mean and standard deviation of its weights (the kernel, or its largest
  tensor), a histogram of them (`{lo, hi, counts}`), and, when given, the size of the
  last update relative to the weights (`previous`: the parameters at the epoch before)
  and the norm of the gradients (`gradients`, same layout as `params`). What NaN or
  infinite weights leave without a value is `nil`.

  Layers with more than #{@sample} weights are sampled with an even stride for the
  histogram, the mean and the standard deviation; norms use every weight.
  """
  def layer_stats(params, previous \\ nil, gradients \\ nil) do
    for {layer, %{} = ps} <- params,
        tensors = Tycho.Topology.tensors(ps),
        tensors != [],
        into: %{} do
      {_, main} = Enum.max_by(tensors, fn {k, t} -> {k == "kernel", Nx.size(t)} end)
      flat = sample(main)
      lo = number(Nx.reduce_min(flat))
      hi = number(Nx.reduce_max(flat))

      stats = %{
        norm: norm(Enum.map(tensors, &elem(&1, 1))),
        mean: number(Nx.mean(flat)),
        std: number(Nx.standard_deviation(flat)),
        hist: if(lo && hi, do: %{lo: lo, hi: hi, counts: histogram(flat, lo, hi)}),
        size: Enum.sum(for {_, t} <- tensors, do: Nx.size(t))
      }

      stats =
        case previous && previous[layer] do
          %{} = before ->
            before = before |> Tycho.Topology.tensors() |> Map.new()

            diffs =
              for {k, t} <- tensors,
                  b = before[k],
                  is_struct(b, Nx.Tensor),
                  b.shape == t.shape,
                  do: Nx.subtract(t, b)

            olds = for {k, _} <- tensors, b = before[k], is_struct(b, Nx.Tensor), do: b

            if diffs == [],
              do: stats,
              else: Map.put(stats, :update, ratio(norm(diffs), norm(olds)))

          _ ->
            stats
        end

      stats =
        case gradients && gradients[layer] do
          %{} = gs ->
            g = gs |> Tycho.Topology.tensors() |> Enum.map(&elem(&1, 1))
            if g == [], do: stats, else: Map.put(stats, :grad, norm(g))

          _ ->
            stats
        end

      {to_string(layer), stats}
    end
  end

  defp ratio(a, b) when is_number(a) and is_number(b) and b > 0, do: a / b
  defp ratio(_, _), do: nil

  defp norm(tensors) do
    tensors
    |> Enum.map(&(&1 |> Nx.as_type(:f32) |> Nx.pow(2) |> Nx.sum() |> Nx.to_number()))
    |> then(&if(Enum.all?(&1, fn x -> is_number(x) end), do: :math.sqrt(Enum.sum(&1))))
  end

  # nil for NaN and infinities.
  defp number(t) do
    v = Nx.to_number(t)
    if is_number(v), do: v
  end

  defp sample(t) do
    flat = t |> Nx.as_type(:f32) |> Nx.flatten()
    n = Nx.size(flat)

    if n > @sample do
      step = div(n, @sample)
      Nx.slice(flat, [0], [step * @sample], strides: [step])
    else
      flat
    end
  end

  defp histogram(flat, lo, hi) when is_number(lo) and is_number(hi) and hi > lo do
    i =
      flat
      |> Nx.subtract(lo)
      |> Nx.multiply(@bins / (hi - lo))
      |> Nx.floor()
      |> Nx.as_type(:s32)
      |> Nx.clip(0, @bins - 1)

    Nx.equal(Nx.new_axis(i, 1), Nx.iota({1, @bins}))
    |> Nx.sum(axes: [0])
    |> Nx.to_flat_list()
  end

  defp histogram(flat, _, _), do: [Nx.size(flat) | List.duplicate(0, @bins - 1)]
end
