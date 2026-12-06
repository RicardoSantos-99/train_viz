if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Graph do
    @moduledoc """
    The network as a graph, updated every epoch.

    Pass the Axon model and the graph is built right away, even before training:

        TrainViz.Kino.Graph.new(model, samples: x, labels: y)

    There are two ways to look at the network:

      * **weights** — edge: color = sign of the weight (blue +, red −), width = |weight|;
        node: color = bias.
      * **activations** (needs the model, to know each layer's activation) — pick an
        input (sliders or "random sample") and the widget computes the forward pass with
        the weights of the epoch shown. Node: color = activation (amber +, purple −) and a
        ring on the most activated neurons. Edge: the signal going through it,
        `weight × source activation`.

    The epoch slider goes back to any epoch already seen; "live" jumps back to the end.

    Options:
      * `:inputs`, `:outputs` — names of the input and output nodes, for example
        `inputs: ["obstacle distance", "speed"], outputs: ["jump", "duck"]`.
        In activations mode the output chosen by the network is highlighted: the largest
        one or, with a sigmoid, every one above 0.5;
      * `:samples` — an `{n, inputs}` tensor to draw inputs from (up to 1000 rows);
      * `:labels` — the right answers for those samples, to compare with the output. With
        several outputs, use the class index (shown with its name from `:outputs`);
      * `:activations` — how to show the activation above each layer: `:plot` (default, a
        small plot of the function), `:name` (a label with its name), `:both` or `false`;
      * `:thickness` — maximum edge width, in px (default `3`);
      * `:edges` — where edges end: at the node's `:center` (default) or at its `:border`;
      * `:shape` — neuron shape: `:circle` (default) or `:square`;
      * `:heatmaps` — `true` paints each neuron with a heatmap: for every point of the
        input plane, how much that neuron activates (needs the model). Looks best with
        `shape: :square`. In activations mode a white dot marks the current input;
      * `:axes` — which two inputs make the map's plane (default `{0, 1}`); the others
        stay fixed at the sliders' values;
      * `:resolution` — map pixels per side (default 24, from 8 to 64);
      * `:range` — `{min, max}` of the input sliders when there are no samples (default `{-1, 1}`);
      * `:layers` — explicit layer order, when there is no model;
      * `:run` — only listen to the training attached with this same `run:`;
      * `:id` — listener id (default `:train_viz_graph`).

    Without a model, dense layers come from the events themselves, in natural name order
    (`dense_2` before `dense_10`), and only weights mode is available.
    """

    use Kino.JS
    use Kino.JS.Live

    @max_samples 1000

    def new(model_or_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(model, opts) do
      TrainViz.Args.options!(
        opts,
        ~w(inputs outputs samples labels activations thickness edges shape heatmaps axes resolution range layers run id)a,
        "TrainViz.Kino.Graph.new/2"
      )

      id = Keyword.get(opts, :id, :train_viz_graph)
      topology = topology(model)

      order =
        if topology,
          do: Enum.map(topology.layers, & &1.name),
          else: Keyword.get(opts, :layers)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          inputs: Keyword.get(opts, :inputs, []),
          outputs: Keyword.get(opts, :outputs, []),
          topology: topology,
          samples: samples(opts[:samples]),
          labels: labels(opts[:labels]),
          range: Tuple.to_list(Keyword.get(opts, :range, {-1.0, 1.0})),
          activations: activations(Keyword.get(opts, :activations, :plot)),
          thickness: Keyword.get(opts, :thickness, 3),
          edges: edges(Keyword.get(opts, :edges, :center)),
          shape: shape(Keyword.get(opts, :shape, :circle)),
          heatmaps: Keyword.get(opts, :heatmaps, false) == true,
          axes: axes(Keyword.get(opts, :axes, {0, 1}), topology),
          resolution: Keyword.get(opts, :resolution, 24)
        })

      TrainViz.listen(
        id,
        fn
          _measurements, %{type: :epoch, params: params} = meta ->
            Kino.JS.Live.cast(widget, {:snapshot, Map.get(meta, :epoch), layers(params, order)})

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    defp topology(nil), do: nil
    defp topology(model), do: TrainViz.Topology.from(model)

    defp activations(true), do: "plot"
    defp activations(f) when f in [false, nil], do: false
    defp activations(f) when f in [:plot, :name, :both], do: Atom.to_string(f)

    defp activations(f),
      do:
        raise(
          ArgumentError,
          ":activations must be :plot, :name, :both or false, got: #{inspect(f)}"
        )

    defp edges(e) when e in [:center, :border], do: Atom.to_string(e)

    defp edges(e),
      do: raise(ArgumentError, ":edges must be :center or :border, got: #{inspect(e)}")

    defp axes({a, b}, topology)
         when is_integer(a) and is_integer(b) and a != b and a >= 0 and b >= 0 do
      n = topology && topology.input.units

      if n && max(a, b) >= n do
        raise ArgumentError, ":axes #{inspect({a, b})} out of the network's #{n} inputs"
      end

      [a, b]
    end

    defp axes(e, _),
      do:
        raise(
          ArgumentError,
          ":axes must be {i, j} with two different input indices, got: #{inspect(e)}"
        )

    defp shape(s) when s in [:circle, :square], do: Atom.to_string(s)

    defp shape(s),
      do: raise(ArgumentError, ":shape must be :circle or :square, got: #{inspect(s)}")

    defp samples(nil), do: nil

    defp samples(%Nx.Tensor{} = t),
      do: t |> Nx.slice_along_axis(0, min(Nx.axis_size(t, 0), @max_samples)) |> Nx.to_list()

    defp labels(nil), do: nil

    defp labels(%Nx.Tensor{} = t),
      do:
        t
        |> Nx.flatten()
        |> Nx.slice_along_axis(0, min(Nx.size(t), @max_samples))
        |> Nx.to_list()

    @doc false
    # Turns params into an ordered list of dense layers, as plain lists.
    def layers(params, order \\ nil) do
      dense =
        for {name, %{"kernel" => %Nx.Tensor{shape: {_, _}} = k} = p} <- params do
          bias = with %Nx.Tensor{} = b <- p["bias"], do: Nx.to_flat_list(b)
          %{name: to_string(name), kernel: Nx.to_list(k), bias: bias}
        end

      case order do
        nil ->
          Enum.sort_by(dense, &TrainViz.Topology.natural_order(&1.name))

        names ->
          by_name = Map.new(dense, &{&1.name, &1})
          for n <- names, l = by_name[to_string(n)], do: l
      end
    end

    @impl true
    def init(opts, ctx), do: {:ok, assign(ctx, opts: opts, history: [])}

    @impl true
    def handle_connect(ctx) do
      {:ok, %{opts: ctx.assigns.opts, history: Enum.reverse(ctx.assigns.history)}, ctx}
    end

    @impl true
    def handle_cast({:snapshot, epoch, layers}, ctx) do
      snap = %{epoch: epoch, layers: layers}
      broadcast_event(ctx, "snapshot", snap)
      max = TrainViz.History.budget(numbers(layers))
      {:noreply, update(ctx, :history, &TrainViz.History.push(&1, snap, max))}
    end

    defp numbers(layers),
      do: Enum.sum(for l <- layers, do: length(List.flatten(l.kernel)) + length(l.bias || []))

    @external_resource Path.join(__DIR__, "graph.js")
    @external_resource Path.join(__DIR__, "network.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "graph.js"))
    end

    asset "network.js" do
      File.read!(Path.join(__DIR__, "network.js"))
    end
  end
end
