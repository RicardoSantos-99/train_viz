if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Decision do
    @moduledoc """
    A large decision map: the network's output painted over the input plane, with the
    samples on top, redrawn every epoch.

        TrainViz.Kino.Decision.new(model, x, y, classes: ["no", "yes"])

      * background: color of the class the network picks at each point, stronger where it
        is more certain;
      * dark line: the decision boundary (where the choice changes);
      * points: the samples in the color of their right class; a black outline marks the
        ones the network gets wrong;
      * hover over the map to see what the network says at that point;
      * the epoch slider goes back in time, as in `TrainViz.Kino.Graph`.

    Works for a binary output (1 unit, sigmoid) and for several classes (softmax or
    linear). With more than two inputs, pick the axes in `:axes`; the other inputs get
    sliders in the widget itself.

    `y` can be the class index (`{n}` or `{n, 1}`) or one-hot (`{n, classes}`).

    Options:
      * `:features` (or `:inputs`) — input names (axis labels);
      * `:classes` — class names (default: `:outputs`, or "0"/"1" in the binary case);
      * `:outputs` — synonym of `:classes`, to reuse the graph's list;
      * `:axes` — `{i, j}`, the inputs on the horizontal and vertical axes (default `{0, 1}`);
      * `:resolution` — grid pixels per side (default 100, from 20 to 200);
      * `:samples` (or `:max_samples`) — how many rows of `x` to draw (default 1500, evenly
        spaced);
      * `:run` — only listen to the training attached with this same `run:`;
      * `:id` — listener id (default `:train_viz_decision`).
    """

    use Kino.JS
    use Kino.JS.Live

    def new(model, x, y, opts \\ []) do
      TrainViz.Args.options!(
        opts,
        ~w(classes outputs features inputs axes resolution samples max_samples run id)a,
        "TrainViz.Kino.Decision.new/4"
      )

      topology = TrainViz.Topology.from(model)
      n = topology.input.units
      id = Keyword.get(opts, :id, :train_viz_decision)
      samples = Keyword.get(opts, :samples, Keyword.get(opts, :max_samples, 1500))
      x = TrainViz.Args.tensor!(x, "x")
      y = TrainViz.Args.tensor!(y, "y")
      TrainViz.Args.same_rows!(x, y)

      unless match?({_, ^n}, Nx.shape(x)) do
        raise ArgumentError, "x must have shape {samples, #{n}}, got: #{inspect(Nx.shape(x))}"
      end

      if n < 2, do: raise(ArgumentError, "the decision map needs at least 2 inputs")

      {a, b} = Keyword.get(opts, :axes, {0, 1})

      unless is_integer(a) and is_integer(b) and a != b and a in 0..(n - 1) and b in 0..(n - 1) do
        raise ArgumentError,
              ":axes must be {i, j} with two different indices between 0 and #{n - 1}"
      end

      order = Enum.map(topology.layers, & &1.name)
      {[x, y], _rows} = TrainViz.Args.sample([x, y], samples)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          topology: topology,
          inputs: Keyword.get(opts, :features, Keyword.get(opts, :inputs, [])),
          classes: Keyword.get(opts, :classes, Keyword.get(opts, :outputs)),
          axes: [a, b],
          resolution: opts |> Keyword.get(:resolution, 100) |> max(20) |> min(200),
          samples: Nx.to_list(x),
          labels: TrainViz.Examples.labels!(y, "TrainViz.Kino.Decision")
        })

      TrainViz.listen(
        id,
        fn
          _measurements, %{type: :epoch, params: params} = meta ->
            layers = TrainViz.Kino.Graph.layers(params, order)
            Kino.JS.Live.cast(widget, {:snapshot, Map.get(meta, :epoch), layers})

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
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

    @external_resource Path.join(__DIR__, "decision.js")
    @external_resource Path.join(__DIR__, "network.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "decision.js"))
    end

    asset "network.js" do
      File.read!(Path.join(__DIR__, "network.js"))
    end
  end
end
