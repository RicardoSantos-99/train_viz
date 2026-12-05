if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Confusion do
    @moduledoc """
    Confusion matrix every epoch, with precision, recall and F1 per class.

        TrainViz.Kino.Confusion.new(model, x, y, classes: ["jump", "duck", "keep going"])

      * rows: the actual class; columns: what the network predicted. Green on the diagonal
        (hits), red off it (errors); the intensity is the fraction of the row;
      * click a cell to see its examples, with the inputs and the probabilities; for
        errors, the most confident come first (they are the most interesting);
      * the epoch slider goes back in time.

    Predictions are computed in the browser with each epoch's weights, over `x`.
    To measure generalization, pass a validation set instead of the training data.

    `y` can be the class index (`{n}` or `{n, 1}`) or one-hot (`{n, classes}`).

    Options:
      * `:classes` (or `:outputs`) — class names;
      * `:inputs` — input names, for the example list;
      * `:max_samples` — how many samples to use (default 2000);
      * `:run` — only listen to the training attached with this same `run:`;
      * `:id` — listener id (default `:train_viz_confusion`).
    """

    use Kino.JS
    use Kino.JS.Live

    @max_history 500

    def new(model, x, y, opts \\ []) do
      topology = TrainViz.Topology.from(model)
      n = topology.input.units
      id = Keyword.get(opts, :id, :train_viz_confusion)

      unless match?({_, ^n}, Nx.shape(x)) do
        raise ArgumentError, "x must have shape {samples, #{n}}, got: #{inspect(Nx.shape(x))}"
      end

      order = Enum.map(topology.layers, & &1.name)
      count = min(Nx.axis_size(x, 0), Keyword.get(opts, :max_samples, 2000))

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          topology: topology,
          classes: Keyword.get(opts, :classes, Keyword.get(opts, :outputs)),
          inputs: Keyword.get(opts, :inputs, []),
          samples: x |> Nx.slice_along_axis(0, count) |> Nx.to_list(),
          labels: y |> classes() |> Nx.slice_along_axis(0, count) |> Nx.to_list()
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

    @doc false
    def classes(%Nx.Tensor{shape: {_, k}} = y) when k > 1, do: Nx.argmax(y, axis: 1)
    def classes(%Nx.Tensor{} = y), do: y |> Nx.flatten() |> Nx.round() |> Nx.as_type(:s32)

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
      {:noreply, update(ctx, :history, &Enum.take([snap | &1], @max_history))}
    end

    @external_resource Path.join(__DIR__, "confusion.js")
    @external_resource Path.join(__DIR__, "network.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "confusion.js"))
    end

    asset "network.js" do
      File.read!(Path.join(__DIR__, "network.js"))
    end
  end
end
