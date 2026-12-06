if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Embeddings do
    @moduledoc """
    What each layer does with the data, epoch by epoch: the activations of a sample of
    inputs, projected to 2D or 3D with PCA and colored by class. See
    `TrainViz.Embeddings` for what is computed.

        TrainViz.Kino.Embeddings.new(model, x, y, classes: ["outside", "inside"])

    Pick a layer, then drag the slider or press ▶: at the start the classes are mixed;
    as the network learns, each layer pulls them further apart, the later ones more. The
    line under the chart is the accuracy of a linear classifier on that layer, epoch by
    epoch (`TrainViz.Embeddings.linear/2`): the same story as a number.

    Works with any Axon model (dense, convolutional...) and with
    `TrainViz.Topology`. It needs the weights in the epoch events (the default of
    `TrainViz.Axon.attach/2`). A new run (`:start` event) starts over, so give it `run:`
    when several runs train in the same notebook.

    Options:
      * `:samples` — how many rows of `x` are projected (default 500), taken evenly
        spaced so sorted data still has every class;
      * `:layers` — the layer names to offer (default: every hidden layer, the input and
        the output when it has more than one unit; see `TrainViz.Embeddings.layers/2`);
      * `:classes` — names for the classes, by index;
      * `:image` — show the hovered example as a picture: guessed when `x` is images,
        `{h, w}` for flat rows, `false` for none (see `TrainViz.Image`);
      * `:run` — only follow this run;
      * `:id` — listener id (default `:train_viz_embeddings`).
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.{Embeddings, History}

    def new(model, x, y, opts \\ []) do
      id = Keyword.get(opts, :id, :train_viz_embeddings)
      TrainViz.Predict.check_input!(model, x)
      {x, y} = evenly(x, y, Keyword.get(opts, :samples, 500))

      layers =
        case Keyword.get(opts, :layers) do
          nil ->
            Embeddings.layers(model, x)

          names ->
            model
            |> Embeddings.layers(x)
            |> Enum.filter(&(&1.name in Enum.map(names, fn n -> to_string(n) end)))
        end

      if layers == [], do: raise(ArgumentError, "no layer to project")
      names = Enum.map(layers, & &1.name)
      labels = Embeddings.labels(y)

      client = %{
        layers: Enum.map(layers, &Map.take(&1, [:name, :units, :op])),
        default: default_layer(layers),
        labels: %{kind: elem(labels, 0), values: elem(labels, 1)},
        classes: class_names(labels, Keyword.get(opts, :classes)),
        inputs: inputs(x),
        input_width: x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product(),
        n: Nx.axis_size(x, 0),
        images: TrainViz.Image.option(x, opts[:image]),
        max: History.budget(Nx.axis_size(x, 0) * 5 * length(layers))
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          activations: Embeddings.activations(model, names),
          labels: labels,
          x: x,
          max: client.max
        })

      TrainViz.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: type, params: params} when type in [:start, :epoch] ->
              epoch = if type == :start, do: nil, else: Map.get(meta, :epoch)
              Kino.JS.Live.cast(widget, {type, epoch, params})

            _ ->
              :ok
          end
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    # Evenly spaced rows, so data sorted by class still shows every class.
    defp evenly(x, y, samples) do
      n = Nx.axis_size(x, 0)

      if n <= samples do
        {x, y}
      else
        idx = Nx.tensor(for i <- 0..(samples - 1), do: round(i * (n - 1) / (samples - 1)))
        {Nx.take(x, idx), Nx.take(y, idx)}
      end
    end

    # The last hidden layer: the most processed representation that is not the output.
    defp default_layer(layers) do
      hidden = Enum.reject(layers, &(&1.output or &1.op == :input))
      (List.last(hidden) || List.last(layers)).name
    end

    defp class_names({:classes, values}, names) do
      for i <- values |> Enum.uniq() |> Enum.sort() do
        name = if names && Enum.at(names, i), do: Enum.at(names, i), else: i
        %{id: i, name: to_string(name)}
      end
    end

    defp class_names(_, _), do: nil

    # The first few input values of each sample, for the tooltip.
    defp inputs(x) do
      n = Nx.axis_size(x, 0)
      flat = Nx.reshape(x, {n, :auto})
      width = min(Nx.axis_size(flat, 1), 4)

      flat[[.., 0..(width - 1)]]
      |> Nx.to_list()
      |> Enum.map(fn row -> Enum.map(row, &round3/1) end)
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         client: opts.client,
         activations: opts.activations,
         labels: opts.labels,
         x: opts.x,
         max: opts.max,
         frames: %{},
         previous: nil,
         error: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      layer = ctx.assigns.client.default

      {:ok,
       Map.merge(ctx.assigns.client, %{
         error: ctx.assigns.error,
         layer: layer,
         frames: history(ctx, layer)
       }), ctx}
    end

    @impl true
    def handle_event("history", %{"layer" => layer}, ctx) do
      send_event(ctx, ctx.origin, "history", %{layer: layer, frames: history(ctx, layer)})
      {:noreply, ctx}
    end

    @impl true
    def handle_cast({type, epoch, params}, ctx) do
      ctx = if type == :start, do: assign(ctx, frames: %{}, previous: nil), else: ctx

      try do
        acts = ctx.assigns.activations.(params, ctx.assigns.x)
        frame = Embeddings.frame(acts, ctx.assigns.labels, ctx.assigns.previous)
        shown = Map.new(frame, fn {layer, f} -> {layer, client_frame(epoch, f)} end)

        frames =
          Enum.reduce(shown, ctx.assigns.frames, fn {layer, f}, acc ->
            Map.update(acc, layer, [f], &History.push(&1, f, ctx.assigns.max))
          end)

        broadcast_event(ctx, "frame", %{reset: type == :start, layers: shown})
        {:noreply, assign(ctx, frames: frames, previous: frame, error: nil)}
      rescue
        e ->
          message = Exception.message(e)
          broadcast_event(ctx, "error", %{message: message})
          {:noreply, assign(ctx, error: message)}
      end
    end

    defp history(ctx, layer), do: ctx.assigns.frames |> Map.get(layer, []) |> Enum.reverse()

    defp client_frame(epoch, f) do
      %{
        epoch: epoch,
        p2: flat(f.p2),
        p3: flat(f.p3),
        explained2: f.explained2,
        explained3: f.explained3,
        linear: f.linear
      }
    end

    defp flat(t), do: t |> Nx.flatten() |> Nx.to_list() |> Enum.map(&round3/1)

    defp round3(v) when is_float(v), do: Float.round(v, 3)
    defp round3(v), do: v

    @external_resource Path.join(__DIR__, "embeddings.js")
    @external_resource Path.join(__DIR__, "scene3d.js")
    @external_resource Path.join(__DIR__, "network.js")
    @external_resource Path.join(__DIR__, "image.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "embeddings.js"))
    end

    asset "scene3d.js" do
      File.read!(Path.join(__DIR__, "scene3d.js"))
    end

    asset "network.js" do
      File.read!(Path.join(__DIR__, "network.js"))
    end

    asset "image.js" do
      File.read!(Path.join(__DIR__, "image.js"))
    end
  end
end
