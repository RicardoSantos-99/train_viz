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

    PCA keeps the large distances, so it shows whether the classes are far apart, but
    it can flatten clusters into each other. With `projections: [:tsne, :umap]` the
    widget also lays the points out with t-SNE or UMAP (`TrainViz.Manifold`), which keep
    the neighborhoods instead: a button switches between them. Those take a second or
    more per layer and epoch, so they are computed apart from the training and epochs
    that arrive meanwhile are skipped; each epoch starts from the previous layout, so
    the points stay where they were.

    Works with any Axon model (dense, convolutional...) and with
    `TrainViz.Topology`. It needs the weights in the epoch events (the default of
    `TrainViz.Axon.attach/2`). A new run (`:start` event) starts over, so give it `run:`
    when several runs train in the same notebook.

    Options:
      * `:samples` — how many rows of `x` are projected (default 500), taken evenly
        spaced so sorted data still has every class;
      * `:layers` — the layer names to offer (default: every hidden layer, the input and
        the output when it has more than one unit; see `TrainViz.Embeddings.layers/2`);
      * `:projections` — `[:pca]` (default), or with `:tsne` and/or `:umap` as well
        (2D only);
      * `:classes` — names for the classes, by index;
      * `:image` — show the hovered example as a picture: guessed when `x` is images,
        `{h, w}` for flat rows, `false` for none (see `TrainViz.Image`);
      * `:link` — see `TrainViz.Selection`: clicking a point (in 2D) picks its example in
        the other widgets on the same data, and an example picked in them is circled
        here;
      * `:run` — only follow this run;
      * `:id` — listener id (default `:train_viz_embeddings`).
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.{Embeddings, History, Manifold, PCA}

    @neighbor [:tsne, :umap]

    def new(model, x, y, opts \\ []) do
      TrainViz.Args.options!(
        opts,
        ~w(samples layers projections classes image link run id)a,
        "TrainViz.Kino.Embeddings.new/4"
      )

      id = Keyword.get(opts, :id, :train_viz_embeddings)
      x = TrainViz.Args.tensor!(x, "x")
      y = TrainViz.Args.tensor!(y, "y")
      TrainViz.Args.same_rows!(x, y)
      TrainViz.Predict.check_input!(model, x)
      link = TrainViz.Selection.link(x, opts)
      {[x, y], indices} = TrainViz.Args.sample([x, y], Keyword.get(opts, :samples, 500))

      available = Embeddings.layers(model, x)

      layers =
        case Keyword.get(opts, :layers) do
          nil ->
            available

          names ->
            names = Enum.map(names, &to_string/1)
            known = Enum.map(available, & &1.name)

            case names -- known do
              [] ->
                Enum.filter(available, &(&1.name in names))

              missing ->
                raise ArgumentError,
                      "layers: no layer named #{Enum.map_join(missing, ", ", &inspect/1)}; " <>
                        "the layers are #{Enum.map_join(known, ", ", &inspect/1)}"
            end
        end

      if layers == [], do: raise(ArgumentError, "no layer to project")
      names = Enum.map(layers, & &1.name)
      labels = Embeddings.labels(y)
      methods = methods(Keyword.get(opts, :projections, [:pca]))

      client = %{
        layers: Enum.map(layers, &Map.take(&1, [:name, :units, :op])),
        default: default_layer(layers),
        methods: methods,
        labels: %{kind: elem(labels, 0), values: elem(labels, 1)},
        classes: class_names(labels, Keyword.get(opts, :classes)),
        inputs: inputs(x),
        input_width: x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product(),
        n: Nx.axis_size(x, 0),
        indices: indices,
        linked: link != nil,
        images: TrainViz.Image.option(x, opts[:image]),
        max: History.budget(Nx.axis_size(x, 0) * 5 * length(layers))
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          activations: Embeddings.activations(model, names),
          labels: labels,
          x: x,
          max: client.max,
          methods: methods,
          link: link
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

    defp methods(list) do
      list = List.wrap(list)
      unknown = list -- [:pca | @neighbor]

      if unknown != [],
        do:
          raise(
            ArgumentError,
            "unknown projections #{inspect(unknown)}, use :pca, :tsne or :umap"
          )

      [:pca | Enum.filter(@neighbor, &(&1 in list))]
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
      TrainViz.Selection.subscribe(opts.link)

      {:ok,
       assign(ctx,
         client: opts.client,
         activations: opts.activations,
         labels: opts.labels,
         x: opts.x,
         link: opts.link,
         max: opts.max,
         frames: %{},
         previous: nil,
         error: nil,
         generation: 0,
         neighbor: Map.new(opts.methods -- [:pca], &{&1, idle()})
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
    def handle_event("history", %{"layer" => layer} = params, ctx) do
      method = Map.get(params, "method", "pca")

      send_event(ctx, ctx.origin, "history", %{
        layer: layer,
        method: method,
        frames: history(ctx, method, layer)
      })

      {:noreply, ctx}
    end

    def handle_event("select", %{"row" => row}, ctx) do
      TrainViz.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    @impl true
    def handle_cast({type, epoch, params}, ctx) do
      ctx = if type == :start, do: restart(ctx), else: ctx

      try do
        acts = ctx.assigns.activations.(params, ctx.assigns.x)
        frame = Embeddings.frame(acts, ctx.assigns.labels, ctx.assigns.previous)
        shown = Map.new(frame, fn {layer, f} -> {layer, client_frame(epoch, f)} end)
        frames = push(ctx.assigns.frames, "pca", shown, ctx.assigns.max)
        broadcast_event(ctx, "frame", %{reset: type == :start, method: "pca", layers: shown})
        ctx = assign(ctx, frames: frames, previous: frame, error: nil)

        # t-SNE and UMAP: started now if idle, otherwise the newest epoch waits its turn.
        job = %{
          generation: ctx.assigns.generation,
          epoch: epoch,
          acts: acts,
          linear: Map.new(frame, fn {layer, f} -> {layer, f.linear} end)
        }

        {:noreply, Enum.reduce(Map.keys(ctx.assigns.neighbor), ctx, &queue(&2, &1, job))}
      rescue
        e -> {:noreply, failed(ctx, Exception.message(e))}
      end
    end

    # A t-SNE or UMAP job ended.
    @impl true
    def handle_info({:DOWN, ref, :process, _pid, reason}, ctx) do
      case Enum.find(ctx.assigns.neighbor, fn {_, n} -> n.ref == ref end) do
        nil ->
          {:noreply, ctx}

        {method, state} ->
          ctx = put_neighbor(ctx, method, %{state | ref: nil, pid: nil})

          ctx =
            case reason do
              {:done, job, layouts} when job.generation == ctx.assigns.generation ->
                neighbor_frames(ctx, method, job, layouts)

              {:done, _old, _} ->
                ctx

              reason ->
                failed(ctx, "#{method}: #{Exception.format_exit(reason)}")
            end

          state = ctx.assigns.neighbor[method]

          {:noreply,
           if(state.pending,
             do: run(put_neighbor(ctx, method, %{state | pending: nil}), method, state.pending),
             else: ctx
           )}
      end
    end

    def handle_info({:train_viz_select, row}, ctx) do
      broadcast_event(ctx, "select", %{row: row})
      {:noreply, ctx}
    end

    def handle_info(_message, ctx), do: {:noreply, ctx}

    defp idle, do: %{ref: nil, pid: nil, pending: nil, raw: %{}, shown: %{}}

    # A new run: everything starts over, and a job still running is dropped.
    defp restart(ctx) do
      for {_, %{pid: pid}} <- ctx.assigns.neighbor, pid, do: Process.exit(pid, :kill)

      assign(ctx,
        frames: %{},
        previous: nil,
        generation: ctx.assigns.generation + 1,
        neighbor: Map.new(ctx.assigns.neighbor, fn {m, _} -> {m, idle()} end)
      )
    end

    defp queue(ctx, method, job) do
      state = ctx.assigns.neighbor[method]

      if state.ref,
        do: put_neighbor(ctx, method, %{state | pending: job}),
        else: run(ctx, method, job)
    end

    defp run(ctx, method, job) do
      state = ctx.assigns.neighbor[method]
      raw = state.raw

      {pid, ref} =
        spawn_monitor(fn ->
          layouts =
            Map.new(job.acts, fn {layer, acts} ->
              {layer, apply(Manifold, method, [acts, [init: raw[layer]]])}
            end)

          exit({:done, job, layouts})
        end)

      put_neighbor(ctx, method, %{state | ref: ref, pid: pid})
    end

    defp neighbor_frames(ctx, method, job, layouts) do
      state = ctx.assigns.neighbor[method]

      aligned =
        Map.new(layouts, fn {layer, layout} ->
          centered = Nx.subtract(layout, Nx.mean(layout, axes: [0]))
          {layer, centered |> PCA.normalize() |> PCA.align(state.shown[layer])}
        end)

      shown =
        Map.new(aligned, fn {layer, p2} ->
          {layer, %{epoch: job.epoch, p2: flat(p2), linear: job.linear[layer]}}
        end)

      name = Atom.to_string(method)
      broadcast_event(ctx, "frame", %{reset: false, method: name, layers: shown})

      ctx
      |> assign(frames: push(ctx.assigns.frames, name, shown, ctx.assigns.max))
      |> put_neighbor(method, %{state | raw: layouts, shown: aligned})
    end

    defp put_neighbor(ctx, method, state),
      do: assign(ctx, neighbor: Map.put(ctx.assigns.neighbor, method, state))

    defp push(frames, method, shown, max) do
      Enum.reduce(shown, frames, fn {layer, f}, acc ->
        Map.update(acc, {method, layer}, [f], &History.push(&1, f, max))
      end)
    end

    defp failed(ctx, message) do
      broadcast_event(ctx, "error", %{message: message})
      assign(ctx, error: message)
    end

    defp history(ctx, method \\ "pca", layer),
      do: ctx.assigns.frames |> Map.get({method, layer}, []) |> Enum.reverse()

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
