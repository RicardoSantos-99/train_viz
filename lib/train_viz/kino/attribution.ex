if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Attribution do
    @moduledoc """
    Which inputs pushed a prediction, for an example you pick, epoch by epoch. See
    `TrainViz.Attribution` for the methods.

        TrainViz.Kino.Attribution.new(model, x_test, y: y_test, classes: digits)

        # tabular inputs: name the columns
        TrainViz.Kino.Attribution.new(model, x, y: y, features: ["age", "income", ...])

    Pick an example and a method (integrated gradients by default). Images get a map
    over the picture, red where the input pushed toward the class and blue where it
    pushed away; other inputs get one bar per feature, largest first. The prediction is
    shown beside it; pick another class to see what would have pushed toward that one.
    The slider goes back through the epochs: early on the map is noise, then it settles
    on what the network learned to look at.

    For integrated gradients the widget also checks *completeness*: the attributions add
    up to the change in the class score from the baseline (a black image, or zeros) to
    the example.

    It needs the weights in the epoch events (the default of `TrainViz.Axon.attach/2`).
    A new run (`:start` event) starts over.

    Options:
      * `:examples` — how many rows of `x` can be picked (default 12, evenly spaced);
      * `:y` — their targets (one-hot or class indices), to show the true class;
      * `:classes` — names for the classes, by index;
      * `:features` (or `:inputs`) — names for the inputs, when they are not images;
      * `:image` — how to draw an example (see `TrainViz.Image`; guessed by default,
        `false` for bars);
      * `:baseline` — `:zeros` (default), a number, or a tensor of one example's shape;
      * `:steps` — points along the path for integrated gradients (default 32);
      * `:output` — `:logits` (default) or `:probabilities`, see
        `TrainViz.Attribution.explainer/2`;
      * `:link` — see `TrainViz.Selection`: an example picked in another widget on the
        same data (Embeddings, Confusion, Examples) is explained here, added to the
        examples if it was not one of them;
      * `:keep` — how many epochs are kept for the slider (default: as many as fit in
        about 4 million weights);
      * `:run` — only follow this run;
      * `:id` — listener id (default `:train_viz_attribution`).
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.{Attribution, History, Image, Predict}

    def new(model, x, opts \\ []) do
      TrainViz.Args.options!(
        opts,
        ~w(examples y classes features inputs image baseline steps output keep link run id)a,
        "TrainViz.Kino.Attribution.new/3"
      )

      id = Keyword.get(opts, :id, :train_viz_attribution)
      x = TrainViz.Args.tensor!(x, "x")
      y_all = opts[:y] && TrainViz.Args.tensor!(opts[:y], "y:")
      TrainViz.Args.same_rows!(x, y_all, {"x", "y:"})
      Predict.check_input!(model, x)
      link = TrainViz.Selection.link(x, opts)
      all = %{x: x, y: y_all}
      {[x, y], indices} = TrainViz.Args.sample([x, y_all], Keyword.get(opts, :examples, 12))
      images = Image.option(x, opts[:image])

      layout =
        if images do
          option = opts[:image]
          Image.layout(x, if(option in [nil, true], do: nil, else: option))
        end

      width = x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()
      names = Keyword.get(opts, :features, opts[:inputs])
      features = names && Enum.map(names, &to_string/1)

      if features && length(features) != width,
        do: raise(ArgumentError, "features: needs #{width} names, got #{length(features)}")

      client = %{
        indices: indices,
        labels: if(y, do: TrainViz.Examples.labels!(y, "TrainViz.Kino.Attribution")),
        classes: opts[:classes] && Enum.map(opts[:classes], &to_string/1),
        images: images,
        features: features,
        values: if(!images, do: x |> Nx.reshape({Nx.axis_size(x, 0), :auto}) |> Nx.to_list()),
        linked: link != nil
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          explain: Attribution.explainer(model, Keyword.take(opts, [:output])),
          options: Keyword.take(opts, [:baseline, :steps]),
          layout: layout,
          x: x,
          keep: opts[:keep],
          link: link,
          all: all,
          image: opts[:image]
        })

      TrainViz.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: type, params: params} when type in [:start, :epoch] and params != nil ->
              Kino.JS.Live.cast(widget, {type, Map.get(meta, :epoch), params})

            _ ->
              :ok
          end
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    @impl true
    def init(opts, ctx) do
      TrainViz.Selection.subscribe(opts.link)

      {:ok,
       assign(ctx,
         client: opts.client,
         explain: opts.explain,
         options: opts.options,
         layout: opts.layout,
         x: opts.x,
         keep: opts.keep,
         link: opts.link,
         all: opts.all,
         image: opts.image,
         snapshots: [],
         key: 0
       )}
    end

    @impl true
    def handle_connect(ctx) do
      {:ok, Map.put(ctx.assigns.client, :epochs, epochs(ctx)), ctx}
    end

    @impl true
    def handle_cast({type, epoch, params}, ctx) do
      snaps = if type == :start, do: [], else: ctx.assigns.snapshots
      # The :start event's weights are the untrained ones, before any epoch.
      snap = %{
        key: ctx.assigns.key,
        epoch: if(type == :start, do: nil, else: epoch),
        params: params
      }

      max = ctx.assigns.keep || History.budget(count(params))
      ctx = assign(ctx, snapshots: History.push(snaps, snap, max), key: ctx.assigns.key + 1)
      broadcast_event(ctx, "epochs", %{reset: type == :start, epochs: epochs(ctx)})
      {:noreply, ctx}
    end

    @impl true
    def handle_event("explain", %{"example" => i, "key" => key} = request, ctx) do
      a = ctx.assigns
      snap = Enum.find(a.snapshots, &(&1.key == key)) || List.first(a.snapshots)

      if snap do
        try do
          method = method(request["method"])
          opts = Keyword.merge(a.options, method: method, class: request["class"])
          result = a.explain.(snap.params, a.x[i..i], opts)

          send_event(ctx, ctx.origin, "explained", %{
            example: i,
            key: snap.key,
            method: Atom.to_string(method),
            class: result.class,
            values: values(result.attribution, a.layout),
            probabilities: Enum.map(result.probabilities, &Float.round(&1, 4)),
            score: result.score,
            baseline_score: result.baseline_score,
            check: result.check
          })
        rescue
          e -> send_event(ctx, ctx.origin, "error", %{message: Exception.message(e)})
        end
      end

      {:noreply, ctx}
    end

    def handle_event("select", %{"row" => row}, ctx) do
      TrainViz.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    # An example picked in a linked widget: explained here, added first if needed.
    @impl true
    def handle_info({:train_viz_select, row}, ctx) do
      a = ctx.assigns
      n = Nx.axis_size(a.all.x, 0)

      cond do
        i = Enum.find_index(a.client.indices, &(&1 == row)) ->
          broadcast_event(ctx, "select", %{example: i, row: row})
          {:noreply, ctx}

        row >= 0 and row < n ->
          {ctx, added} = add(ctx, row)

          broadcast_event(ctx, "select", %{
            example: length(a.client.indices),
            row: row,
            added: added
          })

          {:noreply, ctx}

        true ->
          {:noreply, ctx}
      end
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp add(ctx, row) do
      a = ctx.assigns
      xr = a.all.x[row..row]
      label = if y = a.all.y, do: y[row..row] |> TrainViz.Examples.labels!() |> hd()
      image = if a.client.images, do: xr |> Image.option(a.image) |> Map.fetch!(:data) |> hd()
      values = if a.client.values, do: xr |> Nx.flatten() |> Nx.to_list()

      client =
        a.client
        |> Map.update!(:indices, &(&1 ++ [row]))
        |> Map.update!(:labels, &(&1 && &1 ++ [label]))
        |> Map.update!(:values, &(&1 && &1 ++ [values]))
        |> Map.update!(:images, &(&1 && %{&1 | data: &1.data ++ [image]}))

      x = Nx.concatenate([a.x, xr])
      {assign(ctx, client: client, x: x), %{label: label, image: image, values: values}}
    end

    defp method("gradient"), do: :gradient
    defp method("gradient_x_input"), do: :gradient_x_input
    defp method(_), do: :integrated

    # One value per pixel (channels summed) for images, per input otherwise.
    defp values(attribution, nil), do: attribution |> Nx.flatten() |> rounded()

    defp values(attribution, {h, w, c, order}) do
      t =
        case order do
          :first -> attribution |> Nx.reshape({c, h, w}) |> Nx.sum(axes: [0])
          :last -> attribution |> Nx.reshape({h, w, c}) |> Nx.sum(axes: [2])
        end

      t |> Nx.flatten() |> rounded()
    end

    defp rounded(t) do
      t
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.to_list()
      |> Enum.map(fn v -> if is_float(v), do: Float.round(v, 6), else: v end)
    end

    defp epochs(ctx),
      do: ctx.assigns.snapshots |> Enum.reverse() |> Enum.map(&Map.take(&1, [:key, :epoch]))

    defp count(params) do
      params
      |> Predict.model_state()
      |> Map.get(:data)
      |> TrainViz.Landscape.spec()
      |> Enum.map(fn {_, shape} -> Tuple.product(shape) end)
      |> Enum.sum()
    rescue
      _ -> 0
    end

    @external_resource Path.join(__DIR__, "attribution.js")
    @external_resource Path.join(__DIR__, "image.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "attribution.js"))
    end

    asset "image.js" do
      File.read!(Path.join(__DIR__, "image.js"))
    end
  end
end
