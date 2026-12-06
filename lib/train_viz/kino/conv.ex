if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Conv do
    @moduledoc """
    Inside a convolutional network, live: the filters of every convolution, epoch by
    epoch, and the feature maps they produce for an example you pick.

        TrainViz.Kino.Conv.new(model, x_test, y: y_test, classes: ~w(0 1 2 3 4 5 6 7 8 9))

    * **Filters**: one small picture per filter (red positive weights, blue negative), a
      row per convolution. The slider goes back through the epochs; *change since
      start* shows what training added to the random initial filters. Click a filter to
      see it larger, with the size of its weights over the epochs.
    * **Feature maps**: pick an example among a few rows of `x`; each spatial layer
      shows one map per channel, bright where that channel's filter found its pattern,
      with the model's prediction for the example at that epoch. A clicked filter is
      outlined in the maps it produces.

    It needs the weights in the epoch events (the default of `TrainViz.Axon.attach/2`).
    A new run (`:start` event) starts over, so give it `run:` when several runs train in
    the same notebook. See `TrainViz.Conv` for the computation.

    Options:
      * `:examples` — how many rows of `x` can be picked (default 12, evenly spaced);
      * `:y` — their targets (one-hot or class indices), to show the true class;
      * `:classes` — names for the classes, by index;
      * `:image` — how to draw an example (see `TrainViz.Image`; guessed by default);
      * `:max_filters` — filters shown per layer (default 64), `:max_channels` — input
        channels shown per filter (default 16), `:max_maps` — maps per layer (default 64);
      * `:keep` — how many epochs are kept for the slider (default: as many as fit in
        about 4 million weights; older epochs are thinned, never dropped all);
      * `:run` — only follow this run;
      * `:id` — listener id (default `:train_viz_conv`).
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.{Conv, History, Image, Predict}

    @flush 200

    def new(model, x, opts \\ []) do
      TrainViz.Args.options!(
        opts,
        ~w(examples y classes image max_filters max_channels max_maps keep run id)a,
        "TrainViz.Kino.Conv.new/3"
      )

      id = Keyword.get(opts, :id, :train_viz_conv)
      x = TrainViz.Args.tensor!(x, "x")
      y = opts[:y] && TrainViz.Args.tensor!(opts[:y], "y:")
      TrainViz.Args.same_rows!(x, y, {"x", "y:"})
      Predict.check_input!(model, x)
      {[x, y], indices} = TrainViz.Args.sample([x, y], Keyword.get(opts, :examples, 12))

      maps = Conv.map_layers(model, x)
      if Conv.filter_layers(model) == [], do: raise(ArgumentError, "the model has no convolution")

      labels = if y, do: TrainViz.Examples.labels!(y, "TrainViz.Kino.Conv")

      client = %{
        indices: indices,
        labels: labels,
        classes: opts[:classes] && Enum.map(opts[:classes], &to_string/1),
        images: Image.option(x, Keyword.get(opts, :image, true)),
        maps: Enum.map(maps, &Map.take(&1, [:name, :op, :h, :w, :channels, :source]))
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          model: model,
          x: x,
          maps: Conv.maps(model, maps, max_channels: Keyword.get(opts, :max_maps, 64)),
          predict: Predict.build(model),
          filters: [
            max_out: Keyword.get(opts, :max_filters, 64),
            max_in: Keyword.get(opts, :max_channels, 16)
          ],
          keep: opts[:keep]
        })

      TrainViz.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: type, params: params} when type in [:start, :epoch] and params != %{} ->
              Kino.JS.Live.cast(widget, {type, Map.get(meta, :epoch), params})

            %{type: :start} ->
              Kino.JS.Live.cast(widget, {:start, nil, nil})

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
      {:ok,
       assign(ctx,
         client: opts.client,
         model: opts.model,
         x: opts.x,
         maps: opts.maps,
         predict: opts.predict,
         filter_opts: opts.filters,
         keep: opts.keep,
         max: opts.keep || 20,
         layers: nil,
         snapshots: [],
         pending: [],
         key: 0,
         scheduled: false,
         error: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns

      {:ok,
       Map.merge(a.client, %{
         snapshots: a.snapshots |> Enum.reverse() |> Enum.map(&client_snapshot/1),
         error: a.error
       }), ctx}
    end

    @impl true
    def handle_cast({type, epoch, params}, ctx) do
      ctx =
        if type == :start do
          broadcast_event(ctx, "reset", %{})
          assign(ctx, snapshots: [], pending: [])
        else
          ctx
        end

      if params, do: {:noreply, snapshot(ctx, type, epoch, params)}, else: {:noreply, ctx}
    end

    defp snapshot(ctx, type, epoch, params) do
      a = ctx.assigns
      data = Predict.model_state(params).data
      layers = a.layers || Conv.filter_layers(a.model, params)

      if layers == [] do
        ctx
      else
        filters =
          for name <- layers,
              do: Map.put(Conv.filters(data[name]["kernel"], a.filter_opts), :name, name)

        snap = %{
          key: a.key,
          epoch: epoch,
          start: type == :start,
          filters: filters,
          params: params
        }

        max = a.keep || History.budget(count(data))

        ctx
        |> assign(
          layers: layers,
          key: a.key + 1,
          max: max,
          snapshots: History.push(a.snapshots, snap, max),
          pending: [snap | a.pending]
        )
        |> schedule()
      end
    rescue
      e -> fail(ctx, Exception.message(e))
    end

    defp count(data) do
      data
      |> Map.values()
      |> Enum.flat_map(&Map.values/1)
      |> Enum.map(&Nx.size/1)
      |> Enum.sum()
    end

    @impl true
    def handle_info(:flush, ctx) do
      a = ctx.assigns

      broadcast_event(ctx, "snapshots", %{
        added: a.pending |> Enum.reverse() |> Enum.map(&client_snapshot/1),
        kept: a.snapshots |> Enum.map(& &1.key) |> Enum.reverse()
      })

      {:noreply, assign(ctx, pending: [], scheduled: false)}
    end

    @impl true
    def handle_event("maps", %{"example" => i, "key" => key}, ctx) do
      a = ctx.assigns
      snap = Enum.find(a.snapshots, &(&1.key == key)) || List.first(a.snapshots)

      if snap do
        try do
          example = a.x[i..i]
          layers = a.maps.(snap.params, example)

          probs =
            snap.params
            |> a.predict.(example)
            |> Nx.to_flat_list()
            |> Enum.map(&Float.round(&1, 4))

          send_event(ctx, ctx.origin, "maps", %{
            example: i,
            key: snap.key,
            layers: layers,
            probs: probs
          })
        rescue
          e -> send_event(ctx, ctx.origin, "error", %{message: Exception.message(e)})
        end
      end

      {:noreply, ctx}
    end

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    defp fail(ctx, message) do
      broadcast_event(ctx, "error", %{message: message})
      assign(ctx, error: message)
    end

    defp client_snapshot(snap), do: Map.take(snap, [:key, :epoch, :start, :filters])

    @external_resource Path.join(__DIR__, "conv.js")
    @external_resource Path.join(__DIR__, "image.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "conv.js"))
    end

    asset "image.js" do
      File.read!(Path.join(__DIR__, "image.js"))
    end
  end
end
