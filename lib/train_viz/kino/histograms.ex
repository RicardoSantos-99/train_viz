if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Histograms do
    @moduledoc """
    Per-layer distributions, every epoch, TensorBoard style.

        TrainViz.Kino.Histograms.new(model, samples: x)

    For each dense layer:

      * **weights**: histogram of the epoch shown, with the dashed outline of the first
        epoch to compare; mean, standard deviation and the update/weight ratio
        (`‖W_now − W_previous‖ / ‖W_now‖`), which shows how much the layer still changes;
      * **weights over time**: percentile bands (0–100, 7–93, 16–84, 31–69 and the
        median) epoch by epoch;
      * **gradients** (if training emits them; see `TrainViz.Axon.attach/2`, option
        `:gradients`): histogram and norm, with a warning when they vanish;
      * **activations** (with `:samples`): histogram of the activations on the samples,
        with the count of **dead** neurons (ReLU always zero) and **saturated** ones (tanh
        or sigmoid stuck at the extremes on 95% of the samples).

    Options:
      * `:samples` — an `{n, inputs}` tensor to compute the activations (up to 500 rows);
      * `:run` — only listen to the training attached with this same `run:`;
      * `:id` — listener id (default `:train_viz_histograms`).

    Without a model (`new(opts)`), it shows only weights and gradients, layers in name order.
    """

    use Kino.JS
    use Kino.JS.Live

    @max_history 500
    @max_samples 500

    def new(model_or_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(model, opts) do
      id = Keyword.get(opts, :id, :train_viz_histograms)
      topology = model && TrainViz.Topology.from(model)
      order = topology && Enum.map(topology.layers, & &1.name)

      samples =
        case opts[:samples] do
          nil ->
            nil

          x ->
            if topology && Nx.axis_size(x, 1) != topology.input.units do
              raise ArgumentError,
                    ":samples must have #{topology.input.units} columns, got: #{inspect(Nx.shape(x))}"
            end

            x |> Nx.slice_along_axis(0, min(Nx.axis_size(x, 0), @max_samples)) |> Nx.to_list()
        end

      widget = Kino.JS.Live.new(__MODULE__, %{topology: topology, samples: samples})

      TrainViz.listen(
        id,
        fn
          _measurements, %{type: :epoch, params: params} = meta ->
            gradients =
              case meta do
                %{gradients: g} -> TrainViz.Kino.Graph.layers(g, order)
                _ -> nil
              end

            snap = {Map.get(meta, :epoch), TrainViz.Kino.Graph.layers(params, order), gradients}
            Kino.JS.Live.cast(widget, {:snapshot, snap})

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
    def handle_cast({:snapshot, {epoch, layers, gradients}}, ctx) do
      snap = %{epoch: epoch, layers: layers, gradients: gradients}
      broadcast_event(ctx, "snapshot", snap)
      {:noreply, update(ctx, :history, &Enum.take([snap | &1], @max_history))}
    end

    @external_resource Path.join(__DIR__, "histograms.js")
    @external_resource Path.join(__DIR__, "network.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "histograms.js"))
    end

    asset "network.js" do
      File.read!(Path.join(__DIR__, "network.js"))
    end
  end
end
