if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Histograms do
    @moduledoc """
    Per-layer distributions, every epoch, TensorBoard style.

        TrainViz.Kino.Histograms.new(model, samples: x)

    For each layer with a kernel (dense, convolution...):

      * **weights**: histogram of the epoch shown, with the dashed outline of the first
        epoch to compare; mean, standard deviation and the update/weight ratio
        (`‖W_now − W_previous‖ / ‖W_now‖`), which shows how much the layer still changes;
      * **weights over time**: percentile bands (0–100, 7–93, 16–84, 31–69 and the
        median) epoch by epoch;
      * **gradients** (if training emits them; see `TrainViz.Axon.attach/2`, option
        `:gradients`): histogram and norm, with a warning when they vanish;
      * **activations** (with `:samples`, for chains of dense layers): histogram of the
        activations on the samples, with the count of **dead** neurons (ReLU always zero)
        and **saturated** ones (tanh or sigmoid stuck at the extremes on 95% of the samples).

    The statistics are computed on the server with Nx, outside the training process; the
    browser only gets a fixed-size summary per layer (percentiles and a sample of up to
    #{1024} values), so the widget works the same for 10 weights or 10 million.

    Options:
      * `:samples` — an `{n, inputs}` tensor to compute the activations (up to 500 rows);
      * `:run` — only listen to the training attached with this same `run:`;
      * `:id` — listener id (default `:train_viz_histograms`).

    Without a model (`new(opts)`), it shows only weights and gradients, layers in name order.
    """

    use Kino.JS
    use Kino.JS.Live

    @max_history 300
    @max_samples 500
    @sample 1024
    @percentiles [0, 7, 16, 31, 50, 69, 84, 93, 100]

    def new(model_or_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(model, opts) do
      id = Keyword.get(opts, :id, :train_viz_histograms)

      topology =
        case model && TrainViz.Topology.try_from(model) do
          {:ok, t} -> t
          _ -> nil
        end

      samples =
        case opts[:samples] do
          nil ->
            nil

          x ->
            if topology && Nx.axis_size(x, 1) != topology.input.units do
              raise ArgumentError,
                    ":samples must have #{topology.input.units} columns, got: #{inspect(Nx.shape(x))}"
            end

            Nx.slice_along_axis(x, 0, min(Nx.axis_size(x, 0), @max_samples))
        end

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          topology: topology,
          samples: topology && samples,
          n_samples: if(topology && samples, do: Nx.axis_size(samples, 0), else: 0)
        })

      TrainViz.listen(
        id,
        fn
          _measurements, %{type: :epoch, params: params} = meta ->
            msg = {:params, Map.get(meta, :epoch), params, Map.get(meta, :gradients)}
            Kino.JS.Live.cast(widget, msg)

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    ## Summaries

    @doc false
    # Statistics of a tensor: size, mean, standard deviation, largest |value|, norm,
    # percentiles and a sample at fixed positions (the same ones every epoch).
    def summarize(%Nx.Tensor{} = t, previous \\ nil) do
      flat = t |> Nx.flatten() |> Nx.as_type(:f64)
      n = Nx.size(flat)
      sorted = Nx.sort(flat)
      idx = Nx.tensor(Enum.map(@percentiles, &round(&1 / 100 * (n - 1))))
      norm = flat |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number()

      change =
        case previous do
          %Nx.Tensor{} = p when p.shape == t.shape ->
            diff = flat |> Nx.subtract(Nx.flatten(Nx.as_type(p, :f64))) |> Nx.pow(2) |> Nx.sum()
            diff |> Nx.sqrt() |> Nx.to_number() |> Kernel./(max(norm, 1.0e-12))

          _ ->
            nil
        end

      %{
        n: n,
        mean: flat |> Nx.mean() |> Nx.to_number(),
        sd: flat |> Nx.standard_deviation() |> Nx.to_number(),
        absmax: flat |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number(),
        norm: norm,
        change: change,
        pct: sorted |> Nx.take(idx) |> Nx.to_list(),
        sample: sample(flat)
      }
    end

    defp sample(flat) do
      n = Nx.size(flat)
      step = max(1, ceil(n / @sample))
      count = div(n - 1, step) + 1

      flat
      |> Nx.slice([0], [(count - 1) * step + 1], strides: [step])
      |> Nx.to_list()
      |> Enum.map(&round5/1)
    end

    defp round5(v) when is_float(v), do: Float.round(v, 5)
    defp round5(v), do: v

    @doc false
    # Activations of each layer on the samples: a value sample, the range to plot and the
    # dead and saturated neurons.
    def activations(topology, params, x) do
      topology
      |> TrainViz.Topology.forward(params, x)
      |> Enum.zip(topology.layers)
      |> Enum.map(fn {a, %{activation: act}} ->
        {lo, hi} = range(act, a)

        %{
          sample: sample(Nx.flatten(a)),
          lo: lo,
          hi: hi,
          units: Nx.axis_size(a, 1),
          dead: dead(act, a),
          saturated: saturated(act, a)
        }
      end)
    end

    defp range(act, _) when act in ["sigmoid", "hard_sigmoid", "softmax"], do: {0.0, 1.0}
    defp range(act, _) when act in ["tanh", "softsign", "hard_tanh"], do: {-1.0, 1.0}

    defp range(_, a) do
      {mn, mx} = {Nx.to_number(Nx.reduce_min(a)), Nx.to_number(Nx.reduce_max(a))}
      if mn >= 0, do: {0.0, max(mx, 1.0e-6)}, else: {mn, mx}
    end

    defp dead(act, a) when act in ["relu", "relu6"] do
      a |> Nx.reduce_max(axes: [0]) |> Nx.less_equal(1.0e-6) |> indices()
    end

    defp dead(_, _), do: []

    defp saturated(act, a) do
      extreme =
        cond do
          act in ["tanh", "softsign", "hard_tanh"] ->
            Nx.greater(Nx.abs(a), 0.97)

          act in ["sigmoid", "hard_sigmoid"] ->
            Nx.logical_or(Nx.less(a, 0.03), Nx.greater(a, 0.97))

          true ->
            nil
        end

      if extreme do
        extreme |> Nx.mean(axes: [0]) |> Nx.greater_equal(0.95) |> indices()
      else
        []
      end
    end

    defp indices(mask) do
      mask
      |> Nx.to_list()
      |> Enum.with_index()
      |> Enum.flat_map(fn {m, i} -> if m == 1, do: [i], else: [] end)
    end

    @doc false
    def snapshot(epoch, params, gradients, assigns) do
      order = assigns.topology && Enum.map(assigns.topology.layers, & &1.name)
      activation = Map.new((assigns.topology || %{layers: []}).layers, &{&1.name, &1.activation})
      prev = assigns.previous
      grads = if gradients, do: Map.new(TrainViz.Topology.kernel_layers(gradients)), else: %{}

      acts =
        if assigns.topology && assigns.samples,
          do:
            Enum.zip(order, activations(assigns.topology, params, assigns.samples)) |> Map.new(),
          else: %{}

      layers =
        for {name, p} <- TrainViz.Topology.kernel_layers(params, order) do
          %{
            name: name,
            activation: activation[name],
            weights: summarize(p["kernel"], prev[name]),
            gradients: (g = grads[name]) && summarize(g["kernel"]),
            activations: acts[name]
          }
        end

      kernels =
        for {name, p} <- TrainViz.Topology.kernel_layers(params),
            into: %{},
            do: {name, p["kernel"]}

      {%{epoch: epoch, layers: layers}, kernels}
    end

    ## Kino.JS.Live

    @impl true
    def init(opts, ctx) do
      {:ok, assign(ctx, Map.merge(opts, %{history: [], previous: %{}, error: nil}))}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns

      {:ok,
       %{
         opts: %{n_samples: a.n_samples, max_history: @max_history},
         history: Enum.reverse(a.history),
         error: a.error
       }, ctx}
    end

    @impl true
    def handle_cast({:params, epoch, params, gradients}, ctx) do
      {snap, kernels} = snapshot(epoch, params, gradients, ctx.assigns)
      broadcast_event(ctx, "snapshot", snap)

      {:noreply,
       ctx
       |> update(:history, &TrainViz.History.push(&1, snap, @max_history))
       |> assign(previous: kernels)}
    rescue
      e ->
        message = "could not summarize: " <> Exception.message(e)
        broadcast_event(ctx, "error", message)
        {:noreply, assign(ctx, error: message)}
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
