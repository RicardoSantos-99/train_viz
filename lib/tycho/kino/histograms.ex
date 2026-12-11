if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Histograms do
    @moduledoc """
    Per-layer distributions, every epoch, TensorBoard style.

        Tycho.Kino.Histograms.new(model, inputs: x)

    For each layer with a kernel (dense, convolution...):

      * **weights**: histogram of the epoch shown, with the dashed outline of the first
        epoch to compare; mean, standard deviation and the update/weight ratio
        (`‖W_now − W_previous‖ / ‖W_now‖`, per epoch: divided by the epochs in between
        when the widget skipped some to keep up), which shows how much the layer still
        changes;
      * **weights over time**: percentile bands (0 to 100, 7 to 93, 16 to 84, 31 to 69 and the
        median) epoch by epoch;
      * **gradients** (if training emits them; see `Tycho.Axon.attach/2`, option
        `:gradients`): histogram and norm, with a warning when they vanish;
      * **activations** (with `:inputs`, for chains of dense layers): histogram of the
        activations on those inputs, with the count of **dead** neurons (a ReLU that is
        zero on all of them) and **saturated** ones (tanh or sigmoid stuck at the extremes
        on 95% of them), and on how many rows.

    The statistics are computed on the server with Nx, outside the training process; the
    browser only gets a fixed-size summary per layer (percentiles and a sample of up to
    #{1024} values), so the widget works the same for 10 weights or 10 million.

    Options:
      * `:inputs`: an `{n, features}` tensor to compute the activations on;
      * `:samples`: how many rows of it, evenly spaced (default 500; `:all` for all). A
        neuron is counted as dead when it is zero on all of those: one that only answers
        to a few rows is dead on 500 of them and alive on 20,000, so the count says how
        many it looked at;
      * `:group`: `:auto` (default): beyond 16 layers, one panel per block of layers,
        their kernels summarized together (see `Tycho.Blocks`); `false` for one panel
        per layer, or a function from a layer name to its group;
      * `:run`: only listen to the training attached with this same `run:`;
      * `:id`: listener id (default `:tycho_histograms`).

    Without a model (`new(opts)`), it shows only weights and gradients, layers in name order.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "histograms.js"

    @max_history 300
    @samples 500
    @sample 1024
    @max_sorted 100_000
    @percentiles [0, 7, 16, 31, 50, 69, 84, 93, 100]

    def new(model_or_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(model, opts) do
      Tycho.Args.options!(opts, ~w(inputs samples group run id)a, "Tycho.Kino.Histograms.new/2")
      id = Keyword.get(opts, :id, :tycho_histograms)

      topology =
        case model && Tycho.Topology.try_from(model) do
          {:ok, t} -> t
          _ -> nil
        end

      samples =
        case opts[:inputs] do
          nil ->
            if opts[:samples],
              do:
                raise(
                  ArgumentError,
                  "samples: is how many rows of inputs: to use: give inputs: too"
                )

            nil

          x ->
            if topology && Nx.axis_size(x, 1) != topology.input.units do
              raise ArgumentError,
                    ":inputs must have #{topology.input.units} columns, got: #{inspect(Nx.shape(x))}"
            end

            {[taken], _} = Tycho.Args.sample([x], rows!(opts[:samples], x))
            taken
        end

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          topology: topology,
          samples: topology && samples,
          group: Keyword.get(opts, :group, :auto),
          n_samples: if(topology && samples, do: Nx.axis_size(samples, 0), else: 0),
          n_inputs: if(topology && samples, do: Nx.axis_size(opts[:inputs], 0), else: 0)
        })

      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        id,
        fn
          _measurements, %{type: :start} ->
            Tycho.Kino.Relay.cast(relay, :start)

          _measurements, %{type: :epoch, params: params} = meta ->
            msg = {:params, Map.get(meta, :epoch), params, Map.get(meta, :gradients)}
            Tycho.Kino.Relay.cast(relay, msg, :epoch)

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp rows!(nil, _x), do: @samples
    defp rows!(:all, x), do: Nx.axis_size(x, 0)
    defp rows!(n, _x) when is_integer(n) and n > 0, do: n

    defp rows!(other, _x),
      do:
        raise(
          ArgumentError,
          "samples: must be a number of rows of :inputs, or :all, got: #{inspect(other)}"
        )

    ## Summaries

    @doc false
    def summarize(%Nx.Tensor{} = t, previous \\ nil) do
      values = Tycho.Linalg.floats(t)
      flat = Nx.flatten(t)
      stats = if values, do: list_stats(values), else: nx_stats(Nx.as_type(flat, :f64))

      change =
        case previous do
          %Nx.Tensor{} = p when p.shape == t.shape ->
            d = Tycho.Linalg.distance(t, p)
            if is_number(d) and is_number(stats.norm), do: d / max(stats.norm, 1.0e-12)

          _ ->
            nil
        end

      Map.merge(stats, %{change: change, sample: sample(flat)})
    end

    # Percentiles from at most 100,000 values at fixed strides (the ends are the exact
    # minimum and maximum): sorting a large model's weights would take longer than the
    # epoch, and the bands drawn do not need more.
    defp nx_stats(flat) do
      sorted = flat |> strided(@max_sorted) |> Nx.sort()
      m = Nx.size(sorted)

      %{
        n: Nx.size(flat),
        mean: flat |> Nx.mean() |> Nx.to_number(),
        sd: flat |> Nx.standard_deviation() |> Nx.to_number(),
        absmax: flat |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number(),
        norm: flat |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number(),
        pct:
          sorted
          |> Nx.take(Nx.tensor(positions(m)))
          |> Nx.to_list()
          |> ends(Nx.to_number(Nx.reduce_min(flat)), Nx.to_number(Nx.reduce_max(flat)))
      }
    end

    # The same on Nx.BinaryBackend, with the values as a list: Nx.sort there is about
    # twenty times slower than Enum.sort.
    defp list_stats(values) do
      [first | _] = values

      {n, sum, squares, lo, hi} =
        Enum.reduce(values, {0, 0.0, 0.0, first, first}, fn x, {n, s, q, lo, hi} ->
          {n + 1, s + x, q + x * x, min(lo, x), max(hi, x)}
        end)

      mean = sum / n
      variance = Enum.reduce(values, 0.0, fn x, acc -> acc + (x - mean) * (x - mean) end) / n
      step = max(1, ceil(n / @max_sorted))
      sorted = values |> Enum.take_every(step) |> Enum.sort() |> List.to_tuple()

      %{
        n: n,
        mean: mean,
        sd: :math.sqrt(variance),
        absmax: max(abs(lo), abs(hi)),
        norm: :math.sqrt(squares),
        pct: positions(tuple_size(sorted)) |> Enum.map(&elem(sorted, &1)) |> ends(lo, hi)
      }
    end

    defp ends([_ | rest], lo, hi), do: [lo | List.replace_at(rest, -1, hi)]

    defp positions(m), do: Enum.map(@percentiles, &round(&1 / 100 * (m - 1)))

    defp sample(flat), do: Tycho.Activations.sample(flat, @sample)
    defp strided(flat, max), do: Tycho.Activations.strided(flat, max)

    @doc false
    def snapshot(epoch, params, gradients, assigns) do
      order = assigns.topology && Enum.map(assigns.topology.layers, & &1.name)
      activation = Map.new((assigns.topology || %{layers: []}).layers, &{&1.name, &1.activation})
      prev = assigns.previous
      gap = Tycho.Kino.Relay.gap(epoch, Map.get(assigns, :previous_epoch))
      grads = if gradients, do: Map.new(Tycho.Topology.kernel_layers(gradients)), else: %{}

      kernels =
        Map.new(Tycho.Topology.kernel_layers(params, order), fn {n, p} -> {n, p["kernel"]} end)

      names = params |> Tycho.Topology.kernel_layers(order) |> Enum.map(&elem(&1, 0))
      groups = Tycho.Blocks.group(names, Map.get(assigns, :group, :auto))

      acts =
        if assigns.topology && assigns.samples && length(groups) == length(names),
          do:
            order
            |> Enum.zip(Tycho.Activations.summarize(assigns.topology, params, assigns.samples))
            |> Map.new(),
          else: %{}

      # One panel per group: a block's kernels are summarized together.
      {layers, current} =
        Enum.map_reduce(groups, %{}, fn {label, members}, current ->
          weights = joined(members, kernels)
          grad_members = Enum.map(members, &(grads[&1] && grads[&1]["kernel"]))

          gradients =
            if Enum.all?(grad_members), do: grad_members |> Enum.map(&Nx.flatten/1) |> concat()

          single = if match?([_], members), do: hd(members)

          layer = %{
            name: label,
            members: length(members),
            activation: if(single, do: activation[single]),
            weights: weights |> summarize(prev[label]) |> per_epoch(gap),
            gradients: gradients && summarize(gradients),
            activations: if(single, do: acts[single])
          }

          {layer, Map.put(current, label, weights)}
        end)

      {%{epoch: epoch, layers: layers}, current}
    end

    defp per_epoch(%{change: change} = stats, gap) when is_number(change),
      do: %{stats | change: change / gap}

    defp per_epoch(stats, _gap), do: stats

    defp joined([one], kernels), do: kernels[one]
    defp joined(members, kernels), do: members |> Enum.map(&Nx.flatten(kernels[&1])) |> concat()

    defp concat([one]), do: one
    defp concat(list), do: Nx.concatenate(list)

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
         opts: %{n_samples: a.n_samples, n_inputs: a.n_inputs, max_history: @max_history},
         history: Enum.reverse(a.history),
         error: a.error
       }, ctx}
    end

    @impl true
    # Another training: its first epoch is what its weights are compared with.
    def handle_cast(:start, ctx) do
      broadcast_event(ctx, "reset", %{})
      {:noreply, assign(ctx, history: [], previous: nil, previous_epoch: nil)}
    end

    def handle_cast({:params, epoch, params, gradients}, ctx) do
      {snap, kernels} = snapshot(epoch, params, gradients, ctx.assigns)
      broadcast_event(ctx, "snapshot", snap)

      {:noreply,
       ctx
       |> update(:history, &Tycho.History.push(&1, snap, @max_history))
       |> assign(previous: kernels, previous_epoch: epoch)}
    rescue
      e ->
        message = "could not summarize: " <> Exception.message(e)
        broadcast_event(ctx, "error", message)
        {:noreply, assign(ctx, error: message)}
    end
  end
end
