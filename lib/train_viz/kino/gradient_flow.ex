if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.GradientFlow do
    @moduledoc """
    The gradient of every layer, epoch by epoch, as a heatmap: one row per layer (input
    side at the top), one column per epoch, the color the size of the gradient on a log
    scale.

        TrainViz.Kino.GradientFlow.new(model)

        model
        |> Axon.Loop.trainer(...)
        |> TrainViz.Axon.attach(model: model, loss: :categorical_cross_entropy, gradients: {x_sample, y_sample})
        |> Axon.Loop.run(...)

    Vanishing gradients show as rows that fade to black toward the input: the first
    layers get almost nothing and stop learning. Exploding ones as rows that burn
    brighter epoch after epoch, then turn into crossed cells when the values stop being
    finite. `TrainViz.Health` raises the alert; this shows where and when.

    Two measures:
      * **gradient** — `‖∂loss/∂W‖` of each layer's kernel, on the fixed sample the
        adapter's `gradients:` option gives (without it, this view stays empty);
      * **update** — `‖W_now − W_before‖ / ‖W_now‖`, how much each layer's weights changed
        in the epoch, relative to their size: what the optimizer did with the gradients.
        Always available. A layer far below the others has stopped learning; one far
        above is being thrown around.

    Beyond 16 layers the rows are blocks of layers (`TrainViz.Blocks`), their norms
    combined.

    Options:
      * `:group` — `:auto` (default), `false` (one row per layer) or a function from a
        layer name to its group;
      * `:run` — only follow this run;
      * `:id` — listener id (default `:train_viz_gradient_flow`).

    `model` (an Axon model or a `TrainViz.Topology`) only gives the order of the layers;
    without it they are sorted by name.
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.{Blocks, Linalg, Topology}

    @max_epochs 2000

    def new(model_or_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(model, opts) do
      TrainViz.Args.options!(opts, ~w(group run id)a, "TrainViz.Kino.GradientFlow.new/2")
      id = Keyword.get(opts, :id, :train_viz_gradient_flow)

      order =
        case model do
          nil -> nil
          %Axon{} -> model |> Topology.named_nodes() |> Enum.map(& &1.name)
          %{layers: layers} -> Enum.map(layers, & &1.name)
        end

      widget =
        Kino.JS.Live.new(__MODULE__, %{order: order, group: Keyword.get(opts, :group, :auto)})

      TrainViz.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: type} when type in [:start, :epoch] ->
              Kino.JS.Live.cast(
                widget,
                {type, Map.get(meta, :epoch), Map.get(meta, :params), Map.get(meta, :gradients)}
              )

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
         order: opts.order,
         group: opts.group,
         rows: nil,
         columns: [],
         previous: nil
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx), ctx}

    @impl true
    def handle_cast({:start, _epoch, params, _gradients}, ctx) do
      ctx = assign(ctx, rows: nil, columns: [], previous: params && kernels(ctx, params))
      broadcast_event(ctx, "reset", view(ctx))
      {:noreply, ctx}
    end

    def handle_cast({:epoch, epoch, params, gradients}, ctx) do
      current = params && kernels(ctx, params)
      grads = gradients && kernels(ctx, gradients)
      names = Enum.map(current || grads || [], &elem(&1, 0))

      if names == [] do
        {:noreply, ctx}
      else
        rows = ctx.assigns.rows || Blocks.group(names, ctx.assigns.group)
        previous = ctx.assigns.previous && Map.new(ctx.assigns.previous)
        current_map = current && Map.new(current)
        grads_map = grads && Map.new(grads)

        column = %{
          epoch: epoch,
          gradient:
            grads_map && Enum.map(rows, fn {_, members} -> combined(members, grads_map) end),
          update:
            previous && current_map &&
              Enum.map(rows, fn {_, members} -> update_ratio(members, current_map, previous) end)
        }

        columns = TrainViz.History.push(ctx.assigns.columns, column, @max_epochs)
        # A new run's first epoch, or the history was thinned: the client starts over.
        first = ctx.assigns.rows == nil or length(columns) <= length(ctx.assigns.columns)
        ctx = assign(ctx, rows: rows, columns: columns, previous: current || ctx.assigns.previous)

        if first,
          do: broadcast_event(ctx, "reset", view(ctx)),
          else: broadcast_event(ctx, "column", column)

        {:noreply, ctx}
      end
    rescue
      e ->
        broadcast_event(ctx, "error", %{message: Exception.message(e)})
        {:noreply, ctx}
    end

    defp kernels(ctx, params) do
      params
      |> TrainViz.Landscape.data()
      |> Topology.kernel_layers(ctx.assigns.order)
      |> Enum.map(fn {name, p} -> {name, p["kernel"]} end)
    end

    # The norm of a group: √(Σ ‖member‖²); "nan" when a value is not finite.
    defp combined(members, tensors) do
      members
      |> Enum.filter(&tensors[&1])
      |> Enum.map(&Linalg.norm(tensors[&1]))
      |> sum_squares()
    end

    defp update_ratio(members, current, previous) do
      changes =
        for m <- members,
            previous[m] && current[m] && Nx.shape(previous[m]) == Nx.shape(current[m]),
            do: Linalg.distance(current[m], previous[m])

      size = combined(members, current)
      change = sum_squares(changes)

      cond do
        changes == [] -> nil
        change == "nan" or size == "nan" -> "nan"
        size > 0 -> change / size
        true -> nil
      end
    end

    defp sum_squares([]), do: nil

    defp sum_squares(values) do
      if Enum.all?(values, &is_number/1),
        do: values |> Enum.map(&(&1 * &1)) |> Enum.sum() |> :math.sqrt(),
        else: "nan"
    end

    defp view(ctx) do
      a = ctx.assigns

      %{
        rows:
          Enum.map(a.rows || [], fn {label, members} ->
            %{name: label, members: length(members)}
          end),
        columns: Enum.reverse(a.columns)
      }
    end

    @external_resource Path.join(__DIR__, "gradient_flow.js")
    @external_resource Path.join(__DIR__, "image.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "gradient_flow.js"))
    end

    asset "image.js" do
      File.read!(Path.join(__DIR__, "image.js"))
    end
  end
end
