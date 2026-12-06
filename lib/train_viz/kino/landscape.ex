if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Landscape do
    @moduledoc """
    The loss landscape around the training and the path of each run on it, in 2D (colors
    and contour lines) or 3D (drag to turn it). See `TrainViz.Landscape` for what is
    computed.

        TrainViz.Kino.Landscape.new(model, {x, y}, loss: :binary_cross_entropy)

        # then train one or more runs with TrainViz.Axon.attach(run: "...")

    The widget keeps the weights of every epoch (from the epoch events, so `params: false`
    in `TrainViz.Axon.attach/2` leaves it empty) and computes the surface in the
    background each time a run ends. Runs that are still training are projected onto the
    current plane as they go. Several runs share the plane, so they can be compared: for
    a fair comparison, start them from the **same initial weights** (pass the same
    `Axon.ModelState` to `Axon.Loop.run/4`).

    It works from a recording too: `TrainViz.replay/2` emits the same events.

    Options: those of `TrainViz.Landscape.compute/2` (`:loss` is required; `:samples`
    defaults to 256 here, since every point of the grid is a forward pass over them),
    plus:
      * `:runs` — only these run names (default: every run);
      * `:run` — only this run;
      * `:id` — listener id (default `:train_viz_landscape`).

    On the CPU without EXLA, the default 31 × 31 grid takes one or two seconds for a
    small dense network (2 → 8 → 1) and about ten for two hidden layers of 32; other
    layers (convolutions, normalization) go through Axon and are slower. With EXLA as
    the default compiler it is a fraction of a second. Lower `:resolution` or
    `:samples` for large models.
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.Landscape

    @compute ~w(loss samples resolution plane center margin span seed)a

    def new(model, {x, y}, opts) do
      TrainViz.Args.options!(opts, @compute ++ ~w(runs run id)a, "TrainViz.Kino.Landscape.new/3")
      x = TrainViz.Args.tensor!(x, "x")
      y = TrainViz.Args.tensor!(y, "y")
      TrainViz.Args.same_rows!(x, y)
      id = Keyword.get(opts, :id, :train_viz_landscape)
      only = Keyword.get(opts, :runs)
      samples = min(Keyword.get(opts, :samples, 256), Nx.axis_size(x, 0))

      compute =
        opts
        |> Keyword.take(@compute)
        |> Keyword.merge(model: model, data: {x, y}, samples: samples)

      TrainViz.Predict.check_input!(model, x)
      evaluate = Landscape.evaluator(compute)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          compute: Keyword.drop(compute, [:model, :data]),
          evaluate: evaluate,
          samples: samples
        })

      TrainViz.listen(
        id,
        fn _measurements, meta ->
          type = Map.get(meta, :type)
          run = Map.get(meta, :run)

          if type in [:start, :epoch, :done] and (only == nil or run in only) do
            Kino.JS.Live.cast(widget, {type, run, Map.get(meta, :epoch), Map.get(meta, :params)})
          end

          :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         compute: opts.compute,
         evaluate: opts.evaluate,
         samples: opts.samples,
         runs: %{},
         order: [],
         plane: nil,
         result: nil,
         computing: nil,
         again: false,
         progress: nil,
         error: nil,
         without_params: false
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    @impl true
    def handle_cast({:start, run, _epoch, params}, ctx) do
      # The same run name trained again starts a new path.
      snaps = if params, do: [%{epoch: nil, params: params}], else: []
      ctx = ctx |> seen(run) |> put_run(run, %{snaps: snaps, done: false})

      ctx =
        update_in_result(ctx, fn r ->
          %{r | runs: Enum.reject(r.runs, &(&1.run == label(run)))}
        end)

      {:noreply, broadcast(ctx)}
    end

    def handle_cast({:epoch, run, _epoch, nil}, ctx) do
      ctx = seen(ctx, run)

      {:noreply,
       if(ctx.assigns.without_params, do: ctx, else: broadcast(assign(ctx, without_params: true)))}
    end

    def handle_cast({:epoch, run, epoch, params}, ctx) do
      ctx = seen(ctx, run)
      entry = Map.get(ctx.assigns.runs, run, %{snaps: [], done: false})
      max = TrainViz.History.budget(count(params))
      snap = %{epoch: epoch, params: params}
      ctx = put_run(ctx, run, %{entry | snaps: TrainViz.History.push(entry.snaps, snap, max)})
      {:noreply, ctx |> live_point(run, snap) |> broadcast()}
    end

    def handle_cast({:done, run, _epoch, _params}, ctx) do
      ctx = seen(ctx, run)

      ctx =
        case ctx.assigns.runs do
          %{^run => entry} -> put_run(ctx, run, %{entry | done: true})
          _ -> ctx
        end

      {:noreply, ctx |> start_compute() |> broadcast()}
    end

    @impl true
    def handle_event("options", %{"plane" => plane} = params, ctx) do
      plane = if plane == "random", do: :random, else: :pca
      center = Enum.find(ctx.assigns.order, &((label(&1) || "run") == params["center"]))

      compute =
        ctx.assigns.compute
        |> Keyword.put(:plane, plane)
        |> then(
          &if(center == nil,
            do: Keyword.delete(&1, :center),
            else: Keyword.put(&1, :center, center)
          )
        )

      {:noreply, ctx |> assign(compute: compute) |> start_compute() |> broadcast()}
    end

    @impl true
    def handle_info({:progress, ref, done, total}, %{assigns: %{computing: ref}} = ctx),
      do: {:noreply, ctx |> assign(progress: %{done: done, total: total}) |> broadcast()}

    def handle_info({:computed, ref, outcome}, %{assigns: %{computing: ref}} = ctx) do
      ctx = assign(ctx, computing: nil, progress: nil)

      ctx =
        case outcome do
          {:ok, result} ->
            assign(ctx, plane: result.__plane__, result: client(result, ctx.assigns), error: nil)

          {:error, message} ->
            assign(ctx, error: message)
        end

      ctx = if ctx.assigns.again, do: ctx |> assign(again: false) |> start_compute(), else: ctx
      {:noreply, broadcast(ctx)}
    end

    def handle_info(_, ctx), do: {:noreply, ctx}

    ## Computing

    defp start_compute(%{assigns: %{computing: ref}} = ctx) when ref != nil,
      do: assign(ctx, again: true)

    defp start_compute(ctx) do
      trajectories =
        for run <- ctx.assigns.order,
            entry = ctx.assigns.runs[run],
            entry != nil and length(entry.snaps) >= 2,
            do: {run, Enum.reverse(entry.snaps)}

      if trajectories == [] do
        ctx
      else
        me = self()
        ref = make_ref()
        names = Enum.map(trajectories, &elem(&1, 0))
        compute = ctx.assigns.compute

        compute =
          if Keyword.has_key?(compute, :center) and compute[:center] not in names,
            do: Keyword.delete(compute, :center),
            else: compute

        opts =
          compute ++
            [
              evaluate: ctx.assigns.evaluate,
              on_progress: fn done, total -> send(me, {:progress, ref, done, total}) end
            ]

        Task.start(fn ->
          outcome =
            try do
              {:ok, Landscape.compute(trajectories, opts)}
            rescue
              e -> {:error, Exception.message(e)}
            catch
              # An exit (a compiler that went down, a killed process) must not leave the
              # widget waiting forever.
              kind, reason -> {:error, Exception.format_banner(kind, reason)}
            end

          send(me, {:computed, ref, outcome})
        end)

        assign(ctx, computing: ref, progress: %{done: 0, total: compute[:resolution] || 31})
      end
    end

    # A run that keeps training after the surface was computed: project each new epoch.
    defp live_point(%{assigns: %{plane: nil}} = ctx, _run, _snap), do: ctx

    defp live_point(%{assigns: %{plane: plane}} = ctx, run, %{epoch: epoch, params: params}) do
      if Landscape.spec(params) == plane.spec do
        {a, b} = Landscape.project(plane, params)
        loss = ctx.assigns.evaluate.(params)
        point = %{epoch: epoch, a: a, b: b, loss: if(is_number(loss), do: loss)}
        name = label(run)

        update_in_result(ctx, fn r ->
          runs =
            if Enum.any?(r.runs, &(&1.run == name)),
              do:
                Enum.map(
                  r.runs,
                  &if(&1.run == name, do: %{&1 | points: &1.points ++ [point]}, else: &1)
                ),
              else: r.runs ++ [%{run: name, points: start_points(ctx, run, plane) ++ [point]}]

          %{r | runs: runs}
        end)
      else
        ctx
      end
    end

    # The start of a run that began after the surface was computed.
    defp start_points(ctx, run, plane) do
      case ctx.assigns.runs[run] do
        %{snaps: snaps} ->
          for %{epoch: nil, params: params} <- Enum.reverse(snaps) do
            {a, b} = Landscape.project(plane, params)
            loss = ctx.assigns.evaluate.(params)
            %{epoch: nil, a: a, b: b, loss: if(is_number(loss), do: loss)}
          end

        _ ->
          []
      end
    end

    ## State

    defp seen(ctx, run) do
      if run in ctx.assigns.order, do: ctx, else: assign(ctx, order: ctx.assigns.order ++ [run])
    end

    defp put_run(ctx, run, entry), do: assign(ctx, runs: Map.put(ctx.assigns.runs, run, entry))

    defp update_in_result(%{assigns: %{result: nil}} = ctx, _fun), do: ctx
    defp update_in_result(ctx, fun), do: assign(ctx, result: fun.(ctx.assigns.result))

    defp count(params) do
      params
      |> Landscape.spec()
      |> Enum.map(fn {_, shape} -> Tuple.product(shape) end)
      |> Enum.sum()
    end

    defp label(nil), do: nil
    defp label(run) when is_binary(run), do: run
    defp label(run) when is_atom(run), do: Atom.to_string(run)
    defp label(run), do: inspect(run)

    defp client(result, _assigns) do
      %{
        plane: Atom.to_string(result.plane),
        a: result.a,
        b: result.b,
        loss: result.loss,
        explained: result.explained,
        origin: %{run: label(result.origin.run), epoch: result.origin.epoch},
        runs: Enum.map(result.runs, &%{run: label(&1.run), points: &1.points}),
        skipped: Enum.map(result.skipped, &label/1)
      }
    end

    defp broadcast(ctx) do
      broadcast_event(ctx, "state", view(ctx.assigns))
      ctx
    end

    defp view(assigns) do
      %{
        status: status(assigns),
        progress: assigns.progress,
        result: assigns.result,
        samples: assigns.samples,
        colors: Enum.map(assigns.order, &(label(&1) || "run")),
        plane: Atom.to_string(Keyword.get(assigns.compute, :plane, :pca)),
        center: center_label(assigns),
        centers:
          for(
            run <- assigns.order,
            entry = assigns.runs[run],
            entry != nil and length(entry.snaps) >= 2,
            do: label(run) || "run"
          )
      }
    end

    defp center_label(%{compute: compute, result: result}) do
      cond do
        Keyword.has_key?(compute, :center) -> label(compute[:center]) || "run"
        result != nil -> result.origin.run || "run"
        true -> nil
      end
    end

    defp status(%{error: error}) when error != nil, do: "Could not compute the surface: #{error}"

    defp status(%{progress: %{done: done, total: total}}),
      do: "Computing the surface: row #{done} of #{total}…"

    defp status(assigns) do
      training =
        for run <- assigns.order,
            entry = assigns.runs[run],
            entry != nil and not entry.done and entry.snaps != [],
            do: "#{label(run) || "run"} (#{length(entry.snaps)} epochs)"

      cond do
        assigns.result != nil and training != [] ->
          "Training, drawn live on this plane: " <> Enum.join(training, ", ")

        assigns.result != nil ->
          n = length(assigns.result.runs)
          "#{n} #{if n == 1, do: "run", else: "runs"} on the plane"

        training != [] ->
          "Collecting the weights: " <>
            Enum.join(training, ", ") <> ". The surface is drawn when a run ends."

        assigns.without_params ->
          "The epoch events carry no weights: attach without `params: false`."

        true ->
          "Waiting for training."
      end
    end

    @external_resource Path.join(__DIR__, "landscape.js")
    @external_resource Path.join(__DIR__, "scene3d.js")
    @external_resource Path.join(__DIR__, "contour.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "landscape.js"))
    end

    asset "scene3d.js" do
      File.read!(Path.join(__DIR__, "scene3d.js"))
    end

    asset "contour.js" do
      File.read!(Path.join(__DIR__, "contour.js"))
    end
  end
end
