if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Sharpness do
    @moduledoc """
    How sharp the minimum each run ended in is: the loss when the final weights are
    pushed in random directions, at growing distances. See `TrainViz.Sharpness` for what
    is computed.

        TrainViz.Kino.Sharpness.new(model, {x, y}, loss: :categorical_cross_entropy)

        # then train one or more runs with TrainViz.Axon.attach(run: "...")

    When a run ends (its `:done` event), the widget measures its last epoch's weights in
    the background and adds it to the chart: the median loss against the distance, with
    a band from the 10th to the 90th percentile of the directions, one color per run. A
    curve that stays low further out is a flatter minimum. The table gives each run's
    loss at the minimum and its *reach*, how far the weights can move before the loss
    rises by 0.1. The 3D view shows one run's directions as spokes around the minimum:
    each spoke is the loss along one random direction, so a sharp minimum is a narrow,
    steep funnel and a flat one a wide bowl. The angle between spokes means nothing.

    Every run is measured along the same directions (the same `:seed`), so the curves
    compare. They compare best between runs of the same model on the same data: for
    instance a large batch against a small one, which tends to end sharper.

    `measure/3` adds weights trained elsewhere. The widget needs the weights in the
    epoch events (the default of `TrainViz.Axon.attach/2`); a recording works too.

    Options: those of `TrainViz.Sharpness.profile/2` (`:loss` is required; `:samples`
    defaults to 512), plus:
      * `:runs` — only these run names (default: every run);
      * `:run` — only this run;
      * `:id` — listener id (default `:train_viz_sharpness`).

    Each run costs `directions × radii` forward passes over the samples (240 by
    default): a few seconds for a small network on the CPU, less with EXLA.
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.Sharpness

    @profile ~w(loss samples radii directions seed rise)a

    def new(model, {x, y}, opts) do
      TrainViz.Args.options!(opts, @profile ++ ~w(runs run id)a, "TrainViz.Kino.Sharpness.new/3")
      x = TrainViz.Args.tensor!(x, "x")
      y = TrainViz.Args.tensor!(y, "y")
      TrainViz.Args.same_rows!(x, y)
      id = Keyword.get(opts, :id, :train_viz_sharpness)
      only = opts[:runs] && Enum.map(opts[:runs], &to_string/1)
      TrainViz.Predict.check_input!(model, x)

      profile =
        opts
        |> Keyword.take(@profile)
        |> Keyword.merge(model: model, data: {x, y})
        |> Keyword.put_new(:samples, 512)

      # Built once: an Axon model is compiled here, not for every run.
      evaluate = TrainViz.Landscape.evaluator(profile)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          profile:
            profile |> Keyword.drop([:model, :data, :loss]) |> Keyword.put(:evaluate, evaluate),
          rise: Keyword.get(opts, :rise, 0.1)
        })

      TrainViz.listen(
        id,
        fn _measurements, meta ->
          type = Map.get(meta, :type)
          run = label(Map.get(meta, :run))

          if type in [:start, :epoch, :done] and (only == nil or run in only) do
            Kino.JS.Live.cast(widget, {type, run, Map.get(meta, :epoch), Map.get(meta, :params)})
          end

          :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    @doc """
    Measures `params` (a parameter map or an `Axon.ModelState`) under the name `run`, as
    if a run of that name had just ended.
    """
    def measure(widget, run, params) do
      Kino.JS.Live.cast(widget, {:measure, label(run), nil, params})
      widget
    end

    defp label(nil), do: "run"
    defp label(run), do: to_string(run)

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         profile: opts.profile,
         rise: opts.rise,
         last: %{},
         queue: [],
         job: nil,
         progress: nil,
         results: [],
         error: nil
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx), ctx}

    @impl true
    def handle_cast({:start, run, _epoch, params}, ctx),
      do: {:noreply, assign(ctx, last: Map.put(ctx.assigns.last, run, {nil, params}))}

    def handle_cast({:epoch, run, epoch, params}, ctx) when params != nil,
      do: {:noreply, assign(ctx, last: Map.put(ctx.assigns.last, run, {epoch, params}))}

    def handle_cast({:done, run, _epoch, _params}, ctx) do
      case ctx.assigns.last do
        %{^run => {epoch, params}} when params != nil ->
          {:noreply, ctx |> enqueue(run, epoch, params)}

        _ ->
          {:noreply, failed(ctx, "#{run} ended without weights in its epoch events")}
      end
    end

    def handle_cast({:measure, run, epoch, params}, ctx),
      do: {:noreply, enqueue(ctx, run, epoch, TrainViz.Landscape.data(params))}

    def handle_cast(_other, ctx), do: {:noreply, ctx}

    defp enqueue(ctx, run, epoch, params) do
      ctx = assign(ctx, queue: ctx.assigns.queue ++ [{run, epoch, params}])
      ctx = if ctx.assigns.job, do: ctx, else: next(ctx)
      broadcast(ctx)
    end

    # Measures the next run of the queue in another process.
    defp next(%{assigns: %{queue: []}} = ctx), do: assign(ctx, job: nil, progress: nil)

    defp next(ctx) do
      [{run, epoch, params} | rest] = ctx.assigns.queue
      me = self()
      opts = Keyword.put(ctx.assigns.profile, :on_progress, &send(me, {:progress, &1, &2}))

      {_pid, ref} =
        spawn_monitor(fn -> exit({:done, Sharpness.profile(params, opts)}) end)

      assign(ctx, queue: rest, job: %{ref: ref, run: run, epoch: epoch}, progress: {0, 1})
    end

    @impl true
    def handle_info({:progress, done, total}, ctx) do
      ctx = assign(ctx, progress: {done, total})

      broadcast_event(ctx, "progress", %{
        run: ctx.assigns.job && ctx.assigns.job.run,
        done: done,
        total: total
      })

      {:noreply, ctx}
    end

    def handle_info(
          {:DOWN, ref, :process, _pid, reason},
          %{assigns: %{job: %{ref: ref} = job}} = ctx
        ) do
      ctx =
        case reason do
          {:done, profile} ->
            result = Map.merge(profile, %{run: job.run, epoch: job.epoch})
            results = Enum.reject(ctx.assigns.results, &(&1.run == job.run)) ++ [result]
            assign(ctx, results: results, error: nil)

          reason ->
            failed(ctx, "#{job.run}: #{Exception.format_exit(reason)}")
        end

      {:noreply, ctx |> next() |> broadcast()}
    end

    def handle_info(_message, ctx), do: {:noreply, ctx}

    defp failed(ctx, message) do
      ctx = assign(ctx, error: message)
      broadcast(ctx)
    end

    defp broadcast(ctx) do
      broadcast_event(ctx, "state", view(ctx))
      ctx
    end

    defp view(ctx) do
      a = ctx.assigns

      %{
        results: Enum.map(a.results, &client/1),
        rise: a.rise,
        computing: a.job && a.job.run,
        progress: a.progress && Tuple.to_list(a.progress),
        queued: Enum.map(a.queue, &elem(&1, 0)),
        error: a.error
      }
    end

    defp client(r) do
      Map.take(r, [:run, :epoch, :base, :radii, :median, :low, :high, :reach, :directions])
    end

    @external_resource Path.join(__DIR__, "sharpness.js")
    @external_resource Path.join(__DIR__, "scene3d.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "sharpness.js"))
    end

    asset "scene3d.js" do
      File.read!(Path.join(__DIR__, "scene3d.js"))
    end
  end
end
