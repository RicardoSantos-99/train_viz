if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Slices do
    @moduledoc """
    For whom does the model fail, live: the error on groups of examples, epoch by
    epoch, and the slices where the errors concentrate (`TrainViz.Slices`).

        TrainViz.Kino.Slices.new(model, x_val, y_val,
          by: [:class, {:feature, "income"}],
          features: feature_names
        )

    * **The error by group** at the epoch shown: a bar per group with its uncertainty
      (± two standard errors), and the average as a dashed line.
    * **The error by epoch** of each group, and the average dashed: a group that climbs
      while the average falls pays for the improvement.
    * **Slices found**: where the errors concentrate, in words, without being told the
      groups, searched again as the training goes; their error by epoch, from the start.
    * The **findings** in words, which go to `TrainViz.Diagnosis` too.

    A selector picks the grouping (each of `:by`, and the slices found); an epoch slider
    and ▶ replay the training. It needs the weights in the epoch events (the default of
    `TrainViz.Axon.attach/2`); a new run (`:start` event) starts over.

    Options: those of `TrainViz.Slices`, and `:run` (only follow this run), `:id`
    (listener id, default `:train_viz_slices`).
    """

    use Kino.JS
    use Kino.JS.Live
    use TrainViz.Kino.Assets, "slices.js"

    alias TrainViz.Slices

    @flush 250

    def new(model, x, y, opts \\ []) do
      TrainViz.Args.options!(
        opts,
        ~w(by features inputs classes task discover min_size top output inverse samples run id)a,
        "TrainViz.Kino.Slices.new/4"
      )

      model =
        if is_map(model) and not is_struct(model), do: TrainViz.Topology.from(model), else: model

      {setup, xs} = Slices.prepare!(model, x, y, opts, "TrainViz.Kino.Slices")
      id = Keyword.get(opts, :id, :train_viz_slices)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          setup: setup,
          x: xs,
          id: id,
          predict: Slices.predictor(model, setup.task, opts)
        })

      TrainViz.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: :start} ->
              Kino.JS.Live.cast(widget, :start)

            %{type: :epoch, params: params} ->
              Kino.JS.Live.cast(widget, {:epoch, meta[:epoch], params, meta[:run]})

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
         setup: opts.setup,
         x: opts.x,
         id: opts.id,
         predict: opts.predict,
         run: nil,
         entries: [],
         last: nil,
         views: [],
         pending: [],
         found: [],
         findings: [],
         scheduled: false,
         error: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns
      s = a.setup

      {:ok,
       %{
         n: s.n,
         task: s.task,
         metric: s.metric,
         searched: s.searched,
         conditions: length(s.candidates),
         groupings: Enum.map(s.groupings, &Map.take(&1, [:name, :labels, :counts])),
         epochs: Enum.reverse(a.views),
         found: a.found,
         findings: a.findings,
         error: a.error
       }, ctx}
    end

    @impl true
    def handle_cast(:start, ctx) do
      broadcast_event(ctx, "reset", %{})

      {:noreply,
       assign(ctx,
         entries: [],
         last: nil,
         views: [],
         pending: [],
         found: [],
         findings: [],
         error: nil
       )}
    end

    def handle_cast({:epoch, epoch, params, run}, ctx) do
      a = ctx.assigns
      errors = Slices.errors(a.setup.task, a.predict.(params, a.x), a.setup.truth)
      obs = errors |> Slices.observe(a.setup) |> Map.put(:epoch, epoch)
      view = view(obs)

      ctx =
        assign(ctx,
          entries: [{obs, Slices.pack(errors)} | a.entries],
          last: errors,
          views: [view | a.views],
          pending: [view | a.pending],
          run: run,
          error: nil
        )

      {:noreply, schedule(ctx)}
    rescue
      e ->
        message = Exception.message(e)
        broadcast_event(ctx, "error", %{message: message})
        {:noreply, assign(ctx, error: message)}
    end

    @impl true
    def handle_info(:flush, ctx) do
      a = ctx.assigns
      entries = Enum.reverse(a.entries)
      by_epoch = for {obs, packed} <- entries, do: {obs.epoch, packed}

      found =
        (a.last || [])
        |> Slices.discover(a.setup)
        |> Enum.map(fn s ->
          s
          |> Map.put(:history, Slices.history(s, a.setup, by_epoch))
          |> Map.update!(:rows, &Enum.take(&1, 50))
        end)

      findings =
        entries |> Enum.map(&elem(&1, 0)) |> Slices.analyze(a.setup, found) |> Map.get(:findings)

      if entries != [],
        do:
          TrainViz.Diagnosis.report(:slices, findings,
            run: a.run,
            epoch: elem(List.last(entries), 0).epoch,
            key: a.id
          )

      broadcast_event(ctx, "update", %{
        epochs: Enum.reverse(a.pending),
        found: found,
        findings: findings
      })

      {:noreply, assign(ctx, pending: [], found: found, findings: findings, scheduled: false)}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    # What the browser draws of an epoch: the error overall and, per grouping, each
    # group's [error, standard error] (nil for an empty group).
    defp view(obs) do
      %{
        epoch: obs.epoch,
        error: obs.error,
        groups:
          for g <- obs.groups do
            g &&
              Enum.map(g, fn
                nil -> nil
                [c, mean, sd] -> [mean, sd / :math.sqrt(c)]
              end)
          end
      }
    end
  end
end
