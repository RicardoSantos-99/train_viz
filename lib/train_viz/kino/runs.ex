if Code.ensure_loaded?(Kino) do
  defmodule TrainViz.Kino.Runs do
    @moduledoc """
    The runs recorded in a folder, as a table to sort and filter.

        TrainViz.Kino.Runs.new("runs")

    * Pick runs with their checkboxes to overlay their curves (any metric, by epoch) and
      see where their hyperparameters differ.
    * Click a run for everything about it: status, duration, the model's size, the
      data's fingerprint, backend, versions, git commit, artifacts. Its note and tags can
      be edited there (saved to its file with `TrainViz.Runs.annotate/2`).
    * **Open** a run to see it in the widgets its events allow, below the table: the
      curves always, Health, Histograms (with weights), GradientFlow (with gradients),
      Performance (with timing), Generations, the graph (with the model's topology). The
      run is replayed into them under the name `"<run> · <session>"`, so they do not mix
      with a training that is going on.
    * **Compare** opens the picked runs in `TrainViz.Kino.Compare`.
    * **Refresh** lists the folder again (new runs, or the end of a running one).

    `paths` and the filters are those of `TrainViz.Runs.list/2`. Options: `:metric` (the
    metric drawn first; default the validation loss, or the loss), `:id`.
    """

    use Kino.JS
    use Kino.JS.Live
    use TrainViz.Kino.Assets, "runs.js"

    alias TrainViz.{Run, Runs}

    @filters ~w(status tag name hyperparams where)a

    def new(paths, opts \\ []) do
      TrainViz.Args.options!(opts, @filters ++ [:metric, :id], "TrainViz.Kino.Runs.new/2")
      {filters, opts} = Keyword.split(opts, @filters)
      # Fails here, in the cell, on a path that does not exist.
      Runs.list(paths, filters)
      frame = Kino.Frame.new(placeholder: false)

      table =
        Kino.JS.Live.new(__MODULE__, %{
          paths: paths,
          filters: filters,
          frame: frame,
          metric: opts[:metric] && to_string(opts[:metric]),
          id: Keyword.get(opts, :id, :train_viz_runs)
        })

      Kino.Layout.grid([table, frame], columns: 1)
    end

    @impl true
    def init(opts, ctx) do
      {:ok, assign(ctx, opts: opts, runs: Runs.list(opts.paths, opts.filters))}
    end

    @impl true
    def handle_connect(ctx) do
      {:ok, payload(ctx), ctx}
    end

    defp payload(ctx) do
      %{
        runs: Enum.map(ctx.assigns.runs, &to_payload/1),
        metric: ctx.assigns.opts.metric,
        differences: differences(ctx.assigns.runs)
      }
    end

    @impl true
    def handle_event("refresh", _, ctx) do
      ctx = assign(ctx, runs: Runs.list(ctx.assigns.opts.paths, ctx.assigns.opts.filters))
      broadcast_event(ctx, "runs", payload(ctx))
      {:noreply, ctx}
    end

    def handle_event("annotate", %{"key" => key} = params, ctx) do
      case find(ctx, key) do
        nil ->
          {:noreply, ctx}

        run ->
          tags =
            params
            |> Map.get("tags", "")
            |> String.split(",", trim: true)
            |> Enum.map(&String.trim/1)
            |> Enum.reject(&(&1 == ""))

          note = params |> Map.get("note", "") |> String.trim()
          updated = Runs.annotate(run, note: if(note == "", do: nil, else: note), tags: tags)
          runs = Enum.map(ctx.assigns.runs, &if(&1.key == key, do: updated, else: &1))
          ctx = assign(ctx, runs: runs)
          broadcast_event(ctx, "runs", payload(ctx))
          {:noreply, ctx}
      end
    end

    def handle_event("open", %{"key" => key}, ctx) do
      if run = find(ctx, key), do: open(run, ctx.assigns.opts)
      {:noreply, ctx}
    end

    def handle_event("compare", %{"keys" => keys}, ctx) do
      runs = Enum.filter(ctx.assigns.runs, &(&1.key in keys))
      if runs != [], do: compare(runs, ctx.assigns.opts)
      {:noreply, ctx}
    end

    defp find(ctx, key), do: Enum.find(ctx.assigns.runs, &(&1.key == key))

    @doc false
    # The widgets a run's events allow, in the order they are shown.
    def analyses(%Run{has: has, topology: topology}) do
      has = MapSet.new(has)

      [
        {:curves, MapSet.member?(has, :steps) or MapSet.member?(has, :epochs)},
        {:health, MapSet.member?(has, :epochs)},
        {:histograms, MapSet.member?(has, :params)},
        {:gradient_flow, MapSet.member?(has, :gradients)},
        {:performance, MapSet.member?(has, :timing)},
        {:generations, MapSet.member?(has, :generations)},
        {:graph, topology != nil and MapSet.member?(has, :params)}
      ]
      |> Enum.filter(&elem(&1, 1))
      |> Enum.map(&elem(&1, 0))
    end

    @doc false
    # The name a run is replayed under.
    def replay_name(%Run{name: name, session: session}),
      do: "#{name || "run"} · #{String.slice(to_string(session), 0, 6)}"

    defp open(run, opts) do
      as = replay_name(run)
      id = fn kind -> {opts.id, kind} end

      widgets =
        for kind <- analyses(run) do
          case kind do
            :curves -> TrainViz.Kino.curves(run: as, id: id.(:curves))
            :health -> TrainViz.Kino.Health.new(run: as, id: id.(:health))
            :histograms -> TrainViz.Kino.Histograms.new(run: as, id: id.(:histograms))
            :gradient_flow -> TrainViz.Kino.GradientFlow.new(run: as, id: id.(:gradient_flow))
            :performance -> TrainViz.Kino.Performance.new(run: as, id: id.(:performance))
            :generations -> TrainViz.Kino.Generations.new(run: as, id: id.(:generations))
            :graph -> TrainViz.Kino.Graph.new(run.topology, run: as, id: id.(:graph))
          end
        end

      title = Kino.Markdown.new("### #{as}\n#{describe(run)}")
      Kino.Frame.render(opts.frame, Kino.Layout.grid([title | widgets], columns: 1))
      # The widgets are listening already: replay without blocking the table.
      Task.start(fn -> Runs.replay(run, as: as) end)
    end

    defp compare(runs, opts) do
      names = Enum.map(runs, &replay_name/1)

      # The training metrics the runs have (Compare draws the validation ones with them).
      metrics =
        runs
        |> Enum.flat_map(&Map.keys(&1.metrics))
        |> Enum.reject(&String.starts_with?(&1, "validation_"))
        |> Enum.uniq()
        |> Enum.sort_by(&{&1 != "loss", &1})
        |> Enum.take(3)

      widget =
        TrainViz.Kino.Compare.new(
          id: {opts.id, :compare},
          runs: names,
          metrics: if(metrics == [], do: ["loss"], else: metrics)
        )

      Kino.Frame.render(
        opts.frame,
        Kino.Layout.grid([Kino.Markdown.new("### Compare"), widget], columns: 1)
      )

      Task.start(fn -> for run <- runs, do: Runs.replay(run, as: replay_name(run)) end)
    end

    defp describe(run) do
      [
        run.status && "**#{run.status}**",
        run.epochs && "#{run.epochs} epochs",
        run.started_at && Calendar.strftime(run.started_at, "%Y-%m-%d %H:%M"),
        run.path && "`#{Path.basename(run.path)}`"
      ]
      |> Enum.filter(& &1)
      |> Enum.join(" · ")
    end

    defp differences(runs) do
      runs |> Runs.differences() |> Map.keys()
    end

    defp to_payload(%Run{} = run) do
      %{
        key: run.key,
        name: run.name && to_string(run.name),
        file: run.path && Path.basename(run.path),
        session: run.session && to_string(run.session),
        status: run.status && to_string(run.status),
        started_at: run.started_at && DateTime.to_iso8601(run.started_at),
        duration_ms: run.duration_ms,
        epochs: run.epochs,
        epochs_planned: run.epochs_planned,
        steps: run.steps,
        events: run.events,
        params: run.params,
        hyperparams: Map.new(run.hyperparams, fn {k, v} -> {to_string(k), text(v)} end),
        metrics: numbers(run.metrics),
        best: Map.new(run.best, fn {k, {v, e}} -> {k, %{value: finite(v), epoch: e}} end),
        history: Enum.map(run.history, fn %{epoch: e, metrics: m} -> [e, numbers(m)] end),
        has: Enum.map(run.has, &to_string/1),
        analyses: run |> analyses() |> Enum.map(&to_string/1),
        layers: run.topology && Enum.map(run.topology.layers, & &1.units),
        data:
          run.data &&
            %{
              fingerprint: text(run.data.fingerprint),
              shapes: Enum.map(run.data.shapes, &shape/1)
            },
        backend: run.backend,
        compiler: run.compiler,
        versions:
          run.versions && Map.new(run.versions, fn {k, v} -> {to_string(k), to_string(v)} end),
        git: run.git && %{commit: run.git.commit, dirty: run.git.dirty},
        note: run.note,
        tags: run.tags,
        artifacts: Enum.map(run.artifacts, &%{kind: text(&1.kind), path: &1.path})
      }
    end

    defp numbers(map), do: Map.new(map, fn {k, v} -> {to_string(k), finite(v)} end)

    # Numbers only: Nx gives NaN and infinities as atoms, which JSON cannot carry.
    defp finite(v) when is_number(v), do: v
    defp finite(_), do: nil

    defp shape(shape), do: shape |> Tuple.to_list() |> Enum.join("×")

    defp text(v) when is_binary(v), do: v
    defp text(v) when is_atom(v) or is_number(v), do: to_string(v)
    defp text(v), do: inspect(v)
  end
end
