if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule TrainViz.Kino.Compare do
    @moduledoc """
    Compares trainings: the curves of every run overlaid, one color per run, and a
    summary table updated every epoch.

        TrainViz.Kino.Compare.new(metrics: ["loss", "accuracy"])

        loop |> TrainViz.Axon.attach(run: "adam 0.01", hyperparams: [lr: 0.01])

    Listens to **every** run (that is the point of the widget). Each one is identified by
    the `run:` given to `TrainViz.Axon.attach/2`; the `hyperparams:` show up in the table
    and in the tooltip.

    Options:
      * `:metrics` — which metrics to plot, one chart each (default `["loss", "accuracy"]`);
      * `:smoothing` — exponential moving average factor, from 0 (none) to 0.99 (default
        0.6), as in TensorBoard. The raw curve shows faintly behind the smoothed one;
      * `:window` — how many points to keep per chart (default 5000);
      * `:id` — listener id (default `:train_viz_compare`).
    """

    alias VegaLite, as: Vl

    def new(opts \\ []) do
      id = Keyword.get(opts, :id, :train_viz_compare)
      metrics = opts |> Keyword.get(:metrics, ["loss", "accuracy"]) |> Enum.map(&to_string/1)
      alpha = opts |> Keyword.get(:smoothing, 0.6) |> max(0.0) |> min(0.99)
      window = Keyword.get(opts, :window, 5000)

      charts = Map.new(metrics, &{&1, chart(&1)})
      table = Kino.Frame.new()

      columns =
        ["run", "hyperparams", "epochs"] ++
          Enum.flat_map(metrics, &["#{&1} (last)", "#{&1} (best)"])

      {:ok, state} = Kino.start_child({Agent, fn -> %{} end})

      TrainViz.listen(id, fn measurements, meta ->
        name = run_name(Map.get(meta, :run))
        hyper = Map.get(meta, :hyperparams, %{})

        case meta do
          %{type: :step, step: step} ->
            points =
              Agent.get_and_update(state, &record(&1, name, hyper, measurements, step, alpha))

            for %{metric: m} = p <- points, c = charts[m] do
              Kino.VegaLite.push(c, Map.delete(p, :metric), window: window)
            end

          %{type: :epoch} ->
            rows =
              Agent.get_and_update(state, fn s ->
                s = Map.update(s, name, fresh(hyper), &%{&1 | epochs: &1.epochs + 1})
                {summary(s, metrics), s}
              end)

            # Markdown and not Kino.DataTable: replacing a JS widget every epoch (which may
            # last milliseconds) triggers a race in Livebook's channel and freezes the page.
            Kino.Frame.render(table, Kino.Markdown.new(markdown(rows, columns)))

          _ ->
            :ok
        end
      end)

      Kino.Layout.grid(Enum.map(metrics, &charts[&1]) ++ [table])
    end

    defp fresh(hyper), do: %{smooth: %{}, last: %{}, best: %{}, epochs: 0, hyper: hyper}

    # Updates the moving average, the last and the best value of each metric; returns the
    # points to draw.
    defp record(state, name, hyper, measurements, step, alpha) do
      current = Map.get(state, name, fresh(hyper))

      {points, current} =
        Enum.map_reduce(measurements, current, fn {m, v}, acc ->
          m = to_string(m)
          smooth = alpha * Map.get(acc.smooth, m, v) + (1 - alpha) * v

          acc = %{
            acc
            | smooth: Map.put(acc.smooth, m, smooth),
              last: Map.put(acc.last, m, v),
              best: Map.update(acc.best, m, v, &better(m, &1, v))
          }

          {%{
             metric: m,
             run: name,
             step: step,
             raw: v,
             smooth: smooth,
             hyper: describe(hyper)
           }, acc}
        end)

      {points, Map.put(state, name, current)}
    end

    defp chart(metric) do
      base =
        Vl.new()
        |> Vl.encode_field(:x, "step", type: :quantitative, title: "step")
        |> Vl.encode_field(:color, "run",
          type: :nominal,
          title: "run",
          scale: [scheme: "category10"]
        )

      Vl.new(width: 560, height: 200, title: metric)
      |> Vl.layers([
        base
        |> Vl.mark(:line, opacity: 0.2, stroke_width: 1)
        |> Vl.encode_field(:y, "raw", type: :quantitative, title: nil),
        base
        |> Vl.mark(:line, stroke_width: 2)
        |> Vl.encode_field(:y, "smooth", type: :quantitative, title: metric),
        # Invisible, wide points just for the tooltip: the thin line is hard to hit.
        base
        |> Vl.mark(:point, size: 120, opacity: 0)
        |> Vl.encode_field(:y, "smooth", type: :quantitative)
        |> Vl.encode(:tooltip, [
          [field: "run", type: :nominal, title: "run"],
          [field: "step", type: :quantitative],
          [field: "smooth", type: :quantitative, title: "#{metric} (smoothed)", format: ".4f"],
          [field: "raw", type: :quantitative, title: metric, format: ".4f"],
          [field: "hyper", type: :nominal, title: "hyperparams"]
        ])
      ])
      |> Kino.VegaLite.new()
    end

    # Lower is better for losses; higher is better for everything else.
    defp better(m, a, b) do
      if String.contains?(m, "loss"), do: min(a, b), else: max(a, b)
    end

    defp summary(state, metrics) do
      for {name, e} <- Enum.sort(state) do
        base = %{"run" => name, "hyperparams" => describe(e.hyper), "epochs" => e.epochs}

        Enum.reduce(metrics, base, fn m, acc ->
          acc
          |> Map.put("#{m} (last)", round4(e.last[m]))
          |> Map.put("#{m} (best)", round4(e.best[m]))
        end)
      end
    end

    defp markdown(rows, columns) do
      header = "| " <> Enum.join(columns, " | ") <> " |"
      separator = "|" <> String.duplicate(" --- |", length(columns))

      body =
        for r <- rows do
          "| " <> Enum.map_join(columns, " | ", &cell(r[&1])) <> " |"
        end

      Enum.join(["**Runs**", "", header, separator | body], "\n")
    end

    defp cell(nil), do: "–"
    defp cell(""), do: "–"
    defp cell(v) when is_binary(v), do: String.replace(v, "|", "\\|")
    defp cell(v), do: to_string(v)

    defp round4(v) when is_float(v), do: Float.round(v, 4)
    defp round4(v), do: v

    defp run_name(nil), do: "unnamed"
    defp run_name(n) when is_binary(n), do: n
    defp run_name(n), do: inspect(n)

    defp describe(h) when map_size(h) == 0, do: ""

    defp describe(h),
      do: Enum.map_join(Enum.sort(h), ", ", fn {k, v} -> "#{k}: #{inspect(v)}" end)
  end
end
