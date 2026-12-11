if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule Tycho.Kino.Compare do
    @moduledoc """
    Compares trainings: the curves of every run overlaid, one color per run, and a
    summary table updated every epoch.

        Tycho.Kino.Compare.new(metrics: ["loss", "accuracy"])

        loop |> Tycho.Axon.attach(run: "adam 0.01", hyperparams: [lr: 0.01])

    When epoch events carry `validation_<metric>` (see the `:validation` option of
    `Tycho.Axon.attach/2`), the validation curve of each run is drawn dashed on the same
    chart, in the run's color, and the table gets its last and best values
    (`val <metric>` columns).

    Listens to **every** run (that is the point of the widget). Each one is identified by
    the `run:` given to `Tycho.Axon.attach/2`; the `hyperparams:` show up in the table
    and in the tooltip. Trained again under the same name, a run replaces what it had.

    Options:
      * `:metrics`: which metrics to plot, one chart each (default `["loss", "accuracy"]`);
      * `:smoothing`: exponential moving average factor, from 0 (none) to 0.99 (default
        0.6), as in TensorBoard. The raw curve shows faintly behind the smoothed one;
      * `:window`: how many points to keep per chart (default 5000);
      * `:runs`: only these runs (a list of names; default every run);
      * `:modes`: which way a metric is better when neither its name nor the runs
        (`modes:` of `Tycho.Axon.attach/2`) say: `modes: [regret: :min]`. Until one of
        them does, its column says **highest** rather than best;
      * `:id`: listener id (default `:tycho_compare`).
    """

    alias VegaLite, as: Vl

    def new(opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(metrics smoothing window runs id modes)a,
        "Tycho.Kino.Compare.new/1"
      )

      asked = Tycho.Metric.modes!(opts[:modes], "Tycho.Kino.Compare.new/1")
      id = Keyword.get(opts, :id, :tycho_compare)
      metrics = opts |> Keyword.get(:metrics, ["loss", "accuracy"]) |> Enum.map(&to_string/1)
      alpha = opts |> Keyword.get(:smoothing, 0.6) |> max(0.0) |> min(0.99)
      window = Keyword.get(opts, :window, 5000)

      charts = Map.new(metrics, &{&1, chart(&1)})
      table = Kino.Frame.new(placeholder: false)

      {:ok, state} = Kino.start_child({Agent, fn -> %{} end})

      # What each chart holds, newest first, to draw it again without a run. Drawing from
      # one process keeps it in step with the charts when several runs train at once.
      {:ok, drawn} = Kino.start_child({Agent, fn -> %{} end})

      draw = fn points ->
        points = Enum.filter(points, &charts[&1.metric])

        Agent.update(drawn, fn held ->
          Enum.reduce(points, held, fn %{metric: m} = p, held ->
            p = Map.delete(p, :metric)
            Kino.VegaLite.push(charts[m], p, window: window)
            Map.update(held, m, {1, [p]}, &hold(&1, p, window))
          end)
        end)
      end

      show_table = fn rows, columns ->
        # Markdown and not Kino.DataTable: replacing a JS widget every epoch (which may
        # last milliseconds) triggers a race in Livebook's channel and freezes the page.
        Kino.Frame.render(table, Kino.Markdown.new(markdown(rows, columns)))
      end

      only = opts[:runs] && MapSet.new(opts[:runs], &to_string/1)

      Tycho.listen(
        id,
        fn measurements, meta ->
          name = run_name(Map.get(meta, :run))
          hyper = Map.get(meta, :hyperparams, %{})
          modes = Map.merge(Tycho.Metric.of_event(meta), asked)
          meta = Map.put(meta, :modes, modes)

          case if(only == nil or MapSet.member?(only, name), do: meta, else: :skip) do
            :skip ->
              :ok

            %{type: :start} ->
              known = Agent.get(state, &Map.has_key?(&1, name))

              if known and not Tycho.Kino.Curves.goes_on?(meta) do
                {rows, columns} =
                  Agent.get_and_update(state, fn s ->
                    s = Map.delete(s, name)
                    {{summary(s, metrics), columns(s, metrics)}, s}
                  end)

                Agent.update(drawn, &without(&1, name, charts, window))
                show_table.(rows, columns)
              end

            %{type: :step, step: step} ->
              points =
                Agent.get_and_update(
                  state,
                  &record(&1, name, hyper, measurements, step, alpha, modes)
                )

              draw.(points)

            %{type: :epoch} ->
              {points, rows, columns} =
                Agent.get_and_update(state, fn s ->
                  {points, s} = validation(s, name, hyper, measurements, meta, metrics)
                  s = Map.update!(s, name, &%{&1 | epochs: &1.epochs + 1})
                  {{points, summary(s, metrics), columns(s, metrics)}, s}
                end)

              draw.(points)
              show_table.(rows, columns)

            _ ->
              :ok
          end
        end,
        replaced: fn -> Tycho.Kino.Curves.replaced(table) end
      )

      Kino.Layout.grid(Enum.map(metrics, &charts[&1]) ++ [table])
    end

    # Trimmed once in a while: as many as twice the window are kept.
    defp hold({n, points}, p, window) when n < 2 * window, do: {n + 1, [p | points]}
    defp hold({_, points}, p, window), do: {window, [p | Enum.take(points, window - 1)]}

    defp without(held, name, charts, window) do
      Map.new(held, fn {m, {_, points}} ->
        points = points |> Enum.take(window) |> Enum.reject(&(&1.run == name))
        Kino.VegaLite.clear(charts[m])
        Kino.VegaLite.push_many(charts[m], Enum.reverse(points), window: window)
        {m, {length(points), points}}
      end)
    end

    defp entry(state, name, hyper, modes) do
      state
      |> Map.get(name, %{smooth: %{}, last: %{}, best: %{}, epochs: 0, hyper: hyper, step: 0})
      |> Map.put(:modes, modes)
    end

    @doc false
    # Validation points of an epoch event (drawn at the run's current step) and the
    # updated state. Validation values are tracked as "validation_<metric>".
    def validation(state, name, hyper, measurements, meta, metrics) do
      current = entry(state, name, hyper, Tycho.Metric.of_event(meta))
      step = Map.get(meta, :step) || current.step

      {points, current} =
        Enum.flat_map_reduce(metrics, current, fn m, acc ->
          key = "validation_" <> m

          case Enum.find(measurements, fn {k, v} -> to_string(k) == key and is_number(v) end) do
            nil ->
              {[], acc}

            {_, v} ->
              acc = %{
                acc
                | last: Map.put(acc.last, key, v),
                  best: Map.update(acc.best, key, v, &better(key, &1, v, acc.modes))
              }

              {[
                 %{
                   metric: m,
                   run: name,
                   step: step,
                   raw: v,
                   smooth: v,
                   split: "validation",
                   hyper: describe(hyper)
                 }
               ], acc}
          end
        end)

      {points, Map.put(state, name, current)}
    end

    @doc false
    def columns(state, metrics) do
      entries = Map.values(state)
      validated = entries |> Enum.flat_map(&Map.keys(&1.last)) |> MapSet.new()
      # "best", or "highest" when nothing says which way the metric is better.
      modes = Enum.reduce(entries, %{}, &Map.merge(&2, &1.modes))

      ["run", "hyperparams", "epochs"] ++
        Enum.flat_map(metrics, fn m ->
          val = "validation_" <> m

          word = Tycho.Metric.best_word(m, modes)

          ["#{m} (last)", "#{m} (#{word})"] ++
            if(val in validated, do: ["val #{m} (last)", "val #{m} (#{word})"], else: [])
        end)
    end

    # Updates the moving average, the last and the best value of each metric; returns the
    # points to draw.
    defp record(state, name, hyper, measurements, step, alpha, modes) do
      current = entry(state, name, hyper, modes)

      {points, current} =
        Enum.flat_map_reduce(measurements, current, fn {m, v}, acc ->
          m = to_string(m)
          acc = %{acc | last: Map.put(acc.last, m, v)}

          # NaN and infinity are the last value, as the table says, and no point of the curve.
          if is_number(v) do
            smooth = alpha * Map.get(acc.smooth, m, v) + (1 - alpha) * v

            acc = %{
              acc
              | smooth: Map.put(acc.smooth, m, smooth),
                best: Map.update(acc.best, m, v, &better(m, &1, v, acc.modes))
            }

            {[
               %{
                 metric: m,
                 run: name,
                 step: step,
                 raw: v,
                 smooth: smooth,
                 split: "train",
                 hyper: describe(hyper)
               }
             ], acc}
          else
            {[], acc}
          end
        end)

      {points, Map.put(state, name, %{current | step: step})}
    end

    defp chart(metric) do
      base =
        Vl.new()
        |> Vl.encode_field(:x, "step", type: :quantitative, title: "step")
        |> Vl.encode_field(:color, "run",
          type: :nominal,
          title: "run",
          scale: [scheme: "category10"],
          legend: [label_limit: 220]
        )

      Vl.new(width: 560, height: 200, title: metric)
      |> Vl.layers([
        base
        |> Vl.transform(filter: "datum.split == 'train'")
        |> Vl.mark(:line, opacity: 0.2, stroke_width: 1)
        |> Vl.encode_field(:y, "raw", type: :quantitative, title: nil),
        base
        |> Vl.mark(:line, stroke_width: 2)
        |> Vl.encode_field(:y, "smooth", type: :quantitative, title: metric)
        |> Vl.encode_field(:stroke_dash, "split",
          type: :nominal,
          title: nil,
          scale: [domain: ["train", "validation"], range: [[1, 0], [6, 4]]],
          # The legend would list "validation" even when there is none: dashed is explained
          # in the moduledoc and in the table's "val" columns.
          legend: nil
        )
        |> Vl.encode_field(:detail, "split", type: :nominal),
        # Invisible, wide points just for the tooltip: the thin line is hard to hit.
        base
        |> Vl.mark(:point, size: 120, opacity: 0)
        |> Vl.encode_field(:y, "smooth", type: :quantitative)
        |> Vl.encode(:tooltip, [
          [field: "run", type: :nominal, title: "run"],
          [field: "split", type: :nominal],
          [field: "step", type: :quantitative],
          [field: "smooth", type: :quantitative, title: "#{metric} (smoothed)", format: ".4f"],
          [field: "raw", type: :quantitative, title: metric, format: ".4f"],
          [field: "hyper", type: :nominal, title: "hyperparams"]
        ])
      ])
      |> Kino.VegaLite.new()
    end

    defp better(m, a, b, modes), do: if(Tycho.Metric.better?(m, b, a, modes), do: b, else: a)

    defp summary(state, metrics) do
      for {name, e} <- Enum.sort(state) do
        base = %{"run" => name, "hyperparams" => describe(e.hyper), "epochs" => e.epochs}

        Enum.reduce(metrics, base, fn m, acc ->
          v = "validation_" <> m

          # Under both words: the columns pick the one that holds (columns/2).
          Enum.reduce(["best", "highest"], acc, fn word, acc ->
            acc
            |> Map.put("#{m} (#{word})", round4(e.best[m]))
            |> Map.put("val #{m} (#{word})", round4(e.best[v]))
          end)
          |> Map.put("#{m} (last)", round4(e.last[m]))
          |> Map.put("val #{m} (last)", round4(e.last[v]))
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

    defp cell(nil), do: "-"
    defp cell(""), do: "-"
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
