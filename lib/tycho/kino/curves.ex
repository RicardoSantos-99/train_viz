if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule Tycho.Kino.Curves do
    @moduledoc """
    Live metric curves.

        Tycho.Kino.Curves.new()

      * **by step**: every metric of the step events (loss, accuracy...);
      * **train vs validation**: when epoch events carry `validation_<metric>` (see the
        `:validation` option of `Tycho.Axon.attach/2`), one chart per metric with both
        curves by epoch. A dashed rule marks the epoch with the best validation value; the
        label says how many epochs it has not improved, the usual sign of overfitting when
        the training curve keeps improving.

    A training that starts (its `:start` event) clears what was drawn before it.

    Options: `:window` (points kept in the step chart, default 2000), `:run`, `:id`
    (default `:tycho_curves`) and `:modes`: which way a metric is better when neither its
    name nor the run (`modes:` of `Tycho.Axon.attach/2`) says: `modes: [regret: :min]`.
    Until one of them does, the rule marks the **highest** value, and its label says so.
    """

    alias VegaLite, as: Vl

    @doc "Creates the widget and registers its listener."

    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(window run id modes)a, "Tycho.Kino.Curves.new/1")
      modes = Tycho.Metric.modes!(opts[:modes], "Tycho.Kino.Curves.new/1")
      id = Keyword.get(opts, :id, :tycho_curves)
      window = Keyword.get(opts, :window, 2_000)

      chart =
        Vl.new(width: 600, height: 250, title: "Metrics by step")
        |> Vl.mark(:line)
        |> Vl.encode_field(:x, "step", type: :quantitative, title: "step")
        |> Vl.encode_field(:y, "value", type: :quantitative, title: nil)
        |> Vl.encode_field(:color, "metric", type: :nominal, title: "metric")
        |> Kino.VegaLite.new()

      frame = Kino.Frame.new(placeholder: false)
      {:ok, state} = Kino.start_child({Agent, fn -> %{} end})

      Tycho.listen(
        id,
        fn
          _measurements, %{type: :start} = meta ->
            # A training that goes on from an epoch keeps the curves until there.
            unless goes_on?(meta), do: clear(chart, state)

          measurements, %{type: :step, step: step} ->
            points =
              for {name, v} <- measurements, do: %{step: step, metric: to_string(name), value: v}

            Kino.VegaLite.push_many(chart, points, window: window)

          measurements, %{type: :epoch} = meta ->
            modes = Map.merge(Tycho.Metric.of_event(meta), modes)
            validation_curves(frame, state, measurements, Map.get(meta, :epoch), modes)

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run]) ++ [replaced: fn -> replaced(frame) end]
      )

      Kino.Layout.grid([chart, frame])
    end

    @doc false
    # Whether a training starts from where another stopped (a resumed state).
    def goes_on?(meta), do: is_integer(meta[:epoch]) and meta[:epoch] > 0

    defp clear(chart, state) do
      Kino.VegaLite.clear(chart)

      charts =
        Agent.get_and_update(state, fn s ->
          {Enum.map(s, fn {_, c} -> c.chart end),
           Map.new(s, fn {base, c} -> {base, %{chart: c.chart, last: -1, best: nil}} end)}
        end)

      for c <- charts, dataset <- ["curves", "best"], do: Kino.VegaLite.clear(c, dataset: dataset)
    end

    @doc false
    # A chart of Kino.VegaLite shows no notice of ours: the frame under it does.
    def replaced(frame) do
      Kino.Frame.append(frame, Kino.Markdown.new("**" <> Tycho.Kino.Assets.replaced() <> "**"))
    catch
      # The frame of a cell evaluated again is gone.
      :exit, _ -> :ok
    end

    defp validation_curves(frame, state, measurements, epoch, modes) do
      pairs =
        for {name, v} <- measurements,
            "validation_" <> base <- [to_string(name)],
            is_number(v),
            do: {base, v, train_value(measurements, base)}

      for {base, val, train} <- Enum.sort(pairs) do
        known = Agent.get(state, &Map.get(&1, base))

        {chart, epoch} =
          case known do
            nil ->
              c = epoch_chart(base)
              Kino.Frame.append(frame, c)
              {c, epoch || 0}

            %{chart: c, last: last} ->
              {c, epoch || last + 1}
          end

        points =
          [%{epoch: epoch, split: "validation", value: val}] ++
            if(train, do: [%{epoch: epoch, split: "train", value: train}], else: [])

        Kino.VegaLite.push_many(chart, points, dataset: "curves")

        best =
          Agent.get_and_update(state, fn s ->
            b = s |> Map.get(base, %{}) |> Map.get(:best)

            b =
              if b == nil or Tycho.Metric.better?(base, val, b.value, modes),
                do: %{epoch: epoch, value: val},
                else: b

            {b, Map.put(s, base, %{chart: chart, last: epoch, best: b})}
          end)

        label = best_label(base, best, epoch, modes)
        Kino.VegaLite.push(chart, Map.put(best, :label, label), dataset: "best", window: 1)
      end

      :ok
    end

    @doc false
    def best_label(metric, best, epoch, modes) do
      stale = epoch - best.epoch
      at = "epoch #{best.epoch} (#{Float.round(best.value / 1, 4)})"

      cond do
        not Tycho.Metric.known?(metric, modes) ->
          "highest: #{at} · lower is better? see modes:"

        stale > 0 ->
          "best: #{at} · #{stale} epoch#{if stale > 1, do: "s"} without improving"

        true ->
          "best: #{at}"
      end
    end

    defp train_value(measurements, base) do
      Enum.find_value(measurements, fn {k, v} -> (to_string(k) == base and is_number(v)) && v end)
    end

    defp epoch_chart(metric) do
      x = [field: "epoch", type: :quantitative, title: "epoch", axis: [tick_min_step: 1]]

      # The label of the best epoch goes over the plot, at its right end, whatever the epoch:
      # next to the rule it would run into the legend when the best epoch is a late one.
      Vl.new(
        width: 600,
        height: 220,
        title: [text: "#{metric}: train vs validation", anchor: "start"]
      )
      |> Vl.layers([
        Vl.new()
        |> Vl.data(name: "curves")
        |> Vl.mark(:line, point: [size: 16])
        |> Vl.encode(:x, x)
        |> Vl.encode_field(:y, "value", type: :quantitative, title: metric, scale: [zero: false])
        |> Vl.encode_field(:color, "split",
          type: :nominal,
          title: nil,
          scale: [domain: ["train", "validation"], range: ["#4c78a8", "#f58518"]]
        )
        |> Vl.encode(:tooltip, [
          [field: "split", type: :nominal],
          [field: "epoch", type: :quantitative],
          [field: "value", type: :quantitative, title: metric, format: ".4f"]
        ]),
        Vl.new()
        |> Vl.data(name: "best")
        |> Vl.mark(:rule, stroke_dash: [4, 4], color: "#888")
        |> Vl.encode(:x, x),
        Vl.new()
        |> Vl.data(name: "best")
        |> Vl.mark(:text, align: :right, x: 600, y: -8, color: "#555")
        |> Vl.encode_field(:text, "label")
      ])
      |> Kino.VegaLite.new()
    end
  end
end
