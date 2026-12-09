if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule Tycho.Kino do
    @moduledoc """
    Livebook widgets that listen to `Tycho` events.

    Each function returns a widget and registers its listener. Put it as the last
    expression of a cell, before the cell that trains.

    A widget that works on the weights of each epoch (the histograms, gradient flow,
    embeddings, convolution filters, confusion matrix, calibration, regression and
    slices) may take longer than an epoch of a small model. It does not fall behind: it
    skips the epochs it had no time for, and always ends on the last one. Only
    `Tycho.Kino.Examples` takes every epoch, since what it counts (an example forgotten,
    then learned again) needs them all.
    """

    alias VegaLite, as: Vl

    @doc """
    Live metric curves.

      * **by step**: every metric of the step events (loss, accuracy...);
      * **train vs validation**: when epoch events carry `validation_<metric>` (see the
        `:validation` option of `Tycho.Axon.attach/2`), one chart per metric with both
        curves by epoch. A dashed rule marks the epoch with the best validation value; the
        label says how many epochs it has not improved, the usual sign of overfitting when
        the training curve keeps improving.

    Options: `:window` (points kept in the step chart, default 2000), `:run`, `:id`
    (default `:tycho_curves`).
    """
    def curves(opts \\ []) do
      Tycho.Args.options!(opts, ~w(window run id)a, "Tycho.Kino.curves/1")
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
          measurements, %{type: :step, step: step} ->
            points =
              for {name, v} <- measurements, do: %{step: step, metric: to_string(name), value: v}

            Kino.VegaLite.push_many(chart, points, window: window)

          measurements, %{type: :epoch} = meta ->
            validation_curves(frame, state, measurements, Map.get(meta, :epoch))

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run])
      )

      Kino.Layout.grid([chart, frame])
    end

    defp validation_curves(frame, state, measurements, epoch) do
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
              if b == nil or Tycho.better?(base, val, b.value),
                do: %{epoch: epoch, value: val},
                else: b

            {b, Map.put(s, base, %{chart: chart, last: epoch, best: b})}
          end)

        stale = epoch - best.epoch

        label =
          "best: epoch #{best.epoch} (#{Float.round(best.value / 1, 4)})" <>
            if(stale > 0, do: " · #{stale} epochs without improving", else: "")

        Kino.VegaLite.push(chart, Map.put(best, :label, label), dataset: "best", window: 1)
      end

      :ok
    end

    defp train_value(measurements, base) do
      Enum.find_value(measurements, fn {k, v} -> (to_string(k) == base and is_number(v)) && v end)
    end

    defp epoch_chart(metric) do
      x = [field: "epoch", type: :quantitative, title: "epoch", axis: [tick_min_step: 1]]

      Vl.new(width: 600, height: 220, title: "#{metric}: train vs validation")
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
        |> Vl.mark(:text, align: :left, dx: 4, y: 8, color: "#555")
        |> Vl.encode(:x, x)
        |> Vl.encode_field(:text, "label")
      ])
      |> Kino.VegaLite.new()
    end

    @doc """
    The chart of the learning-rate range test (`Tycho.LRFinder.run/3`), drawn while it
    runs: loss by learning rate on a log scale, raw (faint) and smoothed, with the
    suggestions marked at the end. Create it before running the finder.

    Options: `:run`, `:id` (default `:tycho_lr_finder`).
    """
    def lr_finder(opts \\ []) do
      Tycho.Args.options!(opts, ~w(run id)a, "Tycho.Kino.lr_finder/1")
      id = Keyword.get(opts, :id, :tycho_lr_finder)
      x = [field: "lr", type: :quantitative, title: "learning rate", scale: [type: :log]]

      chart =
        Vl.new(width: 600, height: 280, title: "Learning-rate range test")
        |> Vl.layers([
          Vl.new()
          |> Vl.data(name: "points")
          |> Vl.mark(:line, opacity: 0.25, color: "#4c78a8")
          |> Vl.encode(:x, x)
          |> Vl.encode_field(:y, "shown",
            type: :quantitative,
            title: "loss",
            scale: [zero: false]
          ),
          Vl.new()
          |> Vl.data(name: "points")
          |> Vl.mark(:line, stroke_width: 2.5, color: "#4c78a8")
          |> Vl.encode(:x, x)
          |> Vl.encode_field(:y, "smooth", type: :quantitative)
          |> Vl.encode(:tooltip, [
            [field: "lr", type: :quantitative, title: "learning rate", format: ".2e"],
            [field: "smooth", type: :quantitative, title: "loss (smoothed)", format: ".4f"],
            [field: "loss", type: :quantitative, title: "loss", format: ".4f"]
          ]),
          Vl.new()
          |> Vl.data(name: "marks")
          |> Vl.mark(:rule, stroke_dash: [5, 4], stroke_width: 1.5)
          |> Vl.encode(:x, x)
          |> Vl.encode_field(:color, "kind",
            type: :nominal,
            title: nil,
            scale: [domain: ["suggestion", "min loss ÷ 10"], range: ["#16a34a", "#9ca3af"]]
          ),
          Vl.new()
          |> Vl.data(name: "marks")
          |> Vl.mark(:text, align: :left, dx: 4, y: 10, font_weight: :bold)
          |> Vl.encode(:x, x)
          |> Vl.encode_field(:text, "label")
          |> Vl.encode_field(:color, "kind",
            type: :nominal,
            legend: nil,
            scale: [domain: ["suggestion", "min loss ÷ 10"], range: ["#16a34a", "#9ca3af"]]
          )
        ])
        |> Kino.VegaLite.new()

      Tycho.listen(
        id,
        fn
          _, %{type: :lr_range_start} ->
            Kino.VegaLite.clear(chart, dataset: "points")
            Kino.VegaLite.clear(chart, dataset: "marks")

          m, %{type: :lr_range} ->
            Kino.VegaLite.push(chart, Map.take(m, ["lr", "loss", "smooth", "shown"]),
              dataset: "points"
            )

          _, %{type: :lr_range_done, result: r} ->
            marks =
              [
                r.suggestion &&
                  %{
                    lr: r.suggestion,
                    kind: "suggestion",
                    label: "suggested #{fmt_lr(r.suggestion)}"
                  },
                r.min_loss && r.min_loss != r.suggestion &&
                  %{lr: r.min_loss, kind: "min loss ÷ 10", label: ""}
              ]
              |> Enum.filter(& &1)

            Kino.VegaLite.push_many(chart, marks, dataset: "marks")

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run])
      )

      chart
    end

    defp fmt_lr(lr), do: :erlang.float_to_binary(lr / 1, [{:scientific, 1}])

    @doc """
    Decision boundary of a linear classifier in 2D (a perceptron), redrawn every epoch.

      * `x` — a `{n, 2}` tensor; `y` — `{n}` or `{n, 1}` labels (0/1).
      * `:layer` — name of the dense layer (default: the first one found).

    The boundary is the line `w1*x1 + w2*x2 + b = 0`, where the sigmoid equals 0.5.
    """
    def boundary(x, y, opts \\ []) do
      Tycho.Args.options!(opts, ~w(layer run id)a, "Tycho.Kino.boundary/3")
      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)
      id = Keyword.get(opts, :id, :tycho_boundary)
      layer = Keyword.get(opts, :layer)

      points =
        Enum.zip_with(Nx.to_list(x), Nx.to_flat_list(y), fn [a, b], c ->
          %{x1: a, x2: b, class: to_string(round(c))}
        end)

      {min1, max1} = extent(x[[.., 0]])
      {min2, max2} = extent(x[[.., 1]])
      scale_x = [domain: [min1, max1]]
      scale_y = [domain: [min2, max2]]

      chart =
        Vl.new(width: 400, height: 400, title: "Decision boundary")
        |> Vl.layers([
          Vl.new()
          |> Vl.data(name: "points")
          |> Vl.mark(:circle, opacity: 0.7)
          |> Vl.encode_field(:x, "x1", type: :quantitative, scale: scale_x)
          |> Vl.encode_field(:y, "x2", type: :quantitative, scale: scale_y)
          |> Vl.encode_field(:color, "class", type: :nominal),
          Vl.new()
          |> Vl.data(name: "boundary")
          |> Vl.mark(:line, color: "black", stroke_width: 2, clip: true)
          |> Vl.encode_field(:x, "x1", type: :quantitative, scale: scale_x)
          |> Vl.encode_field(:y, "x2", type: :quantitative, scale: scale_y)
          |> Vl.encode_field(:order, "order", type: :quantitative)
        ])
        |> Kino.VegaLite.new()

      Kino.VegaLite.push_many(chart, points, dataset: "points")

      Tycho.listen(
        id,
        fn
          _measurements, %{type: :epoch, params: params} ->
            case line(params, layer, min1, max1, min2, max2) do
              nil -> :ok
              segment -> Kino.VegaLite.push_many(chart, segment, dataset: "boundary", window: 2)
            end

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run])
      )

      chart
    end

    defp extent(t) do
      {mn, mx} = {Nx.to_number(Nx.reduce_min(t)), Nx.to_number(Nx.reduce_max(t))}
      margin = (mx - mn) * 0.1
      {mn - margin, mx + margin}
    end

    defp line(params, layer, min1, max1, min2, max2) do
      with %{"kernel" => k, "bias" => b} <- pick_layer(params, layer) do
        [w1, w2] = Nx.to_flat_list(k)
        b = Nx.to_number(b[0])

        if abs(w2) > 1.0e-9 do
          for {x1, i} <- [{min1, 0}, {max1, 1}], do: %{x1: x1, x2: -(w1 * x1 + b) / w2, order: i}
        else
          x1 = if abs(w1) > 1.0e-9, do: -b / w1, else: min1
          [%{x1: x1, x2: min2, order: 0}, %{x1: x1, x2: max2, order: 1}]
        end
      else
        _ -> nil
      end
    end

    defp pick_layer(params, nil),
      do:
        params
        |> Enum.sort()
        |> Enum.find_value(fn {_, p} -> if is_map_key(p, "kernel"), do: p end)

    defp pick_layer(params, name), do: Map.get(params, name)
  end
end
