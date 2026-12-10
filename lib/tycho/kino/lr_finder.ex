if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule Tycho.Kino.LRFinder do
    @moduledoc """
    The chart of the learning-rate range test (`Tycho.LRFinder.run/3`), drawn while it
    runs: loss by learning rate on a log scale, raw (faint) and smoothed, with the
    suggestion marked at the end, or that the loss did not clearly fall. Create it before
    running the finder.

        Tycho.Kino.LRFinder.new()

    Options: `:run`, `:id` (default `:tycho_lr_finder`).
    """

    alias VegaLite, as: Vl

    @doc "Creates the widget and registers its listener."

    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(run id)a, "Tycho.Kino.LRFinder.new/1")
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
            scale: [domain: ["suggestion", "unclear"], range: ["#16a34a", "#9ca3af"]]
          ),
          Vl.new()
          |> Vl.data(name: "marks")
          |> Vl.mark(:text, align: :left, dx: 4, y: 10, font_weight: :bold)
          |> Vl.encode(:x, x)
          |> Vl.encode_field(:text, "label")
          |> Vl.encode_field(:color, "kind",
            type: :nominal,
            legend: nil,
            scale: [domain: ["suggestion", "unclear"], range: ["#16a34a", "#9ca3af"]]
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
            Kino.VegaLite.push_many(chart, marks(r), dataset: "marks")

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run])
      )

      chart
    end

    @doc false
    def marks(%{suggestion: nil}), do: []

    def marks(%{clear: false, suggestion: lr}),
      do: [%{lr: lr, kind: "unclear", label: "no clear fall: try more steps"}]

    def marks(%{suggestion: lr}),
      do: [%{lr: lr, kind: "suggestion", label: "suggested #{fmt_lr(lr)}"}]

    defp fmt_lr(lr), do: :erlang.float_to_binary(lr / 1, [{:scientific, 1}])
  end
end
