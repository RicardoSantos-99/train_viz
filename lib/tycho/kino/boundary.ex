if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule Tycho.Kino.Boundary do
    @moduledoc """
    Decision boundary of a linear classifier in 2D (a perceptron), redrawn every epoch.
    `Tycho.Kino.Decision` draws any network's decision map.

        Tycho.Kino.Boundary.new(x, y)

      * `x`: a `{n, 2}` tensor; `y`: `{n}` or `{n, 1}` labels (0/1).
      * `:layer`: name of the dense layer (default: the first one found).

    The boundary is the line `w1*x1 + w2*x2 + b = 0`, where the sigmoid equals 0.5.
    """

    alias VegaLite, as: Vl

    @doc "Creates the widget and registers its listener."

    def new(x, y, opts \\ []) do
      Tycho.Args.options!(opts, ~w(layer run id)a, "Tycho.Kino.Boundary.new/3")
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

        cond do
          # NaN or infinite weights have no line: the last one stays.
          not Enum.all?([w1, w2, b], &is_number/1) ->
            nil

          abs(w2) > 1.0e-9 ->
            for {x1, i} <- [{min1, 0}, {max1, 1}],
                do: %{x1: x1, x2: -(w1 * x1 + b) / w2, order: i}

          true ->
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
