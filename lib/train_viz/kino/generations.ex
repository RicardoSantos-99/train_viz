if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Generations do
    @moduledoc """
    The evolution of a population, generation by generation. Listens to the events of
    `TrainViz.Genetic.generation/3`.

        TrainViz.Kino.Generations.new()

      * **fitness**: every individual is a dot in its generation's column; the blue band
        goes from the first to the third quartile; the lines are the best (green), the
        mean (blue) and the worst (red); the dashed line is the record so far;
      * **distribution**: on the right, the histogram of the generation under the mouse
        (or of the last one), on the same fitness axis;
      * **diversity**: the mean standard deviation of the genes. When it drops near zero
        the population has become copies of one individual and evolution stops exploring;
      * at the top, how many generations the record has not improved (stagnation).

    Options:
      * `:title` — panel title (default "Evolution");
      * `:range` — a fixed `{min, max}` for the fitness axis (default: automatic);
      * `:run` — only listen to the run with this name;
      * `:id` — listener id (default `:train_viz_generations`).
    """

    use Kino.JS
    use Kino.JS.Live

    @max_history 2000
    @max_points 200

    def new(opts \\ []) do
      TrainViz.Args.options!(opts, ~w(title range run id)a, "TrainViz.Kino.Generations.new/1")
      id = Keyword.get(opts, :id, :train_viz_generations)

      range =
        case Keyword.get(opts, :range) do
          nil -> nil
          {a, b} when is_number(a) and is_number(b) and a < b -> [a, b]
          r -> raise ArgumentError, ":range must be {min, max}, got: #{inspect(r)}"
        end

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          title: Keyword.get(opts, :title, "Evolution"),
          range: range
        })

      TrainViz.listen(
        id,
        fn
          _measurements, %{type: :generation} = meta ->
            Kino.JS.Live.cast(widget, {:generation, summary(meta)})

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    @doc false
    # Statistics of the generation and a sample of the fitness values (all, up to @max_points).
    def summary(%{generation: g, fitness: fitness} = meta) do
      sorted = Enum.sort(fitness)
      n = length(sorted)
      q = fn p -> Enum.at(sorted, round(p * (n - 1))) end

      points =
        if n <= @max_points,
          do: sorted,
          else: for(i <- 0..(@max_points - 1), do: q.(i / (@max_points - 1)))

      %{
        g: g,
        n: n,
        best: List.last(sorted),
        worst: hd(sorted),
        mean: Enum.sum(sorted) / n,
        q1: q.(0.25),
        median: q.(0.5),
        q3: q.(0.75),
        div: Map.get(meta, :diversity),
        points: points
      }
    end

    @impl true
    def init(opts, ctx), do: {:ok, assign(ctx, opts: opts, history: [])}

    @impl true
    def handle_connect(ctx) do
      {:ok, %{opts: ctx.assigns.opts, history: Enum.reverse(ctx.assigns.history)}, ctx}
    end

    @impl true
    def handle_cast({:generation, r}, ctx) do
      broadcast_event(ctx, "generation", r)
      {:noreply, update(ctx, :history, &Enum.take([r | &1], @max_history))}
    end

    @external_resource Path.join(__DIR__, "generations.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "generations.js"))
    end
  end
end
