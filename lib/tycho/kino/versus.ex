if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Versus do
    @moduledoc """
    Two models on the same examples (`Tycho.Versus`), drawn: which one errs less, how sure
    that is, and where each of them beats the other.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Versus.models([old: {model, old}, new: {model, new}], x, y)
        |> Tycho.Kino.Versus.new()

      * The **findings** in words.
      * **The difference**, a line per group: the dot is the mean difference and the bar its
        95% interval, on the side of the one that does better. A bar that crosses 0 may be
        chance. First over all the examples, then over the groups of `:by`, then over the
        slices found; a dot in the color of a model says that it is clearly the better one
        there, a hollow gray one that it cannot be told. Next to it, the error of each.
      * With **several runs of each**, a small dot per run under the line (per seed, with
        `paired: true`), so a difference that one seed made and the others did not is seen as
        such. The bar counts the luck of the seeds; the band inside it is what it would be for
        these very runs.
      * **How many each wins**: on how many examples, of how many groups (`:group`) and in how
        many seeds each one errs less.
      * **The examples they differ on by most**, for each, with the row of `x`.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "versus.js"

    @doc "Draws a result of `Tycho.Versus.compare/2` or `Tycho.Versus.models/4`."
    def new(%{names: [_, _], diff: _, wins: _, found: _} = result),
      do: Kino.JS.Live.new(__MODULE__, data(result))

    def new(other) do
      raise ArgumentError,
            "Tycho.Kino.Versus.new/1 expects a result of Tycho.Versus.compare/2 or " <>
              "Tycho.Versus.models/4, got: #{inspect(other, limit: 5)}"
    end

    @impl true
    def init(data, ctx), do: {:ok, assign(ctx, data: data)}

    @impl true
    def handle_connect(ctx), do: {:ok, ctx.assigns.data, ctx}

    defp data(r) do
      all = %{
        label: "all the examples",
        count: r.n,
        units: r.group && r.group.count,
        errors: r.errors,
        diff: r.diff,
        interval: r.interval,
        better: r.better,
        runs: r.runs
      }

      by =
        for g <- r.groupings do
          %{title: "by #{g.name}", rows: for(x <- g.groups, x.count > 0, do: line(x, x.label))}
        end

      slices =
        for s <- r.found do
          case s.confirm do
            nil -> line(s, s.text)
            c -> c |> line(s.text) |> Map.put(:held, c.held)
          end
        end

      kept = if r.confirm, do: ", on the #{r.confirm} rows kept to check", else: ""

      %{
        names: r.names,
        metric: r.metric,
        rate: r.rate,
        n: r.n,
        group: r.group,
        runs: r.runs && Map.take(r.runs, [:paired, :counts, :wins]),
        better: r.better,
        findings: r.findings,
        sections:
          [%{title: nil, rows: [line(all, all.label)]} | by] ++
            if(slices == [], do: [], else: [%{title: "slices found" <> kept, rows: slices}]),
        wins: r.wins,
        examples: for(name <- r.names, do: r.examples[name])
      }
    end

    defp line(x, label) do
      x
      |> Map.take([:count, :units, :errors, :diff, :better])
      |> Map.merge(%{label: label, interval: x.interval && Tuple.to_list(x.interval)})
      |> Map.merge(runs(x.runs))
    end

    defp runs(nil), do: %{}

    # Each run as a difference, with whose it is: of a pair, its own; of one side, the run
    # against the mean of the other side.
    defp runs(%{errors: [a, b]} = runs) do
      dots =
        if runs.diffs do
          for d <- runs.diffs, do: [d, nil]
        else
          [mean_a, mean_b] = for e <- [a, b], do: Enum.sum(e) / length(e)

          for(e <- a, length(a) > 1, do: [mean_b - e, 0]) ++
            for(e <- b, length(b) > 1, do: [e - mean_a, 1])
        end

      %{dots: dots, these: runs.interval && Tuple.to_list(runs.interval), ahead: runs.wins}
    end
  end
end
