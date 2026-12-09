if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.WhatIf do
    @moduledoc """
    The experiments of `TrainViz.WhatIf` on a fork, live: did the change help, or was it
    chance?

        fork = TrainViz.Fork.start(run: "base", build: build, data: train,
                                   attach: [model: model, loss: loss, validation: {x_val, y_val}])

        TrainViz.Kino.WhatIf.new(fork,
          changes: [[learning_rate: 3.0e-4], [learning_rate: 3.0e-3]],
          model: model,
          examples: {x_val, y_val}
        )

    Pick a change, a horizon and a number of seeds, and **What if?** starts the
    experiment at the end of the current epoch of the base: the treatment branches with
    the change, the placebo branches without it. While they train, the chart shows the
    placebo as a gray band (how far chance alone takes the training from that point)
    and the treatment over it, with the training itself dashed; at the end, the verdict
    in words, the difference seed by seed with its interval, and, given a model and
    examples, the examples the change moved the same way in every pair of seeds, by
    class, against how many chance alone moves. Click one to pick it in
    the widgets linked to the same data (`TrainViz.Selection`). **Continue with it**
    forks the base with the change, as `TrainViz.Kino.Fork` shows.

    `new(run: "base")` follows instead the experiments that a training runs itself, from
    the events of their branches: a training in Python that calls `run.what_if` (see
    `guides/from_python.md`), or a recording replayed. The same view, without the
    buttons that ask (the training asks its own) and without the examples (it keeps no
    weights); options `:run` (required), `:metric`, `:id`. A process of
    `TrainViz.WhatIf.follow/1` can be given in place of a fork, too.

    Options:
      * `:changes` — the changes offered (keyword lists or maps); experiments asked from
        code (`TrainViz.WhatIf.ask/3`) are shown too;
      * `:model`, `:examples` (`{x, y}`), `:classes` — for the examples that changed;
      * `:metric` — the metric compared (default the validation loss, or the loss);
      * `:epochs`, `:seeds` — the horizon and the pairs picked first (default 2 and 3);
      * `:link` — see `TrainViz.Selection`.
    """

    use Kino.JS
    use Kino.JS.Live
    use TrainViz.Kino.Assets, "what_if.js"

    alias TrainViz.WhatIf

    @poll 500

    def new(source, opts \\ [])

    def new(opts, []) when is_list(opts) do
      TrainViz.Args.options!(opts, ~w(run metric id)a, "TrainViz.Kino.WhatIf.new/1")
      run = opts[:run] || raise ArgumentError, "TrainViz.Kino.WhatIf.new/1 needs run:"

      # Started by the widget's own process, and linked to it: gone with it.
      follow = [run: run, id: Keyword.get(opts, :id, {__MODULE__, to_string(run)})]
      followed({:follow, follow}, Keyword.take(opts, [:metric]))
    end

    def new(source, opts) when is_pid(source) do
      if TrainViz.WhatIf.Follower.follower?(source),
        do: followed(source, opts),
        else: forked(source, opts)
    end

    defp followed(follower, opts) do
      TrainViz.Args.options!(opts, [:metric], "TrainViz.Kino.WhatIf.new/2 (a followed run)")

      Kino.JS.Live.new(__MODULE__, %{
        fork: follower,
        source: "events",
        changes: [],
        labels: [],
        model: nil,
        x: nil,
        y: nil,
        classes: nil,
        metric: opts[:metric] && to_string(opts[:metric]),
        epochs: 2,
        seeds: 3,
        link: nil
      })
    end

    if Code.ensure_loaded?(Axon.Loop) do
      defp forked(fork, opts) do
        TrainViz.Args.options!(
          opts,
          ~w(changes model examples classes metric epochs seeds link)a,
          "TrainViz.Kino.WhatIf.new/2"
        )

        changes = Enum.map(Keyword.get(opts, :changes, []), &TrainViz.Fork.variant!/1)

        for c <- changes,
            Map.drop(c, [:name, :seed]) == %{},
            do: raise(ArgumentError, "TrainViz.Kino.WhatIf.new/2: changes: an empty change")

        epochs = TrainViz.Fork.epochs!(Keyword.get(opts, :epochs, 2))

        seeds =
          case Keyword.get(opts, :seeds, 3) do
            n when is_integer(n) and n >= 2 ->
              n

            other ->
              raise ArgumentError,
                    "seeds: must be a number of pairs (2 or more), got: #{inspect(other)}"
          end

        {x, y} =
          case Keyword.get(opts, :examples) do
            nil -> {nil, nil}
            {x, y} -> {x, y}
            other -> raise ArgumentError, "examples: must be {x, y}, got: #{inspect(other)}"
          end

        if x != nil and opts[:model] == nil,
          do: raise(ArgumentError, "TrainViz.Kino.WhatIf.new/2: examples: needs model:")

        Kino.JS.Live.new(__MODULE__, %{
          fork: fork,
          source: "fork",
          changes: changes,
          labels: Enum.map(changes, &TrainViz.Fork.change_label/1),
          model: opts[:model],
          x: x,
          y: y,
          classes: opts[:classes] && Enum.map(opts[:classes], &to_string/1),
          metric: opts[:metric] && to_string(opts[:metric]),
          epochs: epochs,
          seeds: seeds,
          link: x && TrainViz.Selection.link(x, opts)
        })
      end

      defp ask(fork, change, epochs, seeds),
        do: safely(fn -> WhatIf.ask(fork, change, epochs: epochs, seeds: seeds) end)

      # A click that arrives after the fork process is gone, or for a branch that has
      # ended in between, does nothing.
      defp safely(fun) do
        fun.()
      rescue
        ArgumentError -> :ok
      catch
        :exit, _ -> :ok
      end

      defp continue(fork, id) do
        safely(fn ->
          case Enum.find(TrainViz.Fork.experiments(fork), &(&1.id == id)) do
            nil -> :ok
            e -> TrainViz.Fork.fork(fork, [e.change], from: e.from)
          end
        end)
      end
    else
      defp forked(_fork, _opts),
        do:
          raise(
            ArgumentError,
            "TrainViz.Kino.WhatIf.new/2: a TrainViz.Fork needs Axon; without it, " <>
              "new(run: name) follows the experiments a training runs itself"
          )

      defp ask(_fork, _change, _epochs, _seeds), do: :ok
      defp continue(_fork, _id), do: :ok
    end

    @impl true
    def init(%{fork: {:follow, follow}} = opts, ctx) do
      follower = TrainViz.WhatIf.follow(follow)
      Process.link(follower)
      init(%{opts | fork: follower}, ctx)
    end

    def init(opts, ctx) do
      Process.send_after(self(), :poll, @poll)
      state = %{last: nil, examples: %{}, computing: nil, results: %{}}
      {:ok, assign(ctx, Map.merge(opts, state))}
    end

    @impl true
    def handle_connect(ctx) do
      case ctx.assigns.last do
        %{alive: false} = last ->
          {:ok, last, ctx}

        _ ->
          {payload, results} = payload(ctx.assigns)
          {:ok, payload, assign(ctx, last: payload, results: results)}
      end
    end

    @impl true
    def handle_info(:poll, ctx) do
      ctx = maybe_examples(ctx)
      {payload, results} = payload(ctx.assigns)
      ctx = assign(ctx, results: results)

      # Once the fork process is gone, the widget keeps what it last showed.
      payload =
        if payload.alive, do: payload, else: %{(ctx.assigns.last || payload) | alive: false}

      if payload.alive, do: Process.send_after(self(), :poll, @poll)

      if payload != ctx.assigns.last do
        broadcast_event(ctx, "update", payload)
        {:noreply, assign(ctx, last: payload)}
      else
        {:noreply, ctx}
      end
    end

    def handle_info({:examples, id, result}, %{assigns: %{computing: {ref, id}}} = ctx) do
      Process.demonitor(ref, [:flush])
      examples = Map.put(ctx.assigns.examples, id, result)
      {:noreply, assign(ctx, examples: examples, computing: nil)}
    end

    def handle_info({:DOWN, ref, :process, _, _}, %{assigns: %{computing: {ref, id}}} = ctx) do
      examples = Map.put(ctx.assigns.examples, id, :failed)
      {:noreply, assign(ctx, examples: examples, computing: nil)}
    end

    def handle_info(_, ctx), do: {:noreply, ctx}

    @impl true
    def handle_event("ask", %{"change" => i, "epochs" => epochs, "seeds" => seeds}, ctx) do
      case Enum.at(ctx.assigns.changes, i) do
        nil ->
          :ok

        change ->
          ask(ctx.assigns.fork, change, epochs, seeds)
      end

      {:noreply, ctx}
    end

    def handle_event("continue", %{"id" => id}, ctx) do
      if ctx.assigns.source == "fork", do: continue(ctx.assigns.fork, id)
      {:noreply, ctx}
    end

    def handle_event("select", %{"row" => row}, ctx) do
      TrainViz.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    # The examples of an experiment that ended, computed once, away from the widget.
    defp maybe_examples(%{assigns: %{x: nil}} = ctx), do: ctx
    defp maybe_examples(%{assigns: %{computing: {_, _}}} = ctx), do: ctx

    defp maybe_examples(ctx) do
      a = ctx.assigns

      done =
        case safely_call(fn -> WhatIf.experiments(a.fork) end) do
          nil -> []
          es -> for e <- es, e.status == :done, not Map.has_key?(a.examples, e.id), do: e.id
        end

      case done do
        [] ->
          ctx

        [id | _] ->
          me = self()

          {_, ref} =
            spawn_monitor(fn ->
              ex = WhatIf.examples(a.fork, id, a.model, a.x, a.y, classes: a.classes, limit: 24)
              send(me, {:examples, id, ex})
            end)

          assign(ctx, computing: {ref, id})
      end
    end

    defp safely_call(fun) do
      fun.()
    catch
      :exit, _ -> nil
    end

    @doc false
    # The payload, and the results of the experiments that ended (they no longer change:
    # computed once).
    def payload(a) do
      fork = a.fork

      data =
        safely_call(fn ->
          {GenServer.call(fork, :branches), GenServer.call(fork, :experiments)}
        end)

      case data do
        nil ->
          payload = %{
            alive: false,
            source: a.source,
            base: nil,
            experiments: [],
            changes: a.labels,
            defaults: defaults(a),
            examples: a.x != nil
          }

          {payload, a.results}

        {branches, experiments} ->
          base = hd(branches)

          results =
            for e <- experiments, into: %{} do
              r = a.results[e.id] || WhatIf.analyze(e, branches, metric: a.metric)
              {e.id, r}
            end

          payload = %{
            alive: true,
            source: a.source,
            base: %{name: base.name, status: to_string(base.status), epoch: base.epoch},
            changes: a.labels,
            defaults: defaults(a),
            examples: a.x != nil,
            experiments:
              for e <- experiments do
                encode(results[e.id], Map.get(a.examples, e.id), a.computing)
              end
          }

          {payload, for({id, %{status: :done} = r} <- results, into: %{}, do: {id, r})}
      end
    end

    defp defaults(a), do: %{epochs: a.epochs, seeds: a.seeds}

    defp encode(r, examples, computing) do
      %{
        id: r.id,
        label: r.label,
        from: r.from,
        epoch: r.epoch,
        epochs: r.epochs,
        seeds: r.seeds,
        metric: r.metric,
        lower: r.lower_is_better,
        status: to_string(r.status),
        verdict: to_string(r.verdict),
        text: r.text,
        warnings: r.warnings,
        origin: r.origin,
        reached: r.reached,
        n: r.n,
        diff: r.diff,
        interval: r.interval && Tuple.to_list(r.interval),
        wins: r.wins,
        spread: r.spread,
        curve: r.curve,
        pairs: pairs(r),
        examples: examples(examples, computing, r.id)
      }
    end

    # The value of each seed at the epoch compared, treatment and placebo.
    defp pairs(%{reached: nil}), do: []

    defp pairs(r) do
      case Enum.find(r.curve, &(&1.epoch == r.reached)) do
        nil ->
          []

        point ->
          by = Enum.group_by(point.seeds, fn [s, _, _] -> s end)

          for s <- r.seeds, vs = by[s], vs != nil do
            t = Enum.find_value(vs, fn [_, role, v] -> if role == :treatment, do: v end)
            p = Enum.find_value(vs, fn [_, role, v] -> if role == :placebo, do: v end)
            %{seed: s, treatment: t, placebo: p}
          end
      end
    end

    defp examples(:failed, _, _), do: %{state: "failed"}
    defp examples(nil, {_, id}, id), do: %{state: "computing"}
    defp examples(nil, _, _), do: nil

    defp examples(ex, _, _) do
      %{
        state: "done",
        kind: to_string(ex.kind),
        n: ex.n,
        improved: ex.improved,
        worsened: ex.worsened,
        expected: ex.expected,
        p: ex.p,
        swaps: ex.swaps,
        as_many: ex.as_many,
        rows: ex.rows,
        by_class: ex.by_class,
        text: ex.text
      }
    end
  end
end
