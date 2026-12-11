if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Progress do
    @moduledoc """
    Where the training is and controls for it: epoch out of total with a bar, steps per
    second, elapsed time and estimated time left, the latest metrics, and **Pause** /
    **Stop** buttons.

        Tycho.Kino.Progress.new()

    The buttons go through `Tycho.Control`: `Tycho.Axon.attach/2` honors them on
    the next iteration (stop ends the loop as halted and returns the current state; pause
    holds the training until resumed). For a hand-written loop, call
    `Tycho.Control.check/1` in it.

    With `Tycho.Axon.attach/2` it also changes the training while it runs (see
    `Tycho.Control.change/2`): a slider for the **learning rate** (for an optimizer
    of `Polaris.Optimizers` with a constant one; ÷2 and ×2 beside it), a **Checkpoint**
    button that keeps the state now (`Tycho.Checkpoint`), and the list of the changes
    made, with the epoch and step of each.

    The estimate uses the mean time of the last epochs (or generations) and the total
    announced by the `:start` event (`epochs` of `Axon.Loop.run/4`) or given in `:total`.

    Options:
      * `:total`: number of epochs or generations, when the events do not say it;
      * `:run`: only follow (and control) the run with this name; without it, the
        buttons control the run of the latest event;
      * `:id`: listener id (default `:tycho_progress`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "progress.js"

    @shown_metrics 4

    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(total run id)a, "Tycho.Kino.Progress.new/1")
      id = Keyword.get(opts, :id, :tycho_progress)
      widget = Kino.JS.Live.new(__MODULE__, %{total: opts[:total], run: opts[:run]})

      Tycho.listen(
        id,
        fn measurements, meta ->
          if Map.get(meta, :type) in [
               :start,
               :step,
               :epoch,
               :generation,
               :done,
               :change,
               :checkpoint
             ] do
            Kino.JS.Live.cast(
              widget,
              {:event, time(meta), measurements,
               Map.drop(meta, [:params, :gradients, :fitness, :checkpoint])}
            )
          end

          :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp now, do: System.monotonic_time(:millisecond)

    # When the event happened, on this clock: events read from a recording all at once
    # (Tycho.Remote) carry the time they were recorded, so the elapsed time and the
    # estimate are the training's, not the reading's.
    defp time(%{emitted_at: at}) when is_integer(at),
      do: now() - max(0, System.os_time(:millisecond) - at)

    defp time(_meta), do: now()

    @doc false
    # Pure state transition, so it can be tested without a browser.
    def apply_event(state, t, measurements, meta) do
      state = %{state | run: meta[:run] || state.run}

      case meta do
        %{type: :start} ->
          %{
            fresh(state.fixed_total)
            | run: state.run,
              status: "running",
              started: t,
              total: state.fixed_total || meta[:epochs],
              hyperparams: Map.get(meta, :hyperparams, %{}),
              learning_rate: meta[:learning_rate]
          }

        %{type: :change} = m ->
          state =
            case m do
              %{change: :learning_rate, value: v} when is_number(v) -> %{state | learning_rate: v}
              # A breakpoint paused the run: the button resumes it.
              %{change: :break} -> %{state | control: "pause"}
              _ -> state
            end

          %{state | changes: Enum.take([change_text(m) | state.changes], 8)}

        %{type: :checkpoint} = m ->
          entry = %{epoch: m[:epoch], reason: to_string(m[:reason])}
          %{state | checkpoints: [entry | state.checkpoints]}

        %{type: :step} = m ->
          state
          |> ensure_started(t)
          |> Map.merge(%{step: m[:step] || state.step, epoch: m[:epoch] || state.epoch})
          |> rate(t, m[:step])
          |> metrics(measurements)

        %{type: type} = m when type in [:epoch, :generation] ->
          n = m[:epoch] || m[:generation] || state.epoch
          state = ensure_started(state, t)
          held = state.held + round(1000 * (m[:held] || 0))

          %{
            state
            | epoch: n,
              completed: n + 1,
              # As if the training had never been paused, for the time left.
              epoch_times: Enum.take([t - held | state.epoch_times], 6),
              held: held,
              step: m[:step] || state.step
          }
          |> metrics(measurements)

        %{type: :done} = m ->
          %{
            state
            | status:
                case m[:status] do
                  :halted -> "stopped"
                  :failed -> "failed"
                  _ -> "done"
                end,
              finished: t,
              step: m[:step] || state.step
          }
      end
    end

    @doc false
    def fresh(total) do
      %{
        run: nil,
        status: "waiting",
        started: nil,
        finished: nil,
        total: total,
        fixed_total: total,
        epoch: nil,
        completed: 0,
        step: 0,
        epoch_times: [],
        held: 0,
        rate: nil,
        rate_mark: nil,
        metrics: %{},
        hyperparams: %{},
        control: "run",
        learning_rate: nil,
        changes: [],
        checkpoints: []
      }
    end

    defp change_text(m) do
      at =
        if m[:step],
          do: "epoch #{m[:epoch]}, step #{m[:step]}",
          else: "end of epoch #{m[:epoch]}"

      text =
        case m do
          %{error: error} ->
            "refused: " <> error

          %{change: :learning_rate, value: v, previous: p} ->
            "learning rate #{fmt(p)} → #{fmt(v)}"

          %{change: :learning_rate, value: v} ->
            "learning rate → #{fmt(v)}"

          %{change: :checkpoint, reason: reason} when reason not in [nil, :requested] ->
            "checkpoint kept (#{reason})"

          %{change: :checkpoint} ->
            "checkpoint kept"

          %{change: :break, title: title} ->
            "paused at a breakpoint: #{title}"

          %{change: :fork, variants: vs} ->
            "forked into #{length(vs)}"

          %{change: c} ->
            to_string(c)
        end

      %{at: at, text: text, error: Map.has_key?(m, :error)}
    end

    defp fmt(x) when is_float(x) and x != 0 and abs(x) < 1.0e-3,
      do: :io_lib.format("~.2e", [x]) |> to_string()

    defp fmt(x) when is_float(x), do: x |> Float.round(6) |> to_string()
    defp fmt(x), do: to_string(x)

    defp ensure_started(%{started: nil} = s, t), do: %{s | started: t, status: "running"}
    defp ensure_started(s, _), do: s

    defp rate(state, t, step) when is_integer(step) do
      case state.rate_mark do
        {t0, s0} when t > t0 and step > s0 ->
          r = (step - s0) / ((t - t0) / 1000)
          smooth = if state.rate, do: 0.7 * state.rate + 0.3 * r, else: r
          %{state | rate: smooth, rate_mark: {t, step}}

        _ ->
          %{state | rate_mark: {t, step}}
      end
    end

    defp rate(state, _, _), do: state

    defp metrics(state, measurements) do
      # A loss that became NaN is the latest one, and what there is to know: the last number
      # before it would say that all is well.
      latest =
        for {k, v} <- measurements,
            is_number(v) or v in [:nan, :infinity, :neg_infinity],
            into: %{},
            do: {to_string(k), v}

      %{state | metrics: Map.merge(state.metrics, latest)}
    end

    @doc false
    # What the browser needs: everything already computed except the clock.
    def view(state, now) do
      elapsed = if state.started, do: (state.finished || now) - state.started, else: 0

      per_epoch =
        case state.epoch_times do
          [last | _] = times when length(times) >= 2 ->
            (last - List.last(times)) / (length(times) - 1)

          [last] when state.started != nil and last > state.started ->
            last - state.started

          _ ->
            nil
        end

      eta =
        if state.total && per_epoch && state.status == "running",
          do: max(0, round((state.total - state.completed) * per_epoch)),
          else: nil

      %{
        run: state.run && to_string(state.run),
        status: state.status,
        epoch: state.epoch,
        completed: state.completed,
        total: state.total,
        step: state.step,
        rate: state.rate,
        elapsed: elapsed,
        eta: eta,
        metrics:
          state.metrics
          |> Enum.sort_by(fn {k, _} -> {String.starts_with?(k, "validation_"), k} end)
          |> Enum.take(@shown_metrics * 2)
          |> Enum.map(fn {k, v} -> [k, v] end),
        control: state.control,
        learning_rate: state.learning_rate,
        changes: state.changes,
        checkpoints: length(state.checkpoints),
        last_checkpoint: List.first(state.checkpoints)
      }
    end

    @impl true
    def init(opts, ctx) do
      {:ok, assign(ctx, state: %{fresh(opts.total) | run: opts.run})}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns.state, now()), ctx}

    @impl true
    def handle_cast({:event, t, measurements, meta}, ctx) do
      state = apply_event(ctx.assigns.state, t, measurements, meta)
      state = if meta[:type] in [:start, :done], do: %{state | control: "run"}, else: state
      broadcast_event(ctx, "state", view(state, now()))
      {:noreply, assign(ctx, state: state)}
    end

    @impl true
    def handle_event("learning_rate", %{"value" => value}, ctx)
        when is_number(value) and value > 0 do
      Tycho.Control.change(ctx.assigns.state.run, {:learning_rate, value * 1.0})
      {:noreply, ctx}
    end

    def handle_event("checkpoint", _, ctx) do
      Tycho.Control.change(ctx.assigns.state.run, :checkpoint)
      {:noreply, ctx}
    end

    def handle_event("control", %{"action" => action}, ctx)
        when action in ["pause", "resume", "stop"] do
      state = ctx.assigns.state

      Tycho.Control.request(state.run, String.to_existing_atom(action))

      control = if action == "resume", do: "run", else: action
      state = %{state | control: control}
      broadcast_event(ctx, "state", view(state, now()))
      {:noreply, assign(ctx, state: state)}
    end
  end
end
