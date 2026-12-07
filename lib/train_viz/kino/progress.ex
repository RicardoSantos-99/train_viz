if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Progress do
    @moduledoc """
    Where the training is and controls for it: epoch out of total with a bar, steps per
    second, elapsed time and estimated time left, the latest metrics, and **Pause** /
    **Stop** buttons.

        TrainViz.Kino.Progress.new()

    The buttons go through `TrainViz.Control`: `TrainViz.Axon.attach/2` honors them on
    the next iteration (stop ends the loop as halted and returns the current state; pause
    holds the training until resumed). For a hand-written loop, call
    `TrainViz.Control.check/1` in it.

    The estimate uses the mean time of the last epochs (or generations) and the total
    announced by the `:start` event (`epochs` of `Axon.Loop.run/4`) or given in `:total`.

    Options:
      * `:total` — number of epochs or generations, when the events do not say it;
      * `:run` — only follow (and control) the run with this name; without it, the
        buttons control the run of the latest event;
      * `:id` — listener id (default `:train_viz_progress`).
    """

    use Kino.JS
    use Kino.JS.Live
    use TrainViz.Kino.Assets, "progress.js"

    @shown_metrics 4

    def new(opts \\ []) do
      TrainViz.Args.options!(opts, ~w(total run id)a, "TrainViz.Kino.Progress.new/1")
      id = Keyword.get(opts, :id, :train_viz_progress)
      widget = Kino.JS.Live.new(__MODULE__, %{total: opts[:total], run: opts[:run]})

      TrainViz.listen(
        id,
        fn measurements, meta ->
          if Map.get(meta, :type) in [:start, :step, :epoch, :generation, :done] do
            Kino.JS.Live.cast(
              widget,
              {:event, time(meta), measurements, Map.drop(meta, [:params, :gradients, :fitness])}
            )
          end

          :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    defp now, do: System.monotonic_time(:millisecond)

    # When the event happened, on this clock: events read from a recording all at once
    # (TrainViz.Remote) carry the time they were recorded, so the elapsed time and the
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
              hyperparams: Map.get(meta, :hyperparams, %{})
          }

        %{type: :step} = m ->
          state
          |> ensure_started(t)
          |> Map.merge(%{step: m[:step] || state.step, epoch: m[:epoch] || state.epoch})
          |> rate(t, m[:step])
          |> metrics(measurements)

        %{type: type} = m when type in [:epoch, :generation] ->
          n = m[:epoch] || m[:generation] || state.epoch
          state = ensure_started(state, t)

          %{
            state
            | epoch: n,
              completed: n + 1,
              epoch_times: Enum.take([t | state.epoch_times], 6),
              step: m[:step] || state.step
          }
          |> metrics(measurements)

        %{type: :done} = m ->
          %{
            state
            | status: if(m[:status] == :halted, do: "stopped", else: "done"),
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
        rate: nil,
        rate_mark: nil,
        metrics: %{},
        hyperparams: %{},
        control: "run"
      }
    end

    defp ensure_started(%{started: nil} = s, t), do: %{s | started: t, status: "running"}
    defp ensure_started(s, _), do: s

    # Steps per second, measured between step events.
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
      numbers = for {k, v} <- measurements, is_number(v), into: %{}, do: {to_string(k), v}
      %{state | metrics: Map.merge(state.metrics, numbers)}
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
        control: state.control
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
    def handle_event("control", %{"action" => action}, ctx)
        when action in ["pause", "resume", "stop"] do
      state = ctx.assigns.state

      TrainViz.Control.request(state.run, String.to_existing_atom(action))

      control = if action == "resume", do: "run", else: action
      state = %{state | control: control}
      broadcast_event(ctx, "state", view(state, now()))
      {:noreply, assign(ctx, state: state)}
    end
  end
end
