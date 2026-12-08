if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Diagnosis do
    @moduledoc """
    Everything the analyses of a training found, in one list, most serious first
    (`TrainViz.Diagnosis`), live.

        TrainViz.Kino.Diagnosis.new(run: "adam")

    It reads the training's events itself for the health checks (`TrainViz.Health`) and
    the timing (`TrainViz.Performance`), and gathers what the other analyses report:
    `TrainViz.Kino.Calibration`, `TrainViz.Kino.Slices`, their trackers, and whatever
    calls `TrainViz.Diagnosis.report/3`. Each finding says where it comes from, as of
    which epoch, and which widget shows it.

    Options: `:run` (only follow this run), `:id` (listener id, default
    `:train_viz_diagnosis`), and `:loss`, `:batch_size` as in `TrainViz.Diagnosis.new/1`.
    """

    use Kino.JS
    use Kino.JS.Live
    use TrainViz.Kino.Assets, "diagnosis.js"

    alias TrainViz.Diagnosis

    @flush 300

    def new(opts \\ []) do
      TrainViz.Args.options!(opts, ~w(run id loss batch_size)a, "TrainViz.Kino.Diagnosis.new/1")
      id = Keyword.get(opts, :id, :train_viz_diagnosis)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          state: Diagnosis.new(Keyword.take(opts, [:loss, :batch_size])),
          run: opts[:run]
        })

      TrainViz.listen(
        id,
        fn measurements, meta ->
          if meta[:type] in [:start, :step, :epoch, :findings],
            do: Kino.JS.Live.cast(widget, {:event, measurements, meta})
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    @impl true
    def init(opts, ctx) do
      {:ok, assign(ctx, state: opts.state, run: opts.run, scheduled: false)}
    end

    @impl true
    def handle_connect(ctx) do
      {:ok, payload(ctx.assigns), ctx}
    end

    @impl true
    def handle_cast({:event, measurements, meta}, ctx) do
      state = Diagnosis.observe(ctx.assigns.state, measurements, meta)
      {:noreply, ctx |> assign(state: state) |> schedule()}
    end

    @impl true
    def handle_info(:flush, ctx) do
      broadcast_event(ctx, "update", payload(ctx.assigns))
      {:noreply, assign(ctx, scheduled: false)}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    defp payload(a) do
      summary = Diagnosis.summary(a.state)

      %{
        run: a.run && to_string(a.run),
        headline: summary.headline,
        counts: summary.counts,
        epoch: summary.epoch,
        findings:
          Enum.map(summary.findings, fn f ->
            %{f | widget: f.widget && inspect(f.widget)} |> Map.drop([:since])
          end)
      }
    end
  end
end
