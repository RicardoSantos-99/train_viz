if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Performance do
    @moduledoc """
    Where the time of a training goes, live: the steps themselves, waiting for data
    between them, TrainViz's own events, and the work after each epoch (validation,
    gradients, copying the weights); steps (and samples) per second, the memory of the
    BEAM, and what is slowing the training down. See `TrainViz.Performance`.

        TrainViz.Kino.Performance.new(batch_size: 64)

    Needs the timing of `TrainViz.Axon.attach/2` (on by default).

    Options:
      * `:batch_size` — to show samples per second;
      * `:run` — only watch the run with this name;
      * `:id` — listener id (default `:train_viz_performance`).
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.Performance

    @refresh 300

    @doc "See the moduledoc."
    def new(opts \\ []) do
      TrainViz.Args.options!(opts, ~w(batch_size run id)a, "TrainViz.Kino.Performance.new/1")
      widget = Kino.JS.Live.new(__MODULE__, %{perf: Performance.new(opts)})

      TrainViz.listen(
        Keyword.get(opts, :id, :train_viz_performance),
        fn _measurements, meta ->
          if Map.get(meta, :type) in [:start, :step, :epoch, :done] do
            Kino.JS.Live.cast(widget, {:event, Map.drop(meta, [:params, :gradients])})
          end

          :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    @impl true
    def init(%{perf: perf}, ctx),
      do: {:ok, assign(ctx, perf: perf, status: "waiting", pending: false)}

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    @impl true
    def handle_cast({:event, meta}, ctx) do
      status =
        case meta.type do
          :start -> "running"
          :done -> "done"
          _ -> if ctx.assigns.status == "waiting", do: "running", else: ctx.assigns.status
        end

      ctx = assign(ctx, perf: Performance.observe(ctx.assigns.perf, meta), status: status)

      # Steps can come fast: the browser is updated a few times a second at most.
      ctx =
        cond do
          meta.type in [:start, :done, :epoch] ->
            flush(ctx)

          ctx.assigns.pending ->
            ctx

          true ->
            Process.send_after(self(), :flush, @refresh)
            assign(ctx, pending: true)
        end

      {:noreply, ctx}
    end

    @impl true
    def handle_info(:flush, ctx), do: {:noreply, flush(ctx)}

    defp flush(ctx) do
      broadcast_event(ctx, "state", view(ctx.assigns))
      assign(ctx, pending: false)
    end

    defp view(%{perf: perf, status: status}) do
      %{
        status: status,
        batch_size: perf.batch_size,
        summary: Performance.summary(perf),
        intervals:
          Enum.map(
            perf.intervals,
            &Map.take(&1, [:step, :epoch, :steps, :compute, :data, :overhead])
          ),
        epochs: perf.epochs
      }
    end

    @external_resource Path.join(__DIR__, "performance.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "performance.js"))
    end
  end
end
