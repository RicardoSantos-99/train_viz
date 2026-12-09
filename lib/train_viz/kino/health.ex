if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Health do
    @moduledoc """
    A panel of training problems, as they appear: NaN, divergence, spikes, a noisy loss,
    plateau, overfitting, exploding or vanishing gradients, dead ReLUs, updates that are
    too big, layers that stopped changing. Each alert says when it started, what was seen
    and what to try. See `TrainViz.Health` for the rules.

        TrainViz.Kino.Health.new(model: model, samples: x, halt_on: [:nan, :diverging])

    Gradient checks need `gradients:` in `TrainViz.Axon.attach/2`; overfitting needs
    `validation:`; dead neurons need `:model` and `:samples` here.

    Options:
      * `:model`, `:samples` — to check dead ReLU neurons (dense chains);
      * `:loss` — name of the loss measurement (default `"loss"`);
      * `:group` — how alerts name the layers of a large model: `:auto` (default: by
        block beyond 16 layers), `false` or a function (see `TrainViz.Blocks`);
      * `:halt_on` — alert ids that stop the training (through `TrainViz.Control`) as
        soon as they appear, e.g. `[:nan, :diverging, :exploding]`;
      * `:run` — only watch the run with this name;
      * `:id` — listener id (default `:train_viz_health`).
    """

    use Kino.JS
    use Kino.JS.Live
    use TrainViz.Kino.Assets, "health.js"

    def new(opts \\ []) do
      TrainViz.Args.options!(
        opts,
        ~w(model samples loss group halt_on run id)a,
        "TrainViz.Kino.Health.new/1"
      )

      id = Keyword.get(opts, :id, :train_viz_health)
      halt_on = opts |> Keyword.get(:halt_on, []) |> Enum.map(&to_string/1)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          health: TrainViz.Health.new(Keyword.take(opts, [:model, :samples, :loss, :group])),
          halt_on: halt_on
        })

      TrainViz.listen(
        id,
        fn measurements, meta ->
          if Map.get(meta, :type) in [:start, :step, :epoch] do
            Kino.JS.Live.cast(widget, {:event, measurements, meta})
          end

          :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    @impl true
    def init(opts, ctx),
      do:
        {:ok,
         assign(ctx, health: opts.health, fresh: opts.health, halt_on: opts.halt_on, halted: nil)}

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    @impl true
    def handle_cast({:event, _m, %{type: :start}}, ctx) do
      ctx = assign(ctx, health: ctx.assigns.fresh, halted: nil)
      broadcast_event(ctx, "state", view(ctx.assigns))
      {:noreply, ctx}
    end

    def handle_cast({:event, measurements, meta}, ctx) do
      before = ctx.assigns.health.alerts
      health = TrainViz.Health.observe(ctx.assigns.health, measurements, meta)
      ctx = assign(ctx, health: health) |> maybe_halt(meta)

      # Steps can come by the thousand: the count is sent every 25 of them, and always
      # at the first event, at the end of an epoch and at the end.
      if health.alerts != before or health.checks == 1 or rem(health.checks, 25) == 0 or
           Map.get(meta, :type) in [:epoch, :done] do
        broadcast_event(ctx, "state", view(ctx.assigns))
      end

      {:noreply, ctx}
    end

    defp maybe_halt(%{assigns: %{halted: nil, halt_on: [_ | _] = ids}} = ctx, meta) do
      case Enum.find(TrainViz.Health.alerts(ctx.assigns.health), &(&1.active and &1.id in ids)) do
        nil ->
          ctx

        alert ->
          TrainViz.Control.request(Map.get(meta, :run), :stop)
          assign(ctx, halted: "Training stopped because of: #{alert.title} (#{alert.since}).")
      end
    end

    defp maybe_halt(ctx, _), do: ctx

    defp view(assigns) do
      %{
        alerts:
          Enum.map(
            TrainViz.Health.alerts(assigns.health),
            &Map.take(&1, [:id, :level, :title, :detail, :hint, :since, :last, :count, :active])
          ),
        checks: assigns.health.checks,
        halted: assigns.halted
      }
    end
  end
end
