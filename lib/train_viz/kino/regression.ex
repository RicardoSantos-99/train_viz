if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Regression do
    @moduledoc """
    A regression, live: how far the predictions are from the target, epoch by epoch
    (`TrainViz.Regression`).

        TrainViz.Kino.Regression.new(model, x_val, y_val, features: names, target: "price")

    * **Predicted × actual**: one dot per example, the diagonal where they would be
      equal. Dots above it are predicted too high.
    * **Residuals × prediction**: the error against the prediction, with its mean in
      bins. A curve or a funnel is structure the model missed.
    * **Residuals × a feature** (chosen from a list): the same against an input.
    * **Histogram of the residuals**, with a normal curve of the same spread: long tails
      and a shifted center show here.
    * **Metrics** at the epoch (R², RMSE, MAE, bias, largest error) and RMSE by epoch.
    * **Largest errors** and **errors that grew** across the epochs, as lists; clicking
      one shows its prediction over the epochs and its inputs, and picks it out in
      every chart.

    An epoch slider and ▶ replay the training. It needs the weights in the epoch events
    (the default of `TrainViz.Axon.attach/2`); a new run (`:start` event) starts over.

    Options: `:samples`, `:output`, `:inverse` (see `TrainViz.Regression`), and:
      * `:features` (or `:inputs`) — names for the input columns;
      * `:target` — a name for the target (default `"target"`);
      * `:link` — see `TrainViz.Selection`: an example clicked here is picked in the
        other widgets on the same data, and one picked there is picked here;
      * `:run` — only follow this run; `:id` — listener id (default
        `:train_viz_regression`).
    """

    use Kino.JS
    use Kino.JS.Live
    use TrainViz.Kino.Assets, "regression.js"

    alias TrainViz.Regression

    @flush 200
    @max_features 24

    def new(model, x, y, opts \\ []) do
      TrainViz.Args.options!(
        opts,
        ~w(samples output inverse features inputs target link run id)a,
        "TrainViz.Kino.Regression.new/4"
      )

      id = Keyword.get(opts, :id, :train_viz_regression)
      link = TrainViz.Selection.link(TrainViz.Args.tensor!(x, "x"), opts)
      {xs, targets, indices} = Regression.prepare!(model, x, y, opts)

      client = %{
        n: length(targets),
        indices: indices,
        targets: Enum.map(targets, &round_sig/1),
        target: to_string(Keyword.get(opts, :target, "target")),
        features: features(xs, Keyword.get(opts, :features, opts[:inputs])),
        inputs: inputs(xs),
        linked: link != nil
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          predict: Regression.predictor(model, opts),
          x: xs,
          targets: targets,
          indices: indices,
          link: link
        })

      TrainViz.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: :start} ->
              Kino.JS.Live.cast(widget, :start)

            %{type: :epoch, params: params} ->
              Kino.JS.Live.cast(widget, {:epoch, meta[:epoch], params})

            _ ->
              :ok
          end
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    defp width(x), do: x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()

    defp features(x, names) do
      for i <- 0..(min(width(x), @max_features) - 1)//1 do
        if names && Enum.at(names, i), do: to_string(Enum.at(names, i)), else: "x#{i + 1}"
      end
    end

    # Column by column: the inputs for the residual × feature charts.
    defp inputs(x) do
      n = Nx.axis_size(x, 0)
      k = min(width(x), @max_features)
      flat = x |> Nx.reshape({n, :auto}) |> Nx.as_type(:f32)

      for j <- 0..(k - 1)//1,
          do: flat[[.., j]] |> Nx.to_flat_list() |> Enum.map(&round_sig/1)
    end

    @impl true
    def init(opts, ctx) do
      TrainViz.Selection.subscribe(opts.link)

      {:ok,
       assign(ctx,
         client: opts.client,
         predict: opts.predict,
         x: opts.x,
         targets: opts.targets,
         indices: opts.indices,
         link: opts.link,
         observations: [],
         pending: [],
         analysis: nil,
         scheduled: false,
         error: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns

      {:ok,
       Map.merge(a.client, %{
         epochs: a.observations |> Enum.reverse() |> Enum.map(&epoch/1),
         analysis: a.analysis,
         error: a.error
       }), ctx}
    end

    @impl true
    def handle_cast(:start, ctx) do
      broadcast_event(ctx, "reset", %{})
      {:noreply, assign(ctx, observations: [], pending: [], analysis: nil, error: nil)}
    end

    def handle_cast({:epoch, epoch, params}, ctx) do
      obs =
        params
        |> ctx.assigns.predict.(ctx.assigns.x)
        |> Regression.observe(ctx.assigns.targets)
        |> Map.put(:epoch, epoch)

      ctx =
        assign(ctx,
          observations: [obs | ctx.assigns.observations],
          pending: [obs | ctx.assigns.pending]
        )

      {:noreply, schedule(ctx)}
    rescue
      e ->
        message = Exception.message(e)
        broadcast_event(ctx, "error", %{message: message})
        {:noreply, assign(ctx, error: message)}
    end

    @impl true
    def handle_info(:flush, ctx) do
      a = ctx.assigns
      analysis = a.observations |> Enum.reverse() |> analysis(a.targets, a.indices)

      broadcast_event(ctx, "update", %{
        epochs: a.pending |> Enum.reverse() |> Enum.map(&epoch/1),
        analysis: analysis
      })

      {:noreply, assign(ctx, pending: [], analysis: analysis, scheduled: false)}
    end

    def handle_info({:train_viz_select, row}, ctx) do
      broadcast_event(ctx, "select", %{row: row})
      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    @impl true
    def handle_event("select", %{"row" => row}, ctx) do
      TrainViz.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    defp epoch(obs) do
      %{
        epoch: obs.epoch,
        predictions: Enum.map(obs.predictions, &round_sig/1),
        metrics: obs.metrics
      }
    end

    # The lists, by position in the sample (the client's index into its arrays).
    defp analysis(observations, targets, indices) do
      result = Regression.analyze(observations, targets, indices)
      position = indices |> Enum.with_index() |> Map.new()

      by_index = Map.new(result.examples, &{&1.index, &1})

      describe = fn index ->
        e = by_index[index]

        %{
          i: position[index],
          row: index,
          best_error: round_sig(e.best_error),
          best_epoch: e.best_epoch,
          growth: round_sig(e.growth)
        }
      end

      %{
        worst: Enum.map(result.worst, describe),
        growing: Enum.map(result.growing, describe),
        growing_count: result.growing_count
      }
    end

    defp round_sig(v) when is_float(v) and v != 0.0 do
      digits = 5 - (v |> abs() |> :math.log10() |> floor())
      if digits > 0, do: Float.round(v, min(digits, 15)), else: v |> round() |> Kernel.*(1.0)
    end

    defp round_sig(v), do: v
  end
end
