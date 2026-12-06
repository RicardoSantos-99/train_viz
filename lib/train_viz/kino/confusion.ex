if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Confusion do
    @moduledoc """
    Confusion matrix every epoch, with precision, recall and F1 per class.

        TrainViz.Kino.Confusion.new(model, x, y, classes: ["jump", "duck", "keep going"])

      * rows: the actual class; columns: what the network predicted. Green on the diagonal
        (hits), red off it (errors); the intensity is the fraction of the row;
      * click a cell to see its examples, with the inputs and the probabilities; for
        errors, the most confident come first (they are the most interesting);
      * the epoch slider goes back in time.

    Works with any Axon model whose output is one probability (binary) or one score per
    class: dense, convolutional, with dropout or normalization. Predictions are computed
    with Nx at the end of each epoch, outside the training process, over `x`. To measure
    generalization, pass a validation set instead of the training data.

    `y` can be the class index (`{n}` or `{n, 1}`) or one-hot (`{n, classes}`).

    Options:
      * `:classes` (or `:outputs`) — class names;
      * `:inputs` — input names, for the example list (only the first 12 inputs are shown);
      * `:image` — show the examples of a cell as pictures: guessed when `x` is images,
        `{h, w}` for flat rows, `false` for none (see `TrainViz.Image`);
      * `:max_samples` — how many samples to use (default 2000, the first rows of `x`);
      * `:link` — see `TrainViz.Selection`: clicking an example picks it in the other
        widgets on the same data, and an example picked in them is highlighted here;
      * `:run` — only listen to the training attached with this same `run:`;
      * `:id` — listener id (default `:train_viz_confusion`).
    """

    use Kino.JS
    use Kino.JS.Live

    @shown_inputs 12

    def new(model, x, y, opts \\ []) do
      model =
        if is_map(model) and not is_struct(model), do: TrainViz.Topology.from(model), else: model

      TrainViz.Predict.check_input!(model, x)
      id = Keyword.get(opts, :id, :train_viz_confusion)
      link = TrainViz.Selection.link(x, opts)
      count = min(Nx.axis_size(x, 0), Keyword.get(opts, :max_samples, 2000))
      x = Nx.slice_along_axis(x, 0, count)
      labels = y |> classes() |> Nx.slice_along_axis(0, count) |> Nx.to_list()
      flat = Nx.reshape(x, {count, :auto})
      n_inputs = Nx.axis_size(flat, 1)

      shown =
        flat
        |> Nx.slice_along_axis(0, min(n_inputs, @shown_inputs), axis: 1)
        |> Nx.to_list()

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: %{
            classes: Keyword.get(opts, :classes, Keyword.get(opts, :outputs)),
            inputs: Keyword.get(opts, :inputs, []),
            samples: shown,
            n_inputs: n_inputs,
            images: TrainViz.Image.option(x, opts[:image]),
            labels: labels,
            linked: link != nil,
            max_history: TrainViz.History.budget(count * 3)
          },
          predict: TrainViz.Predict.build(model),
          x: x,
          link: link
        })

      TrainViz.listen(
        id,
        fn
          _measurements, %{type: :epoch, params: params} = meta ->
            Kino.JS.Live.cast(widget, {:params, Map.get(meta, :epoch), params})

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    @doc false
    def classes(%Nx.Tensor{shape: {_, k}} = y) when k > 1, do: Nx.argmax(y, axis: 1)
    def classes(%Nx.Tensor{} = y), do: y |> Nx.flatten() |> Nx.round() |> Nx.as_type(:s32)

    @doc false
    # The snapshot sent to the browser: predicted class and probabilities of each sample.
    def snapshot(epoch, probs) do
      %{
        epoch: epoch,
        pred: probs |> Nx.argmax(axis: 1) |> Nx.to_list(),
        probs: probs |> Nx.to_list() |> Enum.map(fn row -> Enum.map(row, &Float.round(&1, 3)) end)
      }
    end

    @impl true
    def init(%{client: client, predict: predict, x: x, link: link}, ctx) do
      TrainViz.Selection.subscribe(link)

      {:ok,
       assign(ctx, client: client, predict: predict, x: x, link: link, history: [], error: nil)}
    end

    @impl true
    def handle_connect(ctx) do
      payload = %{
        opts: ctx.assigns.client,
        history: Enum.reverse(ctx.assigns.history),
        error: ctx.assigns.error
      }

      {:ok, payload, ctx}
    end

    @impl true
    def handle_cast({:params, epoch, params}, ctx) do
      snap = snapshot(epoch, ctx.assigns.predict.(params, ctx.assigns.x))
      broadcast_event(ctx, "snapshot", snap)
      max = ctx.assigns.client.max_history
      {:noreply, update(ctx, :history, &TrainViz.History.push(&1, snap, max))}
    rescue
      e ->
        message = "could not predict: " <> Exception.message(e)
        broadcast_event(ctx, "error", message)
        {:noreply, assign(ctx, error: message)}
    end

    @impl true
    def handle_event("select", %{"row" => row}, ctx) do
      TrainViz.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    @impl true
    def handle_info({:train_viz_select, row}, ctx) do
      broadcast_event(ctx, "select", %{row: row})
      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    @external_resource Path.join(__DIR__, "confusion.js")
    @external_resource Path.join(__DIR__, "network.js")
    @external_resource Path.join(__DIR__, "image.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "confusion.js"))
    end

    asset "network.js" do
      File.read!(Path.join(__DIR__, "network.js"))
    end

    asset "image.js" do
      File.read!(Path.join(__DIR__, "image.js"))
    end
  end
end
