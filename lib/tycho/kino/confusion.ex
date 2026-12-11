if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Confusion do
    @moduledoc """
    Confusion matrix every epoch, with precision, recall and F1 per class.

        Tycho.Kino.Confusion.new(model, x, y, classes: ["jump", "duck", "keep going"])

      * rows: the actual class; columns: what the network predicted. Green on the diagonal
        (hits), red off it (errors); the intensity is the fraction of the row;
      * click a cell to see its examples, with the inputs and the probabilities; for
        errors, the most confident come first (they are the most interesting);
      * the epoch slider goes back in time.

    Works with any Axon model whose output is one probability (binary) or one score per
    class: dense, convolutional, with dropout or normalization, or with a prediction function
    in its place (`Tycho.Kino` says when and how). Predictions are computed
    with Nx at the end of each epoch, outside the training process, over `x`. To measure
    generalization, pass a validation set instead of the training data.

    `y` can be the class index (`{n}` or `{n, 1}`) or one-hot (`{n, classes}`).

    With two classes the answer is the one above 0.5. To see the matrix at another threshold,
    see `Tycho.Threshold.move/2`; to choose one, `Tycho.Kino.Threshold`.

    Options:
      * `:classes`: class names;
      * `:features`: input names, for the example list (only the first 12
        inputs are shown);
      * `:text`: what each row of `x` says (a list with a string or a list of tokens per row,
        or a function of a row), shown for each example instead of its inputs;
      * `:image`: show the examples of a cell as pictures: guessed when `x` is images,
        `{h, w}` for flat rows, `false` for none (see `Tycho.Image`);
      * `:samples`: how many rows of `x` to use (default 2000, evenly
        spaced, so data sorted by class keeps every class);
      * `:link`: see `Tycho.Selection`: clicking an example picks it in the other
        widgets on the same data, and an example picked in them is highlighted here;
      * `:run`: only listen to the training attached with this same `run:`;
      * `:id`: listener id (default `:tycho_confusion`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "confusion.js"

    @shown_inputs 12

    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(classes features text image samples link run id)a,
        "Tycho.Kino.Confusion.new/4"
      )

      model =
        if is_map(model) and not is_struct(model), do: Tycho.Topology.from(model), else: model

      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)
      Tycho.Predict.check_input!(model, x)
      id = Keyword.get(opts, :id, :tycho_confusion)
      link = Tycho.Selection.link(x, opts)
      samples = Keyword.get(opts, :samples, 2000)
      n = Nx.axis_size(x, 0)
      {[x, y], indices} = Tycho.Args.sample([x, y], samples)
      text = Tycho.Text.rows!(opts[:text], x, indices, n, "Tycho.Kino.Confusion.new/4")
      count = length(indices)
      labels = Tycho.Examples.labels!(y, "Tycho.Kino.Confusion")
      outputs = Tycho.Predict.outputs(model, x)
      Tycho.Predict.check_classes!(labels, outputs, "Tycho.Kino.Confusion")
      flat = Nx.reshape(x, {count, :auto})
      n_inputs = Nx.axis_size(flat, 1)

      shown =
        flat
        |> Nx.slice_along_axis(0, min(n_inputs, @shown_inputs), axis: 1)
        |> Nx.to_list()

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: %{
            classes: Keyword.get(opts, :classes),
            inputs: Keyword.get(opts, :features, []),
            indices: indices,
            samples: shown,
            n_inputs: n_inputs,
            images: Tycho.Image.option(x, opts[:image]),
            labels: labels,
            texts: Tycho.Text.for_client(text),
            linked: link != nil,
            max_history: Tycho.History.budget(count * 3)
          },
          predict: Tycho.Predict.build(model, indices),
          x: x,
          link: link
        })

      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        id,
        fn
          _measurements, %{type: :start} ->
            Tycho.Kino.Relay.cast(relay, :start)

          _measurements, %{type: :epoch, params: params} = meta ->
            Tycho.Kino.Relay.cast(relay, {:params, Map.get(meta, :epoch), params}, :epoch)

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @doc false
    def snapshot(epoch, probs) do
      %{
        epoch: epoch,
        pred: probs |> Nx.argmax(axis: 1) |> Nx.to_list(),
        probs: probs |> Nx.to_list() |> Enum.map(fn row -> Enum.map(row, &Float.round(&1, 3)) end)
      }
    end

    @impl true
    def init(%{client: client, predict: predict, x: x, link: link}, ctx) do
      Tycho.Selection.subscribe(link)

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
    def handle_cast(:start, ctx) do
      broadcast_event(ctx, "reset", %{})
      {:noreply, assign(ctx, history: [], error: nil)}
    end

    def handle_cast({:params, epoch, params}, ctx) do
      probs = ctx.assigns.predict.(params, ctx.assigns.x)
      labels = ctx.assigns.client.labels
      Tycho.Predict.check_classes!(labels, Nx.axis_size(probs, 1), "Tycho.Kino.Confusion")
      Tycho.Args.finite!(probs, "the probabilities")
      snap = snapshot(epoch, probs)
      broadcast_event(ctx, "snapshot", snap)
      max = ctx.assigns.client.max_history

      {:noreply,
       ctx |> assign(error: nil) |> update(:history, &Tycho.History.push(&1, snap, max))}
    rescue
      e ->
        message = "could not predict: " <> Exception.message(e)
        broadcast_event(ctx, "error", message)
        {:noreply, assign(ctx, error: message)}
    end

    @impl true
    def handle_event("select", %{"row" => row}, ctx) do
      Tycho.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    @impl true
    def handle_info({:tycho_select, row}, ctx) do
      broadcast_event(ctx, "select", %{row: row})
      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}
  end
end
