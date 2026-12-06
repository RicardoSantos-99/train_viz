if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Attention do
    @moduledoc """
    The attention weights of a transformer for one input: every head of every layer as a
    small map, and any of them large, with the tokens on its axes.

        # weights you already have, e.g. from Bumblebee
        inputs = Bumblebee.apply_tokenizer(tokenizer, ["the cat sat on the mat", "hello"])
        outputs = Axon.predict(model, params, inputs, global_layer_options: [output_attentions: true])
        TrainViz.Kino.Attention.new(outputs, tokens: TrainViz.Attention.tokens(tokenizer, inputs))

        # live, while training: a model whose output is the attention weights
        TrainViz.Kino.Attention.new(attention_model, x_sample, tokens: token_lists)

    Rows of a map are the queries (the position that is looking), columns the keys (the
    positions it looks at); each row adds up to 1. The grid has one row per layer and
    one column per head, plus the mean of the heads and, for self-attention, the
    *rollout* through the layers (`TrainViz.Attention.rollout/1`). Click a map to see
    it large, as a matrix or as lines from each token to the ones it attends to.

    ## Weights you already have

    `new(attentions, opts)` takes anything `TrainViz.Attention.normalize/2` does: a
    Bumblebee output (asked for with `global_layer_options: [output_attentions: true]`),
    one tensor per layer, or one tensor `{layers, heads, q, k}`. When they have a batch
    axis, `tokens:` can be a list of token lists, one per row, to pick among them;
    `TrainViz.Attention.tokens/2` makes them from Bumblebee inputs.

    ## While training

    `new(model, x, opts)` keeps the weights of every epoch (from the epoch events, like
    `TrainViz.Kino.Attribution`) and runs `model` on a row of `x` when you look: `model`
    is an Axon model whose output is attention weights `{batch, heads, q, k}`, or a
    container of them (one per layer: build it with `Axon.container/1` from the layers
    of the model you train, so the parameter names match), or a Bumblebee model, whose
    output carries the attentions (the widget asks for them). It can also be a function
    `fn params, x_row -> attentions end`. `x` may be a tensor or a map of tensors (as
    Bumblebee's inputs are). An epoch slider goes back through training.

    Options:
      * `:tokens` — labels of the positions: a list (one input) or a list of lists (one
        per row of `x` or of the batch). Padding beyond the tokens is cut off;
      * `:keys` — labels for the keys, when they differ from the queries
        (cross-attention);
      * `:keep`, `:run`, `:id` (default `:train_viz_attention`) — as in the other
        widgets, for the live form.
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.{Attention, History, Predict}

    @doc "See the moduledoc."
    def new(attentions, opts \\ [])

    def new(attentions, opts) when is_list(opts) do
      TrainViz.Args.options!(opts, ~w(tokens keys keep run id)a, "TrainViz.Kino.Attention.new/2")

      if is_struct(attentions, Axon) or is_function(attentions),
        do: raise(ArgumentError, "a model needs inputs: new(model, x, opts)")

      tokens = tokens(opts[:tokens])
      count = if tokens, do: length(tokens), else: 1

      # Normalize every example now: errors show up here, not in the browser.
      maps =
        for i <- 0..(count - 1) do
          Attention.normalize(attentions,
            example: i,
            length: tokens && length(Enum.at(tokens, i))
          )
        end

      Kino.JS.Live.new(__MODULE__, %{
        client: client(tokens, opts, false),
        source: {:static, maps},
        keep: nil
      })
    end

    def new(model, x, opts) do
      TrainViz.Args.options!(opts, ~w(tokens keys keep run id)a, "TrainViz.Kino.Attention.new/3")
      tokens = tokens(opts[:tokens])
      run = runner(model)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client(tokens, opts, true),
          source: {:live, run, x, tokens},
          keep: opts[:keep]
        })

      TrainViz.listen(
        Keyword.get(opts, :id, :train_viz_attention),
        fn _measurements, meta ->
          case meta do
            %{type: type, params: params} when type in [:start, :epoch] and params != nil ->
              Kino.JS.Live.cast(widget, {type, Map.get(meta, :epoch), params})

            _ ->
              :ok
          end
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    defp tokens(nil), do: nil
    defp tokens([first | _] = lists) when is_list(first), do: Enum.map(lists, &labels/1)
    defp tokens(list) when is_list(list), do: [labels(list)]

    defp labels(list), do: Enum.map(list, &to_string/1)

    defp client(tokens, opts, live) do
      %{
        tokens: tokens,
        keys: opts[:keys] && labels(opts[:keys]),
        live: live,
        epochs: []
      }
    end

    defp runner(fun) when is_function(fun, 2), do: fn params, x -> fun.(params, x) end

    defp runner(%Axon{} = model) do
      # Bumblebee models only output their attention weights when asked; other models
      # ignore the option.
      {_init, predict} =
        Axon.build(model, mode: :inference, global_layer_options: [output_attentions: true])

      fn params, x -> predict.(Predict.model_state(params), x) end
    end

    defp runner(other),
      do:
        raise(
          ArgumentError,
          "expected an Axon model or fn params, x -> attentions end, got: #{inspect(other)}"
        )

    @impl true
    def init(opts, ctx) do
      snapshots =
        case opts.source do
          {:static, _} -> [%{key: 0, epoch: nil, params: nil}]
          _ -> []
        end

      {:ok,
       assign(ctx,
         client: opts.client,
         source: opts.source,
         keep: opts.keep,
         snapshots: snapshots,
         key: 1
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, %{ctx.assigns.client | epochs: epochs(ctx)}, ctx}

    @impl true
    def handle_cast({type, epoch, params}, ctx) do
      snaps = if type == :start, do: [], else: ctx.assigns.snapshots
      # The :start event's weights are the untrained ones, before any epoch.
      snap = %{
        key: ctx.assigns.key,
        epoch: if(type == :start, do: nil, else: epoch),
        params: params
      }

      max = ctx.assigns.keep || History.budget(count(params))
      ctx = assign(ctx, snapshots: History.push(snaps, snap, max), key: ctx.assigns.key + 1)
      broadcast_event(ctx, "epochs", %{reset: type == :start, epochs: epochs(ctx)})
      {:noreply, ctx}
    end

    @impl true
    def handle_event("view", %{"example" => i, "key" => key}, ctx) do
      a = ctx.assigns
      snap = Enum.find(a.snapshots, &(&1.key == key)) || List.first(a.snapshots)

      if snap do
        try do
          attentions = attentions(a.source, snap, i)

          send_event(
            ctx,
            ctx.origin,
            "maps",
            Map.merge(%{example: i, key: snap.key}, encode(attentions))
          )
        rescue
          e -> send_event(ctx, ctx.origin, "error", %{message: Exception.message(e)})
        end
      end

      {:noreply, ctx}
    end

    defp attentions({:static, maps}, _snap, i), do: Enum.at(maps, i) || hd(maps)

    defp attentions({:live, run, x, tokens}, snap, i) do
      row = row(x, i)
      length = tokens && length(Enum.at(tokens, i) || hd(tokens))

      snap.params
      |> run.(row)
      |> Attention.normalize(batch: true, length: length)
    end

    defp row(%Nx.Tensor{} = x, i), do: x[i..i]
    defp row(%{} = inputs, i), do: Map.new(inputs, fn {k, t} -> {k, t[i..i]} end)

    # Every map scaled to its own maximum, as bytes; the maximum goes along.
    defp encode(t) do
      {layers, heads, q, k} = Nx.shape(t)
      t = Nx.backend_copy(t, Nx.BinaryBackend)
      means = Nx.mean(t, axes: [1])

      maps =
        for l <- 0..(layers - 1) do
          for h <- 0..(heads - 1), do: map(t[l][h])
        end

      %{
        layers: layers,
        heads: heads,
        q: q,
        k: k,
        maps: maps,
        means: for(l <- 0..(layers - 1), do: map(means[l])),
        rollout: if(q == k, do: map(Attention.rollout(t)))
      }
    end

    defp map(m) do
      max = m |> Nx.reduce_max() |> Nx.to_number()
      max = if is_number(max) and max > 0, do: max, else: 1.0

      bytes =
        m
        |> Nx.divide(max)
        |> Nx.multiply(255)
        |> Nx.round()
        |> Nx.clip(0, 255)
        |> Nx.as_type(:u8)
        |> Nx.to_binary()

      %{max: max, data: Base.encode64(bytes)}
    end

    defp epochs(ctx) do
      ctx.assigns.snapshots |> Enum.reverse() |> Enum.map(&Map.take(&1, [:key, :epoch]))
    end

    defp count(params) do
      params
      |> Predict.model_state()
      |> TrainViz.Landscape.data()
      |> TrainViz.Landscape.spec()
      |> Enum.map(fn {_, shape} -> Tuple.product(shape) end)
      |> Enum.sum()
    rescue
      _ -> 0
    end

    @external_resource Path.join(__DIR__, "attention.js")
    @external_resource Path.join(__DIR__, "image.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "attention.js"))
    end

    asset "image.js" do
      File.read!(Path.join(__DIR__, "image.js"))
    end
  end
end
