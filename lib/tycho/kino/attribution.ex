if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Attribution do
    @moduledoc """
    Which inputs pushed a prediction, for an example you pick, epoch by epoch. See
    `Tycho.Attribution` for the methods.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Attribution.new(model, x_test, y: y_test, classes: digits)

        # tabular inputs: name the columns
        Tycho.Kino.Attribution.new(model, x, y: y, features: ["age", "income", ...])

        # x holds the ids of words: say what each row says
        Tycho.Kino.Attribution.new(model, x, y: y, text: sentences)

    Pick an example and a method (integrated gradients by default). Images get a map
    over the picture, blue where the input pushed toward the class and red where it
    pushed away; other inputs get one bar per feature, largest first. The prediction is
    shown beside it; pick another class to see what would have pushed toward that one.
    The slider goes back through the epochs: early on the map is noise, then it settles
    on what the network learned to look at.

    A model that predicts a number has no classes: its prediction is explained, in the units it
    is trained on. One output without a sigmoid is read so, unless `:y` holds only 0 and 1 or
    `:classes` are given; `:task` says it otherwise.

    When `x` holds ids looked up in an embedding there is no gradient: each one is taken out
    in turn (`:occlusion` in `Tycho.Attribution`), and with `:text` the words of the sentence
    are colored by what they brought, blue for the class and red against it. Over a word, the
    prediction without it.

    For integrated gradients the widget also checks *completeness*: the attributions add
    up to the change in the class score from the baseline (a black image, or the mean of
    each feature) to the example.

    It needs the weights in the epoch events (the default of `Tycho.Axon.attach/2`).
    A new run (`:start` event) starts over.

    Options:
      * `:examples`: how many rows of `x` can be picked (default 12, evenly spaced);
      * `:y`: their targets (one-hot or class indices, or numbers), to show the true one;
      * `:classes`: names for the classes, by index;
      * `:features`: names for the inputs, when they are not images;
      * `:text`: what each row of `x` says, when it holds ids: a list with a string or a list
        of tokens per row (or a function of a row). A string is cut at its spaces; when the
        tokenizer cuts it otherwise, give the tokens (those of a Bumblebee tokenizer come from
        `Tycho.Attention.tokens/2`);
      * `:image`: how to draw an example (see `Tycho.Image`; guessed by default,
        `false` for bars);
      * `:baseline`: where the path of integrated gradients starts, or what takes the place of
        an input taken out: `:zeros` (the default for images), `:mean`, the mean of the rows
        of `x` (the default for the others), a number, a tensor of one example's shape, or
        `:rows`: the input of each of 64 rows of `x` in turn, on average (only one at a time).
        For ids, the default is the id of the padding: the one that fills the short rows when
        `:text` tells which those are, or 0. Ids with a name each (`:features`), or up to three
        of them, such as a user and a movie, have no padding: the default is `:rows`;
      * `:steps`: points along the path for integrated gradients (default 32);
      * `:output`: `:logits` (default) or `:probabilities`, see
        `Tycho.Attribution.explainer/2`; for a number, the index of the output explained;
      * `:task`: `:classification` or `:regression`, when the guess is wrong (see above);
      * `:link`: see `Tycho.Selection`: an example picked in another widget on the
        same data (Embeddings, Confusion, Examples) is explained here, added to the
        examples if it was not one of them;
      * `:keep`: how many epochs are kept for the slider (default: as many as fit in
        about 4 million weights);
      * `:run`: only follow this run;
      * `:id`: listener id (default `:tycho_attribution`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "attribution.js"

    alias Tycho.{Attribution, History, Image, Predict, Text}

    @methods %{
      "integrated" => :integrated,
      "gradient_x_input" => :gradient_x_input,
      "gradient" => :gradient,
      "occlusion" => :occlusion
    }
    @derived ~w(integrated gradient_x_input gradient)

    def new(model, x, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(examples y classes features text image baseline steps output task keep link run
           id)a,
        "Tycho.Kino.Attribution.new/3"
      )

      id = Keyword.get(opts, :id, :tycho_attribution)
      x = Tycho.Args.tensor!(x, "x")
      y_all = opts[:y] && Tycho.Args.tensor!(opts[:y], "y:")
      Tycho.Args.same_rows!(x, y_all, {"x", "y:"})
      Predict.check_input!(model, x)
      link = Tycho.Selection.link(x, opts)
      text = text(opts[:text], x)
      # Ids have no gradient. Of a function we cannot see what it does with them.
      ids? =
        Attribution.embeds?(model) or
          (is_function(model) and text != nil and Nx.Type.integer?(Nx.type(x)))

      pad = if ids?, do: padding(text, x)
      all = %{x: x, y: y_all, text: text, pad: pad}

      {[x, y], indices} = Tycho.Args.sample([x, y_all], Keyword.get(opts, :examples, 12))
      # What has names for its inputs is no picture.
      image = if opts[:features], do: opts[:image] || false, else: opts[:image]
      images = Image.option(x, image)

      layout =
        if images do
          Image.layout(x, if(image in [nil, true], do: nil, else: image))
        end

      width = x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()
      # A user and a movie have no padding.
      apart? = ids? and text == nil and (opts[:features] != nil or width < 4)

      usual =
        cond do
          apart? -> :rows
          pad -> pad
          images -> :zeros
          true -> :mean
        end

      baseline = Keyword.get(opts, :baseline, usual)
      task = task!(opts, model, all.x, y_all)

      explain =
        Attribution.explainer(model, opts |> Keyword.take([:output]) |> Keyword.put(:task, task))

      names = Tycho.Args.features(opts[:features], x)
      features = names && Enum.map(names, &to_string/1)

      if features && length(features) != width,
        do: raise(ArgumentError, "features: needs #{width} names, got #{length(features)}")

      methods =
        cond do
          ids? or baseline == :rows -> ["occlusion"]
          images -> @derived
          true -> @derived ++ ["occlusion"]
        end

      client = %{
        methods: methods,
        ids: ids?,
        output: to_string(opts[:output] || :logits),
        number: task == :regression,
        texts: all.text && Enum.map(indices, &said(all, &1)),
        indices: indices,
        labels: if(y, do: truth(y, task)),
        classes: opts[:classes] && Enum.map(opts[:classes], &to_string/1),
        images: images,
        features: features,
        values: if(!images, do: x |> Nx.reshape({Nx.axis_size(x, 0), :auto}) |> Nx.to_list()),
        linked: link != nil,
        baseline:
          if(ids? and baseline != :rows,
            do: id_text(baseline, pad),
            else: baseline_text(baseline)
          )
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          explain: explain,
          options:
            opts |> Keyword.take([:steps]) |> Keyword.put(:baseline, from(baseline, all.x)),
          layout: layout,
          x: x,
          keep: opts[:keep],
          link: link,
          all: all,
          task: task,
          image: image
        })

      Tycho.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: type, params: params} when type in [:start, :epoch] and params != nil ->
              Kino.JS.Live.cast(widget, {type, Map.get(meta, :epoch), params})

            _ ->
              :ok
          end
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp task!(opts, model, x, y) do
      case Keyword.get(opts, :task, :auto) do
        :auto ->
          if is_integer(opts[:output]) or (opts[:classes] == nil and Predict.number?(model, x, y)),
            do: :regression,
            else: :classification

        task when task in [:classification, :regression] ->
          task

        other ->
          raise ArgumentError,
                "task must be :auto, :classification or :regression, got: #{inspect(other)}"
      end
    end

    defp truth(y, :classification),
      do: Tycho.Examples.labels!(y, "Tycho.Kino.Attribution")

    # With several numbers per row, there is not one to show.
    defp truth(y, :regression) do
      if Nx.size(y) == Nx.axis_size(y, 0), do: Nx.to_flat_list(y)
    end

    defp text(nil, _x), do: nil

    defp text(text, x) do
      n = Nx.axis_size(x, 0)
      rows = Enum.to_list(0..(n - 1)//1)
      text |> Text.rows!(x, rows, n, "Tycho.Kino.Attribution.new/3") |> List.to_tuple()
    end

    # Some rows are enough to see which id fills the short ones.
    defp padding(nil, _x), do: 0

    defp padding(text, x) do
      rows = Tycho.Args.evenly(tuple_size(text), 200)
      ids = for row <- rows, do: Nx.to_flat_list(x[row])
      rows |> Enum.map(&elem(text, &1)) |> Text.padding(ids)
    end

    # A row's sentence, the token behind each of its ids (nil when they do not match) and the
    # words that did not fit in the row.
    defp said(%{text: text, x: x, pad: pad}, row) do
      entry = elem(text, row)
      {tokens, left} = (pad && Text.align(entry, Nx.to_flat_list(x[row]), pad)) || {nil, []}
      %{sentence: entry |> Text.sentence() |> Text.clip(5000), tokens: tokens, left: left}
    end

    @rows 64

    defp from(:rows, x) do
      rows = x |> Nx.axis_size(0) |> Tycho.Args.evenly(@rows)
      x |> Nx.take(Nx.tensor(rows)) |> Nx.backend_copy(Nx.BinaryBackend)
    end

    defp from(:mean, x), do: x |> Nx.mean(axes: [0]) |> Nx.backend_copy(Nx.BinaryBackend)
    defp from(given, _x), do: given

    defp id_text(:zeros, pad), do: id_text(0, pad)
    defp id_text(pad, pad), do: "#{pad}, the padding"
    defp id_text(id, _pad) when is_number(id), do: "the id #{id}"
    defp id_text(_, _pad), do: "the one given"

    defp baseline_text(:zeros), do: "all zeros"
    defp baseline_text(:mean), do: "the mean of the rows given"
    defp baseline_text(:rows), do: "the one of each of #{@rows} rows, on average"
    defp baseline_text(n) when is_number(n), do: "#{n} everywhere"
    defp baseline_text(_), do: "the one given"

    @impl true
    def init(opts, ctx) do
      Tycho.Selection.subscribe(opts.link)

      {:ok,
       assign(ctx,
         client: opts.client,
         explain: opts.explain,
         options: opts.options,
         layout: opts.layout,
         x: opts.x,
         keep: opts.keep,
         link: opts.link,
         all: opts.all,
         task: opts.task,
         image: opts.image,
         snapshots: [],
         key: 0
       )}
    end

    @impl true
    def handle_connect(ctx) do
      {:ok, Map.put(ctx.assigns.client, :epochs, epochs(ctx)), ctx}
    end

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
    def handle_event("explain", %{"example" => i, "key" => key} = request, ctx) do
      a = ctx.assigns
      snap = Enum.find(a.snapshots, &(&1.key == key)) || List.first(a.snapshots)

      if snap do
        try do
          method = method(request["method"], a.client.methods)
          row = Enum.at(a.client.indices, i)
          opts = Keyword.merge(a.options, method: method, class: request["class"], row: row)
          result = a.explain.(snap.params, a.x[i..i], opts)

          send_event(ctx, ctx.origin, "explained", %{
            example: i,
            key: snap.key,
            method: Atom.to_string(method),
            class: result.class,
            values: values(result.attribution, a.layout),
            without: without(result.without),
            probabilities:
              result.probabilities && Enum.map(result.probabilities, &Float.round(&1, 4)),
            score: result.score,
            baseline_score: result.baseline_score,
            check: result.check
          })
        rescue
          e -> send_event(ctx, ctx.origin, "error", %{message: Exception.message(e)})
        end
      end

      {:noreply, ctx}
    end

    def handle_event("select", %{"row" => row}, ctx) do
      Tycho.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    # An example picked in a linked widget: explained here, added first if needed.
    @impl true
    def handle_info({:tycho_select, row}, ctx) do
      a = ctx.assigns
      n = Nx.axis_size(a.all.x, 0)

      cond do
        i = Enum.find_index(a.client.indices, &(&1 == row)) ->
          broadcast_event(ctx, "select", %{example: i, row: row})
          {:noreply, ctx}

        row >= 0 and row < n ->
          {ctx, added} = add(ctx, row)

          broadcast_event(ctx, "select", %{
            example: length(a.client.indices),
            row: row,
            added: added
          })

          {:noreply, ctx}

        true ->
          {:noreply, ctx}
      end
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp add(ctx, row) do
      a = ctx.assigns
      xr = a.all.x[row..row]
      label = if y = a.client.labels && a.all.y, do: y[row..row] |> truth(a.task) |> hd()
      image = if a.client.images, do: xr |> Image.option(a.image) |> Map.fetch!(:data) |> hd()
      values = if a.client.values, do: xr |> Nx.flatten() |> Nx.to_list()
      text = if a.client.texts, do: said(a.all, row)

      client =
        a.client
        |> Map.update!(:indices, &(&1 ++ [row]))
        |> Map.update!(:labels, &(&1 && &1 ++ [label]))
        |> Map.update!(:values, &(&1 && &1 ++ [values]))
        |> Map.update!(:texts, &(&1 && &1 ++ [text]))
        |> Map.update!(:images, &(&1 && %{&1 | data: &1.data ++ [image]}))

      x = Nx.concatenate([a.x, xr])

      {assign(ctx, client: client, x: x),
       %{label: label, image: image, values: values, text: text}}
    end

    defp method(asked, methods),
      do: @methods[if(asked in methods, do: asked, else: hd(methods))]

    # One value per pixel (channels summed) for images, per input otherwise.
    defp values(attribution, nil), do: attribution |> Nx.flatten() |> rounded()

    defp values(attribution, {h, w, c, order}) do
      t =
        case order do
          :first -> attribution |> Nx.reshape({c, h, w}) |> Nx.sum(axes: [0])
          :last -> attribution |> Nx.reshape({h, w, c}) |> Nx.sum(axes: [2])
        end

      t |> Nx.flatten() |> rounded()
    end

    defp without(nil), do: nil

    # nil where the model has no answer.
    defp without(p),
      do: p |> Nx.flatten() |> rounded() |> Enum.map(&if(is_float(&1), do: &1))

    defp rounded(t) do
      t
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.to_list()
      |> Enum.map(fn v -> if is_float(v), do: Float.round(v, 6), else: v end)
    end

    defp epochs(ctx),
      do: ctx.assigns.snapshots |> Enum.reverse() |> Enum.map(&Map.take(&1, [:key, :epoch]))

    defp count(params) do
      params
      |> Predict.model_state()
      |> Map.get(:data)
      |> Tycho.Landscape.spec()
      |> Enum.map(fn {_, shape} -> Tuple.product(shape) end)
      |> Enum.sum()
    rescue
      _ -> 0
    end
  end
end
