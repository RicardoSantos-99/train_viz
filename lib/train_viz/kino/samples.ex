if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Samples do
    @moduledoc """
    What the model produces, epoch by epoch: text it generates, answers it gives, images
    it reconstructs. A function of the weights makes the samples; the widget runs it at
    the start and after every epoch, and keeps every result.

        TrainViz.Kino.Samples.new(fn state ->
          Enum.map(prompts, &complete(model, state, &1))
        end)

    The function receives the weights as `Axon.predict/4` takes them (an
    `Axon.ModelState`), or `fn state, epoch -> ... end` for the epoch too (`nil` before
    the first one). What it returns decides how it is shown:

      * a string, or a list of strings — as text;
      * a list of `{input, output}` or `{input, output, expected}` tuples, or of maps with
        `:output` (and `:input`, `:expected`) — as a table; with `expected`, each output is
        marked right or wrong and the epoch gets a score;
      * a tensor of images (`{n, h, w}`, `{n, h, w, c}`, channels first, or rows with
        `image: {h, w}`) — as pictures (see `TrainViz.Image`);
      * anything else — inspected.

    Two views: one epoch at a time with a slider, or all of them as a timeline (one row
    per epoch, so an answer can be followed as it forms).

    The function runs in the background: training does not wait for it. If an epoch ends
    while it is still running, that epoch is skipped (the latest waiting one runs next).

    Options:
      * `:every` — make samples every N epochs (default 1);
      * `:image` — the layout of image outputs, when they are flat rows;
      * `:keep` — how many epochs to keep (default 200; beyond it, older ones are
        thinned out);
      * `:run` — only watch the run with this name;
      * `:id` — listener id (default `:train_viz_samples`).
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.{History, Image, Predict}

    @doc "See the moduledoc."
    def new(fun, opts \\ [])

    def new(fun, opts) when is_function(fun, 1) or is_function(fun, 2) do
      TrainViz.Args.options!(opts, ~w(every image keep run id)a, "TrainViz.Kino.Samples.new/2")
      every = Keyword.get(opts, :every, 1)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          fun: fun,
          image: opts[:image],
          keep: Keyword.get(opts, :keep, 200)
        })

      TrainViz.listen(
        Keyword.get(opts, :id, :train_viz_samples),
        fn _measurements, meta ->
          case meta do
            %{type: :start, params: params} when params != nil ->
              Kino.JS.Live.cast(widget, {:start, params})

            %{type: :epoch, params: params, epoch: epoch} when params != nil ->
              if rem(epoch + 1, every) == 0,
                do: Kino.JS.Live.cast(widget, {:epoch, epoch, params})

            _ ->
              :ok
          end
        end,
        Keyword.take(opts, [:run])
      )

      widget
    end

    def new(other, _opts) do
      raise ArgumentError,
            "TrainViz.Kino.Samples.new/2 takes fn state -> ... end or fn state, epoch -> ... end, " <>
              "got: #{inspect(other)}"
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         fun: opts.fun,
         image: opts.image,
         keep: opts.keep,
         entries: [],
         key: 0,
         worker: nil,
         waiting: nil
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    @impl true
    def handle_cast({:start, params}, ctx) do
      # A new run: what was still being made for the previous one is dropped.
      with {ref, _epoch, pid} <- ctx.assigns.worker do
        Process.demonitor(ref, [:flush])
        Process.exit(pid, :kill)
      end

      ctx = assign(ctx, entries: [], waiting: nil, worker: nil)
      broadcast_event(ctx, "reset", view(ctx.assigns))
      {:noreply, run(ctx, nil, params)}
    end

    def handle_cast({:epoch, epoch, params}, ctx), do: {:noreply, run(ctx, epoch, params)}

    @impl true
    def handle_info(
          {:DOWN, ref, :process, _, reason},
          %{assigns: %{worker: {ref, epoch, _}}} = ctx
        ) do
      entry =
        case reason do
          {:shutdown, {:samples, shown}} -> shown
          other -> %{kind: "error", message: "the function stopped: #{inspect(other)}"}
        end

      key = ctx.assigns.key + 1
      entry = Map.merge(entry, %{key: key, epoch: epoch})

      ctx =
        assign(ctx,
          entries: History.push(ctx.assigns.entries, entry, ctx.assigns.keep),
          key: key,
          worker: nil
        )

      # Only the new entry goes, with the keys still kept (older ones may be thinned out).
      broadcast_event(ctx, "entry", %{
        entry: entry,
        keys: Enum.map(ctx.assigns.entries, & &1.key),
        busy: ctx.assigns.waiting != nil
      })

      ctx =
        case ctx.assigns.waiting do
          nil -> ctx
          {epoch, params} -> ctx |> assign(waiting: nil) |> run(epoch, params)
        end

      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    # One run at a time; an epoch that ends meanwhile waits, and replaces any that was
    # already waiting.
    defp run(%{assigns: %{worker: {_, _, _}}} = ctx, epoch, params),
      do: assign(ctx, waiting: {epoch, params})

    defp run(ctx, epoch, params) do
      %{fun: fun, image: image} = ctx.assigns

      {pid, ref} =
        spawn_monitor(fn ->
          state = Predict.model_state(params)

          shown =
            try do
              out = if is_function(fun, 2), do: fun.(state, epoch), else: fun.(state)
              show(out, image)
            rescue
              e -> %{kind: "error", message: Exception.message(e)}
            end

          exit({:shutdown, {:samples, shown}})
        end)

      broadcast_event(ctx, "busy", %{epoch: epoch})
      assign(ctx, worker: {ref, epoch, pid})
    end

    defp view(a) do
      %{
        entries: Enum.reverse(a.entries),
        busy: match?({_, _, _}, a.worker),
        busy_epoch: with({_, e, _} <- a.worker, do: e, else: (_ -> nil))
      }
    end

    @doc false
    # How a result is shown: %{kind: "text" | "rows" | "images" | "error", ...}.
    def show(out, image \\ nil)

    def show(text, _image) when is_binary(text), do: %{kind: "text", items: [text]}

    def show(%Nx.Tensor{} = t, image) do
      case Image.option(t, image) do
        nil -> %{kind: "text", items: [inspect(t)]}
        images -> %{kind: "images", images: images}
      end
    end

    def show([_ | _] = list, image) do
      cond do
        Enum.all?(list, &is_binary/1) ->
          %{kind: "text", items: list}

        Enum.all?(list, &row?/1) ->
          rows = Enum.map(list, &row/1)
          scored = Enum.filter(rows, &Map.has_key?(&1, :ok))

          %{
            kind: "rows",
            rows: rows,
            right: if(scored != [], do: Enum.count(scored, & &1.ok)),
            scored: length(scored)
          }

        true ->
          show(inspect(list, pretty: true, limit: 50), image)
      end
    end

    def show(other, _image), do: %{kind: "text", items: [inspect(other, pretty: true, limit: 50)]}

    defp row?({_, _}), do: true
    defp row?({_, _, _}), do: true
    defp row?(%{output: _}), do: true
    defp row?(_), do: false

    defp row({input, output}), do: row(%{input: input, output: output})

    defp row({input, output, expected}),
      do: row(%{input: input, output: output, expected: expected})

    defp row(%{output: output} = m) do
      base = %{input: m[:input] && text(m[:input]), output: text(output)}

      if Map.has_key?(m, :expected),
        do: Map.merge(base, %{expected: text(m.expected), ok: m.expected == output}),
        else: base
    end

    defp text(s) when is_binary(s), do: s
    defp text(%Nx.Tensor{} = t), do: t |> Nx.to_flat_list() |> inspect(limit: 20)
    defp text(other), do: inspect(other, limit: 20)

    @external_resource Path.join(__DIR__, "samples.js")
    @external_resource Path.join(__DIR__, "image.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "samples.js"))
    end

    asset "image.js" do
      File.read!(Path.join(__DIR__, "image.js"))
    end
  end
end
