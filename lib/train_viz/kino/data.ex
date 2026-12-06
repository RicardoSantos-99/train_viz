if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule TrainViz.Kino.Data do
    @moduledoc """
    A look at the data before training (`TrainViz.Data.check/3`): what deserves
    attention first, then the classes, the features (or pixels and the mean image of
    each class), duplicates and leakage, outliers and, with a test set, how it differs
    from the training set.

        TrainViz.Kino.Data.new(x, y, test: {x_test, y_test}, features: names)

    The check runs in the background: the widget says so until it is done.

    Options: those of `TrainViz.Data.check/3` (`:test`, `:features`, `:classes`,
    `:image`, `:sample`).
    """

    use Kino.JS
    use Kino.JS.Live

    alias TrainViz.{Data, Image}

    @doc "See the moduledoc."
    def new(x, y \\ nil, opts \\ []) do
      # Checked here, so a mistake shows in the cell rather than inside the widget.
      {x, y, opts} = Data.args!(x, y, opts)
      Kino.JS.Live.new(__MODULE__, %{x: x, y: y, opts: opts})
    end

    @impl true
    def init(%{x: x, y: y, opts: opts}, ctx) do
      {pid, ref} =
        spawn_monitor(fn ->
          view =
            try do
              x |> Data.check(y, opts) |> view(x, y, opts)
            rescue
              e -> %{status: "error", message: Exception.message(e)}
            end

          exit({:shutdown, {:report, view}})
        end)

      {:ok, assign(ctx, view: %{status: "checking"}, worker: {pid, ref})}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, ctx.assigns.view, ctx}

    @impl true
    def handle_info({:DOWN, ref, :process, _pid, reason}, %{assigns: %{worker: {_, ref}}} = ctx) do
      view =
        case reason do
          {:shutdown, {:report, view}} -> view
          other -> %{status: "error", message: "the check stopped: #{inspect(other)}"}
        end

      ctx = assign(ctx, view: view, worker: nil)
      broadcast_event(ctx, "report", view)
      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    # What the browser needs: the report, plus pictures or values of the rows it names.
    defp view(r, x, y, opts) do
      {x_test, y_test} =
        case opts[:test] do
          {xt, yt} -> {xt, yt}
          %Nx.Tensor{} = xt -> {xt, nil}
          nil -> {nil, nil}
        end

      names = r.classes && Map.new(r.classes, &{&1.class, &1.name})

      train_rows =
        Enum.map(r.outliers, & &1.row) ++
          List.flatten(r.duplicates.conflicting_examples) ++
          (r.duplicates.examples |> Enum.take(8) |> List.flatten()) ++
          if(r.leakage, do: Enum.map(r.leakage.pairs, &Enum.at(&1, 1)), else: [])

      test_rows = if r.leakage, do: Enum.map(r.leakage.pairs, &hd/1), else: []

      %{
        status: "done",
        rows: r.rows,
        sampled: r.sampled,
        test_rows: r.test_rows,
        shape: Tuple.to_list(r.shape),
        type: type(r.type),
        image: r.image != nil,
        findings: r.findings,
        classes: r.classes,
        features: drift_into(r.features, r.drift),
        pixels: r.pixels,
        duplicates: r.duplicates,
        leakage: r.leakage,
        outliers: r.outliers,
        means: means(r),
        train: rows_view(x, y, Enum.uniq(train_rows), r.image, names),
        test: x_test && rows_view(x_test, y_test, Enum.uniq(test_rows), r.image, names)
      }
    end

    defp type({kind, bits}), do: "#{kind}#{bits}"

    defp drift_into(features, nil), do: features

    defp drift_into(features, drift) do
      by_index = Map.new(drift, &{&1.index, &1})

      Enum.map(features, fn f ->
        case by_index[f.index] do
          nil -> f
          d -> Map.put(f, :shift, d.shift)
        end
      end)
    end

    defp means(%{means: nil}), do: nil
    defp means(%{means: []}), do: nil

    defp means(%{means: means, shape: shape, image: layout}) do
      stacked =
        means
        |> Enum.map(& &1.mean)
        |> Nx.stack()
        |> Nx.reshape(List.to_tuple([length(means) | Tuple.to_list(shape)]))

      %{classes: Enum.map(means, & &1.class), images: Image.encode(stacked, layout)}
    end

    # The rows the report names: as pictures for images, as values otherwise.
    defp rows_view(_x, _y, [], _image, _names), do: nil

    defp rows_view(x, y, rows, image, names) do
      picked = Nx.take(x, Nx.tensor(rows))
      labels = labels(y, rows, names)

      if image do
        %{rows: rows, labels: labels, images: Image.encode(picked, image)}
      else
        values =
          picked
          |> Nx.as_type(:f32)
          |> Nx.reshape({length(rows), :auto})
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.to_list()
          |> Enum.map(fn row -> Enum.map(row, &finite/1) end)

        %{rows: rows, labels: labels, values: values}
      end
    end

    defp finite(v) when is_float(v), do: v
    defp finite(_), do: nil

    # The class names of some rows of y.
    defp labels(nil, _rows, _names), do: nil
    defp labels(_y, _rows, nil), do: nil

    defp labels(y, rows, names) do
      case TrainViz.Embeddings.labels(y) do
        {:classes, all} ->
          all = List.to_tuple(all)
          Enum.map(rows, &Map.get(names, elem(all, &1), to_string(elem(all, &1))))

        _ ->
          nil
      end
    end

    @external_resource Path.join(__DIR__, "data.js")
    @external_resource Path.join(__DIR__, "image.js")
    asset "main.js" do
      File.read!(Path.join(__DIR__, "data.js"))
    end

    asset "image.js" do
      File.read!(Path.join(__DIR__, "image.js"))
    end
  end
end
