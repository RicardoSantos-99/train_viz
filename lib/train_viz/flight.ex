if Code.ensure_loaded?(Axon.Loop) do
  defmodule TrainViz.Flight do
    @moduledoc """
    A flight recorder for loss spikes: which examples made the loss jump?

    The loss of a training goes up from one step to the next by a factor of five, then
    comes back down. The curve shows that it happened, not why. The recorder keeps, at
    every step, the batch about to be trained on and the state the step starts from
    (references, not copies); when the loss of a step is far above the steps before it,
    it keeps those two, and `explain/4` takes the step apart, example by example.

        loop
        |> TrainViz.Axon.attach(run: "r", flight: true)
        |> Axon.Loop.run(TrainViz.Flight.batches(train), Axon.ModelState.empty(), epochs: 10)

        TrainViz.Kino.Flight.new(run: "r", model: model, loss: :mean_squared_error)

    `flight: true` in `TrainViz.Axon.attach/2` measures the loss of each step (from
    Axon's running mean: a read of the loss at every step) and calls a step a **spike**
    when its loss is `factor` times (4) the median of the last `window` (50) steps
    (from the 21st step of a training on, and 4 steps at least after the previous one). A
    spike is a `:spike` event (its step, its loss, the median, the losses before it)
    and a finding of the diagnosis (`"loss_spike"`, source `flight`), so that
    `TrainViz.Diagnosis.act(%{"loss_spike" => :break})` stops the training right after
    it. The first `keep`
    (5) spikes of a training also keep their batch and the weights before the step, as
    a checkpoint does: in the event, and in the recording.

    The batch is only known when the data goes through `batches/1`, which tells the
    training process which batch it is about to train on.

    ## What explain/4 says

    The gradient of a step is the sum of the gradients of its examples. Each example's
    **share** is how much of that sum goes its way: its gradient projected on the
    step's gradient, divided by the step's gradient's length squared. The shares add up
    to 1; a negative share pulls against the step. A spike carried by a few examples
    (one mislabeled point, an outlier of the target) shows as one or two shares near 1;
    a spike spread over the batch (a learning rate too high, an unlucky batch) as many
    small ones. The shares are computed with the weights before the step, in inference
    mode (no dropout).
    """

    alias TrainViz.Checkpoint

    @doc """
    Passes the batches of `data` through, telling the training process which one it is
    about to train on, for the flight recorder of `TrainViz.Axon.attach/2`
    (`flight: true`). Give it to `Axon.Loop.run/4` instead of `data`.
    """
    def batches(data) do
      Stream.transform(data, 0, fn batch, k ->
        Process.put({__MODULE__, :batch}, {k, batch})
        {[batch], k + 1}
      end)
    end

    @doc """
    Collects the spikes of the trainings that run from now on (option `:run`: only this
    one), for `spikes/1`. Returns the collector's pid. Collecting again with the same
    `:id` (default `TrainViz.Flight`) and `:run` replaces the previous collector.
    """
    def collect(opts \\ []) do
      TrainViz.Args.options!(opts, ~w(run id)a, "TrainViz.Flight.collect/1")
      {:ok, pid} = Agent.start(fn -> [] end)
      id = Keyword.get(opts, :id, __MODULE__)

      TrainViz.listen(
        id,
        fn m, meta ->
          if meta[:type] == :spike, do: Agent.update(pid, &(&1 ++ [spike(m, meta)]))
        end,
        Keyword.take(opts, [:run])
      )

      pid
    end

    @doc """
    The spikes collected by `collect/1` (a pid), or those of a recording (a path), in
    order: maps with `:run`, `:epoch`, `:step`, `:loss`, `:median`, `:ratio`,
    `:window` (the losses of the steps before) and `:flight` (`%{batch, model_state}`,
    or `nil` beyond the first `keep`).
    """
    def spikes(pid) when is_pid(pid), do: Agent.get(pid, & &1)

    def spikes(path) when is_binary(path) do
      for %{measurements: m, metadata: %{type: :spike} = meta} <- TrainViz.Recorder.read(path),
          do: spike(m, meta)
    end

    @doc false
    def spike(m, meta) do
      meta
      |> Map.take([:run, :epoch, :step, :median, :ratio, :window, :flight])
      |> Map.put(:loss, m["loss"])
    end

    @doc """
    Takes a spike apart: the loss and the share of the step's gradient of each example
    of its batch (see the moduledoc), with `model` (the Axon model trained) and `loss`
    (an `Axon.Losses` function's name, or `fn y, predicted -> loss end`).

    Options: `:classes` (names, for targets that are classes), `:limit` (examples
    returned, the largest shares first; default all).

    Returns `%{step, epoch, batch, loss, median, ratio, n, examples, carry, layers,
    text}`: `batch` is the batch's position in its epoch (from 0: with data that is not
    shuffled, example `row` of batch `b` is row `b * batch_size + row` of the data);
    `examples` are `%{row, loss, share, norm, target, prediction, input}` (`row` in the
    batch, `norm` the length of its own gradient, `input` its first 8 input values),
    `carry` is `%{k, share}`, the fewest
    examples whose shares add up to half the step or more, `layers` the length of the
    step's gradient in each layer. Without a recorded batch, `examples` is `nil` and the
    text says why.
    """
    def explain(spike, model, loss, opts \\ []) do
      TrainViz.Args.options!(opts, ~w(classes limit)a, "TrainViz.Flight.explain/4")

      unless opts[:limit] == nil or (is_integer(opts[:limit]) and opts[:limit] > 0),
        do:
          raise(ArgumentError, "limit: must be a positive integer, got: #{inspect(opts[:limit])}")

      head =
        spike
        |> Map.take([:step, :epoch, :loss, :median, :ratio])
        |> Map.put(:batch, get_in(spike, [:flight, :index]))

      case spike[:flight] do
        %{batch: {x, y}, model_state: %{} = state} when not is_nil(x) ->
          head |> Map.merge(take_apart(state, x, y, model, loss, opts)) |> with_text()

        %{batch: nil} ->
          Map.merge(head, %{
            examples: nil,
            text:
              "The batch of this step was not recorded: give the data to Axon.Loop.run/4 " <>
                "through TrainViz.Flight.batches/1."
          })

        _ ->
          Map.merge(head, %{
            examples: nil,
            text:
              "Only the first spikes of a training keep their batch and weights " <>
                "(flight: [keep: n])."
          })
      end
    end

    defp take_apart(state, x, y, model, loss, opts) do
      state = Checkpoint.copy(state)
      {_init, predict} = Axon.build(model)
      per_example = per_example(loss)
      summed = fn y, p -> per_example.(y, p) |> Nx.sum() end

      # The batch goes in as arguments: captured, its tensors would clash with the traced
      # ones under a compiler such as EXLA.
      grad =
        Nx.Defn.jit(fn state, x, y ->
          Nx.Defn.grad(state.data, fn p -> summed.(y, predict.(%{state | data: p}, x)) end)
        end)

      predicted = predict.(state, x)
      classes = opts[:classes] && Enum.map(opts[:classes], &to_string/1)
      classes? = match?(%Nx.Tensor{shape: {_, k}} when k > 1, predicted)
      losses = per_example.(y, predicted) |> Nx.to_flat_list()
      n = length(losses)
      total = leaves(grad.(state, x, y))
      length2 = dot(total, total)

      examples =
        for i <- 0..(n - 1) do
          g = leaves(grad.(state, row(x, i), row(y, i)))

          %{
            row: i,
            loss: Enum.at(losses, i),
            input: input(x, i),
            share: if(length2 > 0, do: dot(g, total) / length2, else: 0.0),
            norm: :math.sqrt(dot(g, g)),
            target: y |> answer(i, classes) |> as_class(classes?, classes),
            prediction: answer(predicted, i, classes)
          }
        end

      ranked = Enum.sort_by(examples, &(-&1.share))

      %{
        n: n,
        examples: if(opts[:limit], do: Enum.take(ranked, opts[:limit]), else: ranked),
        carry: carry(ranked),
        median_loss: losses |> Enum.sort() |> Enum.at(div(n, 2)),
        layers:
          total
          |> Enum.group_by(fn {[layer | _], _} -> layer end, fn {_, t} -> t end)
          |> Enum.map(fn {layer, ts} ->
            %{name: layer, norm: :math.sqrt(Enum.sum(Enum.map(ts, &sum_sq/1)))}
          end)
          |> Enum.sort_by(&(-&1.norm))
      }
    end

    # The loss of each example: an Axon.Losses function without reduction, or a function
    # of two tensors applied row by row.
    defp per_example(name) when is_atom(name) do
      fn y, p ->
        l = apply(Axon.Losses, name, [y, p, [reduction: :none]])
        if Nx.rank(l) > 1, do: Nx.mean(l, axes: Enum.to_list(1..(Nx.rank(l) - 1))), else: l
      end
    end

    defp per_example(fun) when is_function(fun, 2) do
      fn y, p ->
        n = Nx.axis_size(y, 0)
        Nx.stack(for i <- 0..(n - 1), do: fun.(y[i..i], p[i..i]) |> Nx.reshape({}))
      end
    end

    defp row(%Nx.Tensor{} = t, i), do: t[i..i]
    defp row(%{} = m, i) when not is_struct(m), do: Map.new(m, fn {k, v} -> {k, row(v, i)} end)

    defp row(t, i) when is_tuple(t),
      do: t |> Tuple.to_list() |> Enum.map(&row(&1, i)) |> List.to_tuple()

    # A class (with its name) when the tensor has a column per class, else a number.
    defp answer(%Nx.Tensor{} = t, i, classes) do
      case Nx.shape(t) do
        {_, k} when k > 1 ->
          c = t[i] |> Nx.argmax() |> Nx.to_number()
          if classes, do: to_string(Enum.at(classes, c, c)), else: c

        _ ->
          t[i] |> Nx.reshape({:auto}) |> Nx.to_flat_list() |> hd()
      end
    end

    defp answer(_, _, _), do: nil

    defp input(%Nx.Tensor{} = x, i) do
      row = Nx.flatten(x[i])
      row |> Nx.slice([0], [min(8, Nx.size(row))]) |> Nx.to_flat_list()
    end

    defp input(_, _), do: nil

    # A target given as the index of its class, when the model's answer is a class.
    defp as_class(v, true, classes) when is_number(v) and v == trunc(v),
      do: (classes && Enum.at(classes, trunc(v))) || trunc(v)

    defp as_class(v, _, _), do: v

    # The float tensors of a gradient, by path, in a fixed order.
    defp leaves(tree, path \\ [])

    defp leaves(%Nx.Tensor{} = t, path),
      do: if(Nx.Type.float?(Nx.type(t)), do: [{Enum.reverse(path), t}], else: [])

    defp leaves(%{} = m, path) when not is_struct(m) do
      m
      |> Enum.sort_by(fn {k, _} -> to_string(k) end)
      |> Enum.flat_map(fn {k, v} -> leaves(v, [to_string(k) | path]) end)
    end

    defp leaves(_, _), do: []

    defp dot(a, b) do
      Enum.zip_with(a, b, fn {_, x}, {_, y} -> Nx.sum(Nx.multiply(x, y)) |> Nx.to_number() end)
      |> Enum.sum()
    end

    defp sum_sq(t), do: t |> Nx.multiply(t) |> Nx.sum() |> Nx.to_number()

    defp carry(ranked) do
      Enum.reduce_while(ranked, {0, 0.0}, fn e, {k, sum} ->
        if sum >= 0.5, do: {:halt, {k, sum}}, else: {:cont, {k + 1, sum + e.share}}
      end)
      |> then(fn {k, share} -> %{k: k, share: share} end)
    end

    defp with_text(r) do
      head =
        "At step #{r.step} (epoch #{r.epoch}) the loss of the batch was " <>
          "#{TrainViz.WhatIf.num(r.ratio)}× the median of the steps before. "

      %{k: k, share: share} = r.carry
      top = hd(r.examples)

      body =
        cond do
          k <= 2 and k * 4 <= r.n ->
            "#{k} of its #{r.n} examples #{if k == 1, do: "carries", else: "carry"} " <>
              "#{pct(share)} of that step's gradient: " <>
              "row #{top.row} alone #{pct(top.share)}, with a loss of " <>
              "#{TrainViz.WhatIf.num(top.loss)} where the median example of the batch has " <>
              "#{TrainViz.WhatIf.num(r.median_loss)}."

          true ->
            "No few examples explain it: it takes #{k} of the #{r.n} to carry half of the " <>
              "step's gradient, which points at the step as a whole (the learning rate, " <>
              "the batch's mix) rather than at its examples."
        end

      Map.put(r, :text, head <> body)
    end

    defp pct(x), do: "#{round(x * 100)}%"
  end
end
