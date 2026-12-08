defmodule TrainViz.SlicesTest do
  use ExUnit.Case, async: false

  alias TrainViz.Slices

  # Rows [age, inland, noise] and a class; the predictions wrong far more often where
  # age < 2.5 and inland = 1 (60%) than elsewhere (8%).
  defp planted(seed, plant? \\ true) do
    :rand.seed(:exsss, {seed, 2, 3})
    rows = for _ <- 1..3000, do: [:rand.uniform() * 10, Enum.random([0, 1]), :rand.normal()]
    truth = for _ <- rows, do: Enum.random([0, 1, 2])

    predicted =
      for {[age, inland, _], t} <- Enum.zip(rows, truth) do
        p = if plant? and age < 2.5 and inland == 1, do: 0.6, else: 0.08
        if :rand.uniform() < p, do: rem(t + 1, 3), else: t
      end

    {Nx.tensor(rows), Nx.tensor(truth), predicted}
  end

  test "finds where the errors concentrate, and nothing in noise" do
    {x, y, predicted} = planted(1)
    r = Slices.find(predicted, y, x, features: ~w(age inland noise), classes: ~w(a b c))

    assert r.task == :classification and r.metric == "error rate" and r.n == 3000
    assert [%{name: "class", labels: ~w(a b c), counts: counts, errors: [_, _, _]}] = r.groupings
    assert Enum.sum(counts) == 3000

    assert [s] = r.found
    assert s.conditions |> Enum.sort() == ["age < 2.42", "inland"]
    assert s.text == "age < 2.42 and inland"
    assert s.count > 300 and s.error > 0.5 and s.lift > 3 and length(s.rows) == s.count

    assert [%{id: "concentrated", level: "warning", title: title}] = r.findings
    assert title =~ "age < 2.42 and inland"

    {x, y, predicted} = planted(2, false)
    r = Slices.find(predicted, y, x)
    assert r.found == []
    assert [%{id: "even", level: "good"}] = r.findings

    # The probabilities work as well as the predicted classes.
    probs = predicted |> Nx.tensor() |> Nx.new_axis(1) |> Nx.equal(Nx.iota({1, 3}))
    assert Slices.find(probs, y, x).error == r.error

    # Nothing is searched on images; the classes are measured.
    images = Nx.broadcast(0.5, {3000, 4, 4, 1})
    r = Slices.find(predicted, y, images, discover: false)
    assert r.found == []
    assert [_] = r.groupings
  end

  test "groups given: features by quartile, by value or by cuts, labels, functions" do
    x = Nx.tensor(for i <- 0..99, do: [i * 1.0, rem(i, 2) * 1.0])
    y = Nx.tensor(for i <- 0..99, do: rem(i, 3))
    predicted = for i <- 0..99, do: if(i < 25, do: 9, else: rem(i, 3))

    r =
      Slices.find(predicted, y, x,
        features: ["size", "odd"],
        by: [
          {:feature, "size"},
          {:feature, 1},
          {:feature, "size", [10, 50]},
          {"half", for(i <- 0..99, do: if(i < 50, do: :low, else: :high))},
          {"first", fn [size, _] -> size < 25 end}
        ],
        discover: false
      )

    [quartiles, odd, cuts, half, first] = r.groupings
    assert quartiles.labels == ["size < 25", "25 ≤ size < 50", "50 ≤ size < 74", "size ≥ 74"]
    assert quartiles.errors == [1.0, 0.0, 0.0, 0.0]
    assert odd.labels == ["odd = 0", "odd = 1"] and odd.counts == [50, 50]

    assert cuts.labels == ["size < 10", "10 ≤ size < 50", "size ≥ 50"] and
             cuts.counts == [10, 40, 50]

    assert half.labels == ["high", "low"] and half.errors == [0.0, 0.5]
    assert first.labels == ["false", "true"] and first.errors == [0.0, 1.0]

    assert [%{id: "served_worst", title: "Served worst by size: size < 25"} | _] = r.findings

    # Regression: by quartile of the target, the absolute error.
    target = Nx.tensor(for i <- 0..99, do: i * 1.0)
    preds = for i <- 0..99, do: if(i >= 75, do: i + 10.0, else: i + 1.0)
    r = Slices.find(Nx.tensor(preds), target, x)
    assert r.task == :regression and r.metric == "mean absolute error"
    # (the last quartile starts at 74, whose error is 1)
    assert [%{name: "target", errors: [1.0, 1.0, 1.0, last]}] = r.groupings
    assert_in_delta last, (25 * 10 + 1) / 26, 1.0e-9

    for {opts, message} <- [
          {[by: [{:feature, "nope"}], features: ["a", "b"]], ~r/no feature named "nope"/},
          {[by: [{:feature, 5}]], ~r/there is no feature 5/},
          {[by: [{"g", [1, 2]}]], ~r/one per row is 100/},
          {[by: [:target]], ~r/needs a regression/},
          {[by: [:whatever]], ~r/by: expects/},
          {[features: ["a"]], ~r/has 1 names/},
          {[min_size: 0], ~r/min_size/},
          {[top: -1], ~r/top:/},
          {[task: :ranking], ~r/task must be/},
          {[bins: 3], ~r/unknown option/}
        ] do
      assert_raise ArgumentError, message, fn -> Slices.find(predicted, y, x, opts) end
    end

    assert_raise ArgumentError, ~r/needs a classification/, fn ->
      Slices.find(preds, target, x, by: [:class])
    end
  end

  test "a group that gets worse while the average improves" do
    x = Nx.tensor(for i <- 0..199, do: [i * 1.0])
    y = Nx.tensor(for i <- 0..199, do: if(i < 40, do: 0, else: 1))
    setup = Slices.setup!(x, y, [classes: ["rare", "common"], discover: false], "test")

    # "rare" is learned, then sacrificed: 40% wrong, down to 5%, back to 45%; the
    # others go from 30% wrong to 2%.
    rare = [0.4, 0.2, 0.05, 0.05, 0.05, 0.2, 0.35, 0.45, 0.45, 0.45]
    common = [0.3, 0.2, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.02]

    observations =
      for {{r, c}, epoch} <- Enum.with_index(Enum.zip(rare, common)) do
        errors =
          for i <- 0..199 do
            {rate, k} = if i < 40, do: {r, i}, else: {c, i - 40}
            n = if i < 40, do: 40, else: 160
            if k < round(rate * n), do: 1.0, else: 0.0
          end

        errors |> Slices.observe(setup) |> Map.put(:epoch, epoch)
      end

    result = Slices.analyze(observations, setup)
    assert result.epochs == Enum.to_list(0..9)

    assert [%{id: "got_worse", level: "warning", title: title, detail: detail} | rest] =
             result.findings

    assert title == "rare got worse while the average held"
    assert detail =~ "from 5.0% at epoch 4"
    assert Enum.any?(rest, &(&1.id == "served_worst"))
  end

  test "follows an Axon training, and reports to the diagnosis" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(3), -1.0, 1.0, shape: {400, 2})
    y = Nx.add(Nx.greater(x[[.., 0]], 0), Nx.greater(x[[.., 1]], 0.5)) |> Nx.as_type(:s64)
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :softmax)

    me = self()

    TrainViz.listen(:slices_spy, fn _, meta ->
      if meta[:type] == :findings, do: send(me, {:findings, meta})
    end)

    assert_raise ArgumentError, ~r/have 401 entries, one per row is 400/, fn ->
      Slices.track(model, x, y, by: [{"g", List.duplicate(1, 401)}], samples: 300)
    end

    tracker =
      Slices.track(model, x, y, by: [:class, {:feature, 0}], samples: 300, id: :slices_test)

    model
    |> Axon.Loop.trainer(:categorical_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0
    )
    |> TrainViz.Axon.attach(run: "sl")
    |> Axon.Loop.run(
      Stream.zip(
        Nx.to_batched(x, 40),
        Nx.to_batched(Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 3})), 40)
      ),
      Axon.ModelState.empty(),
      epochs: 3
    )

    result = Slices.result(tracker)
    Slices.stop(tracker)
    TrainViz.stop(:slices_spy)

    assert result.epochs == [0, 1, 2] and result.last.n == 300
    assert [%{name: "class"}, %{name: "feature 0", labels: [_, _, _, _]}] = result.groupings
    assert result.findings != []
    for s <- result.found, do: assert(length(s.history) == 3)

    assert_received {:findings, %{source: "slices", run: "sl", epoch: 0, key: :slices_test}}
    assert_received {:findings, %{source: "slices", epoch: 2, findings: [_ | _]}}
  end

  test "numbers in three significant digits" do
    assert Slices.num(2.4166) == "2.42"
    assert Slices.num(1234.5) == "1235"
    assert Slices.num(0.012345) == "0.0123"
    assert Slices.num(3.0) == "3"
    assert Slices.num(7) == "7"
    assert Slices.num(2.5e7) =~ "e+07"
  end
end

defmodule TrainViz.Kino.SlicesTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "draws the error by group, epoch by epoch, and the slices found" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(5), -1.0, 1.0, shape: {300, 2})
    y = Nx.greater(x[[.., 0]], 0) |> Nx.as_type(:s64)
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, activation: :softmax)

    widget =
      TrainViz.Kino.Slices.new(model, x, y,
        classes: ["left", "right"],
        features: ["u", "v"],
        by: [:class, {:feature, "v"}],
        id: :slices_widget
      )

    data = connect(widget)
    assert data.n == 300 and data.metric == "error rate" and data.searched
    assert [%{name: "class", labels: ["left", "right"]}, %{name: "v"}] = data.groupings
    assert data.epochs == [] and data.found == [] and data.conditions > 0

    model
    |> Axon.Loop.trainer(:categorical_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0
    )
    |> TrainViz.Axon.attach(run: "slw")
    |> Axon.Loop.run(
      Stream.zip(
        Nx.to_batched(x, 30),
        Nx.to_batched(Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 2})), 30)
      ),
      Axon.ModelState.empty(),
      epochs: 3
    )

    assert_broadcast_event(widget, "update", %{epochs: [_ | _], findings: [_ | _]}, 3000)
    Process.sleep(500)

    data = connect(widget)
    assert [%{epoch: 0, error: e, groups: [class, v]} | _] = data.epochs
    assert length(data.epochs) == 3 and is_float(e)
    assert [[_, _], [_, _]] = class
    assert length(v) == 4

    assert_raise ArgumentError, ~r/unknown option/, fn ->
      TrainViz.Kino.Slices.new(model, x, y, bins: 3)
    end

    TrainViz.emit(%{}, %{type: :start, run: "slw"})
    assert_broadcast_event(widget, "reset", %{}, 1000)
    TrainViz.stop(:slices_widget)
  end
end
