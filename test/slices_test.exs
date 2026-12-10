defmodule Tycho.SlicesTest do
  use ExUnit.Case, async: false

  alias Tycho.Slices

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

    Tycho.listen(:slices_spy, fn _, meta ->
      if meta[:type] == :findings, do: send(me, {:findings, meta})
    end)

    assert_raise ArgumentError, ~r/have 401 entries, one per row is 400/, fn ->
      Slices.track(model, x, y, by: [{"g", List.duplicate(1, 401)}], samples: 300)
    end

    tracker =
      Slices.track(model, x, y, by: [:class, {:feature, 0}], samples: 300, id: :slices_test)

    model
    |> Axon.Loop.trainer(:categorical_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "sl")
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
    Tycho.stop(:slices_spy)

    assert result.epochs == [0, 1, 2] and result.last.n == 300
    assert [%{name: "class"}, %{name: "feature 0", labels: [_, _, _, _]}] = result.groupings
    assert result.findings != []
    for s <- result.found, do: assert(length(s.history) == 3)

    assert_received {:findings, %{source: "slices", run: "sl", epoch: 0, key: :slices_test}}
    assert_received {:findings, %{source: "slices", epoch: 2, findings: [_ | _]}}
  end

  # `games` of 40 positions: the features and part of the error are the game's, as its
  # positions are alike. With `real?`, the error is 2.5 times larger where a and b are.
  defp games(seed, games, real? \\ false) do
    :rand.seed(:exsss, {seed, 1, 1})

    rows =
      for g <- 1..games,
          f = for(_ <- 1..6, do: :rand.normal()),
          e = :rand.normal(),
          _ <- 1..40 do
        [a, b | _] = x = Enum.map(f, &(&1 + 0.3 * :rand.normal()))
        k = if real? and a > 0.67 and b > 0, do: 2.5, else: 1.0
        {x, k * abs(e + :rand.normal()), "game #{g}"}
      end

    [x, y, games] = for i <- 0..2, do: Enum.map(rows, &elem(&1, i))
    {List.duplicate(0.0, length(y)), Nx.tensor(y), Nx.tensor(x), games}
  end

  defp search(seed, count, opts) do
    {predictions, y, x, games} = games(seed, count, Keyword.get(opts, :real, false))
    opts = if opts[:group], do: [group: {"game", games}], else: []

    Slices.find(predictions, y, x, [task: :regression, by: [], features: ~w(a b c d e f)] ++ opts)
  end

  describe "rows that go together" do
    test "chance looks like a finding until they are said to" do
      false_slices = fn opts -> Enum.count(1..20, &(search(&1, 60, opts).found != [])) end
      # Nothing real in any of the 20 sets.
      assert false_slices.([]) >= 15
      assert false_slices.(group: true) <= 2

      # What is real is still found, under its name.
      found =
        Enum.count(1..20, fn seed ->
          case search(seed, 60, real: true, group: true).found do
            [s | _] -> s.conditions |> Enum.map(&String.first/1) |> Enum.sort() == ["a", "b"]
            [] -> false
          end
        end)

      assert found >= 12
    end

    test "the slice says how many of them it is from" do
      r = search(3, 60, real: true, group: true)
      assert r.group == %{name: "game", count: 60}
      assert [%{units: units, z: z} | _] = r.found
      assert units in 10..40 and z > 3
      assert [%{id: "concentrated", detail: detail} | _] = r.findings
      assert detail =~ "game: #{units} of 60"
      refute detail =~ "group:"
    end

    test "without group:, alike neighbors are told next to what was found" do
      r = Enum.find_value(1..5, &(search(&1, 60, []) |> then(fn r -> r.found != [] && r end)))
      assert r.group == nil and hd(r.found).units == nil
      detail = Enum.find(r.findings, &(&1.id == "concentrated")).detail
      assert detail =~ "Errors next to each other in the data are alike (correlation 0."
      assert detail =~ "say it with group:"

      # Independent rows: nothing is said.
      {x, y, predicted} = planted(1)
      assert [%{detail: detail}] = Slices.find(predicted, y, x, by: []).findings
      refute detail =~ "alike"
    end

    test "too few of them: says that nothing could be told from chance" do
      r = search(1, 8, real: true, group: true)
      assert r.found == []
      assert [%{id: "even", level: "info", detail: detail}] = r.findings
      assert detail =~ "rows from 8 groups only (game)"
    end

    test "every row on its own is the same as no group" do
      {x, y, predicted} = planted(1)
      alone = Slices.find(predicted, y, x, group: Enum.to_list(1..3000))
      unlabeled = Slices.find(predicted, y, x, group: List.duplicate(nil, 3000))
      plain = Slices.find(predicted, y, x)
      assert alone.group.count == 3000 and unlabeled.group.count == 3000

      assert Enum.map(alone.found, & &1.rows) == Enum.map(plain.found, & &1.rows)
      assert Enum.map(unlabeled.found, & &1.z) == Enum.map(alone.found, & &1.z)
    end

    test "a group of by: whose rows are from few of them is not called served worst" do
      # 10 games of 30: every position of one of them wrong, a tenth of the others.
      x = Nx.iota({300, 1}, type: :f32)
      games = for i <- 0..299, do: div(i, 30)
      openings = for g <- games, do: if(g == 4, do: "rare", else: "usual")
      truth = List.duplicate(0, 300)

      predicted =
        for {g, i} <- Enum.with_index(games), do: if(g == 4 or rem(i, 10) == 0, do: 1, else: 0)

      opts = [by: [{"opening", openings}], discover: false, task: :classification]

      assert [%{id: "served_worst"}] = Slices.find(predicted, Nx.tensor(truth), x, opts).findings

      r = Slices.find(predicted, Nx.tensor(truth), x, [group: games] ++ opts)
      assert [%{id: "even"}] = r.findings
      # What is measured does not change.
      assert [%{errors: [1.0, usual]}] = r.groupings
      assert_in_delta usual, 0.1, 1.0e-9
    end

    test "labels as a list, a tensor, a function or a column; with :samples; errors" do
      {predictions, y, x, games} = games(1, 12)
      ids = for "game " <> g <- games, do: String.to_integer(g)
      x = Nx.concatenate([x, ids |> Nx.tensor(type: :f32) |> Nx.new_axis(1)], axis: 1)
      names = ~w(a b c d e f id)
      find = &Slices.find(predictions, y, x, task: :regression, features: names, group: &1)
      r = find.(ids)
      assert r.group == %{name: "group", count: 12}

      for spec <- [Nx.tensor(ids), &List.last/1, {"g", ids}, {:feature, "id"}, {:feature, 6}] do
        assert find.(spec).group.count == 12
        assert Enum.map(find.(spec).found, & &1.z) == Enum.map(r.found, & &1.z)
      end

      assert find.({:feature, "id"}).group.name == "id"

      # A sample of the rows takes the labels of its own.
      {[xs, ys], indices} = Tycho.Args.sample([x, y], 96)
      setup = Slices.setup!(xs, ys, [task: :regression, group: ids], "t", indices)
      assert setup.units.count == 12 and tuple_size(setup.units.of) == 96
      of = for i <- indices, do: Enum.at(ids, i)
      assert of |> Enum.zip(Tuple.to_list(setup.units.of)) |> Enum.uniq() |> length() == 12

      for {spec, message} <- [
            {[1, 2], ~r/"group" have 2 entries, one per row is 480/},
            {{"game", [1]}, ~r/"game" have 1 entries/},
            {List.duplicate("a", 480), ~r/group: every row has the same label/},
            {:class, ~r/group: expects a label per row/},
            {{:feature, "nope"}, ~r/no feature named "nope"/}
          ] do
        assert_raise ArgumentError, message, fn -> find.(spec) end
      end
    end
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

defmodule Tycho.Kino.SlicesTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "draws the error by group, epoch by epoch, and the slices found" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(5), -1.0, 1.0, shape: {300, 2})
    y = Nx.greater(x[[.., 0]], 0) |> Nx.as_type(:s64)
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, activation: :softmax)

    widget =
      Tycho.Kino.Slices.new(model, x, y,
        classes: ["left", "right"],
        features: ["u", "v"],
        by: [:class, {:feature, "v"}],
        group: {"pair", for(i <- 0..299, do: div(i, 2))},
        id: :slices_widget
      )

    data = connect(widget)
    assert data.group == %{name: "pair", count: 150}
    assert [%{units: [_, _]}, %{units: [_, _, _, _]}] = data.groupings
    assert data.n == 300 and data.metric == "error rate" and data.searched
    assert [%{name: "class", labels: ["left", "right"]}, %{name: "v"}] = data.groupings
    assert data.epochs == [] and data.found == [] and data.conditions > 0

    model
    |> Axon.Loop.trainer(:categorical_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "slw")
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
      Tycho.Kino.Slices.new(model, x, y, bins: 3)
    end

    Tycho.emit(%{}, %{type: :start, run: "slw"})
    assert_broadcast_event(widget, "reset", %{}, 1000)
    Tycho.stop(:slices_widget)
  end
end
