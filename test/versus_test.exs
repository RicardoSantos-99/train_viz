defmodule Tycho.VersusTest do
  use ExUnit.Case, async: true

  import Kino.Test

  alias Tycho.{Seeds, Slices, Versus}

  defp normal, do: :rand.normal()
  defp finding(v, id), do: Enum.find(v.findings, &(&1.id == id))

  # Games of `per` positions, each with its own luck: what one position says, the others of
  # its game repeat. `new` errs `gain` less, and `loss` more where the first column is high.
  defp games(seed, count, per, gain, loss \\ 0.0) do
    :rand.seed(:exsss, {seed, 4, 9})

    rows =
      for g <- 1..count, hard = normal(), luck = 0.4 * normal(), _ <- 1..per do
        [phase, _, _] = x = [:rand.uniform(), :rand.uniform(), :rand.uniform()]
        old = 2 + hard + 0.3 * normal()
        bad = if phase > 0.75, do: loss, else: 0.0
        {x, old, old - gain + bad + luck + 0.5 * normal(), g}
      end

    %{
      x: Nx.tensor(Enum.map(rows, &elem(&1, 0))),
      old: Enum.map(rows, &elem(&1, 1)),
      new: Enum.map(rows, &elem(&1, 2)),
      game: Enum.map(rows, &elem(&1, 3))
    }
  end

  describe "the difference" do
    test "is the second's error less the first's, with the interval of a paired t" do
      a = [3.0, 5, 2, 8, 4, 6, 7, 5]
      b = [2.0, 3, 2, 5, 4.5, 3, 4, 4]
      v = Versus.compare(old: a, new: b)

      diffs = Enum.zip_with(b, a, &(&1 - &2))
      mean = Enum.sum(diffs) / 8
      sd = :math.sqrt(Enum.sum(for(d <- diffs, do: (d - mean) ** 2)) / 7)
      half = Seeds.t_quantile(0.975, 7) * sd / :math.sqrt(8)

      assert v.names == ["old", "new"] and v.n == 8 and v.metric == "mean error"
      assert_in_delta v.diff, mean, 1.0e-9
      {low, high} = v.interval
      assert_in_delta low, mean - half, 1.0e-9
      assert_in_delta high, mean + half, 1.0e-9

      assert v.better == "new" and v.wins == %{rows: [1, 1, 6], groups: nil}
      assert [5.0, 3.4375] == v.errors

      assert [%{row: 4, errors: [4.0, 4.5], diff: 0.5}] = v.examples["old"]
      assert [%{row: 3}, %{row: 5}, %{row: 6}, %{row: 1} | _] = v.examples["new"]
      assert %{level: "good", title: "new does better than old"} = hd(v.findings)
      assert v.text =~ "new does better than old. Its mean error is 1.56 lower"

      # The other way around, the same, mirrored.
      w = Versus.compare(new: b, old: a)
      assert w.diff == -v.diff and w.better == "new" and w.interval == {-high, -low}
      assert hd(w.findings).detail == hd(v.findings).detail
    end

    test "rows of the same group count as one" do
      g = games(1, 30, 20, 0.5)
      v = Versus.compare([old: g.old, new: g.new], group: {"game", g.game})

      # As many rows in each: the interval of the t over the games' means.
      means =
        Enum.zip_with(g.new, g.old, &(&1 - &2))
        |> Enum.chunk_every(20)
        |> Enum.map(&(Enum.sum(&1) / 20))

      mean = Enum.sum(means) / 30
      sd = :math.sqrt(Enum.sum(for(m <- means, do: (m - mean) ** 2)) / 29)
      {low, high} = v.interval
      assert_in_delta v.diff, mean, 1.0e-9
      assert_in_delta high - low, 2 * Seeds.t_quantile(0.975, 29) * sd / :math.sqrt(30), 1.0e-9
      assert v.group == %{name: "game", count: 30}
      assert Enum.sum(v.wins.groups) == 30

      # Told apart, the rows look like far more proof than they are, and that is said.
      alone = Versus.compare(old: g.old, new: g.new)
      {a, b} = alone.interval
      assert b - a < (high - low) / 2
      assert %{level: "warning", hint: "Say which rows" <> _} = finding(alone, "alike")
      refute finding(v, "alike")
    end

    test "chance does not make a winner, and 95% intervals hold the truth" do
      runs = 400

      {won, held, won_alone} =
        Enum.reduce(1..runs, {0, 0, 0}, fn seed, {won, held, alone} ->
          g = games(seed, 20, 10, 0.0)
          v = Versus.compare([old: g.old, new: g.new], group: g.game)
          {low, high} = v.interval
          w = Versus.compare(old: g.old, new: g.new)

          {won + if(v.better, do: 1, else: 0), held + if(low <= 0 and high >= 0, do: 1, else: 0),
           alone + if(w.better, do: 1, else: 0)}
        end)

      # 5% of 400 is 20, with a standard deviation of 4.4.
      assert won in 7..35
      assert held in 365..393
      assert won_alone > 100
    end

    test "a few groups prove nothing, however far apart" do
      better = fn n -> Versus.compare(a: List.duplicate(1, n), b: List.duplicate(0, n)).better end
      assert better.(5) == nil
      assert better.(6) == "b"

      g = games(3, 4, 50, 3.0)
      v = Versus.compare([old: g.old, new: g.new], group: {"game", g.game}, x: g.x)
      assert {_, high} = v.interval
      assert high < 0 and v.better == nil
      assert finding(v, "unclear").detail =~ "by game, only 4 differ, too few to tell from chance"
      assert finding(v, "few").title == "Too few groups to say where"

      one = Versus.compare(a: [1], b: [0])
      assert one.interval == nil and one.better == nil and one.diff == -1
      assert finding(one, "unclear").detail =~ "on 1 example. One example proves nothing."
    end

    test "a handful of groups that hold the difference are not proof, nor one far-out row" do
      # 5 of 40 differ by as much, all for one side: 2 ways in 32 give that.
      v =
        Versus.compare(a: List.duplicate(1, 5) ++ List.duplicate(0, 35), b: List.duplicate(0, 40))

      assert v.better == nil
      v = Versus.compare(a: [1000 | List.duplicate(0, 99)], b: List.duplicate(0, 100))
      assert v.better == nil and v.wins.rows == [0, 99, 1]
    end

    test "not clear: how much more data it would take; the same: so it says" do
      g = games(5, 30, 10, 0.03)
      v = Versus.compare([old: g.old, new: g.new], group: {"game", g.game})
      assert v.better == nil
      assert %{id: "unclear", detail: detail, hint: hint} = hd(v.findings)
      assert detail =~ "Chance alone could do it: the 95% interval goes from"
      assert hint =~ "more data" or hint =~ "as much data to show, counted by game"

      v = Versus.compare([old: g.old, new: g.old], x: g.x)
      assert v.better == nil and v.diff == 0 and v.found == []
      assert [%{id: "same", title: "The two are the same"}] = v.findings
    end
  end

  describe "where" do
    test "each one does better: groups given and slices found" do
      g = games(7, 60, 40, 0.5, 1.0)

      v =
        Versus.compare([old: g.old, new: g.new],
          x: g.x,
          group: {"game", g.game},
          features: ~w(phase material tempo),
          by: [{:feature, "phase"}],
          metric: "regret"
        )

      assert v.better == "new"
      assert [%{name: "phase", groups: groups}] = v.groupings
      assert Enum.map(groups, & &1.better) == ["new", "new", "new", "old"]
      assert Enum.sum(Enum.map(groups, & &1.count)) == v.n

      for x <- groups, do: assert_in_delta(Enum.at(x.errors, 1) - hd(x.errors), x.diff, 1.0e-9)

      assert %{better: "old", towards: "old", text: "phase ≥ 0.7" <> _} =
               slice = Enum.find(v.found, &(&1.better == "old"))

      assert slice.count == length(slice.rows) and slice.diff > 0.2 and slice.units == 60
      assert Enum.any?(v.found, &(&1.better == "new"))

      assert %{level: "warning", title: "old does better where phase ≥ 0.7" <> _, detail: detail} =
               finding(v, "group_first")

      assert detail =~ "for old against"
      # The slice is the group: told once.
      refute finding(v, "slice_wins_first")
      assert finding(v, "slice_wins_second").title =~ "new is further ahead where"
    end

    test "judged on rows the search did not see" do
      g = games(7, 60, 40, 0.5, 1.0)
      o = [x: g.x, group: {"game", g.game}, features: ~w(phase material tempo), confirm: 0.5]
      v = Versus.compare([old: g.old, new: g.new], o)

      assert v.confirm == 1200
      slice = Enum.find(v.found, &(&1.better == "old"))
      assert %{held: true, better: "old", diff: diff, count: count, rows: rows} = slice.confirm
      assert diff > 0.2 and count == length(rows)
      assert MapSet.disjoint?(MapSet.new(rows), MapSet.new(slice.rows))
      assert finding(v, "slice_wins_first").detail =~ "on the rows kept to check"
    end

    test "an advantage that is the same everywhere is not a slice" do
      for {name, gen, opts} <- [
            # Right and wrong: 12% of the rows go to one, 2% to the other.
            {"classes",
             fn _ ->
               for _ <- 1..400 do
                 case :rand.uniform() do
                   u when u < 0.12 -> {1, 0}
                   u when u < 0.14 -> {0, 1}
                   u when u < 0.3 -> {1, 1}
                   _ -> {0, 0}
                 end
               end
             end, []},
            {"games",
             fn seed ->
               g = games(seed, 40, 10, 0.4)
               Enum.zip(g.old, g.new)
             end, [group: Enum.map(0..399, &div(&1, 10))]}
          ] do
        found =
          Enum.count(1..150, fn seed ->
            :rand.seed(:exsss, {seed, 8, 8})
            {a, b} = seed |> gen.() |> Enum.unzip()
            x = Nx.tensor(for _ <- 1..400, do: [:rand.uniform(), normal(), Enum.random(0..3)])
            v = Versus.compare([old: a, new: b], [x: x] ++ opts)
            assert v.better in ["new", nil]
            v.found != []
          end)

        assert found <= 14, "#{name}: something found in #{found} of 150"
      end
    end

    test "labels need no x; features and functions of a row do" do
      half = {"half", for(i <- 1..200, do: if(i > 100, do: "late", else: "early"))}
      a = for i <- 1..200, do: rem(i, 3)
      b = for i <- 1..200, do: if(i > 100, do: 0, else: 2.5)
      v = Versus.compare([a: a, b: b], by: [half])

      assert [%{name: "half", groups: [%{label: "early", better: "a"}, %{better: "b"}]}] =
               v.groupings

      for opts <- [[by: [feature: 0]], [by: [{"f", &hd/1}]], [group: &hd/1], [features: ["a"]]] do
        assert_raise ArgumentError, ~r/need x:/, fn -> Versus.compare([a: a, b: b], opts) end
      end
    end
  end

  describe "models/4" do
    setup do
      :rand.seed(:exsss, {2, 2, 2})
      rows = for _ <- 1..1200, do: [normal(), normal()]
      x = Nx.tensor(rows)
      y = Nx.tensor(for [a, b] <- rows, do: if(a + b > 0, do: 1, else: 0))
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, name: "out") |> Axon.softmax()

      params = fn w ->
        %{
          "out" => %{
            "kernel" => Nx.tensor([[-1.0, 1.0], [-w, w]]),
            "bias" => Nx.tensor([0.0, 0.0])
          }
        }
      end

      %{x: x, y: y, model: model, params: params}
    end

    test "the errors of each, as Tycho.Slices measures them", c do
      pair = [old: {c.model, c.params.(0.3)}, new: {c.model, c.params.(0.9)}]
      v = Versus.models(pair, c.x, c.y, features: ~w(a b), classes: ~w(no yes))

      assert v.metric == "error rate" and v.rate and v.better == "new"
      assert [%{name: "class", groups: [%{label: "no"}, %{label: "yes"}]}] = v.groupings
      assert v.text =~ "points lower"

      for {name, i} <- [old: 0, new: 1] do
        {model, params} = pair[name]
        probs = Axon.predict(model, Axon.ModelState.new(params), c.x)
        assert_in_delta Slices.find(probs, c.y, c.x, []).error, Enum.at(v.errors, i), 1.0e-9
      end

      # The rows only one of them gets right.
      [only_old, even, only_new] = v.wins.rows
      assert only_old + even + only_new == 1200
      assert_in_delta (only_old - only_new) / 1200, v.diff, 1.0e-9
      assert length(v.examples["new"]) == min(20, only_new)
    end

    test "two kinds of model, a function and an error of one's own", c do
      f = fn params, x ->
        Nx.sigmoid(Nx.multiply(params.w, Nx.sum(x, axes: [1], keep_axes: true)))
      end

      v =
        Versus.models(
          [{"axon", {c.model, c.params.(0.2)}}, {"sum", {f, %{w: Nx.tensor(4.0)}}}],
          c.x,
          c.y,
          by: [{:feature, 0}],
          error: fn p, t ->
            # The two classes' shares, or the second's alone.
            p = p |> List.wrap() |> List.last()
            -:math.log(max(if(t == 1, do: p, else: 1 - p), 1.0e-9))
          end,
          metric: "log loss",
          limit: 3
        )

      assert v.better == "sum" and v.metric == "log loss" and not v.rate
      assert length(v.examples["sum"]) == 3
    end

    test "a prediction that is not a number is told", c do
      f = fn params, x -> Nx.log(Nx.multiply(params.w, x[[.., 0..0]])) end
      y = c.x[[.., 0..0]]
      pair = [a: {f, %{w: 1.0}}, b: {f, %{w: 2.0}}]

      assert_raise ArgumentError, ~r/^a has no error on \d+ of the 1200 rows/, fn ->
        Versus.models(pair, c.x, y)
      end
    end
  end

  test "mistakes are told" do
    raises = fn message, fun -> assert_raise ArgumentError, message, fun end

    raises.(~r/expects two names with their errors/, fn -> Versus.compare(a: [1]) end)
    raises.(~r/expects two names with their errors/, fn -> Versus.compare(%{a: [1], b: [2]}) end)
    raises.(~r/need different names/, fn -> Versus.compare([{"a", [1]}, {:a, [2]}]) end)
    raises.(~r/one number per row of x \(2\)/, fn -> Versus.compare(a: [1, 2], b: [1]) end)
    raises.(~r/finite numbers, got: nil/, fn -> Versus.compare(a: [1, 2], b: [1, nil]) end)
    raises.(~r/there are no errors/, fn -> Versus.compare(a: [], b: []) end)
    raises.(~r/limit: must be a count/, fn -> Versus.compare([a: [1], b: [2]], limit: -1) end)
    raises.(~r/unknown option/i, fn -> Versus.compare([a: [1], b: [2]], error: 1) end)

    x = Nx.iota({4, 2})
    raises.(~r/per row of x \(4\)/, fn -> Versus.compare([a: [1, 2], b: [1, 2]], x: x) end)

    raises.(~r/a: expected \{model, params\}/, fn ->
      Versus.models([a: 1, b: 2], x, Nx.iota({4}))
    end)
  end

  describe "the widget" do
    setup :configure_livebook_bridge

    test "draws a result: a line for all, for each group and for each slice" do
      g = games(7, 60, 40, 0.5, 1.0)
      o = [x: g.x, group: {"game", g.game}, features: ~w(phase material tempo)]
      v = Versus.compare([old: g.old, new: g.new], [by: [{:feature, 0}], confirm: 0.5] ++ o)
      data = connect(Tycho.Kino.Versus.new(v))

      assert data.names == ["old", "new"] and data.n == 2400 and data.findings == v.findings
      assert [%{title: nil, rows: [all]}, %{title: "by phase", rows: rows}, found] = data.sections
      assert all.diff == v.diff and all.interval == Tuple.to_list(v.interval) and all.units == 60
      assert length(rows) == 4
      assert found.title == "slices found, on the 1200 rows kept to check"
      assert Enum.map(found.rows, & &1.diff) == Enum.map(v.found, & &1.confirm.diff)
      assert Enum.all?(found.rows, &is_boolean(&1.held))
      # It goes to the browser, and into a report, as JSON.
      page = %{id: "v", title: "v", module: Tycho.Kino.Versus, payload: data}
      assert Tycho.Report.page("v", nil, [page]) =~ "slices found, on the 1200 rows"

      plain = connect(Tycho.Kino.Versus.new(Versus.compare(a: [1, 2], b: [1, 2])))
      assert [%{rows: [%{diff: zero}]}] = plain.sections
      assert zero == 0
    end

    test "only a result" do
      assert_raise ArgumentError, ~r/expects a result of Tycho.Versus/, fn ->
        Tycho.Kino.Versus.new(%{})
      end
    end
  end
end
