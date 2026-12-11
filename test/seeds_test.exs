defmodule Tycho.SeedsTest do
  use ExUnit.Case, async: false

  alias Tycho.Seeds

  # A training as epoch events: the configuration's level, plus what the seed adds
  # (the same for every configuration with that seed), plus noise of its own.
  defp train(level, seed, run, opts \\ []) do
    own = Keyword.get(opts, :own, 0.0)
    Tycho.emit(%{}, %{type: :start, run: run, epochs: 3})

    for epoch <- 0..2 do
      loss = level / (epoch + 1) + seed / 100 + own * (:erlang.phash2(run, 10_000) / 10_000 - 0.5)

      Tycho.emit(%{"loss" => loss, "validation_loss" => loss + 0.01}, %{
        type: :epoch,
        run: run,
        epoch: epoch
      })
    end

    nil
  end

  test "every configuration over every seed, paired: a clear winner" do
    me = self()

    Tycho.listen(:seeds_spy, fn _, meta ->
      if meta[:seeds] == "t", do: send(me, {meta.type, meta[:run]})
    end)

    result =
      Seeds.run([sgd: 1.0, adam: 0.9], &train/3, seeds: 6, id: "t", max_concurrency: 3)

    Tycho.stop(:seeds_spy)

    # Seed by seed, every configuration.
    assert Enum.map(Enum.take(result.runs, 4), &{&1.config, &1.seed}) ==
             [{"sgd", 1}, {"adam", 1}, {"sgd", 2}, {"adam", 2}]

    assert hd(result.runs).run == "t sgd seed 1"
    assert_received {:seeds_start, nil}
    assert_received {:seed_done, "t adam seed 6"}
    assert_received {:seeds_done, nil}

    # validation_loss, reported, is the metric; the last epoch's value.
    assert result.metric == "validation_loss" and result.mode == :min
    run = Enum.find(result.runs, &(&1.run == "t adam seed 3"))
    assert_in_delta run.value, 0.9 / 3 + 0.03 + 0.01, 1.0e-9
    assert run.epochs == 3 and length(run.history) == 3 and run.status == :completed

    [sgd, adam] = result.groups
    assert sgd.name == "sgd" and sgd.n == 6 and sgd.diverged == 0
    {lo, hi} = sgd.ci
    assert lo <= sgd.mean and sgd.mean <= hi
    assert sgd.best.seed == 1 and sgd.worst.seed == 6
    assert [%{epoch: 0, n: 6}, _, %{epoch: 2, n: 6, mean: m}] = adam.curve
    assert_in_delta m, adam.mean, 1.0e-9

    # The seed's luck is shared, so the gain is the same on every seed.
    assert [c] = result.comparisons
    assert c.paired and c.baseline == "sgd" and c.other == "adam"
    assert c.wins == 6 and c.losses == 0 and c.better == "adam"
    assert_in_delta c.gain, 0.1 / 3, 1.0e-9
    assert c.p == 2 * 0.5 ** 6

    assert c.verdict =~
             ~r/^adam is better than sgd in 6 of 6 seeds, by 0\.033 of validation_loss \(95% interval of the mean gain\)\.$/

    assert Seeds.verdict(result) == c.verdict
    assert [%{"config" => "adam", "seed" => 1} | _] = Seeds.rows(result)
  end

  test "the difference within the seeds' noise; the best epoch; the baseline" do
    result =
      Seeds.run(
        %{a: 1.0, b: 1.0},
        fn level, seed, run -> train(level, seed, run, own: 0.05) end,
        seeds: 12,
        value: :best,
        metric: :loss,
        baseline: :b
      )

    assert result.metric == "loss" and result.baseline == "b"
    assert [%{baseline: "b", other: "a", better: nil} = c] = result.comparisons
    {lo, hi} = c.ci
    assert lo < 0 and hi > 0
    assert c.wins > 0 and c.losses > 0

    assert c.verdict =~
             ~r/^The difference between b and a is within the seeds' noise: a is better in \d+ of 12 seeds, and the mean gain is between −[\d.]+ and [\d.]+ of loss\.$/

    # The best epoch is the last one here (the loss falls).
    run = hd(result.runs)
    assert run.value == Enum.min(run.history)
  end

  test "diverged and failed runs are left out, and said" do
    result =
      Seeds.run(
        [base: 1.0, new: 0.5],
        fn
          0.5, 2, _run -> raise "out of memory"
          0.5, 3, run -> Tycho.emit(%{"loss" => :nan}, %{type: :epoch, run: run, epoch: 0})
          level, seed, _run -> level + seed / 100
        end,
        seeds: [1, 2, 3, 4, 5]
      )

    [_, new] = result.groups
    assert new.n == 3 and new.failed == 1 and new.diverged == 1

    assert Enum.find(result.runs, &(&1.seed == 2 and &1.config == "new")).error ==
             "out of memory"

    [c] = result.comparisons
    assert c.n == 3 and c.wins == 3

    assert c.verdict =~
             "new is better than base in 3 of 3 seeds, by 0.5 of loss (95% interval of the mean gain). 1 diverged and 1 failed of the 5 runs of new (left out)."
  end

  test "a configuration that diverges with nearly every seed" do
    nan = &if(&1 == :high and &2 > 1, do: :nan, else: 1.0 + &2 / 100)
    r = Seeds.run([low: :low, high: :high], fn c, seed, _run -> nan.(c, seed) end, seeds: 8)
    assert [_, %{n: 1, diverged: 7, failed: 0}] = r.groups

    assert Seeds.verdict(r) ==
             "Nothing to compare between low and high: the training diverged with high in 7 " <>
               "of 8 runs. Lower the learning rate there first."
  end

  test "accuracies in points; few seeds; unpaired" do
    runs =
      for {config, level} <- [{"a", 0.80}, {"b", 0.81}], seed <- 1..10 do
        %{config: config, seed: seed, value: level + seed / 1000, status: :completed, history: []}
      end

    result = Seeds.summarize(runs, metric: "validation_accuracy")
    assert result.mode == :max and result.scale == 100
    [c] = result.comparisons

    assert c.verdict ==
             "b is better than a in 10 of 10 seeds, by 1 points of validation_accuracy (95% interval of the mean gain)."

    # Two seeds: too few.
    few = Enum.filter(runs, &(&1.seed <= 2))

    assert hd(Seeds.summarize(few, metric: "accuracy").comparisons).verdict =~
             ~r/^Too few seeds to compare a and b \(2 with a value in both\)/

    # Different seeds: the distributions are compared.
    unpaired = Enum.map(runs, &if(&1.config == "b", do: %{&1 | seed: &1.seed + 100}, else: &1))
    [c] = Seeds.summarize(unpaired, metric: "accuracy").comparisons
    refute c.paired
    assert c.wins == nil and c.p == nil
    assert c.superiority > 0.9

    assert c.verdict =~
             ~r/^b is better than a by [\d.]+ to [\d.]+ points of accuracy \(95% interval of the mean gain; the seeds were not shared\)\.$/
  end

  test "of ten configurations that are equally good, none is called better" do
    :rand.seed(:exsss, {1, 2, 3})

    winners = fn gain ->
      runs =
        for c <- 1..10, s <- 1..8 do
          %{config: "c#{c}", seed: s, value: :rand.normal() - if(c == 2, do: gain, else: 0)}
        end

      Seeds.summarize(runs, metric: "loss", resamples: 300)
    end

    # On their own, 95% intervals leave out 0 in one of these in three.
    none = for _ <- 1..20, do: Enum.any?(winners.(0).comparisons, & &1.better)
    assert Enum.count(none, & &1) <= 3

    r = winners.(6)
    assert %{better: "c2", verdict: verdict} = hd(r.comparisons)
    assert verdict =~ "(95% interval of the mean gain, for the 9 comparisons together)"
    assert r.confidence == 0.95
  end

  test "the sign test sees what the mean does not" do
    # b wins 15 seeds by a little and loses 5 by a lot.
    runs =
      for seed <- 1..20,
          {config, value} <- [{"a", 0.5}, {"b", if(seed <= 15, do: 0.49, else: 0.53)}],
          do: %{config: config, seed: seed, value: value}

    [c] = Seeds.summarize(runs, metric: "loss").comparisons
    assert c.better == nil and c.wins == 15

    assert c.verdict =~
             "The sign test does see a difference (p = 0.041): b is better more often than not"
  end

  test "a training that does not say its run name" do
    result = Seeds.run([a: 1, b: 2], fn _, _, _ -> :ok end, seeds: 3)
    assert Enum.all?(result.runs, &(&1.status == :failed))
    assert hd(result.runs).error =~ "no epoch event for run \"a seed 1\""
  end

  test "the sign test" do
    assert Seeds.sign_test(10, 10) == 1.0
    assert Seeds.sign_test(20, 0) == 2 * 0.5 ** 20
    assert_in_delta Seeds.sign_test(15, 5), 0.041389, 1.0e-6
    assert Seeds.sign_test(0, 0) == 1.0
  end

  @tag :tmp_dir
  test "from recorded runs", %{tmp_dir: dir} do
    for {opt, level} <- [{:sgd, 1.0}, {:adam, 0.8}], seed <- 1..4 do
      run = "#{opt} #{seed}"
      path = Path.join(dir, "#{run}.tycho")
      rec = Tycho.record(path, run: run, hyperparams: [optimizer: opt, seed: seed])
      ref = Process.monitor(rec)
      train(level, seed, run)
      Tycho.emit(%{}, %{type: :done, run: run, status: :completed, epoch: 2})
      # The recorder stops at the run's end, after writing it.
      assert_receive {:DOWN, ^ref, _, _, _}, 2000
    end

    result =
      dir
      |> Tycho.Runs.list()
      |> Seeds.from_runs(group: :optimizer, seed: :seed, baseline: :sgd)

    assert Enum.map(result.groups, & &1.name) |> Enum.sort() == ["adam", "sgd"]
    assert [%{paired: true, n: 4, wins: 4, better: "adam"}] = result.comparisons
    assert result.metric == "validation_loss"
    assert Enum.all?(result.runs, &is_float(&1.seconds))

    assert_raise ArgumentError, ~r/has no :units to group it by/, fn ->
      dir |> Tycho.Runs.list() |> Seeds.from_runs(group: :units)
    end
  end

  test "options are checked" do
    fun = fn _, _, _ -> 1.0 end

    assert_raise ArgumentError, ~r/unknown option/, fn ->
      Seeds.run([a: 1, b: 2], fun, seed: 3)
    end

    assert_raise ArgumentError, ~r/at least two/, fn -> Seeds.run([a: 1], fun) end

    assert_raise ArgumentError, ~r/distinct integers/, fn ->
      Seeds.run([a: 1, b: 2], fun, seeds: [1, 1])
    end

    assert_raise ArgumentError, ~r/:last or :best/, fn ->
      Seeds.run([a: 1, b: 2], fun, value: :first)
    end

    assert_raise ArgumentError, ~r/no configuration named "c"/, fn ->
      Seeds.run([a: 1, b: 2], fun, seeds: 2, baseline: :c)
    end
  end
end

defmodule Tycho.Kino.SeedsTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  defp train(level, seed, run) do
    for epoch <- 0..2 do
      Tycho.emit(%{"loss" => level / (epoch + 1) + seed / 100}, %{
        type: :epoch,
        run: run,
        epoch: epoch
      })
    end
  end

  test "below five seeds the interval is Student's t" do
    # 3 pairs, gains 1, 2 and 6: mean 3, sd 2.646, t(2) = 4.303.
    runs =
      for {s, a, b} <- [{1, 10.0, 9.0}, {2, 10.0, 8.0}, {3, 10.0, 4.0}],
          {config, v} <- [{"a", a}, {"b", b}],
          do: %{config: config, seed: s, value: v}

    summary = Tycho.Seeds.summarize(runs, metric: "loss", mode: :min, configs: ["a", "b"])
    [c] = summary.comparisons
    {lo, hi} = c.ci
    half = 4.3027 * :math.sqrt(7) / :math.sqrt(3)
    assert_in_delta lo, 3 - half, 1.0e-3
    assert_in_delta hi, 3 + half, 1.0e-3
    # All three pairs agree, yet 0 is inside: three pairs say little.
    assert c.wins == 3 and lo < 0 and c.better == nil

    assert_in_delta Tycho.Seeds.t_quantile(0.975, 4), 2.7764, 1.0e-4
    assert_in_delta Tycho.Seeds.t_quantile(0.025, 10), -2.2281, 1.0e-4
  end

  test "follows a comparison as it runs, or draws one done" do
    widget = Tycho.Kino.Seeds.new(id: :seeds_widget_test)
    data = connect(widget)
    assert data.runs == [] and data.configs == []

    result =
      Tycho.Seeds.run([adam: 0.9, sgd: 1.0], &train/3, seeds: 5, id: "w", baseline: :sgd)

    assert_broadcast_event(widget, "update", %{done: true, total: 10}, 2000)
    data = connect(widget)
    assert data.configs == ["adam", "sgd"] and data.seeds == [1, 2, 3, 4, 5]
    assert data.metric == "loss" and data.baseline == "sgd"
    assert length(data.runs) == 10
    assert Enum.all?(data.runs, &(&1.status == :completed and length(&1.history) == 3))
    assert [%{name: "adam", ci: [_, _], curve: [_, _, _]}, %{name: "sgd"}] = data.groups
    assert [%{better: "adam", ci: [lo, _], gains: [_, _, _, _, _]}] = data.comparisons
    assert lo > 0
    Tycho.stop(:seeds_widget_test)

    # A result, drawn as it is.
    done = connect(Tycho.Kino.Seeds.new(result))
    assert done.done and length(done.runs) == 10
    assert hd(done.comparisons).verdict == hd(result.comparisons).verdict
  end
end
