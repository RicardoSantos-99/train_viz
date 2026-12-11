defmodule Tycho.SearchTest do
  # Not async: searches listen to the global telemetry event.
  use ExUnit.Case, async: false

  alias Tycho.Search

  @space %{
    lr: {:log, 1.0e-4, 1.0e-1},
    units: {:log_int, 4, 64},
    dropout: {:float, 0.0, 0.5},
    layers: {:int, 1, 3},
    optimizer: [:adam, :sgd],
    epochs: 10
  }

  describe "sample/4" do
    for sampler <- [:random, :latin, :halton] do
      test "#{sampler}: every value in range, the same each time" do
        configs = Search.sample(@space, 40, unquote(sampler), 3)
        assert configs == Search.sample(@space, 40, unquote(sampler), 3)
        assert configs != Search.sample(@space, 40, unquote(sampler), 4)
        assert length(configs) == 40

        for c <- configs do
          assert c.lr >= 1.0e-4 and c.lr <= 1.0e-1
          assert is_integer(c.units) and c.units in 4..64
          assert c.dropout >= 0.0 and c.dropout <= 0.5
          assert c.layers in 1..3
          assert c.optimizer in [:adam, :sgd]
          assert c.epochs == 10
        end
      end
    end

    test "log scales spread over the decades" do
      lrs = Search.sample(%{lr: {:log, 1.0e-4, 1.0}}, 400, :random, 1) |> Enum.map(& &1.lr)
      below = Enum.count(lrs, &(&1 < 1.0e-2))
      # Half the decades are below 1e-2, so about half of the samples.
      assert below in 160..240
    end

    test "latin hypercube uses each slice of each range once" do
      configs = Search.sample(%{a: {:float, 0.0, 1.0}, b: {:float, 0.0, 1.0}}, 10, :latin, 7)

      for key <- [:a, :b] do
        slices = configs |> Enum.map(&floor(Map.fetch!(&1, key) * 10)) |> Enum.sort()
        assert slices == Enum.to_list(0..9)
      end
    end

    test "halton without a seed is the plain sequence" do
      xs = Search.sample(%{x: {:float, 0.0, 1.0}}, 4, :halton, 0) |> Enum.map(& &1.x)
      assert xs == [0.5, 0.25, 0.75, 0.125]
    end

    test "invalid ranges and samplers are refused" do
      assert_raise ArgumentError, ~r/invalid range/, fn ->
        Search.sample(%{lr: {:log, 0.0, 1.0}}, 2)
      end

      assert_raise ArgumentError, ~r/sampler/, fn -> Search.sample(%{x: [1, 2]}, 2, :grid) end
    end
  end

  test "run: trials that return their value, the best and the importance" do
    result =
      Search.run(
        %{x: {:float, 0.0, 1.0}, noise: {:float, 0.0, 1.0}, kind: [:a, :b]},
        fn config, _run -> config.x * 10 end,
        trials: 12,
        sampler: :latin,
        max_concurrency: 3
      )

    assert length(result.trials) == 12
    assert Enum.all?(result.trials, &(&1.status == :completed))
    assert result.best.value == Enum.min(Enum.map(result.trials, & &1.value))
    assert result.mode == :min
    assert result.importance["x"] == 1.0
    assert result.importance["noise"] < 0.9
    assert Map.has_key?(result.importance, "kind")

    rows = Search.rows(result)
    assert hd(rows)["trial"] == result.best.trial
    assert hd(rows)["kind"] in ["a", "b"]
    assert Enum.map(rows, & &1["value"]) == Enum.sort(Enum.map(rows, & &1["value"]))
  end

  test "run: the metric comes from the epoch events of the trial's run" do
    result =
      Search.run(
        %{start: {:float, 1.0, 2.0}},
        fn config, run ->
          for epoch <- 0..3 do
            Tycho.emit(
              %{"loss" => 9.0, "validation_loss" => config.start - epoch * 0.1},
              %{type: :epoch, run: run, epoch: epoch}
            )
          end

          :trained
        end,
        trials: 3
      )

    for t <- result.trials do
      assert t.epochs == 4
      assert_in_delta t.value, t.config.start - 0.3, 1.0e-9
      assert length(t.history) == 4
    end
  end

  test "run: maximizes metrics where higher is better" do
    result =
      Search.run(
        %{a: {:float, 0.0, 1.0}},
        fn config, run ->
          Tycho.emit(%{"accuracy" => config.a}, %{type: :epoch, run: run, epoch: 0})
        end,
        trials: 5,
        metric: "accuracy"
      )

    assert result.mode == :max
    assert result.best.value == Enum.max(Enum.map(result.trials, & &1.value))
  end

  test "run: a trial that raises is failed, and the search goes on" do
    result =
      Search.run(
        %{x: {:float, 0.0, 1.0}},
        fn config, _run -> if config.x > 0.5, do: raise("too big"), else: config.x end,
        trials: 8,
        sampler: :latin
      )

    failed = Enum.filter(result.trials, &(&1.status == :failed))
    assert length(failed) == 4
    assert Enum.all?(failed, &(&1.error == "too big" and &1.value == nil))
    assert result.best.status == :completed
  end

  test "run: a training that only checks Tycho.Control is stopped, and not in the next search" do
    # No Axon, no :start event: the names of the trials ("trial 4") are the same in both.
    train = fn config, run ->
      Enum.reduce_while(0..9, nil, fn epoch, _ ->
        Tycho.emit(%{"loss" => config.level}, %{type: :epoch, run: run, epoch: epoch})
        if Tycho.Control.check(run) == :stop, do: {:halt, nil}, else: {:cont, nil}
      end)
    end

    space = %{level: {:float, 0.0, 1.0}}
    first = Search.run(space, train, trials: 10, sampler: :latin, prune: :median)
    pruned = for t <- first.trials, t.status == :pruned, do: t
    assert pruned != [] and Enum.all?(pruned, &(&1.epochs < 10))

    second = Search.run(space, train, trials: 10, sampler: :latin, seed: 1)
    assert Enum.all?(second.trials, &(&1.status == :completed and &1.epochs == 10))
  end

  test "run: the median rule stops the trials that are worse than the others" do
    # Each trial reports a loss that stays at its level, and checks for a stop request
    # each epoch, as Tycho.Axon does.
    result =
      Search.run(
        %{level: {:float, 0.0, 1.0}},
        fn config, run ->
          Tycho.emit(%{}, %{type: :start, run: run, epochs: 20})

          Enum.reduce_while(0..19, nil, fn epoch, _ ->
            Tycho.emit(%{"loss" => config.level}, %{type: :epoch, run: run, epoch: epoch})
            if Tycho.Control.status(run) == :stop, do: {:halt, nil}, else: {:cont, nil}
          end)
        end,
        trials: 10,
        sampler: :latin,
        prune: :median
      )

    pruned = Enum.filter(result.trials, &(&1.status == :pruned))
    completed = Enum.filter(result.trials, &(&1.status == :completed))

    # One trial at a time: from the 4th on, a trial stops (at the warmup, a quarter of its
    # epochs) when its level is above the median of the trials before it.
    levels = Enum.map(result.trials, & &1.config.level)

    expected =
      for i <- 3..9//1,
          level = Enum.at(levels, i),
          level > median(Enum.take(levels, i)),
          do: i + 1

    assert Enum.map(pruned, & &1.trial) == expected
    assert expected != []
    assert Enum.all?(pruned, &(&1.epochs == 5))
    # Only trials worse than an earlier median get stopped: the best one never is.
    assert result.best.status == :completed
    assert Enum.min_by(result.trials, & &1.config.level) in completed
    # Pruned trials still count for the importance.
    assert result.importance["level"] == 1.0
  end

  test "importance: best in the middle of its range, and nothing for what does nothing" do
    space = %{lr: {:log, 1.0e-4, 1.0}, five: [1, 2, 3, 4, 5], flag: {:int, 0, 1}}

    of = fn n, value ->
      for seed <- 1..40 do
        trials =
          for config <- Search.sample(space, n, :random, seed),
              do: %{config: config, value: value.(config), status: :completed}

        Search.importance(trials, space, :min)
      end
    end

    # A rank correlation is about 0 here: too low is as bad as too high.
    middle = of.(20, fn c -> abs(:math.log10(c.lr) + 2) end)
    assert median(Enum.map(middle, & &1["lr"])) > 0.9

    # A fifth of the trials each: the choice alone "explains" much of 8 random ranks.
    :rand.seed(:exsss, {1, 2, 3})
    nothing = of.(8, fn _ -> :rand.uniform() end)
    for name <- ~w(lr five flag), do: assert(median(Enum.map(nothing, & &1[name])) < 0.2)

    # Each trial with its own choice leaves nothing to judge by.
    trials =
      for {five, i} <- Enum.with_index([1, 2, 3, 4, 5]),
          do: %{config: %{lr: 0.1, five: five, flag: 0}, value: i, status: :completed}

    assert Search.importance(trials, space, :min) == %{"lr" => 0.0, "five" => 0.0, "flag" => 0.0}
  end

  defp median(values) do
    sorted = Enum.sort(values)
    n = length(sorted)

    if rem(n, 2) == 1,
      do: Enum.at(sorted, div(n, 2)),
      else: (Enum.at(sorted, div(n, 2) - 1) + Enum.at(sorted, div(n, 2))) / 2
  end
end

defmodule Tycho.Kino.SearchTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "follows a search: the space, the trials as they run, the best" do
    widget = Tycho.Kino.Search.new(id: :search_widget_test)
    data = connect(widget)
    assert data.trials == [] and data.total == 0

    task =
      Task.async(fn ->
        Tycho.Search.run(
          %{lr: {:log, 1.0e-3, 1.0}, act: [:relu, :tanh]},
          fn config, run ->
            for epoch <- 0..2 do
              Tycho.emit(%{"loss" => config.lr * (3 - epoch)}, %{
                type: :epoch,
                run: run,
                epoch: epoch
              })
            end
          end,
          trials: 6,
          id: "s"
        )
      end)

    assert_broadcast_event(widget, "reset", %{total: 6, space: space, mode: :min}, 2000)
    assert Enum.map(space, & &1.name) == ["act", "lr"]
    assert Enum.find(space, &(&1.name == "act")).choices == ["relu", "tanh"]

    result = Task.await(task)
    best = result.best.run

    assert_broadcast_event(widget, "update", %{done: true, best: ^best, label: "loss"}, 2000)

    # A client that connects now gets the whole search.
    data = connect(widget)
    assert length(data.trials) == 6
    trial = Enum.find(data.trials, &(&1.run == best))
    assert trial.status == "completed" and trial.epochs == 3 and length(trial.history) == 3
    assert trial.config["act"] in ["relu", "tanh"]
    assert map_size(data.importance) == 2

    Tycho.stop(:search_widget_test)
  end
end
