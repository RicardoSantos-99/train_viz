defmodule TrainViz.WhatIfFollowerTest do
  # Experiments followed from events, and asked of a training that branches itself (as
  # the Python package's Run does with train= and state=), without Python.
  use ExUnit.Case, async: false

  alias TrainViz.WhatIf
  alias TrainViz.WhatIf.Follower

  @opts [at: nil, epochs: 2, seeds: [1, 2, 3]]

  defp event(core, meta), do: Follower.add(core, %{}, Map.put_new(meta, :run, "b"))

  defp started(meta \\ %{}) do
    event(
      Follower.new("b"),
      Map.merge(%{type: :start, epoch: 0, hyperparams: %{}, learning_rate: 0.01}, meta)
    )
  end

  # A branch of experiment `id` starting, as the Python package names and describes it.
  defp branch(core, id, role, seed, label, asked) do
    what = if role == :treatment, do: label, else: "placebo"

    w =
      %{experiment: id, role: role, seed: seed, seeds: [1, 2, 3], change: label, epochs: 2}
      |> Map.merge(%{variant: %{"learning_rate" => 0.05}})
      |> then(&if(asked, do: Map.put(&1, :asked, asked), else: &1))

    event(core, %{
      type: :start,
      run: Follower.branch_name("b", id, what, seed),
      epoch: 4,
      forked_from: %{run: "b", epoch: 3, what_if: w}
    })
  end

  test "asked of a training: waits under its ref, then takes the number the training gives" do
    assert {:error, message} =
             Follower.ask(Follower.new("b"), %{learning_rate: 0.05}, @opts, "r0")

    assert message =~ "b is not training (or started before it was followed"

    assert {:error, message} = Follower.ask(started(), %{learning_rate: 0.05}, @opts, "r0")
    assert message =~ "give train= and state= to run.start()"

    core = started(%{branchable: true})

    assert {:error, message} =
             Follower.ask(core, %{learning_rate: 0.05}, Keyword.put(@opts, :from, "x"), "r0")

    assert message =~ "start from it, not from x"

    {:ok, one, core} = Follower.ask(core, %{learning_rate: 0.05}, @opts, "r1")
    {:ok, two, core} = Follower.ask(core, %{"dropout" => 0.3}, @opts, "r2")
    assert {one.id, one.label, one.asked, one.epoch} == {1, "learning_rate=0.05", "r1", nil}
    assert {two.id, two.label} == {2, "dropout=0.3"}
    assert [%{id: 1}, %{id: 2}] = Follower.experiments(core)
    assert WhatIf.analyze(one, Follower.branches(core)).status == :waiting

    # A what_if of the training's own took number 1 meanwhile: r1 becomes 3.
    core = branch(core, 1, :treatment, 1, "learning_rate=0.1", nil)
    core = branch(core, 3, :treatment, 1, "learning_rate=0.05", "r1")
    listed = for e <- Follower.experiments(core), do: {e.id, Map.get(e, :asked), e.epoch}
    assert listed == [{1, nil, 3}, {3, "r1", 3}, {2, "r2", nil}]
    assert Follower.find(core, %{asked: "r1"}).id == 3
    assert length(Follower.find(core, 3).placebo) == 3

    # The training could not run r2.
    core =
      event(core, %{
        type: :change,
        change: :what_if,
        asked: "r2",
        error: "epoch 0 had ended when it was asked"
      })

    r = WhatIf.analyze(Follower.find(core, %{asked: "r2"}), Follower.branches(core))
    assert r.status == :missed and r.verdict == :pending
    assert r.text == "b did not run it: epoch 0 had ended when it was asked."

    # A new learning rate, and a change the training went on with.
    core = event(core, %{type: :change, change: :learning_rate, value: 0.02, previous: 0.01})
    assert core.hyper.learning_rate == 0.02

    assert {:ok, %{hyperparams: %{learning_rate: 0.02}}, _} =
             Follower.ask(core, %{a: 1}, @opts, "r")

    core = event(core, %{type: :change, change: :adopt, experiment: 3, value: "x", asked: "r9"})
    assert [%{adopted: false}, %{id: 3, adopted: true}, %{id: 2}] = Follower.experiments(core)
  end

  test "a change is named as the training in Python names it" do
    assert Follower.label(%{learning_rate: 3.0e-4, weight_decay: 1.0e-5, nesterov: true}) ==
             "learning_rate=0.0003, nesterov=True, weight_decay=1e-05"

    assert Follower.label(%{"dropout" => 0.5, "mode" => "fast", "n" => 3, "big" => 1.0e16}) ==
             "big=1e+16, dropout=0.5, mode=fast, n=3"
  end

  test "the process: asks through TrainViz.Control, and waits for the training" do
    follower = WhatIf.follow(run: "fb", id: :what_if_follower_test)
    on_exit(fn -> TrainViz.Control.reset("fb") end)

    assert_raise ArgumentError, ~r/fb is not training/, fn ->
      WhatIf.ask(follower, learning_rate: 0.05)
    end

    TrainViz.emit(%{}, %{type: :start, run: "fb", epoch: 0, branchable: true, hyperparams: %{}})

    e = WhatIf.ask(follower, [lr: 0.05], seeds: 2, epochs: 1)
    assert e.change == %{learning_rate: 0.05} and e.seeds == [1, 2]

    assert [{:what_if, request}] = TrainViz.Control.take_changes("fb")

    assert request == %{
             ref: e.asked,
             id: 1,
             change: %{learning_rate: 0.05},
             at: nil,
             seeds: [1, 2],
             epochs: 1
           }

    assert [%{status: :waiting}] = WhatIf.experiments(follower)
    assert WhatIf.result(follower, e).text =~ "Waiting for the end of the current epoch of fb"

    # Nothing to go on with until it has run.
    assert_raise ArgumentError, ~r/no experiment 1 has started/, fn ->
      WhatIf.continue(follower, e)
    end

    waiting = Task.async(fn -> WhatIf.await(follower, e, 5_000) end)
    Process.sleep(50)
    assert Task.yield(waiting, 0) == nil

    # The training ends before it ran it.
    TrainViz.emit(%{}, %{type: :done, run: "fb", status: :completed, epoch: 3})
    r = Task.await(waiting)
    assert r.status == :missed and r.text =~ "fb ended before the end of the current epoch"

    for {change, message} <- [
          {[lr: [1]], ~r/a change is a setting and its value/},
          {[], ~r/needs a change/},
          {[seed: 1], ~r/does not name its branch or its seed/},
          {:lr, ~r/a keyword list or a map/}
        ] do
      assert_raise ArgumentError, message, fn -> WhatIf.ask(follower, change) end
    end

    assert_raise ArgumentError, ~r/epochs: must be a positive integer/, fn ->
      WhatIf.ask(follower, [lr: 0.1], epochs: 0)
    end

    WhatIf.stop(follower)
  end
end
