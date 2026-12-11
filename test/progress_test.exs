defmodule Tycho.Kino.ProgressTest do
  use ExUnit.Case, async: false
  alias Tycho.Kino.Progress

  test "follows start, steps, epochs and done, with rate and ETA" do
    s = Progress.fresh(nil)
    s = Progress.apply_event(s, 0, %{}, %{type: :start, epochs: 10, run: "a"})
    assert %{status: "running", total: 10, run: "a"} = s

    s = Progress.apply_event(s, 1000, %{"loss" => 0.9}, %{type: :step, step: 10, epoch: 0})
    s = Progress.apply_event(s, 2000, %{"loss" => 0.8}, %{type: :step, step: 30, epoch: 0})
    assert_in_delta s.rate, 20.0, 1.0e-9

    s =
      Progress.apply_event(s, 2000, %{"loss" => 0.7, "validation_loss" => 0.9}, %{
        type: :epoch,
        epoch: 0
      })

    s = Progress.apply_event(s, 4000, %{"loss" => 0.6}, %{type: :epoch, epoch: 1})

    v = Progress.view(s, 4500)
    assert v.completed == 2
    assert v.elapsed == 4500
    # 2 s per epoch, 8 epochs left
    assert v.eta == 16_000
    assert v.metrics == [["loss", 0.6], ["validation_loss", 0.9]]

    s = Progress.apply_event(s, 5000, %{}, %{type: :done, status: :halted, step: 50})
    v = Progress.view(s, 9000)
    assert %{status: "stopped", elapsed: 5000, eta: nil, step: 50} = v
  end

  test "a pause is not how long an epoch takes" do
    s = Progress.fresh(10) |> Progress.apply_event(0, %{}, %{type: :start, run: "a"})

    epoch = fn s, t, n, m ->
      Progress.apply_event(s, t, %{}, Map.merge(%{type: :epoch, epoch: n}, m))
    end

    # Paused for a minute in the first epoch, and again in the third; 2 s of training each.
    s = epoch.(s, 62_000, 0, %{held: 60.0})
    assert Progress.view(s, 62_000).eta == 9 * 2000
    s = s |> epoch.(64_000, 1, %{}) |> epoch.(126_000, 2, %{held: 60.0})
    assert %{eta: 14_000, elapsed: 126_000} = Progress.view(s, 126_000)
  end

  test "generations count as epochs and a fixed total wins" do
    s = Progress.fresh(100)
    s = Progress.apply_event(s, 0, %{"best" => 1.0}, %{type: :generation, generation: 4})
    assert %{status: "running", completed: 5, total: 100} = s
  end

  test "control requests reach the Axon loop" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3]])
    y = Nx.tensor([[1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)
    parent = self()

    Tycho.listen(:test_control, fn _, meta ->
      # stop as soon as the second epoch ends
      if meta[:type] == :epoch and meta.epoch == 1, do: Tycho.Control.request("ctl", :stop)
      if meta[:type] == :done, do: send(parent, {:done, meta})
    end)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0, seed: 0)
    |> Tycho.Axon.attach(every: 1, run: "ctl")
    |> Axon.Loop.run(List.duplicate({x, y}, 3), Axon.ModelState.empty(), epochs: 20)

    assert_received {:done, %{status: :halted, epoch: epoch}}
    assert epoch <= 3
    Tycho.stop(:test_control)

    # the next run starts clean
    assert Tycho.Control.status("ctl") == :stop
    Tycho.Control.reset("ctl")
    assert Tycho.Control.check("ctl") == :continue
  end

  test "a training that starts forgets what was asked of the last one; a replay does not" do
    path = Path.join(System.tmp_dir!(), "control-#{System.unique_integer([:positive])}.tycho")
    on_exit(fn -> File.rm(path) end)

    recorder = Tycho.record(path, run: "again")

    Tycho.Control.request("again", :stop)
    Tycho.Control.change("again", :checkpoint)
    Tycho.emit(%{}, %{type: :start, run: "again", epochs: 1})
    assert Tycho.Control.check("again") == :continue
    assert Tycho.Control.take_changes("again") == []

    # An atom names the same run.
    Tycho.Control.request("again", :stop)
    Tycho.emit(%{}, %{type: :start, run: :again})
    assert Tycho.Control.check("again") == :continue

    # Any other event leaves the request, and so does the start of another run.
    Tycho.Control.request("again", :stop)
    Tycho.emit(%{}, %{type: :epoch, run: "again", epoch: 0})
    Tycho.emit(%{}, %{type: :start, run: "another"})
    assert Tycho.Control.check("again") == :stop

    Tycho.Recorder.stop(recorder)
    Tycho.Control.request("again", :pause)
    assert Tycho.Recorder.replay(path) > 0
    assert Tycho.Control.status("again") == :pause
    Tycho.Control.reset("again")
  end

  test "pause blocks until resumed" do
    Tycho.Control.request("p", :pause)
    task = Task.async(fn -> Tycho.Control.check("p") end)
    refute Task.yield(task, 150)
    Tycho.Control.request("p", :resume)
    assert Task.await(task) == :continue
    Tycho.Control.reset("p")
  end

  test "the widget starts" do
    w = Progress.new(id: :test_progress, total: 3)
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, step: 1})
    assert Process.alive?(w.pid)
    Tycho.stop(:test_progress)
  end
end
