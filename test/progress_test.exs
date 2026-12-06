defmodule TrainViz.Kino.ProgressTest do
  use ExUnit.Case, async: false
  alias TrainViz.Kino.Progress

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

    TrainViz.listen(:test_control, fn _, meta ->
      # stop as soon as the second epoch ends
      if meta[:type] == :epoch and meta.epoch == 1, do: TrainViz.Control.request("ctl", :stop)
      if meta[:type] == :done, do: send(parent, {:done, meta})
    end)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0)
    |> TrainViz.Axon.attach(every: 1, run: "ctl")
    |> Axon.Loop.run(List.duplicate({x, y}, 3), Axon.ModelState.empty(), epochs: 20)

    assert_received {:done, %{status: :halted, epoch: epoch}}
    assert epoch <= 3
    TrainViz.stop(:test_control)

    # the next run starts clean
    assert TrainViz.Control.status("ctl") == :stop
    TrainViz.Control.reset("ctl")
    assert TrainViz.Control.check("ctl") == :continue
  end

  test "pause blocks until resumed" do
    TrainViz.Control.request("p", :pause)
    task = Task.async(fn -> TrainViz.Control.check("p") end)
    refute Task.yield(task, 150)
    TrainViz.Control.request("p", :resume)
    assert Task.await(task) == :continue
    TrainViz.Control.reset("p")
  end

  test "the widget starts" do
    w = Progress.new(id: :test_progress, total: 3)
    TrainViz.emit(%{"loss" => 1.0}, %{type: :step, step: 1})
    assert Process.alive?(w.pid)
    TrainViz.stop(:test_progress)
  end
end
