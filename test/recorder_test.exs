defmodule TrainViz.RecorderTest do
  use ExUnit.Case, async: false
  alias TrainViz.Recorder

  @moduletag :tmp_dir

  setup do
    parent = self()
    TrainViz.listen(:test_replay, fn m, meta -> send(parent, {:replayed, m, meta}) end)
    on_exit(fn -> TrainViz.stop(:test_replay) end)
  end

  test "records events with parameters and replays them", %{tmp_dir: dir} do
    path = Path.join(dir, "runs/a.tvr")
    topology = TrainViz.Topology.new(2, [{1, :sigmoid}])
    rec = TrainViz.record(path, run: "a", model: topology)

    params = %{"dense_0" => %{"kernel" => Nx.tensor([[1.0], [2.0]]), "bias" => Nx.tensor([0.5])}}
    TrainViz.emit(%{"loss" => 0.5}, %{type: :step, step: 1, run: "a"})
    TrainViz.emit(%{"loss" => 9.9}, %{type: :step, step: 1, run: "other"})
    TrainViz.emit(%{"loss" => 0.4}, %{type: :epoch, epoch: 0, run: "a", params: params})
    ref = Process.monitor(rec)
    TrainViz.emit(%{}, %{type: :done, run: "a"})
    assert_receive {:DOWN, ^ref, :process, ^rec, _}

    assert [%{run: "a", topology: ^topology, started_at: %DateTime{}}] = Recorder.info(path)
    assert Recorder.runs(path) == ["a"]

    assert [
             %{measurements: %{"loss" => 0.5}, metadata: %{type: :step}},
             %{metadata: %{type: :epoch, params: p}},
             %{metadata: %{type: :done}}
           ] = Recorder.read(path)

    assert Nx.to_flat_list(p["dense_0"]["kernel"]) == [1.0, 2.0]

    # flush the live events
    for _ <- 1..4, do: assert_received({:replayed, _, _})

    assert TrainViz.replay(path, as: "a (yesterday)") == 3
    assert_received {:replayed, %{"loss" => 0.5}, %{run: "a (yesterday)", type: :step}}
    assert_received {:replayed, _, %{type: :epoch, params: _}}
  end

  test "appends recordings, filters by run, drops params and keeps the pace", %{tmp_dir: dir} do
    path = Path.join(dir, "b.tvr")

    for run <- ["x", "y"] do
      rec = TrainViz.record(path, params: false, until: :stop)
      TrainViz.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: run, params: %{}})
      Process.sleep(60)
      TrainViz.emit(%{"loss" => 0.5}, %{type: :epoch, epoch: 1, run: run, params: %{}})
      Recorder.stop(rec)
    end

    assert length(Recorder.info(path)) == 2
    assert Recorder.runs(path) == ["x", "y"]
    refute Enum.any?(Recorder.read(path), &Map.has_key?(&1.metadata, :params))

    flush()
    {time, 2} = :timer.tc(fn -> TrainViz.replay(path, only: "y", speed: 1) end)
    assert time >= 50_000
    assert_received {:replayed, _, %{run: "y", epoch: 0}}
    refute_received {:replayed, _, %{run: "x"}}

    {time, 2} =
      :timer.tc(fn -> TrainViz.replay([Path.join(dir, "*.tvr")], only: "x", speed: 10) end)

    assert time < 50_000
  end

  test "a missing file raises", %{tmp_dir: dir} do
    assert_raise File.Error, fn -> TrainViz.replay(Path.join(dir, "nope.tvr")) end
  end

  test "the Axon adapter emits :start and :done" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3]])
    y = Nx.tensor([[1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    result =
      model
      |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0)
      |> TrainViz.Axon.attach(every: 1, run: "life")
      |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 2)

    # Axon 0.8 returns the model state, 0.9 the loop state.
    assert match?(%Axon.ModelState{}, result) or match?(%Axon.Loop.State{}, result)
    assert_received {:replayed, _, %{type: :start, run: "life"}}
    assert_received {:replayed, _, %{type: :epoch, run: "life", epoch: 1}}
    assert_received {:replayed, _, %{type: :done, status: :completed, run: "life", step: 1}}
    refute_received {:replayed, _, %{type: :done}}
  end

  test "TrainViz.Axon.run/4 sends :done when another handler halts the loop" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3]])
    y = Nx.tensor([[1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0)
    |> TrainViz.Axon.attach(every: 1, run: "early")
    |> Axon.Loop.handle_event(:epoch_completed, &{:halt_loop, &1})
    |> TrainViz.Axon.run([{x, y}], Axon.ModelState.empty(), epochs: 5)

    assert_received {:replayed, _, %{type: :epoch, run: "early", epoch: 0}}
    assert_received {:replayed, _, %{type: :done, status: :halted, run: "early"}}
    refute_received {:replayed, _, %{type: :done}}
  end

  test "a stop from TrainViz.Control ends with :done, halted" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3]])
    y = Nx.tensor([[1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0)
    |> TrainViz.Axon.attach(every: 1, run: "stopped")
    |> Axon.Loop.handle_event(:epoch_completed, fn state ->
      TrainViz.Control.request("stopped", :stop)
      {:continue, state}
    end)
    |> Axon.Loop.run(List.duplicate({x, y}, 3), Axon.ModelState.empty(), epochs: 5)

    assert_received {:replayed, _, %{type: :done, status: :halted, run: "stopped"}}
    refute_received {:replayed, _, %{type: :epoch, run: "stopped", epoch: 2}}
  end

  defp flush do
    receive do
      {:replayed, _, _} -> flush()
    after
      0 -> :ok
    end
  end
end
