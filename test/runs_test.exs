defmodule Tycho.RunsTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.{Recorder, Run, Runs}

  @moduletag :tmp_dir

  setup :configure_livebook_bridge

  # A run the way the Axon adapter emits it, by hand.
  defp emit_run(name, losses, opts) do
    hyper = Keyword.get(opts, :hyperparams, %{})

    params = %{
      "dense_0" => %{"kernel" => Nx.iota({3, 2}, type: :f32), "bias" => Nx.tensor([0.0, 0.0])}
    }

    base = %{run: name, hyperparams: hyper}
    Tycho.emit(%{}, Map.merge(base, %{type: :start, epochs: length(losses), params: params}))

    for {loss, e} <- Enum.with_index(losses) do
      Tycho.emit(%{"loss" => loss}, Map.merge(base, %{type: :step, step: e * 10 + 5}))

      Tycho.emit(
        %{"loss" => loss, "validation_loss" => loss + 0.1, "accuracy" => 1 - loss},
        Map.merge(base, %{
          type: :epoch,
          epoch: e,
          params: params,
          timing: %{steps: 1, compute: 0.08, data: 0.01, overhead: 0.01, seconds: 0.1}
        })
      )
    end

    if status = Keyword.get(opts, :done, :completed) do
      Tycho.emit(
        %{},
        Map.merge(base, %{type: :done, status: status, epoch: length(losses) - 1})
      )
    end
  end

  test "a recording carries what describes the run, and a summary", %{tmp_dir: dir} do
    path = Path.join(dir, "a.tycho")
    x = Nx.iota({10, 3}, type: :f32)

    Tycho.record(path,
      run: "adam",
      params: false,
      hyperparams: [batch: 32],
      note: "first try",
      tags: [:baseline],
      data: {x, Nx.iota({10})},
      model: Tycho.Topology.new(3, [{2, :tanh}])
    )

    emit_run("adam", [0.9, 0.5, 0.6], hyperparams: %{lr: 0.01})
    Process.sleep(50)

    assert [%Run{} = run] = Runs.list(dir)
    assert run.name == "adam" and run.status == :completed
    assert run.epochs == 3 and run.epochs_planned == 3 and run.steps == 25
    assert run.hyperparams == %{batch: 32, lr: 0.01}
    assert run.note == "first try" and run.tags == ["baseline"]
    assert run.metrics["loss"] == 0.6
    assert run.best["loss"] == {0.5, 1}
    assert run.best["accuracy"] == {0.5, 1}
    assert [%{epoch: 0, metrics: %{"loss" => 0.9}} | _] = run.history
    # The weights were left out of the file, but their count was kept.
    assert run.params == 8
    # So the run cannot be opened in the widgets that need them.
    assert :timing in run.has and :validation in run.has
    refute :params in run.has
    assert run.data.shapes == [{10, 3}, {10}]
    assert run.data.fingerprint == elem(Tycho.Selection.link(x, []), 1)
    assert run.topology.layers == [%{name: "dense_0", units: 2, activation: "tanh"}]
    assert run.backend =~ "BinaryBackend"
    assert is_binary(run.versions.nx) and run.versions.elixir == System.version()
    assert %DateTime{} = run.started_at
    assert run.duration_ms >= 0
    refute Enum.any?(Recorder.read(path), &Map.has_key?(&1.metadata, :params))
  end

  test "status: stopped, running, interrupted, halted", %{tmp_dir: dir} do
    # Stopped before the training ended: a summary, no :done.
    rec = Tycho.record(Path.join(dir, "stopped.tycho"), run: "s", until: :stop, git: false)
    emit_run("s", [0.5], done: nil)
    Recorder.stop(rec)

    # Still recording.
    running = Tycho.record(Path.join(dir, "running.tycho"), run: "r", git: false)
    emit_run("r", [0.5], done: nil)

    # The recorder died without writing its summary.
    dead = Tycho.record(Path.join(dir, "dead.tycho"), run: "d", git: false)
    emit_run("d", [0.5, 0.4], done: nil)
    :sys.get_state(dead)
    Process.exit(dead, :kill)
    Tycho.stop({Recorder, Path.expand(Path.join(dir, "dead.tycho"))})

    Tycho.record(Path.join(dir, "halted.tycho"), run: "h", git: false)
    emit_run("h", [0.5], done: :halted)
    :sys.get_state(running)

    statuses = dir |> Runs.list() |> Map.new(&{&1.name, &1.status})
    assert statuses == %{"s" => :stopped, "r" => :running, "d" => :interrupted, "h" => :halted}

    # Without a summary, the history comes from the events.
    assert [%Run{epochs: 2, metrics: %{"loss" => 0.4}}] = Runs.list(dir, name: "d")
    Recorder.stop(running)
  end

  test "a training that was stopped halfway, and the next one", %{tmp_dir: dir} do
    # By hand, as Tycho.Axon.attach/2 does: one recorder per training.
    begin = fn -> Tycho.Recorder.begin({dir, [git: false]}, "adam", %{}) end

    epochs = fn n ->
      Tycho.emit(%{}, %{type: :start, run: "adam", epochs: 5})

      for e <- 0..(n - 1),
          do: Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: e, run: "adam"})
    end

    listed = fn -> for r <- Enum.reverse(Runs.list(dir)), do: {r.status, r.epochs} end

    gone = fn pid ->
      with ref = Process.monitor(pid), do: assert_receive({:DOWN, ^ref, _, _, _})
    end

    # The cell was interrupted: its process is gone.
    {pid, _} = spawn_monitor(fn -> begin.() && epochs.(3) && Process.sleep(:infinity) end)
    Process.sleep(50)
    assert listed.() == [{:running, 3}]
    Process.exit(pid, :kill)
    gone.(pid)
    Process.sleep(50)
    assert listed.() == [{:interrupted, 3}]

    # It raised, in a process that lives on (a notebook's, IEx): known when it starts over.
    raised = begin.()
    epochs.(2)
    new = begin.()
    epochs.(5)
    gone.(raised)

    # Another one with the same name at the same time is not mixed in either.
    Task.await(Task.async(fn -> epochs.(4) end))
    Tycho.emit(%{}, %{type: :done, run: "adam", epoch: 4})
    gone.(new)
    assert listed.() == [{:interrupted, 3}, {:interrupted, 2}, {:completed, 5}]
  end

  test "trained again into the same recording, what counts is the last time", %{tmp_dir: dir} do
    path = Path.join(dir, "same.tycho")
    rec = Tycho.record(path, until: :stop, git: false)

    train = fn lr, from, to ->
      meta = %{run: "a", hyperparams: %{lr: lr}}
      Tycho.emit(%{}, Map.merge(meta, %{type: :start, epoch: from, epochs: to}))

      for e <- from..(to - 1) do
        Tycho.emit(%{"loss" => lr}, Map.merge(meta, %{type: :step, step: e + 1, epoch: e}))
        Tycho.emit(%{"loss" => lr}, Map.merge(meta, %{type: :epoch, epoch: e}))
      end
    end

    seen = fn ->
      :sys.get_state(rec)
      [run] = Runs.list(path)
      {Enum.map(run.history, &{&1.epoch, &1.metrics["loss"]}), run.hyperparams.lr, run.steps}
    end

    train.(0.1, 0, 4)
    train.(0.2, 0, 2)
    assert seen.() == {[{0, 0.2}, {1, 0.2}], 0.2, 2}

    # One that goes on from where it was adds to it.
    train.(0.3, 2, 3)
    assert {[{0, 0.2}, {1, 0.2}, {2, 0.3}], _, 3} = seen.()
    Tycho.Recorder.stop(rec)
    assert {[{0, 0.2}, {1, 0.2}, {2, 0.3}], _, 3} = seen_after(path)
    page = Tycho.Report.html(path, analyses: [])
    assert page =~ ~s("steps":{"loss":[[1,0.2],[2,0.2],[3,0.3]]})
  end

  defp seen_after(path) do
    [run] = Runs.list(path)
    {Enum.map(run.history, &{&1.epoch, &1.metrics["loss"]}), run.hyperparams.lr, run.steps}
  end

  test "recordings of format 1 (TrainViz, .tvr) are listed from their events", %{tmp_dir: dir} do
    # Tycho was named TrainViz before: its recordings, their tags and their .tvr files.
    File.mkdir_p!(Path.join(dir, "old"))
    path = Path.join([dir, "old", "old.tvr"])

    frames = [
      {:train_viz_recording, 1,
       %{started_at: ~U[2026-01-02 03:04:05Z], run: "old", topology: nil}},
      {5, %{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: "old"}},
      {9, %{"loss" => 0.5}, %{type: :epoch, epoch: 1, run: "old"}},
      {10, %{}, %{type: :done, run: "old", status: :completed}}
    ]

    File.write!(
      path,
      for(f <- frames, data = :erlang.term_to_binary(f), do: [<<byte_size(data)::32>>, data])
    )

    assert [%Run{name: "old", status: :completed, epochs: 2, duration_ms: 10} = run] =
             Runs.list(dir)

    assert Recorder.decode(:erlang.term_to_binary({:train_viz_summary, "s", %{}})) ==
             {:summary, "s", %{}}

    assert Recorder.decode(:erlang.term_to_binary({:train_viz_annotation, {"s", "r"}, %{}})) ==
             {:annotation, {"s", "r"}, %{}}

    assert run.started_at == ~U[2026-01-02 03:04:05Z] and run.best["loss"] == {0.5, 1}

    # Annotations work on them too.
    Runs.annotate(run, note: "from before")
    assert [%Run{note: "from before"}] = Runs.list(path)
  end

  test "filters, differences, annotations and replaying one run", %{tmp_dir: dir} do
    path = Path.join(dir, "many.tycho")

    for {name, lr, opt} <- [{"a", 0.1, :adam}, {"b", 0.01, :adam}, {"c", 0.1, :sgd}] do
      Tycho.record(path,
        run: name,
        params: false,
        git: false,
        tags: if(name == "c", do: ["odd"], else: [])
      )

      emit_run(name, [0.5, 0.3], hyperparams: %{lr: lr, optimizer: opt})
      Process.sleep(5)
    end

    Process.sleep(50)
    runs = Runs.list(dir)
    assert Enum.map(runs, & &1.name) == ["c", "b", "a"]
    assert Enum.map(Runs.list(dir, hyperparams: [optimizer: "adam"]), & &1.name) == ["b", "a"]
    assert Enum.map(Runs.list(dir, hyperparams: [lr: 0.1, optimizer: :sgd]), & &1.name) == ["c"]
    assert Enum.map(Runs.list(dir, tag: "odd"), & &1.name) == ["c"]
    assert Enum.map(Runs.list(dir, name: ~r/^[ab]$/), & &1.name) == ["b", "a"]
    assert Enum.map(Runs.list(dir, where: &(&1.hyperparams.lr < 0.05)), & &1.name) == ["b"]

    assert Runs.differences(runs) == %{
             "lr" => [0.1, 0.01, 0.1],
             "optimizer" => [:sgd, :adam, :adam]
           }

    b = Enum.find(runs, &(&1.name == "b"))
    b = Runs.annotate(b, note: "keep", tags: ["best", "best"])
    b = Runs.annotate(b, artifact: {:checkpoint, "ckpt/b.nx"})
    assert b.tags == ["best"] and b.artifacts == [%{kind: :checkpoint, path: "ckpt/b.nx"}]
    assert [%Run{name: "b", note: "keep", artifacts: [_]}] = Runs.list(dir, tag: "best")
    Runs.annotate(b, note: nil)
    assert [%Run{note: nil}] = Runs.list(dir, tag: "best")

    # Only that run's session is replayed, under another name.
    me = self()
    Tycho.listen(:runs_test, fn m, meta -> send(me, {:replayed, m, meta}) end)
    assert Runs.replay(b, as: "b again") == length(Runs.events(b))
    assert_received {:replayed, _, %{run: "b again", type: :start}}
    refute_received {:replayed, _, %{run: "a"}}
    Tycho.stop(:runs_test)
  end

  test "the Axon adapter records each run by itself", %{tmp_dir: dir} do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [0.3, 0.3], [-0.2, 0.1]])
    y = Nx.tensor([[1.0], [0.0], [1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    for lr <- [0.1, 0.5] do
      model
      |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.sgd(learning_rate: lr),
        log: 0,
        seed: 0
      )
      |> Tycho.Axon.attach(
        run: "sgd #{lr}",
        hyperparams: [lr: lr],
        model: model,
        record: [path: Path.join(dir, "runs"), tags: ["auto"], params: false]
      )
      |> Tycho.Axon.run([{x, y}], Axon.ModelState.empty(), epochs: 2)
    end

    Process.sleep(50)
    assert length(Path.wildcard(Path.join(dir, "runs/sgd-0.*.tycho"))) == 2
    runs = Runs.list(Path.join(dir, "runs"))
    assert Enum.map(runs, & &1.name) |> Enum.sort() == ["sgd 0.1", "sgd 0.5"]

    for run <- runs do
      assert run.status == :completed and run.epochs == 2 and run.tags == ["auto"]
      assert run.topology.layers == [%{name: "dense_0", units: 1, activation: "sigmoid"}]
      assert run.params == 3
    end

    assert_raise ArgumentError, ~r/record: needs a :path/, fn ->
      Tycho.Axon.attach(Axon.Loop.trainer(model, :mean_squared_error, :sgd, seed: 0),
        record: [note: "x"]
      )
    end
  end

  test "the widget lists, annotates and opens runs", %{tmp_dir: dir} do
    path = Path.join(dir, "w.tycho")
    Tycho.record(path, run: "w", git: false)
    emit_run("w", [0.5, 0.25], hyperparams: %{lr: 0.1})
    Tycho.record(path, run: "v", git: false, params: false)
    emit_run("v", [0.6, 0.35], hyperparams: %{lr: 0.2})
    Process.sleep(50)

    layout = Tycho.Kino.Runs.new(dir, id: :runs_widget)
    %Kino.Layout{items: [widget, _frame]} = layout
    %{runs: [v, w], differences: ["lr"]} = connect(widget)

    assert v.name == "v" and
             w.history == [
               [0, %{"loss" => 0.5, "validation_loss" => 0.6, "accuracy" => 0.5}],
               [1, %{"loss" => 0.25, "validation_loss" => 0.35, "accuracy" => 0.75}]
             ]

    assert "histograms" in w.analyses and "health" in w.analyses and "performance" in w.analyses
    refute "histograms" in v.analyses

    push_event(widget, "annotate", %{"key" => w.key, "note" => " good ", "tags" => "a, b,"})
    assert_broadcast_event(widget, "runs", %{runs: [_, %{note: "good", tags: ["a", "b"]}]})

    # Opening a run replays it into widgets listening under its replay name.
    me = self()
    [run] = Runs.list(dir, name: "w")
    as = Tycho.Kino.Runs.replay_name(run)
    Tycho.listen(:runs_widget_test, fn _, meta -> send(me, {:got, meta.type}) end, run: as)
    push_event(widget, "open", %{"key" => w.key})
    assert_receive {:got, :done}, 2000

    handlers = for %{id: id} <- :telemetry.list_handlers(Tycho.event()), do: id
    assert {{:runs_widget, :curves}, {:run, as}} in handlers
    assert {{:runs_widget, :histograms}, {:run, as}} in handlers
    Tycho.stop(:runs_widget_test)

    push_event(widget, "refresh", %{})
    assert_broadcast_event(widget, "runs", %{runs: [_, _]})
  end

  test "Compare follows only the runs it is given" do
    Tycho.Kino.Compare.new(runs: ["mine"], metrics: ["loss"], id: :compare_only)
    # Nothing to assert on the chart from here; it must simply ignore other runs.
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, step: 1, run: "other"})
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, step: 1, run: "mine"})
    Tycho.stop(:compare_only)
  end
end
