defmodule TrainViz.PythonTest do
  use ExUnit.Case, async: false

  @moduletag :python
  @moduletag :tmp_dir

  import Kino.Test, only: [connect: 1, configure_livebook_bridge: 1]

  alias TrainViz.{Control, Python, Remote}

  setup :configure_livebook_bridge

  # A training in Python, writing a recording: steps until stopped (or 400 of them).
  @training """
  import sys, time
  sys.path.insert(0, sys.argv[1])
  import train_viz

  class Optimizer:
      param_groups = [{"lr": 0.01}]

  run = train_viz.Run("py", path=sys.argv[2], every=2, hyperparams={"layers": 2}, git=False)
  run.start(epochs=4, steps_per_epoch=50, optimizer=Optimizer())
  stop = False
  for epoch in range(4):
      for step in range(50):
          time.sleep(0.01)
          if not run.step(loss=1.0 / (epoch * 50 + step + 1)):
              stop = True
              break
      run.epoch(val_loss=0.5 / (epoch + 1))
      if stop:
          break
  run.done()
  print(Optimizer.param_groups[0]["lr"])
  """

  defp python(args) do
    exe = Application.fetch_env!(:train_viz, :python)
    System.cmd(exe, args, stderr_to_stdout: true)
  end

  setup do
    test = self()
    TrainViz.listen(:python_test, fn m, meta -> send(test, {:event, m, meta}) end)
    on_exit(fn -> TrainViz.stop(:python_test) end)
    :ok
  end

  test "a recording written in Python, followed here; its Stop and learning rate go back",
       %{tmp_dir: dir} do
    path = Path.join(dir, "py.tvr")
    script = Path.join(dir, "train.py")
    File.write!(script, @training)
    task = Task.async(fn -> python([script, Python.path(), path]) end)

    tail = Remote.tail(path, poll: 30, id: :python_tail, from: :start)
    assert_receive {:event, _, %{type: :start, run: "py", remote: _} = start}, 10_000
    assert start.epochs == 4 and start.iterations == 50 and start.learning_rate == 0.01
    assert start.hyperparams == %{"layers" => 2}

    assert_receive {:event, %{"loss" => loss}, %{type: :step, run: "py", step: 2}}, 5000
    assert_in_delta loss, 0.75, 1.0e-9
    assert_receive {:event, m, %{type: :epoch, run: "py", epoch: 0}}, 10_000
    assert m["validation_loss"] == 0.5 and is_float(m["loss"])

    Control.change("py", {:learning_rate_by, 0.5})
    assert_receive {:event, _, %{type: :change, change: :learning_rate, value: 0.005}}, 5000
    Control.request("py", :stop)

    assert {out, 0} = Task.await(task, 20_000)
    assert String.trim(out) == "0.005"
    assert_receive {:event, _, %{type: :done, run: "py", status: :halted}}, 5000
    Remote.stop(tail)

    # Read back as any recording.
    [run] = TrainViz.Runs.list(dir)
    assert run.name == "py" and run.status == :halted and run.epochs >= 1
    assert %DateTime{} = run.started_at
    assert run.versions["python"] =~ ~r/^3\./
    assert :changes in run.has
    assert TrainViz.Report.html(path) =~ "tv-report"
    Control.reset("py")
  end

  # The examples of a training seen from Python: 6 of them, 3 classes, 5 epochs. Example
  # 0 is learned at once; 1 late; 2 is forgotten; 3 never learned; 4 always predicted as
  # another class with confidence (a wrong label); 5 is given as logits.
  @examples """
  import sys, json
  sys.path.insert(0, sys.argv[1])
  import train_viz

  run = train_viz.Run("pyex", path=sys.argv[2], git=False)
  run.start(epochs=5)
  tables = json.loads(sys.argv[3])
  for epoch, probs in enumerate(tables):
      run.examples([0, 1, 2, 1, [0, 0, 1], 2], probs=probs, index=[10, 11, 12, 13, 14, 15])
      run.epoch(loss=1.0 / (epoch + 1))
  run.done()
  """

  test "examples seen from Python are sorted as those predicted here", %{tmp_dir: dir} do
    path = Path.join(dir, "ex.tvr")
    script = Path.join(dir, "examples.py")
    File.write!(script, @examples)

    # One table of probabilities per epoch: rows are examples, columns classes.
    tables =
      for e <- 0..4 do
        late = if e >= 3, do: [0.1, 0.8, 0.1], else: [0.6, 0.3, 0.1]
        forgotten = if e < 3, do: [0.1, 0.1, 0.8], else: [0.7, 0.2, 0.1]

        [
          [0.9, 0.05, 0.05],
          late,
          forgotten,
          [0.4, 0.25, 0.35],
          [0.85, 0.1, 0.05],
          [0.2, 0.3, 0.5]
        ]
      end

    assert {_, 0} = python([script, Python.path(), path, inspect(tables, limit: :infinity)])

    tracker = TrainViz.Examples.track(run: "pyex", id: :python_examples)
    widget = TrainViz.Kino.Examples.new(run: "pyex", id: :python_examples_widget)
    TrainViz.replay(path)

    result = TrainViz.Examples.result(tracker)
    by_index = Map.new(result.examples, &{&1.index, &1})
    assert by_index[10].category == :easy
    assert by_index[11].category == :learned and by_index[11].learned_at == 3
    assert by_index[12].category == :forgotten
    assert by_index[13].category == :never_learned
    assert by_index[14].category == :mislabeled
    assert result.epochs == [0, 1, 2, 3, 4]

    # The same as predicting them here.
    labels = [0, 1, 2, 1, 2, 2]

    here =
      tables
      |> Enum.with_index()
      |> Enum.map(fn {t, e} ->
        TrainViz.Examples.observe(Nx.tensor(t), labels) |> Map.put(:epoch, e)
      end)
      |> TrainViz.Examples.analyze(labels, [10, 11, 12, 13, 14, 15])

    for {a, b} <- Enum.zip(result.examples, here.examples) do
      assert a.category == b.category and a.forgets == b.forgets
      assert_in_delta a.aum, b.aum, 1.0e-5
    end

    Process.sleep(400)
    assert %{n: 6, indices: [10 | _], labels: ^labels, stats: %{epochs: 5}} = connect(widget)

    TrainViz.Examples.stop(tracker)
    TrainViz.stop(:python_examples_widget)
  end

  test "the listener emits what Python sends, and forgets a run once done" do
    pid = Python.listen(id: :python_listen, path: false)

    send(
      pid,
      {:train_viz, :erlang.term_to_binary({0, %{}, %{type: :start, run: "lst", epochs: 2}})}
    )

    assert_receive {:event, _, %{type: :start, run: "lst"}}, 1000

    # As the Python package writes it.
    {data, 0} =
      python([
        "-c",
        """
        import sys; sys.path.insert(0, sys.argv[1])
        from train_viz.etf import encode, Atom as A
        sys.stdout.write(encode((5, {"loss": 0.5}, {A("type"): A("step"), A("run"): "lst", A("step"): 1, A("epoch"): 0})).hex())
        """,
        Python.path()
      ])

    send(pid, {:train_viz, Base.decode16!(data, case: :lower)})
    assert_receive {:event, %{"loss" => 0.5}, %{type: :step, run: "lst", step: 1}}, 1000

    # Not an event, or an atom this node does not have: passed over.
    send(pid, {:train_viz, "junk"})

    unknown =
      <<131, 104, 3, 97, 0, 116, 0, 0, 0, 0, 116, 0, 0, 0, 1, 119, 4, "type", 119, 9,
        "zz_unseen">>

    send(pid, {:train_viz, unknown})
    send(pid, {:train_viz, :erlang.term_to_binary({9, %{}, %{type: :done, run: "lst"}})})
    assert_receive {:event, _, %{type: :done, run: "lst"}}, 1000
    refute_received {:event, _, %{type: :zz_unseen}}

    assert Process.alive?(pid)
    Python.stop(:python_listen)
    refute Process.alive?(pid)
    assert_raise ArgumentError, ~r/unknown option/, fn -> Python.listen(colour: 1) end
  end
end
