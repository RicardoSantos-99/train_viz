defmodule TrainViz.PythonTest do
  use ExUnit.Case, async: false

  @moduletag :python
  @moduletag :tmp_dir

  alias TrainViz.{Control, Python, Remote}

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
