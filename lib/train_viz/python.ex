defmodule TrainViz.Python do
  @moduledoc """
  Trainings written in Python (PyTorch, Lightning, the Hugging Face Trainer), drawn by
  TrainViz's widgets.

  The Python side is the `train_viz` package in this library's `priv/python` (no
  dependencies; `pip install "git+https://github.com/RicardoSantos-99/train_viz#subdirectory=priv/python"`
  elsewhere). Its `train_viz.Run` emits the events of `TrainViz.Axon.attach/2`: a start,
  a step event every few steps, an epoch with its metrics, the end; and, with
  `run.examples`, how a classifier sees a fixed sample of examples each epoch, for
  `TrainViz.Kino.Examples.new/1`.

  ## Inside Livebook

  With a Python cell (Pythonx), the events come straight here:

      # an Elixir cell
      tv = TrainViz.Python.listen()
      TrainViz.Kino.Progress.new(run: "mlp")

      # a Python cell
      import train_viz
      run = train_viz.Run("mlp", pid=tv)
      run.start(epochs=5, steps_per_epoch=len(loader), optimizer=optimizer)
      for epoch in range(5):
          for x, y in loader:
              ...
              if not run.step(loss=loss):
                  break
          run.epoch(validation_loss=val_loss)
      run.done()

  `listen/1` adds `priv/python` to Python's `sys.path`, so `import train_viz` needs no
  install. Each event is sent with Pythonx's `send_tagged_object`, as the bytes of the
  recording format, and emitted here as a TrainViz event: every widget, a recording
  (`TrainViz.record/2`), the terminal see a Python run as any other. Pause, Stop and the
  learning rate of `TrainViz.Kino.Progress` (or `TrainViz.Control`) go back: this
  process writes them into the run (Python waits while paused, `step` returns False once
  stopped, the optimizer's `param_groups` take the new rate).

  ## Outside Livebook

  On a machine of its own, the run writes a recording, which a notebook follows like any
  other (`TrainViz.Remote.tail/2`), Pause and Stop going back through `<path>.control`:

      run = train_viz.Run("mlp", path="/shared/runs/mlp.tvr")

  `train_viz.lightning.TrainVizCallback` and `train_viz.hf.TrainVizCallback` do it for
  Lightning and the Hugging Face Trainer; see `guides/from_python.md`.

  The weights stay in Python (the widgets that predict or look inside a model need an
  Axon model).
  """

  use GenServer

  @compile {:no_warn_undefined, Pythonx}
  @poll 100

  # The atoms of the events the Python package writes. Decoding is safe (a Python run
  # cannot make atoms here), so they must exist before the first event: they do once
  # this module is loaded, which a script may not have done for the modules using them.
  @atoms ~w(start step epoch done change type run epochs iterations learning_rate
            hyperparams status completed halted failed value previous reason error
            checkpoint nan infinity neg_infinity examples index label p margin predicted
            confidence forked_from what_if experiment role seed seeds variant treatment
            placebo fork variants branchable asked adopt decide spike median ratio window
            flight explained findings source key wait id level title detail hint row share
            norm target prediction input n median_loss layers name)a

  @doc false
  def atoms, do: @atoms

  @doc """
  Starts the process that receives the events of Python runs (`train_viz.Run(...,
  pid=...)`), and returns its pid. Options:

    * `:id` — a second `listen/1` with the same id (default `:train_viz_python`)
      replaces the first (a cell evaluated again);
    * `:path` — add `priv/python` to Python's `sys.path` (default `true`, when Pythonx
      is loaded).
  """
  def listen(opts \\ []) do
    TrainViz.Args.options!(opts, [:id, :path], "TrainViz.Python.listen/1")
    id = Keyword.get(opts, :id, :train_viz_python)
    stop(id)
    if Keyword.get(opts, :path, true) and Code.ensure_loaded?(Pythonx), do: add_path()
    {:ok, pid} = GenServer.start(__MODULE__, id, name: name(id))
    pid
  end

  @doc "Stops the listener with this id (or pid)."
  def stop(id_or_pid \\ :train_viz_python)
  def stop(pid) when is_pid(pid), do: GenServer.stop(pid)

  def stop(id) do
    case GenServer.whereis(name(id)) do
      nil -> :ok
      pid -> GenServer.stop(pid)
    end
  end

  @doc "Where the `train_viz` Python package is."
  def path, do: Application.app_dir(:train_viz, "priv/python")

  defp name(id), do: {:global, {__MODULE__, id}}

  defp add_path do
    Pythonx.eval(
      """
      import sys
      p = p.decode("utf-8")
      if p not in sys.path:
          sys.path.insert(0, p)
      """,
      %{"p" => path()}
    )

    :ok
  rescue
    e ->
      reraise ArgumentError,
              "TrainViz.Python.listen/1 could not reach Python (#{Exception.message(e)}): " <>
                "start it first (Pythonx.uv_init/1, or a Python cell), or give path: false",
              __STACKTRACE__
  end

  ## Server

  @impl true
  def init(id), do: {:ok, %{id: id, boxes: %{}, polling: false}}

  @impl true
  def handle_info({:train_viz, object}, state) do
    {:noreply, event(state, object)}
  end

  # The object of a run that this process writes its requests into (sent by Python
  # before the run's start event).
  def handle_info({:train_viz_control, box}, state) do
    run = Pythonx.decode(eval(box, "box.run", %{}))
    state = put_in(state.boxes[to_string(run)], %{box: box, sent: :run})
    {:noreply, poll_soon(state)}
  rescue
    # Not a box of the train_viz package (Pythonx.Error, which may not be compiled here).
    _ -> {:noreply, state}
  end

  def handle_info(:poll, state) do
    boxes =
      Enum.reduce(state.boxes, %{}, fn {run, b}, acc ->
        case push(run, b) do
          nil -> acc
          b -> Map.put(acc, run, b)
        end
      end)

    state = %{state | boxes: boxes, polling: false}
    {:noreply, if(boxes == %{}, do: state, else: poll_soon(state))}
  end

  def handle_info(_other, state), do: {:noreply, state}

  defp event(state, object) do
    case decode(object) do
      {_t, measurements, %{type: type, run: run} = meta} when is_map(measurements) ->
        if type == :start, do: TrainViz.Control.reset(run)
        # The handlers have decided on it (TrainViz.Diagnosis: the end of an epoch, a
        # loss spike).
        TrainViz.emit(measurements, meta)

        cond do
          type == :done -> %{state | boxes: Map.delete(state.boxes, to_string(run))}
          is_integer(meta[:decide]) -> decided(state, to_string(run), meta.decide)
          true -> state
        end

      _ ->
        state
    end
  end

  defp decode(object) do
    data = if is_binary(object), do: object, else: Pythonx.decode(object)
    # Only atoms TrainViz knows: a Python run cannot make new ones here.
    :erlang.binary_to_term(data, [:safe])
  rescue
    _ -> nil
  end

  # The training waits until the events it numbers (`decide`: the end of an epoch, a
  # loss spike) are decided (train_viz's Run): the requests made meanwhile (a
  # breakpoint's pause, an experiment) go with the answer.
  defp decided(state, run, decided) do
    case state.boxes[run] do
      nil ->
        state

      b ->
        case push(run, b, decided) do
          nil -> %{state | boxes: Map.delete(state.boxes, run)}
          b -> put_in(state.boxes[run], b)
        end
    end
  end

  defp push(run, %{box: box, sent: sent} = b, decided \\ nil) do
    status = TrainViz.Control.status(run)
    changes = TrainViz.Control.take_changes(run)

    if status != sent or changes != [] or decided != nil do
      eval(box, "box.push(status, changes, decided)", %{
        "status" => status,
        "changes" => changes,
        "decided" => decided
      })
    end

    %{b | sent: status}
  rescue
    # The run's Python objects are gone (the evaluation ended): forget it.
    _ -> nil
  end

  defp eval(box, code, globals) do
    {result, _} = Pythonx.eval(code, Map.put(globals, "box", box))
    result
  end

  defp poll_soon(%{polling: true} = state), do: state

  defp poll_soon(state) do
    Process.send_after(self(), :poll, @poll)
    %{state | polling: true}
  end
end
