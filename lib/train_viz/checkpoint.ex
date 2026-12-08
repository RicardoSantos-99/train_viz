defmodule TrainViz.Checkpoint do
  @moduledoc """
  The state of a training kept at an epoch: its weights and its optimizer's state, to
  use the model as it was then, or to train on from there.

      loop |> TrainViz.Axon.attach(run: "adam", checkpoint: [best: "validation_loss"])

  With `:checkpoint`, `TrainViz.Axon.attach/2` emits a `:checkpoint` event (see the
  options below), and a recording (`TrainViz.record/2`, or `record:`) keeps it:

      TrainViz.Checkpoint.list("runs/adam.tvr")
      #=> [%{epoch: 3, reason: :best, metric: {"validation_loss", 0.41}}, ...]

      best = TrainViz.Checkpoint.load("runs/adam.tvr", epoch: :best)
      Axon.predict(model, TrainViz.Checkpoint.model_state(best), x)

      # train on from there: the loop as built before, then the remaining epochs
      loop |> TrainViz.Checkpoint.resume(best) |> Axon.Loop.run(data, %{}, epochs: 20)

  A checkpoint holds the whole step state of the loop (for an Adam optimizer, about
  three times the size of the weights), so `best:` keeps one each time the metric
  improves: early in a training that is almost every epoch. Record with `params: false`
  to keep the weights of the other epochs out of the file.

  ## Options of `TrainViz.Axon.attach/2`

  `checkpoint: true` keeps the best epoch by the validation loss (by the loss without
  validation); `checkpoint: [best: metric, every: n]` by any metric of the epoch events
  (`"validation_accuracy"` is higher-better, as `TrainViz.better?/3` says), and every
  `n` epochs. `TrainViz.Control.change(run, :checkpoint)` (or the button of
  `TrainViz.Kino.Progress`) keeps one at once, and `TrainViz.Kino.Diagnosis` can keep one
  when a finding appears (its `:on` option).
  """

  @doc false
  # The checkpoint of a loop state: what an event carries, copied off the device.
  def snapshot(state) do
    %{
      epoch: state.epoch,
      iteration: state.iteration,
      max_iteration: state.max_iteration,
      max_epoch: state.max_epoch,
      step_state: copy(state.step_state)
    }
  end

  @doc false
  def copy(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)

  def copy(%{__struct__: _} = s) do
    if Nx.Container.impl_for(s),
      do: Nx.Defn.Composite.traverse(s, &copy/1),
      else: s
  end

  def copy(%{} = m), do: Map.new(m, fn {k, v} -> {k, copy(v)} end)
  def copy(t) when is_tuple(t), do: t |> Tuple.to_list() |> Enum.map(&copy/1) |> List.to_tuple()
  def copy(v), do: v

  @doc """
  The checkpoints of a recording (its last run, or `run:`), oldest first, without their
  state: `%{epoch, reason, metric}`, `reason` being `:best`, `:every`, `:requested` or a
  finding's id, and `metric` the `{name, value}` it was judged by.
  """
  def list(path, opts \\ []) do
    path
    |> events(opts)
    |> Enum.map(&Map.drop(&1, [:state]))
  end

  @doc """
  A checkpoint of a recording, with its state: `epoch: :best` (default; the last kept
  for being the best), `:last`, or an epoch number. Options: `:run`. Raises when there
  is none.
  """
  def load(path, opts \\ []) do
    TrainViz.Args.options!(opts, ~w(epoch run)a, "TrainViz.Checkpoint.load/2")
    all = events(path, opts)
    wanted = Keyword.get(opts, :epoch, :best)

    found =
      case wanted do
        :best ->
          all |> Enum.filter(&(&1.reason == :best)) |> List.last()

        :last ->
          List.last(all)

        e when is_integer(e) ->
          all |> Enum.filter(&(&1.epoch == e)) |> List.last()

        other ->
          raise ArgumentError, "epoch: must be :best, :last or an integer, got: #{inspect(other)}"
      end

    if found do
      found
    else
      have =
        case all do
          [] -> " (it has none: attach with checkpoint: to keep some)"
          _ -> " (it has epochs #{all |> Enum.map(& &1.epoch) |> Enum.uniq() |> Enum.join(", ")})"
        end

      raise ArgumentError, "no checkpoint #{describe(wanted)} in #{path}#{have}"
    end
  end

  defp describe(:best), do: "kept for being the best"
  defp describe(:last), do: "at all"
  defp describe(e), do: "at epoch #{e}"

  defp events(path, opts) do
    run = TrainViz.Report.resolve(path, opts[:run])

    run.path
    |> TrainViz.Recorder.stream(session: run.session)
    # A follower that dropped the weights (`TrainViz.Remote`, `params: false`) records
    # the event without its state: not a checkpoint to load.
    |> Stream.filter(fn {_, _, meta} ->
      Map.get(meta, :type) == :checkpoint and Map.get(meta, :run) == run.name and
        is_map(Map.get(meta, :checkpoint))
    end)
    |> Enum.map(fn {_, _, meta} ->
      %{
        epoch: meta.epoch,
        reason: meta.reason,
        metric: Map.get(meta, :metric),
        state: meta.checkpoint
      }
    end)
  end

  @doc "The model state of a checkpoint, for `Axon.predict/4` or a new loop."
  def model_state(%{state: %{step_state: %{model_state: ms}}}), do: ms
  def model_state(%{step_state: %{model_state: ms}}), do: ms

  if Code.ensure_loaded?(Axon.Loop.State) do
    @doc """
    The loop (built as the one that was checkpointed: same model, loss and optimizer)
    set to train on from the epoch after the checkpoint's, with its weights and its
    optimizer's state. Then `Axon.Loop.run(loop, data, %{}, epochs: n)` trains `n` more
    epochs.

    The optimizers of `Polaris.Optimizers` keep their learning rate in their state: it
    goes on at the checkpoint's, whatever the loop was built with. Change it with
    `TrainViz.Control.change/2` once it runs (or start a `TrainViz.Fork` branch, which
    takes the learning rate of its own loop).

    A checkpoint kept during an epoch (on request, or by a finding) resumes at the start
    of the next epoch, with the weights of the step it was kept at.
    """
    def resume(%Axon.Loop{} = loop, %{state: snapshot}), do: resume(loop, snapshot)

    def resume(%Axon.Loop{} = loop, %{step_state: _} = snapshot),
      do: Axon.Loop.from_state(loop, state(snapshot))

    @doc false
    # The loop state to start from: the epoch after the snapshot's.
    def state(snapshot) do
      %Axon.Loop.State{
        epoch: snapshot.epoch + 1,
        iteration: 0,
        max_iteration: Map.get(snapshot, :max_iteration, -1),
        step_state: snapshot.step_state,
        metrics: %{},
        times: %{}
      }
    end
  end
end
