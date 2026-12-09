defmodule TrainViz.Control do
  @moduledoc """
  Pause, resume and stop a training from outside of it, such as from the buttons of
  `TrainViz.Kino.Progress`.

  `TrainViz.Axon.attach/2` checks it on every iteration. A hand-written loop (a genetic
  algorithm, a perceptron) calls `check/1` itself:

      Enum.reduce_while(1..1000, population, fn g, pop ->
        if TrainViz.Control.check("evolution") == :stop do
          {:halt, pop}
        else
          {:cont, next_generation(pop)}
        end
      end)

  Runs are identified by the same name given to `run:` (or `nil`); `:big` and `"big"`
  are the same run.

  A training followed from another machine (`TrainViz.Remote`) gets the requests too.

  ## Changes

  Besides pausing and stopping, `change/2` asks a running training to change something
  (`TrainViz.Axon.attach/2` applies them between two steps):

    * `{:learning_rate, x}` — the learning rate becomes `x`; `{:learning_rate_by, f}`
      multiplies it by `f`. For an optimizer of `Polaris.Optimizers` built with a
      constant learning rate (not a schedule);
    * `:checkpoint` — keep the training's state now (see `TrainViz.Checkpoint`);
      `{:checkpoint, reason}` with the reason it is listed under (an atom or a string).

  (A training in Python also takes the experiments that `TrainViz.WhatIf.ask/3` sends
  it, and the changes it adopts from them.)

  A change asked before the training starts is not kept for it: the start of a run
  clears what was asked of the previous one.

  Each change is applied once, even when it reaches the training by two ways (a node and
  its recording's `.control` file), and each applied change goes out as a `:change`
  event, so the curves and the recording say when it happened.
  """

  @poll 100

  @doc """
  Asks the run to `:pause`, `:resume` (continue) or `:stop`: here, and in the trainings
  followed with `TrainViz.Remote`.
  """
  def request(run, action) when action in [:pause, :resume, :stop] do
    apply_request(run, action)
    TrainViz.Remote.relay(run, action)
  end

  @doc false
  # The request on this node only (what a relayed request does when it arrives).
  def apply_request(run, action) when action in [:pause, :resume, :stop] do
    state = if action == :resume, do: :run, else: action
    :persistent_term.put(key(run), state)
    :ok
  end

  def apply_request(run, {:change, id, change}) do
    changes = :persistent_term.get(changes_key(run), [])

    unless List.keymember?(changes, id, 0),
      do: :persistent_term.put(changes_key(run), changes ++ [{id, change}])

    :ok
  end

  @doc """
  Asks the run to change something while it trains (see "Changes" above): here, and in
  the trainings followed with `TrainViz.Remote`. Returns `:ok`; the change is applied at
  the next step of the run, if it is running.
  """
  def change(run, change) do
    check_change!(change)
    request = {:change, :crypto.strong_rand_bytes(8), change}
    apply_request(run, request)
    unless match?({:fork, _, _, _, _}, change), do: TrainViz.Remote.relay(run, request)
    :ok
  end

  @doc false
  def check_change!({:learning_rate, x}) when is_number(x) and x > 0, do: :ok
  def check_change!({:learning_rate_by, f}) when is_number(f) and f > 0, do: :ok
  def check_change!(:checkpoint), do: :ok
  def check_change!({:checkpoint, reason}) when is_binary(reason) or is_atom(reason), do: :ok

  def check_change!({:fork, pid, _ref, variants, at})
      when is_pid(pid) and is_list(variants) and (at == nil or is_integer(at)),
      do: :ok

  # Of TrainViz.WhatIf, to a training that branches itself (in Python).
  def check_change!({kind, %{ref: ref, change: change}})
      when kind in [:what_if, :adopt] and is_binary(ref) and is_map(change),
      do: :ok

  def check_change!(change),
    do:
      raise(
        ArgumentError,
        "a change is {:learning_rate, x}, {:learning_rate_by, factor} (positive numbers) " <>
          "or :checkpoint / {:checkpoint, reason}, got: #{inspect(change)}"
      )

  @doc false
  def take_changes(run) do
    taken = Process.get({__MODULE__, :taken, key(run)}, MapSet.new())

    new =
      for {id, change} <- :persistent_term.get(changes_key(run), []),
          id not in taken,
          do: {id, change}

    if new != [],
      do:
        Process.put({__MODULE__, :taken, key(run)}, Enum.into(Enum.map(new, &elem(&1, 0)), taken))

    Enum.map(new, &elem(&1, 1))
  end

  @doc "The requested state of a run: `:run`, `:pause` or `:stop`."
  def status(run), do: :persistent_term.get(key(run), :run)

  @doc """
  Clears any request (done when a run starts).

      iex> TrainViz.Control.request("doc_run", :pause)
      iex> TrainViz.Control.status("doc_run")
      :pause
      iex> TrainViz.Control.reset("doc_run")
      iex> TrainViz.Control.status("doc_run")
      :run
  """
  def reset(run) do
    :persistent_term.erase(key(run))
    :persistent_term.erase(changes_key(run))
    Process.delete({__MODULE__, :taken, key(run)})
    :ok
  end

  @doc """
  Called by the training loop: returns `:stop` if a stop was requested, `:continue`
  otherwise. While the run is paused, it blocks until it is resumed or stopped.
  """
  def check(run) do
    case status(run) do
      :run ->
        :continue

      :stop ->
        :stop

      :pause ->
        Process.sleep(@poll)
        check(run)
    end
  end

  defp key(run) when is_atom(run) and run != nil, do: {__MODULE__, Atom.to_string(run)}
  defp key(run), do: {__MODULE__, run}

  defp changes_key(run), do: {__MODULE__, :changes, elem(key(run), 1)}
end
