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

  Runs are identified by the same name given to `run:` (or `nil`).
  """

  @poll 100

  @doc "Asks the run to `:pause`, `:resume` (continue) or `:stop`."
  def request(run, action) when action in [:pause, :resume, :stop] do
    state = if action == :resume, do: :run, else: action
    :persistent_term.put(key(run), state)
    :ok
  end

  @doc "The requested state of a run: `:run`, `:pause` or `:stop`."
  def status(run), do: :persistent_term.get(key(run), :run)

  @doc "Clears any request (done when a run starts)."
  def reset(run) do
    :persistent_term.erase(key(run))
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

  defp key(run), do: {__MODULE__, run}
end
