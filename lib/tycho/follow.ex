defmodule Tycho.Follow do
  @moduledoc false
  # What the trackers do with an epoch they cannot measure (weights that became NaN, or
  # those of another model): they say so, once per training, and go on with the next one. An
  # error would take their listener away for good, and the next training would not be seen.
  require Logger

  def start(id), do: Process.delete({__MODULE__, id})

  def epoch(id, who, meta, measure) do
    measure.()
    :ok
  rescue
    error ->
      unless Process.put({__MODULE__, id}, true) do
        Logger.warning(
          "#{who}: epoch #{inspect(meta[:epoch])} could not be measured, and is left out: " <>
            Exception.message(error)
        )
      end

      :ok
  end
end
