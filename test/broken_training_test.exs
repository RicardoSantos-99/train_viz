Code.require_file("support/broken_training.exs", __DIR__)

defmodule Tycho.BrokenTrainingTest do
  # A training whose weights turn into NaN or infinity is when the widgets are looked at the
  # most: none of them may stop, or lose the events that come after. (What they draw then is
  # in test/browser_test.exs.)
  use ExUnit.Case, async: false

  import ExUnit.CaptureLog
  import Kino.Test

  alias Tycho.BrokenTraining

  setup :configure_livebook_bridge

  @event [:tycho, :event]
  defp handlers, do: for(%{id: id} <- :telemetry.list_handlers(@event), do: id)

  # What went wrong with one widget, or nil.
  defp trouble({kind, model, new}) do
    before = handlers()
    widget = new.(id: {:broken, kind}, run: "broken")
    mine = handlers() -- before
    assert mine != [], "#{kind} follows nothing"

    log =
      capture_log(fn ->
        BrokenTraining.breaks(model, "broken")
        BrokenTraining.recovers(model, "broken")
        send(self(), {:data, data(widget)})
      end)

    assert_receive {:data, data}
    left = mine -- handlers()
    Enum.each(mine, &:telemetry.detach/1)

    cond do
      log != "" -> "#{kind}:\n" <> String.slice(log, 0, 1500)
      left != [] -> "#{kind} does not listen any more"
      # The training is well again, and so is what the widget shows.
      data[:error] != nil -> "#{kind} still says: #{data.error}"
      true -> nil
    end
  end

  # What it shows once the last epoch got there: the slow widgets skip some, and some work
  # in a process of their own.
  defp data(widget, tries \\ 50)

  defp data(%Kino.JS.Live{pid: pid} = widget, tries) do
    Process.sleep(100)

    if Process.alive?(pid) do
      :sys.get_state(pid, 60_000)
      data = connect(widget, nil, 30_000)
      if data[:error] && tries > 0, do: data(widget, tries - 1), else: data
    else
      %{error: "stopped"}
    end
  end

  defp data(_chart, _tries), do: %{}

  test "no widget stops when the numbers are not finite" do
    models = BrokenTraining.models()

    troubles =
      for {kind, model, new} <- BrokenTraining.widgets(models),
          trouble = trouble({kind, models[model], new}),
          do: trouble

    assert troubles == [], Enum.join(troubles, "\n\n")
  end
end
