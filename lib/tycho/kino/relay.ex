if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Relay do
    @moduledoc false

    # Stands between a training and a widget whose work on an epoch (summaries,
    # predictions, a projection) may take longer than the epoch itself.
    #
    # The widget gets the messages as soon as it has handled the ones sent before them,
    # in the order they were sent. Meanwhile a message sent with a key (the newest
    # weights of a run) takes the place of the one with the same key still waiting. So a
    # widget behind the training skips the epochs it had no time for instead of piling
    # up their weights, and ends on the last one; a widget that keeps up sees them all.

    @doc false
    def start(%Kino.JS.Live{pid: pid} = widget) do
      spawn(fn ->
        ref = Process.monitor(pid)
        loop(%{widget: widget, ref: ref, waiting: [], busy: nil})
      end)
    end

    @doc "Sends `message` to the widget; with a `key`, it replaces a waiting one."
    def cast(relay, message, key \\ nil) do
      send(relay, {:cast, message, key})
      :ok
    end

    @doc """
    At the end of a training: waits (up to `timeout` ms) until the widget has handled what
    was sent to it and reported what it found, so that the findings of the last epoch are in
    the recording, which closes when the run ends. The widget gets `{:finish, ref}` and
    answers with `finished/1`.
    """
    def finish(relay, timeout \\ 10_000) do
      ref = Process.monitor(relay, alias: :reply_demonitor)
      cast(relay, {:finish, ref})

      receive do
        {^ref, :finished} -> :ok
        {:DOWN, ^ref, :process, _, _} -> :ok
      after
        timeout ->
          Process.demonitor(ref, [:flush])
          :ok
      end
    end

    def finished(ref) do
      send(ref, {ref, :finished})
      :ok
    end

    defp loop(%{ref: ref, busy: busy} = s) do
      receive do
        {:cast, message, key} -> s |> hold(message, key) |> flush() |> loop()
        {:handled, ^busy} -> loop(flush(%{s | busy: nil}))
        {:DOWN, ^ref, :process, _, _} -> :ok
      end
    end

    # Newest first; at most one waiting message per key.
    defp hold(s, message, nil), do: %{s | waiting: [{nil, message} | s.waiting]}

    defp hold(s, message, key),
      do: %{s | waiting: [{key, message} | List.keydelete(s.waiting, key, 0)]}

    # One process sends what waits, then a request the widget answers only once it has
    # handled them (a process takes its messages in order, and the order is kept only
    # between two processes: hence the same one for both).
    defp flush(%{busy: nil, waiting: [_ | _]} = s) do
      %{widget: widget, waiting: waiting} = s
      me = self()
      busy = make_ref()

      spawn(fn ->
        for {_, message} <- Enum.reverse(waiting), do: Kino.JS.Live.cast(widget, message)

        try do
          :sys.statistics(widget.pid, :get, :infinity)
        catch
          :exit, _ -> :ok
        end

        send(me, {:handled, busy})
      end)

      %{s | waiting: [], busy: busy}
    end

    defp flush(s), do: s

    @doc """
    The epochs from `previous` to `epoch`: more than one when the widget skipped some, so
    that a change since the epoch before can be told per epoch.
    """
    def gap(epoch, previous) when is_integer(epoch) and is_integer(previous) and epoch > previous,
      do: epoch - previous

    def gap(_epoch, _previous), do: 1
  end
end
