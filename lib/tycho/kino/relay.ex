if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Relay do
    @moduledoc false

    # Stands between a training and a widget whose work on an epoch (summaries,
    # predictions, a projection) may take longer than the epoch itself.
    #
    # The widget gets the messages one at a time, in the order they were sent. A widget that
    # keeps up sees them all. Behind it, those sent with a key (the weights of a run after an
    # epoch) wait, and not all of them: as many as it can handle in two seconds, 24 at most
    # and no more than 64 MB, evenly spaced, the last one always there. So a widget behind the
    # training skips epochs, but knows the way and not only the two ends, and is done shortly
    # after it.
    @most 24
    @behind 2_000
    @bytes 64_000_000

    @doc false
    # `opts` has other limits, for the tests: `:most`, `:behind` (ms) and `:bytes`.
    def start(%Kino.JS.Live{pid: pid} = widget, opts \\ []) do
      limits = Map.merge(%{most: @most, behind: @behind, bytes: @bytes}, Map.new(opts))

      spawn(fn ->
        ref = Process.monitor(pid)

        loop(%{
          widget: widget,
          ref: ref,
          limits: limits,
          # Newest first, as %{key, message, at, bytes}; `at` counts the messages.
          waiting: [],
          at: 0,
          # The last one sent of each key, and how long the widget took with the last few.
          sent: %{},
          times: [],
          busy: nil
        })
      end)
    end

    @doc "Sends `message` to the widget; with a `key`, it may be left out for later ones."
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
        {:cast, message, key} -> s |> hold(message, key) |> thin() |> flush() |> loop()
        {:handled, ^busy, ms} -> %{s | busy: nil} |> took(ms) |> thin() |> flush() |> loop()
        {:DOWN, ^ref, :process, _, _} -> :ok
      end
    end

    defp hold(s, message, key) do
      one = %{key: key, message: message, at: s.at, bytes: if(key, do: bytes(message), else: 0)}
      %{s | waiting: [one | s.waiting], at: s.at + 1}
    end

    # The first time includes compiling, and says little of the next ones.
    defp took(s, nil), do: s
    defp took(s, ms), do: %{s | times: [ms | Enum.take(s.times, 3)]}

    # Leaves out the ones whose neighbors are the closest, until the rest is within limits.
    defp thin(s) do
      keyed = Enum.filter(s.waiting, & &1.key)
      bytes = keyed |> Enum.map(& &1.bytes) |> Enum.sum()

      with true <- length(keyed) > most(s) or bytes > s.limits.bytes,
           {_gap, one} <- least(keyed, s.sent) do
        thin(%{s | waiting: List.delete(s.waiting, one)})
      else
        _ -> s
      end
    end

    defp most(%{limits: limits, times: [_, _ | _] = times}) do
      time = times |> Enum.drop(-1) |> Enum.min()
      min(limits.most, div(limits.behind, max(time, 1)))
    end

    defp most(s), do: s.limits.most

    # The last one of each key always stays, and the first goes after all the others: until
    # it was sent there is nothing before it.
    defp least(keyed, sent) do
      keyed
      |> Enum.group_by(& &1.key)
      |> Enum.flat_map(fn {key, [last | rest]} -> gaps(last, rest, sent[key]) end)
      |> Enum.min_by(fn {gap, one} -> {gap, -one.at} end, fn -> nil end)
    end

    defp gaps(_next, [], _sent), do: []

    defp gaps(next, [one | rest], sent) do
      gap =
        case {rest, sent} do
          {[before | _], _} -> next.at - before.at
          {[], nil} -> :first
          {[], at} -> next.at - at
        end

      # (In the order of terms, :first comes after any number.)
      [{gap, one} | gaps(one, rest, sent)]
    end

    # The next one goes alone, after those without a key that came before it. Then a request
    # the widget answers only once it has handled them: a process takes its messages in
    # order, and the order is kept only between two processes, hence the same one for both.
    defp flush(%{busy: nil, waiting: [_ | _]} = s) do
      {plain, rest} = s.waiting |> Enum.reverse() |> Enum.split_while(&(&1.key == nil))
      {one, rest} = Enum.split(rest, 1)
      %{widget: widget} = s
      messages = for m <- plain ++ one, do: m.message
      me = self()
      busy = make_ref()

      spawn(fn ->
        started = System.monotonic_time(:millisecond)
        for message <- messages, do: Kino.JS.Live.cast(widget, message)

        try do
          :sys.statistics(widget.pid, :get, :infinity)
        catch
          :exit, _ -> :ok
        end

        ms = if one != [], do: System.monotonic_time(:millisecond) - started
        send(me, {:handled, busy, ms})
      end)

      sent = for m <- one, into: s.sent, do: {m.key, m.at}
      %{s | waiting: Enum.reverse(rest), busy: busy, sent: sent}
    end

    defp flush(s), do: s

    # Of the tensors in a message.
    defp bytes(%Nx.Tensor{} = t), do: Nx.byte_size(t)
    defp bytes(%_{} = struct), do: struct |> Map.from_struct() |> bytes()
    defp bytes(%{} = map), do: map |> Map.values() |> Enum.map(&bytes/1) |> Enum.sum()
    defp bytes(t) when is_tuple(t), do: t |> Tuple.to_list() |> Enum.map(&bytes/1) |> Enum.sum()
    defp bytes(_), do: 0

    @doc """
    The epochs from `previous` to `epoch`: more than one when the widget skipped some, so
    that a change since the epoch before can be told per epoch.
    """
    def gap(epoch, previous) when is_integer(epoch) and is_integer(previous) and epoch > previous,
      do: epoch - previous

    def gap(_epoch, _previous), do: 1
  end
end
