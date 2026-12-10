if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Fork do
    @moduledoc """
    The branches of a `Tycho.Fork`, live: a metric by epoch with a line per branch,
    each starting where it forked from its parent, and a table of the branches with
    their state and value, a **Stop** button and **Keep only this** (which stops the
    others).

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        fork = Tycho.Fork.start(run: "base", build: build, data: data)
        Tycho.Kino.Fork.new(fork,
          variants: [
            [[learning_rate: 3.0e-4], [learning_rate: 3.0e-3]],
            [[optimizer: :sgd]]
          ]
        )

    With `:variants`, a list of sets of variants, it has a **Fork** button for each set,
    which branches at the end of the current epoch of the branch picked in "from".

    Options: `:metric` (shown first; default the validation loss, or the loss),
    `:variants`.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "fork.js"

    @poll 500

    def new(fork, opts \\ []) when is_pid(fork) do
      Tycho.Args.options!(opts, ~w(metric variants)a, "Tycho.Kino.Fork.new/2")

      variants =
        for set <- Keyword.get(opts, :variants, []), do: Enum.map(set, &Map.new/1)

      Tycho.Fork.check!(fork, List.flatten(variants), "Tycho.Kino.Fork.new/2: variants:")

      Kino.JS.Live.new(__MODULE__, %{
        fork: fork,
        metric: opts[:metric] && to_string(opts[:metric]),
        variants: variants
      })
    end

    @impl true
    def init(opts, ctx) do
      Process.send_after(self(), :poll, @poll)
      {:ok, assign(ctx, Map.put(opts, :last, nil))}
    end

    @impl true
    def handle_connect(ctx) do
      payload =
        case ctx.assigns.last do
          %{alive: false} = last -> last
          _ -> payload(ctx.assigns)
        end

      {:ok, payload, assign(ctx, last: payload)}
    end

    @impl true
    def handle_info(:poll, ctx) do
      payload = payload(ctx.assigns)

      # Once the fork process is gone (closed, or a cell evaluated again started
      # another), the widget keeps what it last showed, without the buttons.
      payload =
        if payload.alive, do: payload, else: %{(ctx.assigns.last || payload) | alive: false}

      if payload.alive, do: Process.send_after(self(), :poll, @poll)

      if payload != ctx.assigns.last do
        broadcast_event(ctx, "update", payload)
        {:noreply, assign(ctx, last: payload)}
      else
        {:noreply, ctx}
      end
    end

    @impl true
    def handle_event("stop", %{"name" => name}, ctx) do
      safely(fn -> Tycho.Fork.stop(ctx.assigns.fork, name) end)
      {:noreply, ctx}
    end

    def handle_event("keep", %{"name" => name}, ctx) do
      safely(fn -> Tycho.Fork.keep(ctx.assigns.fork, name) end)
      {:noreply, ctx}
    end

    def handle_event("fork", %{"set" => i, "from" => from}, ctx) do
      case Enum.at(ctx.assigns.variants, i) do
        nil -> :ok
        set -> safely(fn -> Tycho.Fork.fork(ctx.assigns.fork, set, from: from) end)
      end

      {:noreply, ctx}
    end

    # A click that arrives after the fork process is gone does nothing, nor does one that
    # the training refuses.
    defp safely(fun) do
      fun.()
    rescue
      ArgumentError -> :ok
    catch
      :exit, _ -> :ok
    end

    defp modes(fork) do
      Tycho.Fork.modes(fork)
    catch
      :exit, _ -> %{}
    end

    @doc false
    def payload(%{fork: fork} = a) do
      # The branches of Tycho.WhatIf have a widget of their own.
      branches =
        case safely_branches(fork) do
          nil -> nil
          bs -> Enum.reject(bs, &(&1.role in [:treatment, :placebo]))
        end

      names =
        (branches || [])
        |> Enum.flat_map(fn b -> Enum.flat_map(b.history, &Map.keys(elem(&1, 1))) end)

      names = names |> Enum.uniq() |> Enum.sort()

      metric =
        a.metric ||
          if("validation_loss" in names, do: "validation_loss", else: "loss")

      %{
        metric: metric,
        metrics: names,
        directions: Tycho.Run.directions([metric | names], modes(fork)),
        alive: branches != nil,
        variants:
          Enum.map(a.variants, fn set ->
            Enum.map_join(set, " · ", &(Tycho.Fork.name("", &1) |> String.trim_leading(" › ")))
          end),
        branches:
          Enum.map(branches || [], fn b ->
            %{
              name: b.name,
              parent: b.parent,
              status: to_string(b.status),
              epoch: b.epoch,
              forked_at: b.forked_at,
              history: Enum.map(b.history, fn {e, m} -> [e, numbers(m)] end)
            }
          end)
      }
    end

    defp safely_branches(fork) do
      Tycho.Fork.branches(fork)
    catch
      :exit, _ -> nil
    end

    defp numbers(m), do: for({k, v} <- m, is_number(v), into: %{}, do: {k, v})
  end
end
