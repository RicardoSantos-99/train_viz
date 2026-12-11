defmodule Tycho.LandscapeTest do
  use ExUnit.Case, async: true

  alias Tycho.Landscape

  defp params(kernel, bias) do
    %{
      "dense" => %{
        "kernel" => Nx.tensor(kernel, type: :f32),
        "bias" => Nx.tensor(bias, type: :f32)
      },
      "counter" => %{"steps" => Nx.tensor(7, type: :s64)}
    }
  end

  # Squared distance to a fixed point: a bowl with its minimum at `target`.
  defp bowl(target, bias \\ 0.0) do
    fn p ->
      Nx.add(
        Nx.sum(Nx.pow(Nx.subtract(p["dense"]["kernel"], target), 2)),
        Nx.sum(Nx.pow(Nx.subtract(p["dense"]["bias"], bias), 2))
      )
    end
  end

  test "flatten and unflatten round trip, leaving integer tensors alone" do
    p = params([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0])
    spec = Landscape.spec(p)

    assert spec == [{["dense", "bias"], {2}}, {["dense", "kernel"], {2, 2}}]
    v = Landscape.flatten(p, spec)
    assert Nx.to_list(v) == [5.0, 6.0, 1.0, 2.0, 3.0, 4.0]

    back = Landscape.unflatten(Nx.multiply(v, 2), spec, p)
    assert Nx.to_list(back["dense"]["kernel"]) == [[2.0, 4.0], [6.0, 8.0]]
    assert Nx.to_number(back["counter"]["steps"]) == 7
  end

  test "a trajectory that lies on a plane is projected exactly onto it" do
    # θ(t) = start + t·u + t²·w: a curve inside a 2D plane of the 6D weight space.
    epochs =
      for t <- 0..9 do
        t = t / 9
        params([[1 - t, 2 * t * t], [3.0, t]], [t * t, 0.5])
      end

    result =
      Landscape.compute(epochs,
        evaluate: bowl(Nx.tensor([[0.0, 2.0], [3.0, 1.0]])),
        resolution: 7
      )

    [e1, e2] = result.explained
    assert_in_delta e1 + e2, 1.0, 1.0e-4
    assert e1 > e2

    plane = result.__plane__

    for {%{a: a, b: b}, p} <- Enum.zip(hd(result.runs).points, epochs) do
      on_plane = Landscape.at(plane, a, b)

      assert Nx.to_number(
               Nx.all_close(on_plane["dense"]["kernel"], p["dense"]["kernel"], atol: 1.0e-4)
             ) ==
               1
    end

    # The last epoch is the origin.
    last = List.last(hd(result.runs).points)
    assert_in_delta last.a, 0.0, 1.0e-5
    assert_in_delta last.b, 0.0, 1.0e-5
    assert result.origin == %{run: nil, epoch: 9}
  end

  test "the grid covers the paths, with one row per b and one value per a" do
    # A curve, so both directions are real; the last epoch is the bottom of the bowl.
    epochs = for t <- 0..5, do: params([[t * 1.0, 0.0], [0.0, t * 0.5]], [0.0, t * t * 0.04])

    result =
      Landscape.compute(epochs,
        evaluate: bowl(Nx.tensor([[5.0, 0.0], [0.0, 2.5]]), Nx.tensor([0.0, 1.0])),
        resolution: 9
      )

    assert length(result.a) == 9 and length(result.b) == 9
    assert length(result.loss) == 9 and Enum.all?(result.loss, &(length(&1) == 9))

    for %{a: a, b: b} <- hd(result.runs).points do
      assert a >= hd(result.a) and a <= List.last(result.a)
      assert b >= hd(result.b) and b <= List.last(result.b)
    end

    # The bowl's minimum is the last epoch, the origin: the lowest value of the grid is
    # near (0, 0).
    {min_row, i} =
      result.loss |> Enum.with_index() |> Enum.min_by(fn {row, _} -> Enum.min(row) end)

    j = Enum.find_index(min_row, &(&1 == Enum.min(min_row)))
    assert abs(Enum.at(result.a, j)) <= abs(Enum.at(result.a, 1) - Enum.at(result.a, 0)) + 1.0e-6
    assert abs(Enum.at(result.b, i)) <= abs(Enum.at(result.b, 1) - Enum.at(result.b, 0)) + 1.0e-6
  end

  test "random directions are filter-normalized and leave biases fixed" do
    p = params([[1.0, 10.0], [1.0, 10.0]], [1.0, 1.0])

    result =
      Landscape.compute([p, p],
        evaluate: fn _ -> 1.0 end,
        plane: :random,
        resolution: 3,
        span: 2.0
      )

    assert result.plane == :random
    assert result.explained == nil
    assert result.a == [-2.0, 0.0, 2.0]

    plane = result.__plane__
    d = Landscape.unflatten(plane.directions[[.., 0]], plane.spec, p)
    assert Nx.to_list(d["dense"]["bias"]) == [0.0, 0.0]

    # Each column (output unit) of the direction has the norm of that column of the weights.
    norms = d["dense"]["kernel"] |> Nx.pow(2) |> Nx.sum(axes: [0]) |> Nx.sqrt() |> Nx.to_list()
    [n1, n2] = norms
    assert_in_delta n1, :math.sqrt(2), 1.0e-3
    assert_in_delta n2, :math.sqrt(200), 1.0e-2
  end

  test "several runs share the plane; other architectures are skipped" do
    a = for t <- 0..4, do: params([[t * 1.0, 0.0], [0.0, 0.0]], [0.0, 0.0])
    b = for t <- 0..4, do: params([[0.0, t * 1.0], [0.0, 0.0]], [0.0, 0.0])

    other = [
      %{"dense" => %{"kernel" => Nx.tensor([[1.0]]), "bias" => Nx.tensor([0.0])}},
      %{"dense" => %{"kernel" => Nx.tensor([[2.0]]), "bias" => Nx.tensor([0.0])}}
    ]

    result =
      Landscape.compute([{"b", b}, {"a", a}, {"other", other}],
        evaluate: fn _ -> 0.5 end,
        resolution: 3,
        center: "a"
      )

    assert result.origin.run == "a"
    assert Enum.map(result.runs, & &1.run) == ["a", "b"]
    assert result.skipped == ["other"]
    assert Enum.all?(result.runs, fn r -> length(r.points) == 5 end)
  end

  test "epochs whose weights broke are left out, and said" do
    good = for t <- 0..4, do: params([[1.0 + t, 2.0], [3.0, 4.0 - t * t]], [0.0, 0.0])
    bad = for v <- [:nan, :infinity, 1.0e30], do: params([[v, 2.0], [3.0, 4.0]], [0.0, 0.0])
    opts = [evaluate: bowl(1.0), resolution: 3]

    r = Landscape.compute([a: good ++ bad, b: bad], opts)

    assert r.broken ==
             for(e <- 5..7, do: %{run: :a, epoch: e}) ++ for(e <- 0..2, do: %{run: :b, epoch: e})

    assert [%{run: :a, points: points}] = r.runs
    assert length(points) == 5 and r.origin == %{run: :a, epoch: 4}
    assert r.loss == Landscape.compute([a: good], opts).loss
    assert Landscape.compute([a: good], opts).broken == []

    assert_raise ArgumentError, ~r/in any epoch: did the training diverge/, fn ->
      Landscape.compute(bad, opts)
    end
  end

  test "the progress callback is called once per row" do
    epochs = for t <- 0..3, do: params([[t * 1.0, 0.0], [0.0, t * 1.0]], [0.0, 0.0])
    me = self()

    Landscape.compute(epochs,
      evaluate: fn _ -> 1.0 end,
      resolution: 4,
      on_progress: fn done, total -> send(me, {:row, done, total}) end
    )

    for i <- 1..4, do: assert_received({:row, ^i, 4})
  end

  test "evaluates an Axon model" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)
    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    x = Nx.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = Nx.tensor([[1.0], [0.0], [1.0]])

    shifted = %{state | data: put_in(state.data, ["dense_0", "bias"], Nx.tensor([1.0]))}
    shifted2 = %{state | data: put_in(state.data, ["dense_0", "bias"], Nx.tensor([2.0]))}

    result =
      Landscape.compute(%{"r" => [state, shifted, shifted2]},
        model: model,
        data: {x, y},
        loss: :binary_cross_entropy,
        resolution: 5
      )

    assert Enum.all?(List.flatten(result.loss), &(is_float(&1) and &1 > 0))
    assert Enum.all?(hd(result.runs).points, &is_float(&1.loss))
  end
end

defmodule Tycho.Kino.LandscapeTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  defp wait_for(widget, check, tries \\ 100) do
    data = connect(widget)

    cond do
      check.(data) ->
        data

      tries == 0 ->
        flunk("condition never met, last state: #{inspect(Map.delete(data, :result))}")

      true ->
        Process.sleep(50) && wait_for(widget, check, tries - 1)
    end
  end

  defp train(start, run, epochs) do
    meta = %{run: run}
    Tycho.emit(%{}, Map.merge(meta, %{type: :start, params: start.data}))

    Enum.reduce(0..(epochs - 1), start.data, fn epoch, params ->
      # A made-up walk: every weight drifts in its own direction.
      params =
        Map.new(params, fn {layer, ps} ->
          {layer,
           Map.new(ps, fn {k, t} ->
             {k, Nx.add(t, Nx.multiply(0.1 * (epoch + 1), Nx.sin(Nx.add(t, epoch))))}
           end)}
        end)

      Tycho.emit(
        %{"loss" => 1.0},
        Map.merge(meta, %{type: :epoch, epoch: epoch, params: params})
      )

      params
    end)

    Tycho.emit(%{}, Map.merge(meta, %{type: :done, status: :completed}))
  end

  test "computes when a run ends, recomputes on request and follows new runs live" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    {init, _} = Axon.build(model, seed: 0)
    start = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    x = Nx.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    y = Nx.tensor([[1.0], [1.0], [0.0], [0.0]])

    widget =
      Tycho.Kino.Landscape.new(model, x, y,
        loss: :binary_cross_entropy,
        resolution: 5,
        id: :landscape_test
      )

    train(start, "a", 4)
    train(start, "b", 4)

    data =
      wait_for(widget, &(&1.result != nil and length(&1.result.runs) == 2 and &1.progress == nil))

    assert data.result.plane == "pca"
    assert data.result.origin.run == "a"
    assert data.centers == ["a", "b"]
    # The start (epoch nil) and four epochs.
    assert [%{epoch: nil} | _] = hd(data.result.runs).points
    assert length(hd(data.result.runs).points) == 5

    push_event(widget, "options", %{"plane" => "random", "center" => "b"})

    data =
      wait_for(
        widget,
        &(&1.result.plane == "random" and &1.result.origin.run == "b" and &1.progress == nil)
      )

    assert data.plane == "random" and data.center == "b"

    # A run that starts after the surface exists is projected as it trains.
    Tycho.emit(%{}, %{type: :start, run: "c", params: start.data})
    Tycho.emit(%{}, %{type: :epoch, run: "c", epoch: 0, params: start.data})

    data = wait_for(widget, fn d -> Enum.any?(d.result.runs, &(&1.run == "c")) end)
    c = Enum.find(data.result.runs, &(&1.run == "c"))
    assert Enum.map(c.points, & &1.epoch) == [nil, 0]
    assert data.status =~ "drawn live"

    Tycho.stop(:landscape_test)
  end
end
