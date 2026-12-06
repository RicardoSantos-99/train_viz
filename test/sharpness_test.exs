defmodule TrainViz.SharpnessTest do
  use ExUnit.Case, async: true
  alias TrainViz.Sharpness

  # A quadratic bowl: loss = Σ c·(w − 1)², minimum at w = 1; larger c is sharper.
  defp bowl(c) do
    fn params ->
      params["d"]["kernel"] |> Nx.subtract(1.0) |> Nx.pow(2) |> Nx.sum() |> Nx.multiply(c)
    end
  end

  defp params,
    do: %{"d" => %{"kernel" => Nx.broadcast(1.0, {4, 3}), "bias" => Nx.broadcast(0.0, {3})}}

  test "a sharper bowl climbs earlier and has a shorter reach" do
    flat = Sharpness.profile(params(), evaluate: bowl(1.0), directions: 8)
    sharp = Sharpness.profile(params(), evaluate: bowl(100.0), directions: 8)

    assert flat.base == 0.0 and sharp.base == 0.0
    assert length(flat.directions) == 8 and length(hd(flat.directions)) == length(flat.radii)
    assert Enum.zip(flat.median, sharp.median) |> Enum.all?(fn {f, s} -> s >= f end)
    assert sharp.reach < flat.reach

    # Loss = c·r²·‖w‖² along a filter-normalized direction: ‖w‖² = 12, so 0.1 at r = √(0.1/12c).
    assert_in_delta sharp.reach, :math.sqrt(0.1 / 1200), 0.002
    assert Enum.all?(Enum.zip(flat.low, flat.high), fn {l, h} -> l <= h end)
  end

  test "reach is nil when the loss never rises enough, and handles non-finite losses" do
    still = Sharpness.profile(params(), evaluate: fn _ -> 0.5 end, directions: 2)
    assert still.reach == nil

    exploding =
      Sharpness.profile(params(),
        evaluate: fn p ->
          if Nx.to_number(Nx.sum(p["d"]["kernel"])) == 12.0, do: 0.1, else: :nan
        end,
        directions: 2
      )

    assert exploding.median |> hd() == nil
    assert exploding.reach == hd(exploding.radii)
  end

  test "with a model and data" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(4, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    {init, _} = Axon.build(model)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {50, 2})
    y = x[[.., 0]] |> Nx.greater(0.5) |> Nx.as_type(:f32) |> Nx.new_axis(1)

    p =
      Sharpness.profile(state,
        model: model,
        data: {x, y},
        loss: :binary_cross_entropy,
        directions: 3
      )

    assert is_float(p.base) and length(p.median) == 10
  end
end

defmodule TrainViz.Kino.SharpnessTest do
  use ExUnit.Case, async: false
  import Kino.Test

  setup :configure_livebook_bridge

  test "measures each run when it ends, and weights given directly" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    {init, _} = Axon.build(model)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {40, 2})
    y = x[[.., 0]] |> Nx.greater(0.5) |> Nx.as_type(:f32) |> Nx.new_axis(1)

    widget =
      TrainViz.Kino.Sharpness.new(model, {x, y},
        loss: :binary_cross_entropy,
        directions: 4,
        id: :sharpness_test
      )

    data = connect(widget)
    assert data.results == []

    TrainViz.emit(%{}, %{type: :start, run: "a", params: state.data})
    TrainViz.emit(%{}, %{type: :epoch, run: "a", epoch: 0, params: state.data})
    TrainViz.emit(%{}, %{type: :done, run: "a", status: :completed})

    assert_broadcast_event(
      widget,
      "state",
      %{results: [%{run: "a", epoch: 0, directions: d}]},
      10_000
    )

    assert length(d) == 4

    TrainViz.Kino.Sharpness.measure(widget, "b", state)

    assert_broadcast_event(
      widget,
      "state",
      %{results: [%{run: "a"}, %{run: "b", epoch: nil}]},
      10_000
    )

    TrainViz.emit(%{}, %{type: :done, run: "c", status: :completed})
    assert_broadcast_event(widget, "state", %{error: "c ended without weights" <> _}, 2000)

    TrainViz.stop(:sharpness_test)
  end
end
