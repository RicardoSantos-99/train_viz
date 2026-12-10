defmodule Tycho.AttributionTest do
  use ExUnit.Case, async: true
  alias Tycho.Attribution

  defp model do
    Axon.input("x", shape: {nil, 4})
    |> Axon.dense(8, activation: :tanh)
    |> Axon.dropout(rate: 0.3)
    |> Axon.dense(3, activation: :softmax)
  end

  defp state do
    {init, _} = Axon.build(model(), seed: 0)
    init.(Nx.template({1, 4}, :f32), Axon.ModelState.empty())
  end

  defp scores(state, x) do
    {_, predict} =
      Axon.build(
        Axon.input("x", shape: {nil, 4}) |> Axon.dense(8, activation: :tanh) |> Axon.dense(3),
        mode: :inference,
        seed: 0
      )

    predict.(state, x)
  end

  test "the gradient of the logit matches finite differences" do
    s = state()
    x = Nx.tensor([[0.5, -1.2, 0.3, 2.0]])
    r = Attribution.explainer(model()).(s, x, method: :gradient, class: 2)

    numeric =
      for i <- 0..3 do
        e = Nx.put_slice(Nx.broadcast(0.0, {1, 4}), [0, i], Nx.tensor([[1.0e-3]]))
        up = scores(s, Nx.add(x, e))[[0, 2]] |> Nx.to_number()
        down = scores(s, Nx.subtract(x, e))[[0, 2]] |> Nx.to_number()
        (up - down) / 2.0e-3
      end

    for {a, b} <- Enum.zip(Nx.to_list(r.attribution), numeric), do: assert_in_delta(a, b, 1.0e-3)
    assert r.class == 2 and r.check == nil
    assert_in_delta Enum.sum(r.probabilities), 1.0, 1.0e-5
  end

  test "integrated gradients add up to the change in the score, for Axon and a topology" do
    s = state()
    x = Nx.tensor([[0.5, -1.2, 0.3, 2.0]])
    r = Attribution.explainer(model()).(s, x, class: 1, steps: 64)
    assert r.method == :integrated
    assert_in_delta r.check, r.score - r.baseline_score, 1.0e-3

    topo = Tycho.Topology.new(4, [{8, :tanh}, {3, :softmax}])

    t =
      Attribution.explainer(topo).(Map.take(s.data, ["dense_0", "dense_1"]), x,
        class: 1,
        steps: 64
      )

    assert_in_delta t.check, r.check, 1.0e-4

    # The predicted class by default, and a baseline other than zeros.
    predicted = r.probabilities |> Enum.with_index() |> Enum.max_by(&elem(&1, 0)) |> elem(1)
    assert Attribution.explainer(model()).(s, x, baseline: 1.0).class == predicted
  end

  test "ids looked up in an embedding have no gradient, and it says so" do
    m =
      Axon.input("t", shape: {nil, 5}) |> Axon.embedding(20, 4) |> Axon.flatten() |> Axon.dense(2)

    assert_raise ArgumentError, ~r/x holds ids/, fn -> Attribution.explainer(m) end
  end

  test "a single sigmoid output: class 0 is the opposite of class 1" do
    m = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)
    {init, _} = Axon.build(m, seed: 0)
    s = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    x = Nx.tensor([[0.3, -0.7]])
    explain = Attribution.explainer(m)
    one = explain.(s, x, class: 1, method: :gradient).attribution |> Nx.to_list()
    zero = explain.(s, x, class: 0, method: :gradient).attribution |> Nx.to_list()
    # The gradient of the logit of a dense layer is its kernel.
    assert_in_delta hd(one), s.data["dense_0"]["kernel"][[0, 0]] |> Nx.to_number(), 1.0e-6
    for {a, b} <- Enum.zip(one, zero), do: assert_in_delta(a, -b, 1.0e-6)
  end

  test "a convolutional model and images" do
    m =
      Axon.input("img", shape: {nil, 6, 6, 1})
      |> Axon.conv(2, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {init, _} = Axon.build(m, seed: 0)
    s = init.(Nx.template({1, 6, 6, 1}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {1, 6, 6, 1})
    r = Attribution.explainer(m).(s, x, steps: 16)
    assert Nx.shape(r.attribution) == {6, 6, 1}
    assert_in_delta r.check, r.score - r.baseline_score, 1.0e-2
  end
end

defmodule Tycho.Kino.AttributionTest do
  use ExUnit.Case, async: false
  import Kino.Test

  setup :configure_livebook_bridge

  test "explains an example on request, at an epoch" do
    m =
      Axon.input("img", shape: {nil, 4, 4, 1})
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {init, _} = Axon.build(m, seed: 0)
    s = init.(Nx.template({1, 4, 4, 1}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(2), shape: {20, 4, 4, 1})
    y = Nx.iota({20}) |> Nx.remainder(3)

    widget =
      Tycho.Kino.Attribution.new(m, x, y: y, classes: ~w(a b c), examples: 5, id: :attr_test)

    data = connect(widget)
    assert length(data.indices) == 5 and data.images.w == 4 and data.epochs == []

    Tycho.emit(%{}, %{type: :start, params: s.data})

    assert_broadcast_event(
      widget,
      "epochs",
      %{reset: true, epochs: [%{key: 0, epoch: nil}]},
      2000
    )

    push_event(widget, "explain", %{
      "example" => 1,
      "key" => 0,
      "method" => "integrated",
      "class" => 2
    })

    assert_receive {:event, "explained",
                    %{class: 2, values: values, check: check, score: sc, baseline_score: b}, _},
                   5000

    assert length(values) == 16
    assert_in_delta check, sc - b, 1.0e-3

    push_event(widget, "explain", %{
      "example" => 0,
      "key" => 0,
      "method" => "gradient",
      "class" => nil
    })

    assert_receive {:event, "explained", %{method: "gradient", check: nil}, _}, 5000

    Tycho.stop(:attr_test)
  end

  test "tabular inputs with feature names" do
    m = Axon.input("x", shape: {nil, 3}) |> Axon.dense(1, activation: :sigmoid)
    x = Nx.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
    widget = Tycho.Kino.Attribution.new(m, x, features: ~w(a b c), id: :attr_tab)
    data = connect(widget)
    assert data.values == [[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]] and data.images == nil

    # A table starts from the mean of its rows: here the score is its sum.
    assert data.baseline == "the mean of the rows given"
    params = %{"dense_0" => %{"kernel" => Nx.broadcast(1.0, {3, 1}), "bias" => Nx.tensor([0.0])}}
    Tycho.emit(%{}, %{type: :start, params: params})
    assert_broadcast_event(widget, "epochs", %{epochs: [%{key: 0}]}, 2000)

    push_event(widget, "explain", %{
      "example" => 0,
      "key" => 0,
      "method" => "integrated",
      "class" => 1
    })

    assert_receive {:event, "explained", %{values: values, baseline_score: baseline}, _}, 5000
    assert_in_delta baseline, 3.5, 1.0e-5
    for {v, d} <- Enum.zip(values, [0.5, 0.5, 1.5]), do: assert_in_delta(v, d, 1.0e-4)

    assert_raise ArgumentError, ~r/needs 3 names/, fn ->
      Tycho.Kino.Attribution.new(m, x, features: ~w(a b), id: :attr_bad)
    end

    Tycho.stop(:attr_tab)
  end
end
