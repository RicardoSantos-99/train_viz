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

  test "a model that predicts a number: the prediction itself" do
    m = Axon.input("x", shape: {nil, 3}) |> Axon.dense(2)
    kernel = Nx.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    p = %{"dense_0" => %{"kernel" => kernel, "bias" => Nx.tensor([100.0, 0.0])}}
    x = Nx.tensor([[1.0, 2.0, -1.0]])

    r = Attribution.explainer(m, task: :regression).(p, x, [])
    assert r.class == nil and r.probabilities == nil
    assert_in_delta r.score, 102.0, 1.0e-3
    assert_in_delta r.baseline_score, 100.0, 1.0e-3

    for {a, b} <- Enum.zip(Nx.to_list(r.attribution), [1, 4, -3]),
        do: assert_in_delta(a, b, 1.0e-3)

    r = Attribution.explainer(m, task: :regression, output: 1).(p, x, method: :occlusion)

    for {a, b} <- Enum.zip(Nx.to_list(r.attribution), [10, 40, -30]),
        do: assert_in_delta(a, b, 1.0e-3)

    for {a, b} <- Enum.zip(Nx.to_list(r.without), [10, -20, 50]),
        do: assert_in_delta(a, b, 1.0e-3)

    assert_raise ArgumentError, ~r/index of an output/, fn ->
      Attribution.explainer(m, task: :regression, output: :logits)
    end
  end

  defp recommender(last) do
    x = Axon.input("x", shape: {nil, 2})
    u = x |> Axon.nx(& &1[[.., 0]]) |> Axon.embedding(3, 1, name: "user")
    v = x |> Axon.nx(& &1[[.., 1]]) |> Axon.embedding(3, 1, name: "movie")
    Axon.add(u, v) |> Axon.dense(1, activation: last)
  end

  @stars %{
    "user" => %{"kernel" => Nx.tensor([[0.0], [1.0], [-1.0]])},
    "movie" => %{"kernel" => Nx.tensor([[0.0], [2.0], [4.0]])},
    "dense_0" => %{"kernel" => Nx.tensor([[1.0]]), "bias" => Nx.tensor([0.0])}
  }

  test "a user and a movie: without one of them is any of them" do
    rows = Nx.tensor(for u <- 0..2, m <- 0..2, do: [u, m])
    explain = Attribution.explainer(recommender(:linear), task: :regression)
    r = explain.(@stars, Nx.tensor([[2, 2]]), baseline: rows)
    # The average user adds 0 and the average movie 2.
    assert_in_delta r.score, 3.0, 1.0e-5
    assert_in_delta r.baseline_score, 2.0, 1.0e-5
    for {a, b} <- Enum.zip(Nx.to_list(r.attribution), [-1, 2]), do: assert_in_delta(a, b, 1.0e-5)
    for {a, b} <- Enum.zip(Nx.to_list(r.without), [4, 1]), do: assert_in_delta(a, b, 1.0e-5)

    # Of a class, the average is that of the probability.
    r =
      Attribution.explainer(recommender(:sigmoid)).(@stars, Nx.tensor([[2, 2]]),
        baseline: rows,
        class: 1
      )

    s = fn z -> 1 / (1 + :math.exp(-z)) end
    assert_in_delta Nx.to_number(r.without[0]), (s.(4) + s.(5) + s.(3)) / 3, 1.0e-5

    m = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/several rows are for method: :occlusion/, fn ->
      p = %{"dense_0" => %{"kernel" => Nx.tensor([[1.0], [1.0]]), "bias" => Nx.tensor([0.0])}}
      Attribution.explainer(m).(p, Nx.tensor([[1.0, 1.0]]), baseline: Nx.iota({4, 2}))
    end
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

  test "ratings of a user and a movie: a number, and no padding" do
    x = Nx.tensor(for u <- 0..2, m <- 0..2, do: [u, m])
    y = Nx.tensor(for(u <- 0..2, m <- 0..2, do: [1.0 + rem(u + m, 5)]))
    x_in = Axon.input("x", shape: {nil, 2})
    u = x_in |> Axon.nx(& &1[[.., 0]]) |> Axon.embedding(3, 1, name: "user")
    v = x_in |> Axon.nx(& &1[[.., 1]]) |> Axon.embedding(3, 1, name: "movie")
    m = Axon.add(u, v) |> Axon.dense(1)

    params = %{
      "user" => %{"kernel" => Nx.tensor([[0.0], [1.0], [-1.0]])},
      "movie" => %{"kernel" => Nx.tensor([[0.0], [2.0], [4.0]])},
      "dense_0" => %{"kernel" => Nx.tensor([[1.0]]), "bias" => Nx.tensor([0.0])}
    }

    widget = Tycho.Kino.Attribution.new(m, x, y: y, features: ["user", "movie"], id: :attr_ids)
    data = connect(widget)
    assert data.number and data.ids and data.methods == ["occlusion"]
    assert data.baseline =~ "64 rows, on average" and Enum.at(data.labels, 5) == 4.0

    Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: params})
    assert_broadcast_event(widget, "epochs", %{epochs: [%{key: 0}]}, 2000)
    push_event(widget, "explain", %{"example" => 8, "key" => 0, "method" => "x", "class" => nil})

    assert_receive {:event, "explained", %{values: [a, b], score: 3.0, probabilities: nil}, _},
                   5000

    assert_in_delta a, -1.0, 1.0e-4
    assert_in_delta b, 2.0, 1.0e-4
    Tycho.stop(:attr_ids)

    # 0 and 1, or names for them, are classes; a sigmoid too.
    linear = Axon.input("x", shape: {nil, 3}) |> Axon.dense(1)
    x = Nx.iota({4, 3}, type: :f32)

    number? = fn model, opts ->
      widget = Tycho.Kino.Attribution.new(model, x, [id: :attr_kind] ++ opts)
      Tycho.stop(:attr_kind)
      connect(widget).number
    end

    assert number?.(linear, [])
    refute number?.(linear, y: Nx.tensor([0, 1, 1, 0]))
    refute number?.(linear, classes: ["no", "yes"])
    refute number?.(Axon.sigmoid(linear), [])
    refute number?.(linear, task: :classification)
  end
end
