defmodule TrainViz.AttentionTest do
  use ExUnit.Case, async: true

  alias TrainViz.Attention

  defp softmax(t), do: Nx.divide(Nx.exp(t), Nx.sum(Nx.exp(t), axes: [-1], keep_axes: true))

  defp random(shape, seed) do
    {t, _} = Nx.Random.normal(Nx.Random.key(seed), shape: shape)
    softmax(t)
  end

  test "normalizes the usual shapes to {layers, heads, q, k}" do
    per_layer = {random({2, 3, 5, 5}, 1), random({2, 3, 5, 5}, 2)}
    a = Attention.normalize(per_layer)
    assert Nx.shape(a) == {2, 3, 5, 5}
    assert a[1][2] == per_layer |> elem(1) |> then(& &1[0][2])

    # A Bumblebee output, the second row of the batch, padding cut off.
    b = Attention.normalize(%{attentions: per_layer}, example: 1, length: 3)
    assert Nx.shape(b) == {2, 3, 3, 3}
    assert b[0][0] == elem(per_layer, 0)[1][0][0..2][[.., 0..2]]

    assert Nx.shape(Attention.normalize(random({4, 4}, 3))) == {1, 1, 4, 4}
    assert Nx.shape(Attention.normalize(random({2, 4, 4}, 3))) == {1, 2, 4, 4}
    assert Nx.shape(Attention.normalize(random({3, 2, 4, 4}, 3))) == {3, 2, 4, 4}
    assert Nx.shape(Attention.normalize(random({3, 2, 4, 4}, 3), batch: true)) == {1, 2, 4, 4}

    assert Nx.shape(Attention.normalize(%{b: random({1, 2, 4, 4}, 4), a: random({2, 4, 4}, 5)})) ==
             {2, 2, 4, 4}

    assert_raise ArgumentError, ~r/out of range/, fn ->
      Attention.normalize([random({1, 2, 4, 4}, 1)], example: 3)
    end

    assert_raise ArgumentError, fn -> Attention.normalize(:nope) end

    # A Bumblebee output when output_attentions was not asked for.
    assert_raise ArgumentError, ~r/global_layer_options: \[output_attentions: true\]/, fn ->
      Attention.normalize(%{attentions: %Axon.None{}})
    end
  end

  test "rollout: rows add up to 1, and one layer of identity is the identity" do
    a = random({3, 2, 6, 6}, 7)
    r = Attention.rollout(a)
    assert Nx.shape(r) == {6, 6}
    for s <- Nx.to_flat_list(Nx.sum(r, axes: [1])), do: assert_in_delta(s, 1.0, 1.0e-5)

    eye = Nx.eye(4) |> Nx.broadcast({1, 2, 4, 4})

    assert Attention.rollout(eye)
           |> Nx.subtract(Nx.eye(4))
           |> Nx.abs()
           |> Nx.reduce_max()
           |> Nx.to_number() < 1.0e-6

    # Two layers that each attend to the previous position: two steps back, half via the residual.
    shift = Nx.tensor([[1, 0, 0], [1, 0, 0], [0, 1, 0]], type: :f32) |> Nx.broadcast({2, 1, 3, 3})
    assert Attention.rollout(shift)[2] |> Nx.to_flat_list() == [0.25, 0.5, 0.25]
  end
end

defmodule TrainViz.Kino.AttentionTest do
  use ExUnit.Case, async: false
  import Kino.Test

  setup :configure_livebook_bridge

  defp decode(%{data: data, max: max}),
    do: data |> Base.decode64!() |> :binary.bin_to_list() |> Enum.map(&(&1 / 255 * max))

  test "weights you already have: every head, the means and the rollout" do
    {raw, _} = Nx.Random.uniform(Nx.Random.key(0), shape: {2, 2, 5, 5})
    a = Nx.divide(raw, Nx.sum(raw, axes: [-1], keep_axes: true))
    layers = {a[0] |> Nx.new_axis(0), a[1] |> Nx.new_axis(0)}

    widget = TrainViz.Kino.Attention.new(layers, tokens: ~w(the cat sat on it))
    data = connect(widget)
    assert data.tokens == [~w(the cat sat on it)]
    assert [%{key: 0}] = data.epochs

    push_event(widget, "view", %{"example" => 0, "key" => 0})
    assert_receive {:event, "maps", %{layers: 2, heads: 2, q: 5, k: 5} = maps, _}, 2_000

    values = decode(Enum.at(Enum.at(maps.maps, 1), 0))
    expected = Nx.to_flat_list(a[1][0])
    for {v, e} <- Enum.zip(values, expected), do: assert_in_delta(v, e, 0.005)
    assert length(maps.means) == 2
    assert maps.rollout
  end

  test "padding beyond the tokens is cut off; one example per token list" do
    {raw, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {2, 1, 6, 6})
    widget = TrainViz.Kino.Attention.new([raw], tokens: [~w(a b c), ~w(d e f g h)])
    connect(widget)

    push_event(widget, "view", %{"example" => 1, "key" => 0})
    assert_receive {:event, "maps", %{example: 1, q: 5, k: 5, layers: 1}, _}, 2_000

    assert_raise ArgumentError, fn ->
      TrainViz.Kino.Attention.new(Axon.input("x"), tokens: ~w(a))
    end
  end

  test "live: a model whose output is its attention weights, at any epoch" do
    x = Axon.input("x", shape: {nil, 4, 3})
    q = Axon.dense(x, 3, name: "q")
    k = Axon.dense(x, 3, name: "k")

    weights =
      Axon.layer(
        fn q, k, _ ->
          s = Nx.dot(q, [2], [0], k, [2], [0])
          e = Nx.exp(Nx.subtract(s, Nx.reduce_max(s, axes: [-1], keep_axes: true)))
          e |> Nx.divide(Nx.sum(e, axes: [-1], keep_axes: true)) |> Nx.new_axis(1)
        end,
        [q, k],
        name: "weights"
      )

    {init, _} = Axon.build(weights)
    params = init.(Nx.template({1, 4, 3}, :f32), Axon.ModelState.empty())
    {input, _} = Nx.Random.normal(Nx.Random.key(2), shape: {3, 4, 3})

    widget =
      TrainViz.Kino.Attention.new(weights, input,
        tokens: [~w(a b c d), ~w(e f g h), ~w(i j k l)],
        id: :attn_live
      )

    data = connect(widget)
    assert data.live and data.epochs == []

    TrainViz.emit(%{}, %{type: :start, params: params})
    assert_broadcast_event(widget, "epochs", %{reset: true, epochs: [%{key: key}]})

    push_event(widget, "view", %{"example" => 2, "key" => key})
    assert_receive {:event, "maps", %{example: 2, layers: 1, heads: 1, q: 4} = maps, _}, 5_000

    rows = maps.maps |> hd() |> hd() |> decode() |> Enum.chunk_every(4)
    for r <- rows, do: assert_in_delta(Enum.sum(r), 1.0, 0.02)
  end
end
