defmodule Tycho.ArchitectureTest do
  use ExUnit.Case, async: true
  alias Tycho.Architecture

  test "folds activations and dropout into the layer before them" do
    model =
      Axon.input("x", shape: {nil, 784})
      |> Axon.dense(128, activation: :relu)
      |> Axon.dropout(rate: 0.2)
      |> Axon.dense(10, activation: :softmax)

    %{nodes: nodes, size: size} = Architecture.from_axon(model)

    assert Enum.map(nodes, & &1.ops) == [
             ["input"],
             ["dense", "relu", "dropout"],
             ["dense", "softmax"]
           ]

    assert Enum.map(nodes, & &1.shape) == [[nil, 784], [nil, 128], [nil, 10]]
    assert size == 784 * 128 + 128 + 128 * 10 + 10
    [input, first, second] = nodes
    assert first.parents == [input.id]
    assert second.parents == [first.id]
    assert first.layer == "dense_0"
    assert input.layer == nil

    assert Enum.sort_by(first.params, & &1.name) == [
             %{name: "bias", shape: [128], size: 128},
             %{name: "kernel", shape: [784, 128], size: 784 * 128}
           ]
  end

  test "an activation stays a node of its own when its layer feeds something else too" do
    x = Axon.input("x", shape: {nil, 4})
    h = Axon.dense(x, 4, name: "d")
    out = Axon.add(Axon.relu(h, name: "act"), h, name: "skip")
    nodes = Architecture.from_axon(out).nodes
    assert Enum.map(nodes, & &1.name) == ["x", "d", "act", "skip"]
    assert Enum.find(nodes, &(&1.name == "d")).ops == ["dense"]
  end

  test "convolutions, pooling and open sizes" do
    model =
      Axon.input("x", shape: {nil, 28, 28, 1})
      |> Axon.conv(8, kernel_size: 3, activation: :relu)
      |> Axon.max_pool(kernel_size: 2)
      |> Axon.flatten()
      |> Axon.dense(10)

    shapes = Map.new(Architecture.from_axon(model).nodes, &{&1.op, &1.shape})
    assert shapes["conv"] == [nil, 26, 26, 8]
    assert shapes["max_pool"] == [nil, 13, 13, 8]
    assert shapes["flatten"] == [nil, 13 * 13 * 8]

    tokens = Axon.input("t", shape: {nil, nil})
    seq = tokens |> Axon.embedding(50, 16) |> Axon.layer_norm()
    [_, emb, norm] = Architecture.from_axon(seq).nodes
    assert emb.shape == [nil, nil, 16]
    assert norm.shape == [nil, nil, 16]
    assert emb.size == 50 * 16
  end

  test "a model with two inputs" do
    a = Axon.input("a", shape: {nil, 3})
    b = Axon.input("b", shape: {nil, 2})
    out = Axon.concatenate(a, b) |> Axon.dense(1)
    nodes = Architecture.from_axon(out).nodes
    assert Enum.count(nodes, &(&1.op == "input")) == 2
    concat = Enum.find(nodes, &(&1.op == "concatenate"))
    assert length(concat.parents) == 2
    assert concat.shape == [nil, 5]
  end

  test "layer statistics: norms, spread, histogram, update and gradients" do
    params = %{
      "dense_0" => %{"kernel" => Nx.tensor([[3.0, 4.0]]), "bias" => Nx.tensor([0.0, 0.0])},
      "steps" => %{"count" => Nx.tensor(3, type: :s64)}
    }

    previous = %{
      "dense_0" => %{"kernel" => Nx.tensor([[3.0, 3.0]]), "bias" => Nx.tensor([0.0, 0.0])}
    }

    gradients = %{
      "dense_0" => %{"kernel" => Nx.tensor([[0.6, 0.8]]), "bias" => Nx.tensor([0.0, 0.0])}
    }

    %{"dense_0" => s} = stats = Architecture.layer_stats(params, previous, gradients)
    refute Map.has_key?(stats, "steps")
    assert_in_delta s.norm, 5.0, 1.0e-6
    assert_in_delta s.mean, 3.5, 1.0e-6
    assert_in_delta s.std, 0.5, 1.0e-6
    assert_in_delta s.update, 1.0 / :math.sqrt(18), 1.0e-6
    assert_in_delta s.grad, 1.0, 1.0e-6
    assert s.size == 4
    assert s.hist.lo == 3.0 and s.hist.hi == 4.0
    assert Enum.sum(s.hist.counts) == 2

    assert %{"dense_0" => alone} = Architecture.layer_stats(params)
    refute Map.has_key?(alone, :update)
    refute Map.has_key?(alone, :grad)
  end

  test "large layers are sampled for the histogram, not for the norm" do
    big = Nx.broadcast(1.0, {400, 400})
    %{"big" => s} = Architecture.layer_stats(%{"big" => %{"kernel" => big}})
    assert_in_delta s.norm, 400.0, 1.0e-3
    assert Enum.sum(s.hist.counts) <= 50_000
  end
end

defmodule Tycho.TopologyImageTest do
  use ExUnit.Case, async: true

  test "an image input flattened into dense layers is a chain that keeps the image's shape" do
    model =
      Axon.input("pixels", shape: {nil, 28, 28})
      |> Axon.flatten()
      |> Axon.dense(32, activation: :relu)
      |> Axon.dense(10, activation: :softmax)

    t = Tycho.Topology.from(model)
    assert t.input == %{name: "pixels", units: 784, image: [28, 28, 1]}
    assert Enum.map(t.layers, & &1.units) == [32, 10]

    color = Axon.input("x", shape: {nil, 8, 8, 3}) |> Axon.flatten() |> Axon.dense(2)
    assert Tycho.Topology.from(color).input.image == [8, 8, 3]
  end

  test "forward flattens images" do
    t = Tycho.Topology.new(4, [{1, :linear}])
    params = %{"dense_0" => %{"kernel" => Nx.broadcast(1.0, {4, 1}), "bias" => Nx.tensor([0.0])}}
    [out] = Tycho.Topology.forward(t, params, Nx.iota({2, 2, 2}, type: :f32))
    assert Nx.to_flat_list(out) == [6.0, 22.0]
  end

  test "a recurrent layer is one box, with the weights of its gates" do
    input = Axon.input("x", shape: {nil, 24, 7})
    {sequence, {_c, h}} = Axon.lstm(input, 16)

    last = sequence |> Axon.nx(& &1[[.., -1, ..]]) |> Axon.dense(1)
    map = Tycho.Architecture.from_axon(last)
    assert Enum.map(map.nodes, & &1.op) == ["input", "lstm", "nx", "dense"]
    lstm = Enum.at(map.nodes, 1)
    # 4 gates of 16 units, each with 7 inputs, the 16 of the state and a bias.
    assert lstm.size == 4 * 16 * (7 + 16 + 1) and lstm.shape == [nil, 24, 16]
    assert lstm.layer == "lstm_0" and lstm.parents == [hd(map.nodes).id]
    assert "input_kernel.wif" in Enum.map(lstm.params, & &1.name)

    # Only its last state used.
    map = Tycho.Architecture.from_axon(Axon.dense(h, 1))
    assert Enum.map(map.nodes, &{&1.op, &1.shape}) |> Enum.at(1) == {"lstm", [nil, 16]}

    {init, _} = Axon.build(last, seed: 0)
    params = init.(Nx.template({1, 24, 7}, :f32), Axon.ModelState.empty()).data
    stats = Tycho.Architecture.layer_stats(params, params)
    assert stats["lstm_0"].size == lstm.size and stats["lstm_0"].update == 0.0

    # The gradient flow, the histograms and the health read it as they do the others.
    assert [{"dense_0", _}, {"lstm_0", %{"kernel" => k}}] = Tycho.Topology.kernel_layers(params)
    assert Nx.shape(k) == {4 * 16 * (7 + 16)}
    x = Nx.broadcast(0.0, {3, 24, 7})
    names = last |> Tycho.Embeddings.layers(x) |> Enum.map(& &1.name)
    assert names == ["input", "lstm_0_output_sequence", "nx_0"]
  end
end
