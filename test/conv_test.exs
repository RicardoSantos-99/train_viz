defmodule Tycho.ConvTest do
  use ExUnit.Case, async: true

  alias Tycho.{Conv, Image}

  defp model do
    Axon.input("x", shape: {nil, 8, 8, 1})
    |> Axon.conv(4, kernel_size: 3, padding: :same, activation: :relu)
    |> Axon.max_pool(kernel_size: 2)
    |> Axon.conv(3, kernel_size: 3, padding: :same)
    |> Axon.flatten()
    |> Axon.dense(2, activation: :softmax)
  end

  defp params(model) do
    {init, _} = Axon.build(model, seed: 0)
    init.(Nx.template({1, 8, 8, 1}, :f32), Axon.ModelState.empty())
  end

  test "image layouts: guessed, channels first, flat rows" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {3, 4, 5, 1})
    img = Image.encode(x)
    assert {img.w, img.h, img.c, length(img.data)} == {5, 4, 1, 3}
    assert img.data |> hd() |> Base.decode64!() |> byte_size() == 20

    assert Image.encode(Nx.transpose(x, axes: [0, 3, 1, 2])).data == img.data
    assert Image.encode(Nx.reshape(x, {3, 4, 5})).data == img.data
    assert Image.encode(Nx.reshape(x, {3, 20}), {4, 5}).data == img.data

    # A pixel that is not a number is drawn as the lowest, and changes no other.
    for odd <- [:nan, :infinity, :neg_infinity] do
      broken = Nx.tensor([[[0.0, odd, 2.0, 4.0]]], type: :f32)
      assert [data] = Image.encode(broken).data
      assert Base.decode64!(data) == <<0, 0, 128, 255>>
      nothing = Nx.broadcast(Nx.tensor(odd, type: :f32), {1, 1, 4})
      assert Image.encode(nothing).data == [Base.encode64(<<0, 0, 0, 0>>)]
    end

    # The darkest value of all of x is 0, the brightest 255.
    all = img.data |> Enum.map(&Base.decode64!/1) |> Enum.join() |> :binary.bin_to_list()
    assert Enum.min(all) == 0 and Enum.max(all) == 255

    assert_raise ArgumentError, ~r/image: \{h, w\}/, fn -> Image.layout(Nx.iota({3, 20})) end
    assert_raise ArgumentError, ~r/needs 12/, fn -> Image.layout(Nx.iota({3, 20}), {3, 4}) end
    assert Image.option(x, false) == nil
  end

  test "filters: signed bytes, filter by filter, scaled by the largest weight" do
    # kernel {kh, kw, in, out} = {1, 2, 1, 2}: filter 0 is [1, -2], filter 1 is [0.5, 4].
    kernel = Nx.tensor([[[[1.0, 0.5]], [[-2.0, 4.0]]]])
    f = Conv.filters(kernel)
    assert {f.kh, f.kw, f.in, f.out, f.scale} == {1, 2, 1, 2, 4.0}
    <<a::signed-8, b::signed-8, c::signed-8, d::signed-8>> = Base.decode64!(f.data)
    assert [a, b, c, d] == [32, -64, 16, 127]

    assert Conv.filters(Nx.broadcast(1.0, {3, 3, 20, 70})).shown_in == 16
    assert Conv.filters(Nx.broadcast(1.0, {3, 3, 20, 70})).shown_out == 64
  end

  test "layers, maps and their sources" do
    model = model()
    state = params(model)
    {x, _} = Nx.Random.uniform(Nx.Random.key(2), shape: {5, 8, 8, 1})

    assert Conv.filter_layers(model) == ["conv_0", "conv_1"]
    assert Conv.filter_layers(model, state) == ["conv_0", "conv_1"]

    layers = Conv.map_layers(model, x)
    # conv_0 is shown after its activation; conv_1 has none.
    assert Enum.map(layers, &{&1.name, &1.source, &1.h, &1.channels}) ==
             [
               {"relu_0", "conv_0", 8, 4},
               {"max_pool_0", "conv_0", 4, 4},
               {"conv_1", "conv_1", 4, 3}
             ]

    [relu, _pool, conv] = Conv.maps(model, layers, max_channels: 3).(state, x[0..0])
    assert relu.shown == 3 and relu.channels == 4 and relu.lo >= 0
    assert relu.data |> Base.decode64!() |> byte_size() == 3 * 8 * 8
    # A signed map is centered on 0.
    if conv.lo < 0, do: assert(conv.lo == -conv.hi)

    # Also when every value is negative: none of them falls in the positive half.
    below =
      Axon.ModelState.update(state, %{
        "conv_1" => %{
          "kernel" => Nx.broadcast(0.0, {3, 3, 4, 3}),
          "bias" => Nx.tensor([-1.0, -0.5, -2.0])
        }
      })

    [_, _, conv] = Conv.maps(model, layers).(below, x[0..0])
    assert {conv.lo, conv.hi} == {-2.0, 2.0}
    assert conv.data |> Base.decode64!() |> :binary.bin_to_list() |> Enum.all?(&(&1 < 128))
  end
end

defmodule Tycho.Kino.ConvTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "sends the filters of each epoch and the maps on request" do
    model =
      Axon.input("x", shape: {nil, 6, 6, 1})
      |> Axon.conv(2, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 6, 6, 1}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(3), shape: {20, 6, 6, 1})
    y = Nx.iota({20}) |> Nx.remainder(3)

    widget =
      Tycho.Kino.Conv.new(model, x,
        y: y,
        examples: 4,
        classes: ~w(a b c),
        id: :conv_widget_test
      )

    data = connect(widget)
    assert data.indices == [0, 6, 13, 19]
    assert data.labels == [0, 0, 1, 1]
    assert data.images.w == 6 and length(data.images.data) == 4
    assert [%{name: "relu_0", source: "conv_0", h: 4, channels: 2}] = data.maps
    assert data.snapshots == []

    Tycho.emit(%{}, %{type: :start, epoch: 0, params: state.data})
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: state.data})

    assert_broadcast_event(widget, "snapshots", %{added: [start, first], kept: [0, 1]}, 2000)
    assert start.start and first.epoch == 0
    assert [%{name: "conv_0", kh: 3, out: 2}] = first.filters

    push_event(widget, "maps", %{"example" => 2, "key" => 1})
    assert_send_event(widget, "maps", %{example: 2, key: 1, layers: [map], probs: probs}, 2000)
    assert map.name == "relu_0" and length(probs) == 3

    data = connect(widget)
    assert length(data.snapshots) == 2

    Tycho.stop(:conv_widget_test)
  end

  test "image-shaped inputs give pictures in Examples, Confusion and Embeddings" do
    model =
      Axon.input("x", shape: {nil, 4, 4, 1})
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {x, _} = Nx.Random.uniform(Nx.Random.key(4), shape: {9, 4, 4, 1})
    y = Nx.iota({9}) |> Nx.remainder(3)

    examples = connect(Tycho.Kino.Examples.new(model, x, y, id: :conv_examples_test))
    assert examples.images.w == 4 and length(examples.images.data) == 9

    confusion = connect(Tycho.Kino.Confusion.new(model, x, y, id: :conv_confusion_test))
    assert length(confusion.opts.images.data) == 9

    embeddings = connect(Tycho.Kino.Embeddings.new(model, x, y, id: :conv_embeddings_test))
    assert embeddings.images.h == 4

    # Flat rows: only when asked, with the layout.
    flat = Nx.reshape(x, {9, 16})
    dense = Axon.input("x", shape: {nil, 16}) |> Axon.dense(3, activation: :softmax)
    assert connect(Tycho.Kino.Examples.new(dense, flat, y, id: :conv_flat_test)).images == nil

    assert connect(Tycho.Kino.Examples.new(dense, flat, y, image: {4, 4}, id: :conv_flat_test)).images.data ==
             examples.images.data

    for id <- [:conv_examples_test, :conv_confusion_test, :conv_embeddings_test, :conv_flat_test],
        do: Tycho.stop(id)
  end

  test "refuses a model with no convolution" do
    model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(2)

    assert_raise ArgumentError, ~r/no convolution/, fn ->
      Tycho.Kino.Conv.new(model, Nx.iota({3, 4}, type: :f32), image: {2, 2})
    end
  end
end
