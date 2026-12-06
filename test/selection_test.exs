defmodule TrainViz.SelectionTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias TrainViz.Selection
  alias TrainViz.Kino.{Attribution, Confusion, Embeddings, Examples}

  setup :configure_livebook_bridge

  defp data(n \\ 60) do
    x = Nx.iota({n, 4}, type: :f32) |> Nx.divide(n * 4)
    y = Nx.remainder(Nx.iota({n}), 3)
    {x, y}
  end

  defp model do
    Axon.input("x", shape: {nil, 4})
    |> Axon.dense(5, activation: :relu)
    |> Axon.dense(3, activation: :softmax)
  end

  test "widgets on the same data share a link; link: names it or turns it off" do
    {x, _} = data()
    assert Selection.link(x, []) == Selection.link(Nx.add(x, 0), [])
    assert Selection.link(x, []) != Selection.link(Nx.add(x, 1), [])
    assert Selection.link(x, []) != Selection.link(x[0..29], [])
    assert Selection.link(x, link: false) == nil
    assert Selection.link(x, link: :test) == Selection.link(Nx.add(x, 1), link: :test)
  end

  test "a selection reaches the other subscribers, not its source" do
    me = self()

    listener = fn link ->
      spawn(fn ->
        Selection.subscribe(link)
        send(me, :ready)

        receive do
          {:train_viz_select, row} -> send(me, {:got, self(), row})
        end
      end)
    end

    a = listener.(:one)
    b = listener.(:two)
    assert_receive :ready
    assert_receive :ready

    Selection.subscribe(:one)
    Selection.publish(:one, 7)
    assert_receive {:got, ^a, 7}
    refute_receive {:got, ^b, _}, 50
    refute_received {:train_viz_select, _}

    Selection.publish(nil, 1)
    :telemetry.detach({Selection, self()})
    Process.exit(b, :kill)
  end

  test "a point clicked in Embeddings is picked in Examples, Confusion and Attribution" do
    {x, y} = data()
    embeddings = Embeddings.new(model(), x, y, samples: 20, id: :sel_emb)
    examples = Examples.new(model(), x, y, samples: 30, id: :sel_ex)
    confusion = Confusion.new(model(), x, y, id: :sel_conf)
    attribution = Attribution.new(model(), x, y: y, examples: 4, id: :sel_attr)
    other = Examples.new(model(), Nx.add(x, 1), y, id: :sel_other)

    %{indices: emb_rows, linked: true} = connect(embeddings)
    connect(examples)
    connect(confusion)
    %{indices: attr_rows, labels: labels} = connect(attribution)
    connect(other)

    # A row Embeddings projects (one of 20) that is not one of Attribution's 4.
    row = Enum.at(emb_rows, 10)
    refute row in attr_rows
    push_event(embeddings, "select", %{"row" => row})

    assert_broadcast_event(examples, "select", %{row: ^row})
    assert_broadcast_event(confusion, "select", %{row: ^row})

    assert_broadcast_event(attribution, "select", %{
      example: 4,
      row: ^row,
      added: %{label: label, values: [_, _, _, _]}
    })

    assert label == Nx.to_number(y[row])
    # Neither the widget clicked nor one on other data.
    for w <- [embeddings, other] do
      ref = w.ref
      refute_receive {:runtime_broadcast, _, ^ref, {:event, "select", _, _}}, 50
    end

    # Attribution now explains it, and has it on reconnect.
    assert %{indices: rows, labels: new_labels} = connect(attribution)
    assert rows == attr_rows ++ [row] and new_labels == labels ++ [label]

    # A row it already has is just picked.
    push_event(examples, "select", %{"row" => hd(attr_rows)})
    assert_broadcast_event(attribution, "select", %{example: 0})
    assert_broadcast_event(embeddings, "select", %{row: 0})
    assert_broadcast_event(confusion, "select", %{row: 0})
  end

  test "Attribution adds a picked image with its picture" do
    x = Nx.iota({10, 4, 4}, type: :f32) |> Nx.divide(160)

    model =
      Axon.input("x", shape: {nil, 4, 4}) |> Axon.flatten() |> Axon.dense(2, activation: :softmax)

    attribution = Attribution.new(model, x, examples: 2, id: :sel_attr_img)
    %{indices: [0, 9], images: %{data: [_, _]}} = connect(attribution)

    Selection.publish(Selection.link(x, []), 4)

    assert_broadcast_event(attribution, "select", %{
      example: 2,
      added: %{image: image, values: nil}
    })

    assert is_binary(image)
    assert %{indices: [0, 9, 4], images: %{data: [_, _, ^image]}} = connect(attribution)
  end
end
