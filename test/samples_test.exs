defmodule Tycho.SamplesTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Kino.Samples

  setup :configure_livebook_bridge

  test "shows each kind of result" do
    assert %{kind: "text", items: ["hi"]} = Samples.show("hi")
    assert %{kind: "text", items: ["a", "b"]} = Samples.show(["a", "b"])

    assert %{kind: "rows", right: 1, scored: 2, rows: [r1, r2]} =
             Samples.show([{"1+1", "2", "2"}, {"2+2", "5", "4"}])

    assert r1 == %{input: "1+1", output: "2", expected: "2", ok: true}
    assert r2.ok == false

    assert %{kind: "rows", right: nil, rows: [%{input: nil, output: "x"}]} =
             Samples.show([%{output: "x"}])

    assert %{kind: "images", images: %{w: 4, h: 3, data: [_, _]}} =
             Samples.show(Nx.iota({2, 3, 4}))

    assert %{kind: "images", images: %{w: 2, h: 2}} = Samples.show(Nx.iota({3, 4}), {2, 2})

    # What a generator that diverged gives.
    assert_raise ArgumentError, ~r/pixels of these images are not all numbers/, fn ->
      Samples.show(Nx.broadcast(Nx.tensor(:nan, type: :f32), {2, 3, 4}))
    end

    assert %{kind: "text", items: [t]} = Samples.show(%{a: 1})
    assert t =~ "a: 1"
  end

  test "runs the function at the start and after each epoch, with the weights" do
    me = self()

    widget =
      Samples.new(
        fn state, epoch ->
          send(me, {:called, state, epoch})
          "epoch #{inspect(epoch)}"
        end,
        id: :samples_test
      )

    assert %{entries: [], busy: false} = connect(widget)

    params = %{"dense" => %{"kernel" => Nx.tensor([[1.0]])}}
    Tycho.emit(%{}, %{type: :start, epoch: 0, params: params})
    assert_receive {:called, %Axon.ModelState{data: ^params}, nil}, 2000

    assert_broadcast_event(
      widget,
      "entry",
      %{entry: %{epoch: nil, kind: "text", items: ["epoch nil"]}, keys: [1]},
      2000
    )

    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})
    assert_broadcast_event(widget, "entry", %{entry: %{epoch: 0, items: ["epoch 0"]}}, 2000)
    assert %{entries: [_, _]} = connect(widget)
  end

  test "every: N, and errors shown, not raised" do
    widget = Samples.new(fn _ -> raise "boom" end, every: 2, id: :samples_test_2)
    connect(widget)

    params = %{"d" => %{"k" => Nx.tensor(1.0)}}
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})
    Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: params})

    assert_broadcast_event(
      widget,
      "entry",
      %{entry: %{epoch: 1, kind: "error", message: "boom"}},
      2000
    )

    refute_received {:runtime_broadcast, _, _, {:event, "entry", %{entry: %{epoch: 0}}, _}}
  end

  test "an epoch that ends while the function runs waits; the latest replaces it" do
    me = self()

    widget =
      Samples.new(
        fn _, epoch ->
          Process.sleep(150)
          send(me, {:ran, epoch})
          "ok"
        end,
        id: :samples_test_3
      )

    connect(widget)
    params = %{"d" => %{"k" => Nx.tensor(1.0)}}
    for e <- 0..3, do: Tycho.emit(%{}, %{type: :epoch, epoch: e, params: params})

    assert_receive {:ran, 0}, 2000
    assert_receive {:ran, 3}, 2000
    refute_received {:ran, 1}
    refute_received {:ran, 2}
  end

  test "a new run drops what was still being made for the previous one" do
    widget =
      Samples.new(
        fn _, epoch ->
          if epoch == 0, do: Process.sleep(300)
          "made for #{inspect(epoch)}"
        end,
        id: :samples_test_4
      )

    connect(widget)
    params = %{"d" => %{"k" => Nx.tensor(1.0)}}
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})
    Tycho.emit(%{}, %{type: :start, epoch: 0, params: params})

    assert_broadcast_event(widget, "entry", %{entry: %{epoch: nil}}, 2000)
    ref = widget.ref
    refute_receive {:runtime_broadcast, _, ^ref, {:event, "entry", _, _}}, 500
    assert %{entries: [%{epoch: nil}]} = connect(widget)
  end
end
