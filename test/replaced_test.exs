defmodule Tycho.ReplacedTest do
  use ExUnit.Case, async: false
  import Kino.Test

  setup :configure_livebook_bridge

  test "listen/3 tells the listener whose place is taken, and only that one" do
    me = self()

    listen =
      &Tycho.listen(:replaced_test, fn _, _ -> :ok end, [replaced: fn -> send(me, &1) end] ++ &2)

    listen.(:all, [])
    listen.(:a, run: "a")
    refute_received _
    listen.(:a2, run: :a)
    assert_received :a
    refute_received _
    Tycho.stop(:replaced_test)
    refute_received _
  end

  test "a replaced widget says so, to the pages open now and to those that open later" do
    old = Tycho.Kino.Progress.new(id: :replaced_widget)
    connect(old)
    refute_receive {:event, "tycho_replaced", _, _}, 50

    new = Tycho.Kino.Progress.new(id: :replaced_widget)
    assert_broadcast_event(old, "tycho_replaced", text)
    assert text =~ "id: :second"

    # A page that opens after it was replaced.
    connect(old)
    assert_broadcast_event(old, "tycho_replaced", ^text)

    connect(new)
    refute_receive {:runtime_broadcast, "js_live", _, {:event, "tycho_replaced", _, _}}, 50

    # A widget with messages of its own still takes them, and one per run is no takeover.
    a = Tycho.Kino.Progress.new(id: :replaced_widget, run: "a")
    connect(a)
    refute_receive {:runtime_broadcast, "js_live", _, {:event, "tycho_replaced", _, _}}, 50
    Tycho.stop(:replaced_widget)
  end

  test "Curves, drawn by Kino.VegaLite, says it under its chart" do
    frame = Kino.Frame.new(placeholder: false)
    Tycho.Kino.Curves.replaced(frame)
    assert [%Kino.Markdown{}] = Kino.Frame.get_items(frame)
    Tycho.Kino.Curves.replaced(%{frame | pid: spawn(fn -> :ok end)})
  end
end
