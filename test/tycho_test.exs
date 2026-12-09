defmodule TychoTest do
  use ExUnit.Case, async: false

  test "better?/3 is lower for losses and errors, higher otherwise" do
    assert Tycho.better?("loss", 0.1, 0.2)
    assert Tycho.better?("validation_mean_absolute_error", 1, 2)
    assert Tycho.better?(:accuracy, 0.9, 0.8)
    refute Tycho.better?("validation_accuracy", 0.7, 0.8)
  end

  test "one listener per id and run: other runs live side by side, the same one is replaced" do
    me = self()
    to = fn tag -> fn _m, meta -> send(me, {tag, meta.run}) end end

    Tycho.listen(:core_test, to.(:a1), run: "a")
    Tycho.listen(:core_test, to.(:b), run: "b")
    Tycho.listen(:core_test, to.(:a2), run: "a")

    Tycho.emit(%{}, %{type: :step, run: "a"})
    Tycho.emit(%{}, %{type: :step, run: "b"})
    assert_received {:a2, "a"}
    assert_received {:b, "b"}
    refute_received {:a1, _}

    # An atom and a string name the same run.
    Tycho.listen(:core_test, to.(:atom), run: :c)
    Tycho.emit(%{}, %{type: :step, run: "c"})
    assert_received {:atom, "c"}

    Tycho.stop(:core_test)
    Tycho.emit(%{}, %{type: :step, run: "b"})
    refute_received {:b, _}
  end
end
