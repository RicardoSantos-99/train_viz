defmodule TrainVizTest do
  use ExUnit.Case, async: false

  test "better?/3 is lower for losses and errors, higher otherwise" do
    assert TrainViz.better?("loss", 0.1, 0.2)
    assert TrainViz.better?("validation_mean_absolute_error", 1, 2)
    assert TrainViz.better?(:accuracy, 0.9, 0.8)
    refute TrainViz.better?("validation_accuracy", 0.7, 0.8)
  end

  test "one listener per id and run: other runs live side by side, the same one is replaced" do
    me = self()
    to = fn tag -> fn _m, meta -> send(me, {tag, meta.run}) end end

    TrainViz.listen(:core_test, to.(:a1), run: "a")
    TrainViz.listen(:core_test, to.(:b), run: "b")
    TrainViz.listen(:core_test, to.(:a2), run: "a")

    TrainViz.emit(%{}, %{type: :step, run: "a"})
    TrainViz.emit(%{}, %{type: :step, run: "b"})
    assert_received {:a2, "a"}
    assert_received {:b, "b"}
    refute_received {:a1, _}

    # An atom and a string name the same run.
    TrainViz.listen(:core_test, to.(:atom), run: :c)
    TrainViz.emit(%{}, %{type: :step, run: "c"})
    assert_received {:atom, "c"}

    TrainViz.stop(:core_test)
    TrainViz.emit(%{}, %{type: :step, run: "b"})
    refute_received {:b, _}
  end
end
