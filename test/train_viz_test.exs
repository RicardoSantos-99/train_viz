defmodule TrainVizTest do
  use ExUnit.Case, async: true

  test "better?/3 is lower for losses and errors, higher otherwise" do
    assert TrainViz.better?("loss", 0.1, 0.2)
    assert TrainViz.better?("validation_mean_absolute_error", 1, 2)
    assert TrainViz.better?(:accuracy, 0.9, 0.8)
    refute TrainViz.better?("validation_accuracy", 0.7, 0.8)
  end
end
