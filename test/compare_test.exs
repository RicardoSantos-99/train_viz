defmodule TrainViz.Kino.CompareTest do
  use ExUnit.Case, async: false
  alias TrainViz.Kino.Compare

  test "takes steps and epochs from several runs without crashing" do
    layout = Compare.new(id: :test_compare, metrics: [:loss, "accuracy"])
    assert %Kino.Layout{} = layout

    for {run, lr} <- [{"slow", 0.001}, {:fast, 0.1}, {nil, nil}], step <- 0..3 do
      hyper = if lr, do: %{lr: lr}, else: %{}
      meta = %{type: :step, step: step, run: run, hyperparams: hyper}
      TrainViz.emit(%{"loss" => 1.0 / (step + 1), "accuracy" => step / 4}, meta)
    end

    TrainViz.emit(%{}, %{type: :epoch, epoch: 0, run: "slow", params: %{}})
    # an epoch from a run that has not sent any steps yet
    TrainViz.emit(%{}, %{type: :epoch, epoch: 0, run: "new", params: %{}})

    assert :telemetry.list_handlers([:train_viz, :event])
           |> Enum.any?(&(&1.id == :test_compare))

    TrainViz.stop(:test_compare)
  end

  test "validation values become dashed points at the run's step and new columns" do
    state = %{}

    {[p], state} =
      Compare.validation(
        state,
        "a",
        %{},
        %{"validation_loss" => 0.5, "loss" => 0.4},
        %{step: 30},
        ["loss", "accuracy"]
      )

    assert %{metric: "loss", step: 30, split: "validation", raw: 0.5} = p

    {[], state} = Compare.validation(state, "a", %{}, %{}, %{}, ["loss"])
    {_, state} = Compare.validation(state, "a", %{}, %{"validation_loss" => 0.7}, %{}, ["loss"])

    assert state["a"].best["validation_loss"] == 0.5
    assert state["a"].last["validation_loss"] == 0.7

    assert Compare.columns(state, ["loss", "accuracy"]) ==
             [
               "run",
               "hyperparams",
               "epochs",
               "loss (last)",
               "loss (best)",
               "val loss (last)",
               "val loss (best)",
               "accuracy (last)",
               "accuracy (best)"
             ]
  end
end
