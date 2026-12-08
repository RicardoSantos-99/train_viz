defmodule TrainViz.TerminalTest do
  use ExUnit.Case, async: false

  alias TrainViz.Terminal

  setup do
    {:ok, device} = StringIO.open("")
    on_exit(fn -> Terminal.stop(:terminal_test) end)
    %{device: device}
  end

  defp output(device), do: device |> StringIO.contents() |> elem(1)

  defp run(name, losses, opts \\ []) do
    hyper = [lr: 0.1]

    TrainViz.emit(%{}, %{
      type: :start,
      run: name,
      epochs: 3,
      hyperparams: hyper,
      params_count: 1234
    })

    for {loss, e} <- Enum.with_index(losses) do
      TrainViz.emit(%{"loss" => loss}, %{type: :step, run: name, epoch: e, step: e * 4 + 2})

      TrainViz.emit(
        %{"loss" => loss, "accuracy" => 1 - loss, "validation_loss" => loss + 0.05},
        %{type: :epoch, run: name, epoch: e, step: e * 4 + 4}
      )
    end

    status = Keyword.get(opts, :status, :completed)
    TrainViz.emit(%{}, %{type: :done, run: name, status: status, epoch: length(losses) - 1})
  end

  test "a line per change made while it trains", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    TrainViz.emit(%{}, %{type: :start, run: "lr", epochs: 3})
    at = %{type: :change, run: "lr", epoch: 1, step: 9}
    TrainViz.emit(%{}, Map.merge(at, %{change: :learning_rate, value: 5.0e-4, previous: 1.0e-3}))
    TrainViz.emit(%{}, Map.merge(at, %{change: :checkpoint, reason: "overfitting"}))
    TrainViz.emit(%{}, Map.merge(at, %{change: :learning_rate, error: "cannot change"}))
    TrainViz.emit(%{}, Map.merge(at, %{change: :fork, variants: [[a: 1], [a: 2]]}))
    TrainViz.emit(%{}, Map.merge(at, %{change: :something_new}))

    assert output(device) |> String.split("\n", trim: true) |> tl() == [
             "↳ learning rate 0.001 → 0.0005  epoch 2, step 9",
             "↳ checkpoint (overfitting)  epoch 2, step 9",
             "↳ cannot change  epoch 2, step 9",
             "↳ forked into 2 branches  epoch 2, step 9"
           ]
  end

  test "a line per epoch, and a last line with the best", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    run("adam", [0.9, 0.5, 0.6])
    out = output(device)
    lines = String.split(out, "\n", trim: true)

    assert hd(lines) == "▶ adam · 3 epochs · 1.2 k parameters · lr=0.1"

    assert Enum.at(lines, 1) =~
             ~r/^✓ epoch 1\/3  loss 0\.9000 ▄  accuracy 0\.1000  val_loss 0\.9500  \d+ ms  ETA/

    assert Enum.at(lines, 3) =~ "loss 0.6000 █▁▃"
    # No ETA after the last epoch.
    refute Enum.at(lines, 3) =~ "ETA"

    assert List.last(lines) =~
             ~r/^■ adam completed in \d+ ms · best val_loss 0\.5500 \(epoch 1\)$/

    # Without progress, steps print nothing; without color, no escapes.
    refute out =~ "\e"
    assert length(lines) == 5
  end

  test "progress bar, problems, runs and stop", %{device: device} do
    {:ok, pid} =
      Terminal.start(id: :terminal_test, device: device, color: true, progress: true, run: "b")

    # Another run: not this terminal's.
    run("a", [0.5])
    assert output(device) == ""

    TrainViz.emit(%{}, %{type: :start, run: "b", epochs: 2})
    TrainViz.emit(%{"loss" => 0.5}, %{type: :step, run: "b", epoch: 0, step: 1})
    TrainViz.emit(%{"loss" => :nan}, %{type: :step, run: "b", epoch: 0, step: 2})
    TrainViz.emit(%{"loss" => 0.4}, %{type: :epoch, run: "b", epoch: 0, step: 2})
    TrainViz.emit(%{}, %{type: :done, run: "b", status: :halted, epoch: 0})

    out = output(device)
    # The bar, redrawn in place.
    assert out =~ "\r\e[2K  epoch 1/2"
    assert out =~ "loss 0.5000"
    # NaN: the problem, once, with what to do.
    assert [_] = Regex.scan(~r/✗ critical/, out)
    assert out =~ "step 2 (epoch 0) · loss became NaN or infinite"
    assert out =~ "Lower the learning rate"
    assert out =~ "b halted in"
    assert out =~ IO.ANSI.green()

    # Starting again with the same id replaces it.
    {:ok, other} = Terminal.start(id: :terminal_test, device: device)
    refute Process.alive?(pid)
    assert :ok = Terminal.stop(other)
    refute Process.alive?(other)
    refute Enum.any?(:telemetry.list_handlers([]), &(&1.id == :terminal_test))
  end

  test "options are checked" do
    assert_raise ArgumentError, ~r/unknown option/, fn -> Terminal.start(colour: false) end
  end
end
