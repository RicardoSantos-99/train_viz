defmodule Tycho.DiagnosisTest do
  use ExUnit.Case, async: false

  alias Tycho.Diagnosis

  @moduletag :tmp_dir

  defp epoch(state, e, loss, run \\ "d"),
    do: Diagnosis.observe(state, %{"loss" => loss}, %{type: :epoch, epoch: e, run: run})

  defp reported(source, findings, opts),
    do: Map.merge(%{type: :findings, source: source, findings: findings}, Map.new(opts))

  test "gathers the health checks and what the analyses report, most serious first" do
    state = Diagnosis.new()
    assert Diagnosis.summary(state).headline == "Nothing found yet."

    state =
      Diagnosis.observe(
        state,
        %{},
        reported(
          "calibration",
          [
            %{id: "overconfident", level: "warning", title: "Overconfident", detail: "a"},
            %{id: "temperature", level: :info, title: "Temperature", detail: "b"}
          ],
          epoch: 3,
          key: :one
        )
      )

    state = Enum.reduce(0..3, state, &epoch(&2, &1, 1.0 / (&1 + 1)))
    state = Diagnosis.observe(state, %{"loss" => :nan}, %{type: :step, step: 9, epoch: 4})

    [first, second, third] = Diagnosis.findings(state)

    assert %{source: "health", id: "nan", level: "critical", epoch: 4, active: true} = first
    assert first.widget == Tycho.Kino.Health and first.hint
    assert %{source: "calibration", id: "overconfident", level: "warning", epoch: 3} = second
    assert second.widget == Tycho.Kino.Calibration
    assert %{id: "temperature", level: "info"} = third

    summary = Diagnosis.summary(state)
    assert summary.counts == %{"critical" => 1, "warning" => 1, "info" => 1, "good" => 0}
    assert summary.headline =~ ~r/^1 critical problem and 1 warning\. First: /
    assert summary.epoch == 3

    # A source that reports again replaces only its own; another key stays apart.
    state =
      state
      |> Diagnosis.observe(%{}, reported("calibration", [], key: :one))
      |> Diagnosis.observe(
        %{},
        reported("calibration", [%{"id" => "calibrated", "level" => "good", "title" => "Fine"}],
          key: :two,
          epoch: 4
        )
      )
      |> Diagnosis.observe(%{}, reported("data", [%{id: "dup", level: "info", title: "Dup"}], []))

    ids = state |> Diagnosis.findings() |> Enum.map(& &1.id)
    assert ids == ["nan", "dup", "calibrated"]

    # A new training starts over, but keeps what was reported before any epoch.
    state = Diagnosis.observe(state, %{}, %{type: :start})
    assert state |> Diagnosis.findings() |> Enum.map(& &1.id) == ["dup"]
    assert Diagnosis.summary(state).headline == "Nothing serious found (1 note)."
  end

  test "a run that compiles with EXLA is not told to" do
    timing = %{steps: 100, compute: 1.0, data: 0.01, overhead: 0.01, seconds: 1.02}

    hint = fn start ->
      Diagnosis.new()
      |> Diagnosis.observe(%{}, Map.put(start, :type, :start))
      |> Diagnosis.observe(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, timing: timing})
      |> Diagnosis.findings()
      |> Enum.find(&(&1.id == "compute"))
      |> Map.fetch!(:hint)
    end

    assert hint.(%{}) =~ "EXLA" and hint.(%{compiler: "Nx.Defn.Evaluator"}) =~ "EXLA"
    refute hint.(%{compiler: "EXLA"}) =~ "EXLA"
  end

  test "the same finding from two reporters of a source is listed once" do
    finding = %{id: "underconfident", level: "info", title: "Underconfident", detail: "same"}

    state =
      Diagnosis.new()
      |> Diagnosis.observe(%{}, reported("calibration", [finding], key: :overall, epoch: 2))
      |> Diagnosis.observe(%{}, reported("calibration", [finding], key: :by_class, epoch: 2))

    assert [%{id: "underconfident"}] = Diagnosis.findings(state)
    assert Diagnosis.summary(state).counts["info"] == 1

    other = %{finding | detail: "for class 1"}

    state =
      Diagnosis.observe(state, %{}, reported("calibration", [other], key: :by_class, epoch: 2))

    assert length(Diagnosis.findings(state)) == 2
  end

  test "a recorded run keeps what was reported during it", %{tmp_dir: dir} do
    path = Path.join(dir, "d.tycho")
    Tycho.record(path, run: "rec")
    Tycho.emit(%{}, %{type: :start, run: "rec", epochs: 3})

    Tycho.Diagnosis.report(:data, [%{id: "leak", level: :warning, title: "Leak", detail: "x"}],
      run: "rec"
    )

    for e <- 0..2 do
      Tycho.emit(%{"loss" => 1.0 / (e + 1)}, %{type: :epoch, epoch: e, run: "rec"})

      Tycho.Diagnosis.report(
        :slices,
        [%{id: "concentrated", level: "info", title: "Where #{e}", detail: "", extra: :dropped}],
        run: "rec",
        epoch: e
      )
    end

    Tycho.emit(%{}, %{type: :done, run: "rec", status: :completed, epoch: 2})
    Process.sleep(50)

    [run] = Tycho.Runs.list(dir)
    assert :findings in run.has
    assert :diagnosis in Tycho.Run.analyses(run)

    summary = Tycho.diagnose(path)

    assert [%{source: "data", id: "leak"}, %{source: "slices", title: "Where 2", epoch: 2}] =
             summary.findings

    assert summary.headline == "1 warning. First: Leak."
    assert Tycho.diagnose(run).findings == summary.findings

    assert_raise ArgumentError, ~r/unknown option/, fn -> Tycho.diagnose(path, foo: 1) end

    assert_raise ArgumentError, ~r/unknown option/, fn ->
      Diagnosis.report(:x, [], epochs: 1)
    end
  end

  test "the terminal prints what the analyses report" do
    {:ok, device} = StringIO.open("")
    {:ok, _} = Tycho.Terminal.start(device: device, color: false, progress: false, id: :dt)
    Tycho.emit(%{}, %{type: :start, run: "t", epochs: 2})
    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: "t"})

    Tycho.Diagnosis.report(
      :calibration,
      [
        %{
          id: "overconfident",
          level: "warning",
          title: "Overconfident",
          detail: "80% right, 95% sure",
          hint: "try T"
        }
      ],
      run: "t",
      epoch: 0
    )

    Tycho.Diagnosis.report(:calibration, [%{id: "calibrated", level: "good", title: "Fine"}],
      run: "t",
      epoch: 1
    )

    Tycho.emit(%{"loss" => 0.5}, %{type: :epoch, epoch: 1, run: "t"})
    Tycho.Terminal.stop(:dt)
    {_, out} = StringIO.contents(device)

    assert out =~ "⚠ warning · calibration, epoch 0 · Overconfident"
    assert out =~ "80% right, 95% sure" and out =~ "try T"
    refute out =~ "Fine"
  end
end

defmodule Tycho.Kino.DiagnosisTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "shows every finding as they come" do
    widget = Tycho.Kino.Diagnosis.new(run: "kd", id: :diagnosis_widget)
    data = connect(widget)
    assert data.headline == "Nothing found yet." and data.findings == [] and data.run == "kd"

    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: "kd"})
    Tycho.emit(%{"loss" => :nan}, %{type: :step, step: 5, epoch: 1, run: "kd"})

    Tycho.Diagnosis.report(:slices, [%{id: "even", level: "good", title: "No group"}],
      run: "kd",
      epoch: 1
    )

    Tycho.Diagnosis.report(:slices, [%{id: "x", level: "warning", title: "Other run"}],
      run: "elsewhere"
    )

    assert_broadcast_event(widget, "update", %{findings: [_ | _]}, 2000)
    Process.sleep(400)

    data = connect(widget)

    assert [%{source: "health", id: "nan", widget: "Tycho.Kino.Health"}, %{source: "slices"}] =
             data.findings

    assert data.counts["critical"] == 1 and data.counts["good"] == 1 and data.epoch == 0
    Tycho.stop(:diagnosis_widget)
  end
end
