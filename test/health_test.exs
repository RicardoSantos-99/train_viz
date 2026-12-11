defmodule Tycho.HealthTest do
  use ExUnit.Case, async: true
  alias Tycho.Health

  defp steps(state, values, from \\ 1) do
    values
    |> Enum.with_index(from)
    |> Enum.reduce(state, fn {v, i}, s ->
      Health.observe(s, %{"loss" => v}, %{type: :step, step: i, epoch: 0})
    end)
  end

  defp epochs(state, rows) do
    Enum.reduce(rows, state, fn {e, m}, s -> Health.observe(s, m, %{type: :epoch, epoch: e}) end)
  end

  defp ids(state), do: state |> Health.alerts() |> Enum.filter(& &1.active) |> Enum.map(& &1.id)

  test "a healthy decreasing loss raises nothing" do
    s = Health.new() |> steps(for i <- 1..100, do: 1.0 / i + 0.01 * :math.sin(i))
    assert ids(s) == []
  end

  test "NaN is critical and says where it started" do
    s =
      Health.new()
      |> steps([0.7, 0.6])
      |> Health.observe(%{"loss" => :nan}, %{type: :step, step: 3})

    assert [%{id: "nan", level: "critical", since: "step 3"}] = Health.alerts(s)

    # An epoch later, it is still where it started.
    s = Health.observe(s, %{"loss" => :nan}, %{type: :epoch, epoch: 0})
    assert [%{id: "nan", since: "step 3", last: "step 3", count: 1}] = Health.alerts(s)
  end

  test "NaN in a training that only reports epochs" do
    s = Health.new() |> epochs([{0, %{"loss" => 0.7}}, {1, %{"loss" => :infinity}}])
    assert [%{id: "nan", level: "critical", since: "epoch 1", title: title}] = Health.alerts(s)
    assert title == "loss became NaN or infinite"
    # Out of nowhere, it is the data that is looked at first; after a climb, the rate.
    assert hd(Health.alerts(s)).hint =~ "Check the data"
    sudden = Health.new() |> steps([0.7, 0.6, 0.5, :nan])
    assert [%{detail: "It was 0.5000 just before. " <> _, hint: hint}] = Health.alerts(sudden)
    assert hint =~ "look at the data first"
    climbed = Health.new() |> steps([0.7, 0.9, 2.5, :infinity])
    assert [%{detail: "It had climbed to 2.5000" <> _, hint: hint}] = Health.alerts(climbed)
    assert hint =~ "Lower the learning rate"
  end

  test "a metric that is NaN is not the end of the training" do
    # A precision of 0/0 in the first epochs, and the loss goes down.
    s =
      Health.new()
      |> Health.observe(%{"loss" => 0.7, "precision" => :nan}, %{type: :step, step: 1})

    assert [%{id: "nan_metric", level: "info", title: "precision is NaN or infinite"}] =
             Health.alerts(s)

    s = Health.observe(s, %{"loss" => 0.6, "precision" => 0.5}, %{type: :step, step: 2})
    assert ids(s) == []

    # The validation loss is worth a look, and stays said until it comes again as a number.
    s = Health.new() |> epochs([{0, %{"loss" => 1.0, "validation_loss" => :nan}}])
    assert [%{id: "nan_metric", level: "warning", active: true}] = Health.alerts(s)
    assert ids(steps(s, [0.9, 0.8])) == ["nan_metric"]
    assert ids(epochs(s, [{1, %{"loss" => 0.9, "validation_loss" => 0.95}}])) == []

    # With a loss that is NaN, the rest is too, and it is said once.
    s = Health.new() |> epochs([{0, %{"loss" => :nan, "validation_loss" => :nan}}])
    assert ids(s) == ["nan"]
    # The two losses of a GAN have other names.
    s = Health.new() |> Health.observe(%{"d_loss" => :nan}, %{type: :step, step: 1})
    assert ids(s) == ["nan"]
  end

  test "one batch whose loss is infinite, and the training goes on" do
    s = Health.new() |> steps([0.7, :infinity])
    assert ids(s) == ["nan"]
    assert ids(steps(s, [0.6, 0.5], 3)) == []
  end

  test "divergence, then recovery leaves the alert inactive" do
    s = Health.new() |> steps([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 8.0])
    # One high batch is not a divergence.
    assert ids(s) == []
    s = steps(s, [9.0, 12.0], 8)
    assert "diverging" in ids(s)
    s = steps(s, [0.9], 10)
    refute "diverging" in ids(s)
    assert [%{id: "diverging", active: false, since: "step 9 (epoch 0)"}] = Health.alerts(s)
    # It stays said for as long as the loss stays up there.
    up = Health.new() |> steps(List.duplicate(1.0, 5) ++ List.duplicate(8.0, 100))
    assert "diverging" in ids(up)
  end

  test "a learning rate that blows the loss up before the first reading" do
    run = fn losses, meta ->
      losses
      |> Enum.with_index(1)
      |> Enum.reduce(Health.new(), fn {v, i}, s ->
        Health.observe(s, %{"loss" => v}, Map.merge(%{type: :step, step: 10 * i}, meta))
      end)
    end

    # The mean of the first ten steps is already enormous: nothing to compare it with.
    assert ids(run.([8.0e3, 90.0, 20.0, 8.0, 6.0], %{})) == []
    s = run.([8.0e3, 90.0, 20.0, 8.0, 6.0], %{first_loss: 5.1})

    assert [%{id: "diverging", since: "step 10", active: false, detail: detail}] =
             Health.alerts(s)

    assert detail == "It is 8.00e+03, more than 100× the 5.1000 it started at."
    assert "diverging" in ids(run.([1.0e14, 1.0e14], %{first_loss: 5.1}))

    # What is left of the network says what did it, and not "try ReLU".
    grads = %{
      "dense_0" => %{"kernel" => Nx.tensor([[0.0]])},
      "dense_1" => %{"kernel" => Nx.tensor([[0.5]])}
    }

    s =
      Enum.reduce(0..6, s, fn e, s ->
        meta = %{type: :epoch, epoch: e, gradients: grads}
        Health.observe(s, %{"loss" => 5.2}, meta)
      end)

    hints = for a <- Health.alerts(s), a.active, into: %{}, do: {a.id, {a.level, a.hint}}
    assert {"warning", "The loss had blown up at step 10: " <> _} = hints["vanishing"]
    assert {"warning", "It had blown up at step 10, and " <> _} = hints["plateau"]
  end

  test "losses that go below zero" do
    :rand.seed(:exsss, {1, 2, 3})
    curve = fn from, to -> &(to + (from - to) * :math.exp(-&1 / 80)) end

    run = fn smooth ->
      f = &(smooth.(&1) + 0.08 * :rand.normal())

      Enum.reduce(0..11, Health.new(), fn e, s ->
        s = steps(s, for(i <- 0..49, do: f.(50 * e + i)), 50 * e)
        at = 50 * (e + 1)

        epochs(s, [{e, %{"loss" => f.(at), "validation_loss" => smooth.(at)}}])
      end)
    end

    # The log-likelihood of a density, and minus a similarity.
    for {from, to} <- [{1.4, -2.5}, {-0.5, -3.0}, {0.0, -0.95}], s = run.(curve.(from, to)) do
      assert Enum.reject(Health.alerts(s), &(&1.id == "plateau")) == []
    end

    # Up there, it is diverging all the same.
    s = Health.new() |> steps([-0.5, -0.6, -0.7, -0.9, -1.0, -1.1, 5.0, 9.0, 14.0])
    assert [%{id: "diverging", detail: detail}] = Health.alerts(s)
    assert detail =~ "it started at -0.7000 and has been as low as -1.1000"

    worse = for {e, v} <- Enum.with_index([0.5, -1.0, -2.0, -1.6, -1.2, -0.9]), do: {v, e}

    s =
      Health.new()
      |> epochs(for {e, v} <- worse, do: {e, %{"loss" => 0.5 - e, "validation_loss" => v}})

    assert [%{id: "overfitting", detail: detail}] = Health.alerts(s)
    assert detail =~ "best at epoch 2 (-2.0000) and is -0.9000 now, while"
  end

  test "repeated spikes and a noisy flat loss" do
    calm = List.duplicate([0.50, 0.52, 0.49, 0.51], 8) |> List.flatten()
    s = Health.new() |> steps(calm ++ [3.0] ++ calm ++ [3.0] ++ calm ++ [3.0])
    assert "spikes" in ids(s)
    # Three in a long training are not "again and again", and they are forgotten.
    long = List.duplicate(calm, 10) |> List.flatten()
    rare = long ++ [3.0] ++ long ++ [3.0] ++ long ++ [3.0] ++ calm
    assert Health.alerts(Health.new() |> steps(rare)) == []
    refute "spikes" in ids(steps(s, long ++ long, 100))
    # A loss that jumps and stays is at another level.
    moved = Health.new() |> steps(calm ++ List.duplicate(1.4, 60))
    refute "spikes" in ids(moved)

    noisy = for i <- 1..80, do: if(rem(i, 2) == 0, do: 0.3, else: 1.0)
    assert "noisy" in ids(Health.new() |> steps(noisy))

    # Learned: with almost nothing left of the loss, what is left always bounces.
    learned = for i <- 1..80, do: 0.01 * if(rem(i, 2) == 0, do: 0.3, else: 1.0)
    assert ids(Health.new() |> steps(List.duplicate(0.7, 10) ++ learned)) == []
    low = for e <- 0..9, do: {e, %{"loss" => if(e < 3, do: 0.7, else: 0.008 + rem(e, 2) * 0.015)}}
    assert ids(Health.new() |> epochs(low)) == []
  end

  test "weights that multiply while the loss falls are learning" do
    k = fn v -> %{"embedding_0" => %{"kernel" => Nx.tensor([[v, v], [v, v]])}} end

    run = fn losses ->
      losses
      |> Enum.with_index()
      |> Enum.reduce(Health.new(), fn {loss, e}, s ->
        Health.observe(s, %{"loss" => loss}, %{type: :epoch, epoch: e, params: k.(0.1 * 3 ** e)})
      end)
      |> ids()
    end

    refute "big_updates" in run.([0.7, 0.5, 0.4])
    assert "big_updates" in run.([0.7, 0.7, 0.71])
  end

  test "plateau and overfitting by epoch" do
    flat = for e <- 0..7, do: {e, %{"loss" => 0.4}}
    assert [%{id: "plateau", level: "info"}] = Health.alerts(Health.new() |> epochs(flat))
    # Where it started, it has learned nothing.
    s = Health.new() |> steps([0.41, 0.4, 0.4]) |> epochs(flat)
    assert [%{id: "plateau", level: "warning", title: title}] = Health.alerts(s)
    assert title == "The training loss is still where it started"

    rows =
      for {e, t, v} <- [
            {0, 0.6, 0.6},
            {1, 0.5, 0.5},
            {2, 0.45, 0.55},
            {3, 0.4, 0.6},
            {4, 0.35, 0.7}
          ],
          do: {e, %{"loss" => t, "validation_loss" => v}}

    s = Health.new() |> epochs(rows)
    assert [%{id: "overfitting", since: "epoch 4", detail: detail}] = Health.alerts(s)
    assert detail =~ "best at epoch 1"
    assert hd(Health.alerts(s)).hint =~ "look at the validation accuracy first"

    # The loss climbs with the answers still improving: stopping would throw them away.
    with_accuracy = fn values ->
      for({{e, m}, a} <- Enum.zip(rows, values), do: {e, Map.put(m, "validation_accuracy", a)})
      |> then(&epochs(Health.new(), &1))
      |> Health.alerts()
      |> hd()
    end

    better = with_accuracy.([0.6, 0.7, 0.74, 0.77, 0.78])
    assert better.detail =~ "was 70.0% at epoch 1 and is 78.0% now"
    assert better.hint =~ "do not stop there"
    assert with_accuracy.([0.6, 0.7, 0.7, 0.69, 0.68]).hint =~ "Stop earlier"
  end

  test "gradients, weights and dead neurons" do
    topo = Tycho.Topology.new(1, [{2, :relu}, {1, :sigmoid}])

    k = fn w ->
      %{
        "dense_0" => %{"kernel" => Nx.tensor([w]), "bias" => Nx.tensor([0.0, 0.0])},
        "dense_1" => %{"kernel" => Nx.tensor([[1.0], [1.0]]), "bias" => Nx.tensor([0.0])}
      }
    end

    s = Health.new(model: topo, inputs: Nx.tensor([[1.0], [2.0]]))

    s =
      Health.observe(s, %{}, %{
        type: :epoch,
        epoch: 0,
        params: k.([-1.0, -1.0]),
        gradients: k.([1.0e-9, 1.0e-9])
      })

    assert "dead" in ids(s)
    assert "vanishing" in ids(s)

    s =
      Health.observe(s, %{}, %{
        type: :epoch,
        epoch: 1,
        params: k.([5.0, 5.0]),
        gradients: k.([1.0e4, 1.0])
      })

    assert "exploding" in ids(s)
    assert "big_updates" in ids(s)
    refute "dead" in ids(s)

    s =
      Health.observe(s, %{}, %{
        type: :epoch,
        epoch: 2,
        params: k.([:nan, 1.0]) |> put_in(["dense_0", "kernel"], Nx.tensor([[:nan, 1.0]]))
      })

    assert "nan_weights" in ids(s)
    # sorted: critical first
    assert hd(Health.alerts(s)).level == "critical"

    # Taken back to a checkpoint: they are numbers again.
    s = Health.observe(s, %{}, %{type: :epoch, epoch: 3, params: k.([0.1, 0.2])})
    refute "nan_weights" in ids(s)
  end

  test "dead neurons: a note from a quarter of a layer, a warning from half, or where told" do
    topo = Tycho.Topology.new(1, [{6, :relu}, {1, :sigmoid}])

    # Neurons that only fire for inputs above their threshold.
    dead = fn s, epoch, count ->
      thresholds = for i <- 1..6, do: if(i <= count, do: -100.0, else: 0.0)

      params = %{
        "dense_0" => %{"kernel" => Nx.broadcast(1.0, {1, 6}), "bias" => Nx.tensor(thresholds)},
        "dense_1" => %{"kernel" => Nx.broadcast(1.0, {6, 1}), "bias" => Nx.tensor([0.0])}
      }

      Health.observe(s, %{}, %{type: :epoch, epoch: epoch, params: params})
    end

    few = Nx.iota({90, 1}, type: :f32)
    active = fn s -> for(a <- Health.alerts(s), a.active, do: {a.id, a.level}) end
    s = Health.new(model: topo, inputs: few)

    assert s |> dead.(0, 1) |> active.() == []

    # A third of the layer: it was silent.
    s = dead.(s, 1, 2)
    assert active.(s) == [{"some_dead", "info"}]
    assert [%{detail: detail, since: "epoch 1"}] = Health.alerts(s)
    assert detail =~ "dense_0 2/6 (33%) output zero on every one of the 90 rows"

    s = dead.(s, 2, 3)
    assert active.(s) == [{"dead", "warning"}]
    s = dead.(s, 3, 0)
    assert active.(s) == [] and length(Health.alerts(s)) == 2

    # A limit of one's own moves both.
    s = Health.new(model: topo, inputs: few, dead: 0.3)
    assert s |> dead.(0, 2) |> active.() == [{"dead", "warning"}]
    assert s |> dead.(0, 1) |> active.() == [{"some_dead", "info"}]
    s = Health.new(model: topo, inputs: few, dead: 1)
    assert s |> dead.(0, 5) |> active.() == [{"some_dead", "info"}]

    # On more rows they are alive: the count is as good as the rows it looked at.
    s = Health.new(model: topo, inputs: Nx.iota({2000, 1}, type: :f32))
    assert s |> dead.(0, 6) |> active.() == []

    for wrong <- [0, 1.5, :half],
        do:
          assert_raise(ArgumentError, ~r/dead: must be a share/, fn -> Health.new(dead: wrong) end)
  end

  test "vanishing relative to the layer that gets the most gradient" do
    grads = fn first ->
      %{
        "dense_0" => %{"kernel" => Nx.tensor([[first]])},
        "dense_1" => %{"kernel" => Nx.tensor([[0.1]])},
        "dense_2" => %{"kernel" => Nx.tensor([[0.5]])}
      }
    end

    s = Health.observe(Health.new(), %{}, %{type: :epoch, epoch: 0, gradients: grads.(2.0e-6)})
    alert = s |> Health.alerts() |> Enum.find(&(&1.id == "vanishing"))

    assert alert.detail =~
             "In dense_0 the gradient norm is over 10,000 times smaller than in dense_2"

    s = Health.observe(Health.new(), %{}, %{type: :epoch, epoch: 0, gradients: grads.(1.0e-3)})
    refute "vanishing" in ids(s)
  end

  test "with many layers, alerts name blocks" do
    params =
      for i <- 0..11, part <- ~w(query output), into: %{} do
        {"encoder.blocks.#{i}.#{part}", %{"kernel" => Nx.tensor([[1.0, 2.0]])}}
      end

    grads = Map.new(params, fn {n, _} -> {n, %{"kernel" => Nx.tensor([[1.0e-9, 0.0]])}} end)

    s =
      Health.observe(Health.new(), %{}, %{
        type: :epoch,
        epoch: 0,
        params: params,
        gradients: grads
      })

    alert = s |> Health.alerts() |> Enum.find(&(&1.id == "vanishing"))

    assert alert.detail =~ "encoder.blocks.0 (2 layers), encoder.blocks.1 (2 layers)"
    assert alert.detail =~ "and 6 more"

    s = Health.observe(Health.new(group: false), %{}, %{type: :epoch, epoch: 0, gradients: grads})
    alert = s |> Health.alerts() |> Enum.find(&(&1.id == "vanishing"))
    assert alert.detail =~ "encoder.blocks.0.output, encoder.blocks.0.query"
  end

  test "a gradient is exploding for its loss, and against the largest at first" do
    run = fn rows ->
      rows
      |> Enum.with_index()
      |> Enum.reduce(Health.new(), fn {{loss, a, b}, e}, s ->
        grads = %{
          "dense_0" => %{"kernel" => Nx.tensor([[a]])},
          "dense_1" => %{"kernel" => Nx.tensor([[b]])}
        }

        Health.observe(s, %{"loss" => loss}, %{type: :epoch, epoch: e, gradients: grads})
      end)
      |> ids()
    end

    # A target in the thousands.
    refute "exploding" in run.([{4.0e6, 5.0e4, 2.0e4}, {1.0e6, 3.0e4, 1.0e4}])
    # The first layer of a deep network, when it starts to learn.
    refute "exploding" in run.([{2.6, 1.0e-6, 0.5}, {2.5, 1.0e-2, 0.5}])
    assert "exploding" in run.([{2.6, 0.5, 0.5}, {2.5, 60.0, 0.5}])
    assert "exploding" in run.([{2.6, 5.0e3, 0.5}])
  end

  test "layers frozen on purpose are as they should be" do
    p = %{
      "body" => %{"kernel" => Nx.tensor([[1.0]])},
      "head" => %{"kernel" => Nx.tensor([[1.0]])}
    }

    g = %{
      "body" => %{"kernel" => Nx.tensor([[0.0]])},
      "head" => %{"kernel" => Nx.tensor([[0.4]])}
    }

    run = fn extra ->
      Enum.reduce(0..4, Health.new(), fn e, s ->
        p = put_in(p, ["head", "kernel"], Nx.tensor([[1.0 + 0.1 * e]]))
        meta = Map.merge(%{type: :epoch, epoch: e, params: p, gradients: g}, extra)
        Health.observe(s, %{"loss" => 1.0 / (e + 1)}, meta)
      end)
      |> ids()
    end

    assert run.(%{}) == ["vanishing", "frozen"]
    assert run.(%{frozen: ["body"]}) == []
  end

  test "frozen layers" do
    p = %{"d" => %{"kernel" => Nx.tensor([[1.0]])}}

    s =
      Enum.reduce(0..4, Health.new(), fn e, s ->
        Health.observe(s, %{}, %{type: :epoch, epoch: e, params: p})
      end)

    assert "frozen" in ids(s)
  end

  test "answers hardly better than always saying the most common class" do
    base = %{rows: 40_000, accuracy: 1 - 60 / 40_000}

    run = fn wrongs ->
      wrongs
      |> Enum.with_index()
      |> Enum.reduce(Health.new(), fn {wrong, e}, s ->
        m = %{"loss" => 0.01 / (e + 1), "validation_accuracy" => 1 - wrong / 40_000}
        Health.observe(s, m, %{type: :epoch, epoch: e, baseline: base})
      end)
    end

    # Every training starts there: nothing before the third epoch.
    assert ids(run.([60, 60])) == []
    assert [%{id: "one_class", level: "warning"} = a] = Health.alerts(run.([60, 55, 52]))
    assert a.detail =~ "wrong 52 times in 40000 (accuracy 99.87%)"
    assert a.detail =~ "would be 60 times (99.85%)"
    # Over once it finds them, and then forgotten.
    assert Health.alerts(run.([60, 55, 52, 20])) == []
    # Without the share of the most common class, nothing to compare with.
    s =
      Health.new()
      |> epochs(for e <- 0..4, do: {e, %{"loss" => 0.1, "validation_accuracy" => 0.5}})

    refute "one_class" in ids(s)
  end

  test "a recurrent layer with the gradient of its last step" do
    meta = %{
      type: :epoch,
      epoch: 0,
      last_step_only: %{layers: ["lstm_0", "lstm_1"], nx: "0.13.1"}
    }

    assert [a] = Health.new() |> Health.observe(%{"loss" => 0.5}, meta) |> Health.alerts()
    assert a.id == "last_step_only" and a.level == "critical"
    assert a.title == "lstm_0, lstm_1 learn from the last step alone"
    assert a.detail =~ "Nx 0.13.1" and a.hint =~ "unroll: :static"
  end
end

defmodule Tycho.Kino.HealthTest do
  use ExUnit.Case, async: false

  test "the widget stops the run on the alerts in halt_on" do
    w = Tycho.Kino.Health.new(id: :test_health, halt_on: [:nan], run: "h")
    Tycho.Control.reset("h")
    Tycho.emit(%{"loss" => 0.5}, %{type: :step, step: 1, run: "h"})
    Tycho.emit(%{"loss" => :nan}, %{type: :step, step: 2, run: "h"})
    :sys.get_state(w.pid)
    assert Tycho.Control.status("h") == :stop
    Tycho.Control.reset("h")
    Tycho.stop(:test_health)
  end
end
