defmodule TrainViz.DataTest do
  use ExUnit.Case, async: true

  alias TrainViz.Data

  # 400 rows of 5 features with planted problems: feature 2 constant, feature 3 on a
  # scale 10,000 times larger, two NaN in feature 4, one extreme value, 10 copied rows
  # (2 of them with the other label), a 9:1 class balance, and a test set with 20 rows
  # taken from training and a shifted mean.
  defp planted do
    {x, key} = Nx.Random.normal(Nx.Random.key(1), shape: {400, 5})

    x =
      x
      |> Nx.put_slice([0, 2], Nx.broadcast(3.0, {400, 1}))
      |> then(&Nx.put_slice(&1, [0, 3], Nx.multiply(&1[[.., 3..3]], 10_000)))
      |> Nx.indexed_put(Nx.tensor([[5, 4], [17, 4]]), Nx.tensor([:nan, :nan], type: :f32))
      |> Nx.indexed_put(Nx.tensor([[42, 0]]), Nx.tensor([40.0]))
      |> then(&Nx.put_slice(&1, [100, 0], &1[20..29]))

    y = Nx.concatenate([Nx.broadcast(0, {360}), Nx.broadcast(1, {40})])
    y = Nx.put_slice(y, [100], Nx.tensor([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]))

    {xt, _} = Nx.Random.normal(key, 1.0, 1.0, shape: {100, 5})
    xt = Nx.put_slice(xt, [0, 0], x[200..219])
    yt = Nx.concatenate([Nx.broadcast(0, {90}), Nx.broadcast(1, {10})])
    {x, y, xt, yt}
  end

  test "finds the planted problems" do
    {x, y, xt, yt} = planted()
    r = Data.check(x, y, test: {xt, yt}, features: ~w(a b c d e), classes: ~w(cat dog))

    ids = Enum.map(r.findings, & &1.id)

    for id <-
          ~w(leakage nan conflicting imbalance duplicates drift outliers scale constant),
        do: assert(id in ids, "missing #{id} in #{inspect(ids)}")

    # Most serious first.
    assert hd(r.findings).level == "critical"

    assert r.leakage.rows == 20
    assert [0, 200] in r.leakage.pairs
    assert r.duplicates.rows == 10 and r.duplicates.conflicting == 2
    assert [20, 100] in r.duplicates.conflicting_examples

    assert [%{name: "cat", train: 358, test: 90}, %{name: "dog", train: 42, test: 10}] =
             r.classes

    c = Enum.find(r.features, &(&1.name == "c"))
    assert c.constant and c.std == 0.0 and c.histogram |> Enum.sum() == 400

    e = Enum.find(r.features, &(&1.name == "e"))
    # NaN are counted over every row: two planted, and nothing copied them.
    assert e.bad == 2
    assert Enum.sum(e.histogram) == 398

    assert hd(r.outliers).row == 42
    assert hd(r.outliers).score > 10

    drifted = Enum.map(r.drift, & &1.name)
    assert "a" in drifted or "b" in drifted
    refute r.image
  end

  test "statistics come from a sample, counts from every row" do
    {x, y, _, _} = planted()
    r = Data.check(x, y, samples: 100)
    assert r.sampled == 100 and r.rows == 400
    # NaN, duplicates and classes still see all 400 rows.
    assert Enum.find(r.features, &(&1.index == 4)).bad == 2
    assert r.duplicates.rows == 10
    assert Enum.map(r.classes, & &1.train) == [358, 42]
    assert r.features |> hd() |> Map.fetch!(:histogram) |> Enum.sum() == 100

    assert Data.check(x, y, sample: :all).sampled == 400
  end

  test "images: pixels as a whole, a mean image per class, outliers by distance" do
    # Class 0 is dark, class 1 bright; one bright image is labeled 0.
    {noise, _} = Nx.Random.uniform(Nx.Random.key(3), shape: {60, 1, 6, 6})
    level = Nx.concatenate([Nx.broadcast(0.1, {30}), Nx.broadcast(0.8, {30})])
    level = Nx.put_slice(level, [7], Nx.tensor([0.95]))
    x = noise |> Nx.multiply(0.1) |> Nx.add(Nx.reshape(level, {60, 1, 1, 1})) |> Nx.multiply(255)
    y = Nx.concatenate([Nx.broadcast(0, {30}), Nx.broadcast(1, {30})])

    r = Data.check(x, y)
    assert r.image == {6, 6, 1, :first}
    assert r.features == []
    assert Enum.sum(r.pixels.histogram) == 60 * 36
    assert length(r.means) == 2
    assert hd(r.outliers).row == 7
    assert "pixel_range" in Enum.map(r.findings, & &1.id)
  end

  test "integer data and plain labels" do
    x = Nx.tensor([[1, 2], [1, 2], [3, 4], [5, 6]], type: :u8)
    r = Data.check(x)
    assert r.classes == nil
    assert r.duplicates.rows == 1 and r.duplicates.conflicting == 0
    assert Enum.all?(r.features, &(&1.bad == 0))

    assert_raise ArgumentError, ~r/2 names/, fn -> Data.check(x, nil, features: ["a"]) end
    assert_raise ArgumentError, ~r/rows/, fn -> Data.check(x, Nx.tensor([0, 1])) end
  end

  describe "widget" do
    import Kino.Test

    setup :configure_livebook_bridge

    test "checks in the background, then sends the report" do
      {x, y, xt, yt} = planted()
      widget = TrainViz.Kino.Data.new(x, y, test: {xt, yt}, features: ~w(a b c d e))

      assert_broadcast_event(widget, "report", %{status: "done"} = view, 5000)
      assert view.rows == 400 and view.test_rows == 100

      assert Enum.find(view.features, &(&1.name == "b")) |> Map.has_key?(:shift) or
               Enum.find(view.features, &(&1.name == "a")) |> Map.has_key?(:shift)

      # Values of the rows the report names, with their labels.
      assert 42 in view.train.rows
      i = Enum.find_index(view.train.rows, &(&1 == 42))
      assert Enum.at(Enum.at(view.train.values, i), 0) == 40.0
      assert view.test.rows |> Enum.member?(0)

      # A later client gets it on connect.
      assert %{status: "done"} = connect(widget)
    end

    test "images: pictures of the rows and of the class means" do
      {x, _} = Nx.Random.uniform(Nx.Random.key(4), shape: {40, 5, 5})
      y = Nx.iota({40}) |> Nx.remainder(4)
      widget = TrainViz.Kino.Data.new(x, y)
      assert_broadcast_event(widget, "report", %{status: "done"} = view, 5000)
      assert view.image and view.means.images.w == 5 and length(view.means.classes) == 4
      assert length(view.train.images.data) == length(view.train.rows)
      assert length(view.train.labels) == length(view.train.rows)
    end

    test "wrong arguments raise in the cell; an error in the check is shown" do
      assert_raise ArgumentError, ~r/at least 2 rows/, fn ->
        TrainViz.Kino.Data.new(Nx.tensor([[1.0]]))
      end

      assert_raise ArgumentError, ~r/unknown option :tset \(did you mean :test\?\)/, fn ->
        TrainViz.Kino.Data.new(Nx.iota({4, 2}), tset: Nx.iota({2, 2}))
      end

      widget = TrainViz.Kino.Data.new(Nx.iota({4, 2}), test: Nx.iota({2, 3}))
      assert_broadcast_event(widget, "report", %{status: "error", message: msg}, 5000)
      assert msg =~ "different sizes"
    end
  end
end
