defmodule Tycho.TargetsTest do
  # A y with several columns is one class per row only when its rows are one-hot.
  use ExUnit.Case, async: true

  alias Tycho.{Calibration, Data, Embeddings, Examples, Slices}

  @labels Nx.tensor([[1, 1, 0], [0, 1, 0], [0, 0, 0], [1, 1, 1]])
  @numbers Nx.tensor([[0.5, -2.0, 100.0], [3.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.5, 2.0, 3.0]])

  test "what the columns of y are" do
    for {y, is} <- [
          {Nx.tensor([2, 0, 1]), :column},
          {Nx.tensor([[2.5], [0.1]]), :column},
          {Nx.tensor([[0, 1, 0], [1, 0, 0]]), :classes},
          {Nx.tensor([[[0, 1, 0]], [[1, 0, 0]]]), :classes},
          # Smoothed labels, the shares another model gives, and -1 for "not".
          {Nx.tensor([[0.05, 0.9, 0.05], [0.9, 0.05, 0.05]]), :classes},
          {Nx.tensor([[-1, 1], [1, -1]]), :classes},
          {@labels, :columns},
          {@numbers, :columns},
          {Nx.tensor([[0.0, 1.0], [:nan, 0.0]]), :columns}
        ],
        do: assert({y, Tycho.Args.targets(y)} == {y, is})
  end

  test "no class is made up from several labels or several numbers" do
    assert Examples.labels!(Nx.tensor([[[0, 1, 0]], [[1, 0, 0]]])) == [1, 0]
    assert Examples.labels!(Nx.tensor([[-1, 1], [1, -1]])) == [1, 0]

    for y <- [@labels, @numbers] do
      assert_raise ArgumentError,
                   ~r/Tycho.Calibration needs one class per row, and y has 3 col/,
                   fn ->
                     Calibration.observe(Nx.broadcast(0.5, {4, 3}), y)
                   end
    end

    assert Embeddings.labels(@labels) == {:values, [1.0, 0.0, 0.0, 1.0]}
    assert Embeddings.labels(@numbers) == {:values, [0.5, 3.0, 0.0, 1.5]}
  end

  test "the data check looks at x, and says that y was not checked" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 3})

    for y <- [Nx.greater(x, 0), x] do
      r = Data.check(x[0..39], y[0..39], test: {x[40..59], y[40..59]})
      assert r.outputs == 3 and r.classes == nil
      assert [%{id: "several_outputs", level: "info", detail: detail}] = r.findings
      assert detail =~ "y has 3 columns that are not one-hot"
    end

    assert Data.check(x, x[[.., 0]]).outputs == nil
    assert Data.check(x).outputs == nil
  end

  test "the slices measure one output, and say which" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 3})
    off = Nx.add(x, Nx.tensor([1.0, 2.0, 3.0]))

    assert %{task: :regression, metric: "mean absolute error (output 0)", error: one} =
             Slices.find(off, x, x)

    assert %{metric: "mean absolute error (output 2)", error: three} =
             Slices.find(off, x, x, output: 2)

    assert_in_delta one, 1.0, 1.0e-5
    assert_in_delta three, 3.0, 1.0e-5
    assert Slices.find(off[[.., 0]], x[[.., 0]], x).metric == "mean absolute error"
  end

  test "one label at a time, as the error says" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 3})
    y = Nx.greater(x, 0)

    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :sigmoid)
    one = Axon.nx(model, & &1[[.., 1..1]])
    state = model |> Axon.build() |> elem(0) |> then(& &1.(x, Axon.ModelState.empty()))

    observed = Calibration.observe(Axon.predict(one, state, x), y[[.., 1]])
    assert observed.n == 60
  end
end
