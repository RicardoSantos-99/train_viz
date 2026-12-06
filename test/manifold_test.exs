defmodule TrainViz.ManifoldTest do
  use ExUnit.Case, async: true
  alias TrainViz.Manifold

  # Six clusters in 20 dimensions whose centers are close on the largest directions.
  defp clusters do
    key = Nx.Random.key(3)
    {centers, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {6, 20})
    {noise, _} = Nx.Random.normal(key, 0.0, 0.4, shape: {120, 20})
    labels = for i <- 0..119, do: rem(i, 6)
    {Nx.add(Nx.take(centers, Nx.tensor(labels)), noise), labels}
  end

  # The share of each point's 5 nearest neighbors that have its label.
  defp agreement(layout, labels) do
    labels = List.to_tuple(labels)

    layout
    |> Manifold.distances()
    |> Enum.with_index()
    |> Enum.map(fn {row, i} ->
      row
      |> Enum.with_index()
      |> Enum.reject(&(elem(&1, 1) == i))
      |> Enum.sort()
      |> Enum.take(5)
      |> Enum.count(fn {_, j} -> elem(labels, j) == elem(labels, i) end)
    end)
    |> Enum.sum()
    |> Kernel./(5 * tuple_size(labels))
  end

  test "distances are the squared Euclidean ones" do
    x = Nx.tensor([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]])
    assert Manifold.distances(x) == [[0.0, 25.0, 1.0], [25.0, 0.0, 20.0], [1.0, 20.0, 0.0]]
  end

  test "t-SNE and UMAP keep the clusters as neighbors" do
    {x, labels} = clusters()

    for method <- [:tsne, :umap] do
      layout = apply(Manifold, method, [x])
      assert Nx.shape(layout) == {120, 2}
      assert agreement(layout, labels) > 0.95, "#{method}"
    end
  end

  test "starting from a layout keeps the points close to it" do
    {x, labels} = clusters()

    layout = Manifold.tsne(x)
    again = Manifold.tsne(x, init: layout)
    moved = Nx.subtract(again, layout) |> Nx.abs() |> Nx.mean() |> Nx.to_number()
    assert moved < 0.05 * spread(layout)

    # UMAP keeps optimizing from the layout, so points move within their clusters (by
    # 10 to 20% of the spread, a little more or less from one platform's floats to
    # another's). What must stay is where each cluster is: far closer to the layout it
    # started from than a layout made from scratch is.
    layout = Manifold.umap(x)
    again = Manifold.umap(x, init: layout)
    fresh = Manifold.umap(x, seed: 142)
    warm = centroid_shift(again, layout, labels)
    assert warm < 0.6 * spread(layout)
    assert warm < 0.5 * centroid_shift(fresh, layout, labels)
  end

  # Mean distance from each point to the center of the layout.
  defp spread(layout),
    do:
      layout |> Nx.subtract(Nx.mean(layout, axes: [0])) |> Nx.abs() |> Nx.mean() |> Nx.to_number()

  # How far each label's center moved between two layouts, on average.
  defp centroid_shift(a, b, labels) do
    onehot = Nx.equal(Nx.new_axis(Nx.tensor(labels), 1), Nx.iota({1, 6}))

    center =
      &(Nx.dot(Nx.transpose(onehot), &1)
        |> Nx.divide(Nx.sum(onehot, axes: [0]) |> Nx.new_axis(1)))

    Nx.subtract(center.(a), center.(b))
    |> Nx.pow(2)
    |> Nx.sum(axes: [1])
    |> Nx.sqrt()
    |> Nx.mean()
    |> Nx.to_number()
  end

  test "a handful of points and duplicates do not break it" do
    x = Nx.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [5.0, 5.0]])

    for method <- [:tsne, :umap] do
      layout = apply(Manifold, method, [x])
      assert layout |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 0
    end
  end
end
