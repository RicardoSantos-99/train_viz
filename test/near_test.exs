defmodule Tycho.NearTest do
  use ExUnit.Case, async: true

  alias Tycho.Near

  @size 16
  # The window only in the middle: the plain backend is slow.
  @still [shifts: [0], zooms: [1.0], least: 200]

  # Smooth images, each a mix of a few waves.
  defp images(n, seed) do
    waves =
      for a <- 0..3, b <- 0..3, a + b > 0 do
        for y <- 0..(@size - 1), x <- 0..(@size - 1) do
          :math.cos(:math.pi() * a * (y + 0.5) / @size) *
            :math.cos(:math.pi() * b * (x + 0.5) / @size) / (a + b)
        end
      end
      |> Nx.tensor()

    {mix, _} = Nx.Random.normal(Nx.Random.key(seed), shape: {n, 15})

    mix
    |> Nx.dot(waves)
    |> Nx.multiply(30)
    |> Nx.add(120)
    |> Nx.reshape({n, @size, @size, 1})
  end

  defp noise(t, seed, scale) do
    {z, _} = Nx.Random.normal(Nx.Random.key(seed), 0.0, scale, shape: Nx.shape(t))
    Nx.add(t, z)
  end

  defp layout(c \\ 1), do: {@size, @size, c, :last}

  test "finds the images that are another one, changed, and no others" do
    x = images(220, 1)

    changed = [
      # brighter and with less contrast, compressed, mirrored
      x[3..4] |> Nx.multiply(0.6) |> Nx.add(70),
      noise(x[50..51], 2, 2.0),
      Nx.reverse(x[[100..101, .., .., ..]], axes: [2])
    ]

    test = Nx.concatenate([images(20, 3) | changed])
    r = Near.search(x, test, layout(), true, @still)

    assert r.rows == 6 and r.searched == 26 and r.of == 26 and r.group == nil
    found = r.pairs |> Enum.map(fn {j, i, _} -> {j, i} end) |> Enum.sort()
    assert found == [{20, 3}, {21, 4}, {22, 50}, {23, 51}, {24, 100}, {25, 101}]
    assert Enum.all?(r.pairs, fn {_, _, alike} -> alike > 0.99 end)

    # Those left are told as the most alike, and nothing more.
    assert length(r.alike) == 12 and Enum.all?(r.alike, fn {j, _, _} -> j < 20 end)
  end

  test "also where it was moved or cropped" do
    x = images(200, 4)
    moved = Nx.concatenate([x[[7..7, .., 1..15, ..]], x[[7..7, .., 15..15, ..]]], axis: 2)

    assert [{0, 7, still}] = Near.search(x, moved, layout(), true, @still).pairs
    r = Near.search(x, moved, layout(), true, zooms: [1.0], least: 200)
    assert [{0, 7, alike}] = r.pairs
    assert alike > 0.998 and still < 0.96

    # Moved down as well, the middle of it is no longer enough.
    far = Nx.concatenate([moved[[.., 1..15, .., ..]], moved[[.., 15..15, .., ..]]], axis: 1)
    assert Near.search(x, far, layout(), true, @still).rows == 0
    assert [{0, 7, _}] = Near.search(x, far, layout(), true, zooms: [1.0], least: 200).pairs
  end

  test "a doubtful copy counts among many, and not alone" do
    x = images(220, 18)
    clean = images(20, 19)
    doubtful = noise(x[0..0], 20, 14.0)
    found = &(Near.search(x, &1, layout(), true, @still).pairs |> Enum.map(fn {j, _, _} -> j end))

    assert found.(Nx.concatenate([clean, doubtful])) == []
    many = found.(Nx.concatenate([clean, doubtful, noise(x[10..69], 21, 2.0)]))
    assert Enum.sort(many) == Enum.to_list(20..80)
  end

  test "within one set, each is found from the other, and none from itself" do
    x = Nx.concatenate([images(200, 5), noise(images(200, 5)[9..9], 6, 1.0)])
    r = Near.search(x, nil, layout(), true, @still)
    assert r.pairs |> Enum.map(fn {j, i, _} -> {j, i} end) |> Enum.sort() == [{9, 200}, {200, 9}]
  end

  test "when all come in groups none stands out, and the groups are told" do
    frames = fn n, each, seed ->
      images(n, seed)
      |> Nx.new_axis(1)
      |> Nx.broadcast({n, each, @size, @size, 1})
      |> Nx.reshape({n * each, @size, @size, 1})
      |> noise(seed + 1, 1.5)
    end

    assert Near.search(frames.(30, 8, 7), nil, layout(), true, @still).group == 7
    assert Near.search(images(240, 9), nil, layout(), true, @still).group == nil
  end

  test "reads the same from any order of the channels, and large images" do
    x = Nx.concatenate([images(200, 10), images(200, 11), images(200, 12)], axis: 3)
    test = Nx.concatenate([noise(x[0..2], 13, 1.0), noise(x[0..2], 14, 120.0)])
    r = Near.search(x, test, layout(3), true, @still)
    assert r.rows == 3

    first = &Nx.transpose(&1, axes: [0, 3, 1, 2])
    flat = &Nx.reshape(&1, {:auto, @size * @size * 3})
    assert Near.search(first.(x), first.(test), {@size, @size, 3, :first}, true, @still) == r
    assert Near.search(flat.(x), flat.(test), layout(3), true, @still) == r

    # Wider than what is compared: a strip of the images, each pixel as 4.
    strip = & &1[[.., 4..11, .., 0..0]]

    wide = fn t ->
      n = Nx.axis_size(t, 0)
      t |> Nx.new_axis(3) |> Nx.broadcast({n, 8, @size, 4, 1}) |> Nx.reshape({n, 8, @size * 4, 1})
    end

    pairs = fn r -> r.pairs |> Enum.map(fn {j, i, _} -> {j, i} end) |> Enum.sort() end
    {x, test} = {strip.(x), strip.(test)}
    r = Near.search(x, test, {8, @size, 1, :last}, true, @still)
    assert pairs.(r) == [{0, 0}, {1, 1}, {2, 2}]
    r = Near.search(wide.(x), wide.(test), {8, @size * 4, 1, :last}, true, @still)
    assert pairs.(r) == [{0, 0}, {1, 1}, {2, 2}]
  end

  test "does not look when told not to, with few images, or without a backend for it" do
    x = images(200, 15)
    assert Near.search(x, x[0..3], layout(), false, @still) == nil
    assert Near.search(x, x[0..3], layout(), true) == nil
    assert Near.search(x, x[0..3], layout(), nil, @still) == nil
  end

  test "an image without any contrast is like no other" do
    x = images(200, 16)
    test = Nx.concatenate([Nx.broadcast(5.0, {2, @size, @size, 1}), noise(x[1..1], 17, 1.0)])
    assert %{rows: 1, pairs: [{2, 1, _}]} = Near.search(x, test, layout(), true, @still)
  end
end
