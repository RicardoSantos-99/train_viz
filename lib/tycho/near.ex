defmodule Tycho.Near do
  @moduledoc false
  # Images that are almost another one: resized, compressed again, a little brighter,
  # cropped or moved, mirrored, or the same thing photographed twice.
  #
  # How alike two images must be depends on the images: two photos of different moles
  # correlate at 0.995, and two of the same one, from another angle, at 0.92. So an image is
  # not compared with a threshold but with its own neighbors. Where no image is a copy, the
  # distances to the nearest, the second, the third... grow in a known way: among points
  # spread evenly in m dimensions, (d1 / d11)^m is the least of 10 uniform numbers. A copy is
  # far closer than that allows. The dimension m comes from the images themselves (Levina and
  # Bickel, 2004).
  #
  # That sees an image with a few copies. When all of them have many (the frames of a video),
  # close neighbors are the rule and none stands out. Then the distances give it away as a
  # whole: they grow slowly up to the size of a group, and jump. See `jump/1`.

  # Each image is seen as 8 x 8 averages of a window, without its mean brightness and its
  # contrast. The window of a training image is the middle of it; the one of the image looked
  # for moves, grows and is mirrored.
  @side 8
  @frame 24 / 28
  @shifts for s <- -2..2, do: s / 28
  @zooms [0.9, 1.0, 1 / 0.9]

  # The most an image is reduced to before: enough for the windows to move by less than one
  # of its pixels.
  @small 56

  # With fewer images the eleventh neighbor can be of another kind, and the nearest looks like
  # a copy next to it: 5 of 40 samples of 200 digits had a false one, and none of 500.
  @least 500
  # A copy by chance: in one of a hundred sets without any, and where there are many, one of a
  # hundred of them (Benjamini and Hochberg, 1995). With the first alone, 385 of the 10
  # thousand test images of CIFAR-10 had a copy, and the next hundred were copies as well.
  @chance 1.0e-2
  # The dimension at a distance is never much less than further away, except in groups.
  @fall 0.5

  # Ranks between which the dimension is measured.
  @bands [{2, 11}, {11, 21}, {21, 41}, {41, 81}, {81, 161}, {161, 321}, {321, 641}]

  # Pairs of images compared by default. Without a backend for it, 10 thousand take a minute.
  @pairs 50_000_000

  @doc """
  Images of `test` almost the same as one of `x`, or, without `test`, images of `x` almost
  the same as another. `layout` is that of `Tycho.Image.layout/2`, `ask` the option `:near`:
  nil looks at as many as it can in a few seconds, true at all of them. For the tests,
  `shifts:` and `zooms:` move the window less, and `least:` is enough images.

  Returns nil when it did not look, or

      %{rows, searched, of, pairs, alike, group}

  `pairs` has the copies, the most striking first, as `{row, row of x, correlation}`, and
  `alike` the next ones, which chance explains. `group` is how many images almost the same
  each has when most of them do.
  """
  def search(x, test, layout, ask \\ nil, opts \\ []) do
    n = Nx.axis_size(x, 0)
    of = if test, do: Nx.axis_size(test, 0), else: n

    case if(ask != false and n >= (opts[:least] || @least), do: looked_at(of, n, ask)) do
      nil ->
        nil

      picked ->
        x = reduce(x, layout)
        base = describe(x, box(0.5, @frame, axis(x, 2)), box(0.5, @frame, axis(x, 3)))

        near =
          if(test, do: reduce(test, layout), else: x)
          |> neighbors(picked, base, test == nil, opts)

        read(near, picked, of)
    end
  end

  # The rows to look for: all of them, evenly spaced ones, or nil.
  defp looked_at(of, n, ask) do
    most = max(div(@pairs, n), 100)

    cond do
      ask == true or (fast?() and of <= most) -> Enum.to_list(0..(of - 1))
      fast?() -> for i <- 0..(most - 1), do: div(i * of, most)
      true -> nil
    end
  end

  defp fast? do
    backend = with {backend, _} <- Nx.default_backend(), do: backend

    backend != Nx.BinaryBackend or
      Nx.Defn.default_options()[:compiler] not in [nil, Nx.Defn.Evaluator]
  end

  ## The images as windows

  # As `{n, c, h, w}` of f32, each side at most @small.
  defp reduce(x, {h, w, c, order}) do
    n = axis(x, 0)
    shape = if order == :last, do: {n, h, w, c}, else: {n, c, h, w}
    x = Nx.reshape(x, shape)

    if h <= @small and w <= @small do
      x = if order == :last, do: Nx.transpose(x, axes: [0, 3, 1, 2]), else: x
      Nx.as_type(x, :f32)
    else
      axis = if order == :last, do: 1, else: 2
      rows = box(0.5, 1.0, h, min(h, @small))
      cols = box(0.5, 1.0, w, min(w, @small))
      small = Nx.Defn.jit(fn t, r, c -> t |> Nx.as_type(:f32) |> shrink(r, c, axis) end)

      for(i <- 0..(n - 1)//2000, size = min(2000, n - i)) do
        x |> Nx.slice_along_axis(i, size, axis: 0) |> small.(rows, cols)
      end
      |> Nx.concatenate()
    end
  end

  # `rows` and `cols` average the pixels of each box. The height is at `axis`, and the width
  # takes its place once the height goes to the end.
  defp shrink(t, rows, cols, axis),
    do: t |> Nx.dot([axis], rows, [1]) |> Nx.dot([axis], cols, [1])

  # The share of each pixel of a side in each of `parts` equal boxes, over `size` of the side
  # around `center`.
  defp box(center, size, pixels, parts \\ @side) do
    for b <- 0..(parts - 1) do
      from = (center - size / 2 + b * size / parts) * pixels
      to = from + size * pixels / parts
      for p <- 0..(pixels - 1), do: max(0.0, min(to, p + 1.0) - max(from, p * 1.0)) / (to - from)
    end
    |> Nx.tensor(type: :f32)
  end

  defp axis(t, i), do: Nx.axis_size(t, i)

  defp describe(t, rows, cols) do
    t = t |> shrink(rows, cols, 2) |> then(&Nx.reshape(&1, {axis(&1, 0), :auto}))
    t = Nx.subtract(t, Nx.mean(t, axes: [1], keep_axes: true))
    size = t |> Nx.multiply(t) |> Nx.sum(axes: [1], keep_axes: true) |> Nx.sqrt()
    Nx.divide(t, Nx.max(size, 1.0e-6))
  end

  # Where the window of the image looked for can be, all inside it.
  defp windows(h, w, opts) do
    for zoom <- opts[:zooms] || @zooms, size = min(1.0, @frame * zoom) do
      at = for s <- opts[:shifts] || @shifts, abs(s) <= (1 - size) / 2 + 1.0e-9, do: 0.5 + s
      rows = Enum.map(at, &box(&1, size, h))
      cols = Enum.map(at, &box(&1, size, w))
      for r <- rows, c <- cols, c <- [c, Nx.reverse(c, axes: [0])], do: {r, c}
    end
    |> List.flatten()
  end

  ## Neighbors

  # Of each picked image: the distances to its nearest, by rank, and which one is the first.
  defp neighbors(t, picked, base, self?, opts) do
    n = axis(base, 0)
    bands = Enum.filter(@bands, fn {_, to} -> to <= max(11, div(n, 4)) end)
    {_, k} = List.last(bands)
    windows = windows(axis(t, 2), axis(t, 3), opts)
    base = Nx.transpose(base)

    closer =
      Nx.Defn.jit(fn best, t, rows, cols, base ->
        Nx.max(best, t |> describe(rows, cols) |> Nx.dot(base))
      end)

    # (Both results of top_k leave whole: with the second cut to a column in here, some
    # versions of XLA sort every distance, and MNIST took 12 s and not 3.)
    nearest =
      Nx.Defn.jit(fn best, own ->
        itself = Nx.equal(Nx.iota(Nx.shape(best), axis: 1), Nx.new_axis(own, 1))
        {best, at} = best |> then(&Nx.select(itself, -1.0, &1)) |> Nx.top_k(k: k)
        {Nx.sqrt(Nx.max(Nx.subtract(2.0, Nx.multiply(2.0, best)), 1.0e-8)), at}
      end)

    {distances, first} =
      picked
      |> Enum.chunk_every(250)
      |> Enum.map(fn rows ->
        part = Nx.take(t, Nx.tensor(rows))
        none = Nx.broadcast(-1.0, {length(rows), n})
        best = Enum.reduce(windows, none, fn {r, c}, best -> closer.(best, part, r, c, base) end)
        own = if self?, do: rows, else: Enum.map(rows, fn _ -> -1 end)
        {distances, first} = nearest.(best, Nx.tensor(own))
        {distances, Nx.to_flat_list(first[[.., 0]])}
      end)
      |> Enum.unzip()

    %{distances: Nx.concatenate(distances), first: Enum.concat(first), bands: bands}
  end

  defp read(%{distances: distances, first: first, bands: bands}, picked, of) do
    log = Nx.log(distances)
    mean = log |> Nx.mean(axes: [0]) |> Nx.to_list() |> List.to_tuple()
    at = fn rank -> elem(mean, rank - 1) end

    # Among points spread evenly, log(d_b / d_a) is on average the sum of 1/i, for i from a to
    # b - 1, over the dimension.
    dimensions =
      for {a, b} <- bands,
          do: Enum.sum(for(i <- a..(b - 1), do: 1 / i)) / max(at.(b) - at.(a), 1.0e-9)

    m = Enum.max(dimensions)
    count = length(picked)

    ranked =
      Enum.zip([picked, first, column(distances, 1), column(distances, 11)])
      |> Enum.map(fn {row, other, d1, d11} ->
        {chance(d1 / d11, m), {row, other, Float.round(1 - d1 * d1 / 2, 4)}}
      end)
      |> Enum.sort()

    {copies, rest} = Enum.split(ranked, copies(ranked, count))

    %{
      rows: length(copies),
      searched: count,
      of: of,
      pairs: Enum.map(copies, &elem(&1, 1)),
      alike: rest |> Enum.take(12) |> Enum.map(&elem(&1, 1)),
      group: if(fall(dimensions) < @fall, do: jump(log))
    }
  end

  # How many of the first are copies: the longest list in which chance explains @chance of it.
  defp copies(ranked, count) do
    for({{p, _}, k} <- Enum.with_index(ranked, 1), p * count < @chance * k, do: k)
    |> List.last(0)
  end

  defp column(t, rank), do: Nx.to_flat_list(t[[.., rank - 1]])

  # Of the least of 10 uniform numbers being at most `ratio` to the power `m`.
  defp chance(ratio, m) do
    u = :math.pow(min(ratio, 1.0), m)
    if u < 1.0e-6, do: 10 * u, else: 1 - :math.pow(1 - u, 10)
  end

  # The least of each dimension over the largest of those further away. The dimension seen at
  # a longer distance is the same or less, so this is about 1 or more; past the last image of
  # a group the distances jump, which reads as hardly any dimension.
  defp fall([_]), do: 1.0

  defp fall([d | further]),
    do: min(d / Enum.max(further), if(tl(further) == [], do: 1.0, else: fall(further)))

  # How many neighbors come before the longest jump, for the median image.
  defp jump(log) do
    k = axis(log, 1)

    Nx.subtract(log[[.., 1..(k - 1)]], log[[.., 0..(k - 2)]])
    |> Nx.argmax(axis: 1)
    |> Nx.to_flat_list()
    |> Enum.sort()
    |> then(&(Enum.at(&1, div(length(&1), 2)) + 1))
  end
end
