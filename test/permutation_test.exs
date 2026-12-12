defmodule Tycho.PermutationTest do
  use ExUnit.Case, async: true

  alias Tycho.Permutation

  defp combinations(_, 0), do: [[]]
  defp combinations([], _), do: []

  defp combinations([h | t], k),
    do: Enum.map(combinations(t, k - 1), &[h | &1]) ++ combinations(t, k)

  defp centered(values) do
    mean = Enum.sum(values) / length(values)
    Enum.map(values, &(&1 - mean))
  end

  defp z_of(p), do: Permutation.normal_quantile(-:math.log(p))

  # Units whole in the slice or out of it: every way to choose 5 of 16 can be listed.
  for name <- [:normal, :skewed, :one_far_out] do
    test "whole units: what listing every deal gives (#{name})" do
      :rand.seed(:exsss, {1, 2, 3})

      totals =
        case unquote(name) do
          :normal -> for _ <- 1..16, do: :rand.normal()
          :skewed -> for _ <- 1..16, do: :rand.normal() ** 4
          :one_far_out -> [10.0 | for(_ <- 1..15, do: 0.1 * :rand.normal())]
        end
        |> centered()

      deals =
        0..15
        |> Enum.to_list()
        |> combinations(5)
        |> Enum.map(fn units -> {Enum.sum(for(i <- units, do: Enum.at(totals, i))), units} end)
        |> Enum.sort(:desc)

      # The k-th worst deal: k of the 4368 are as bad or worse.
      # The tail is what is asked of it: at most 1 in 20.
      for k <- [1, 3, 10, 40, 200] do
        {_, inside} = Enum.at(deals, k - 1)

        units =
          for {t, i} <- Enum.with_index(totals),
              do: if(i in inside, do: {t, t, 1.0}, else: {0.0, t, 0.0})

        assert_in_delta Permutation.z(units), z_of(k / length(deals)), 0.15
      end
    end
  end

  test "units in part: what drawing the deals and the signs gives" do
    for seed <- 1..8 do
      :rand.seed(:exsss, {seed, 2, 3})
      # One of the totals is far from the others in most of these: the hard case.
      totals = centered(for _ <- 1..12, do: 40 * abs(:rand.normal()) ** 3)
      shares = for _ <- 1..12, do: :rand.uniform(9) / 40
      within = for _ <- 1..12, do: 1.5 * :rand.normal()
      sum = fn shares, within -> Enum.sum(Enum.zip_with(totals, shares, &(&1 * &2)) ++ within) end
      x = sum.(shares, within)

      units = Enum.zip_with([totals, shares, within], fn [t, q, w] -> {q * t + w, t, q} end)

      draws = 20_000

      worse =
        Enum.count(1..draws, fn _ ->
          signs = for w <- within, do: if(:rand.uniform() < 0.5, do: w, else: -w)
          sum.(Enum.shuffle(shares), signs) >= x
        end)

      if x > 0 and worse < draws / 2,
        do: assert_in_delta(Permutation.z(units), z_of((worse + 1) / draws), 0.15),
        else: assert(Permutation.z(units) < 0.15)
    end
  end

  test "every row a unit: the z of a plain mean" do
    :rand.seed(:exsss, {4, 5, 6})
    errors = centered(for _ <- 1..2000, do: :rand.normal())
    sigma = :math.sqrt(Enum.sum(for(e <- errors, do: e * e)) / 2000)

    units =
      for {e, i} <- Enum.with_index(errors),
          do: if(i < 200 and e > -1, do: {e, e, 1.0}, else: {0.0, e, 0.0})

    inside = for {e, _, 1.0} <- units, do: e
    c = length(inside)
    plain = Enum.sum(inside) / (sigma * :math.sqrt(c * (2000 - c) / 1999))

    assert plain > 2
    assert_in_delta Permutation.z(units), plain, 0.1
  end

  # The chance of k more +1s than -1s in m of n rows, of which p are +1 and q are -1, is a
  # sum of counts of ways. Few rows that weigh are the hard case: there a normal is far off.
  test "every row a unit, few of them not 0: what counting every way gives" do
    log_fact = fn n -> Enum.reduce(1..n//1, 0.0, &(:math.log(&1) + &2)) end
    ways = fn n, k -> log_fact.(n) - log_fact.(k) - log_fact.(n - k) end

    for {n, p, q, m, k} <- [
          {800, 14, 0, 51, 5},
          {800, 14, 12, 51, 5},
          {800, 13, 14, 206, 8},
          {800, 760, 0, 120, 120},
          {800, 100, 90, 80, 22},
          {300, 6, 0, 30, 4},
          {3000, 600, 0, 300, 90}
        ] do
      exact =
        for a <- 0..min(p, m),
            b <- 0..min(q, m),
            a - b >= k,
            (m - a - b) in 0..(n - p - q),
            do: :math.exp(ways.(p, a) + ways.(q, b) + ways.(n - p - q, m - a - b) - ways.(n, m))

      mean = (p - q) / n
      values = [{-1 - mean, q}, {0 - mean, n - p - q}, {1 - mean, p}]
      z = Permutation.rows_z(k - m * mean, m, {n, values}, 1.0)
      assert_in_delta z, z_of(Enum.sum(exact)), 0.1

      # The same, told row by row: the slice has the last k rows and the first zeros.
      rows = Enum.flat_map(values, fn {v, c} -> List.duplicate(v, c) end)

      units =
        for {v, i} <- Enum.with_index(rows) do
          if i >= n - k or i in q..(q + m - k - 1)//1, do: {v, v, 1.0}, else: {0.0, v, 0.0}
        end

      assert_in_delta Permutation.z(units, 1.0), z, 1.0e-6
    end
  end

  # All the wrong rows in the slice: the first step of the climb went far past the top, and
  # the z was 0. It is now a little under the exact one, never over.
  test "every row a unit, all the wrong ones in the slice" do
    log_fact = fn n -> Enum.reduce(1..n//1, 0.0, &(:math.log(&1) + &2)) end
    ways = fn n, k -> log_fact.(n) - log_fact.(k) - log_fact.(n - k) end

    for {n, w, m} <- [{2000, 4, 65}, {1000, 4, 40}, {1000, 6, 20}, {1000, 8, 20}, {2000, 10, 200}] do
      exact = :math.exp(ways.(n - w, m - w) - ways.(n, m))
      mean = w / n
      z = Permutation.rows_z(w - m * mean, m, {n, [{-mean, n - w}, {1 - mean, w}]}, 1.0)
      assert z <= z_of(exact) + 0.05 and z >= z_of(exact) - 0.3
    end
  end

  test "many different values are put together, and the far ones kept" do
    :rand.seed(:exsss, {1, 2, 3})
    errors = centered(for _ <- 1..20_000, do: :math.exp(:rand.normal()))
    inside = errors |> Enum.sort(:desc) |> Enum.take_every(9) |> Enum.take(1900)
    {n, values} = all = Permutation.values(errors)

    assert n == 20_000 and Enum.sum(Enum.map(values, &elem(&1, 1))) == n
    assert length(values) <= 2000
    assert_in_delta Enum.sum(Enum.map(values, fn {v, c} -> v * c end)), 0, 1.0e-6

    sum = Enum.sum(inside)
    each = {n, Enum.map(errors, &{&1, 1})}
    assert_in_delta Permutation.rows_z(sum, 1900, all), Permutation.rows_z(sum, 1900, each), 0.01
  end

  test "one bad unit proves nothing, however many rows it has" do
    # 20 units, one with all the error, whole in the slice with another one.
    units = [{95.0, 95.0, 1.0}, {-5.0, -5.0, 1.0} | List.duplicate({0.0, -5.0, 0.0}, 18)]
    # 2 of the 20 in the slice: the bad one is there one time out of ten (z of 1.28).
    assert_in_delta Permutation.z(units, 1.0), 1.28, 0.3
  end

  test "nothing above the average, nothing to tell, or no chance of it" do
    assert Permutation.z([{-1.0, -1.0, 1.0}, {0.0, 1.0, 0.0}]) == 0.0
    assert Permutation.z([{0.0, 0.0, 0.5}, {0.0, 0.0, 0.5}]) == 0.0
    # Every unit whole in it: the slice is everything.
    assert Permutation.z([{1.0, 1.0, 1.0}, {-1.0, -1.0, 1.0}]) == 0.0
    # The same share of each: only what is in each unit counts, 10 of 10 worse inside.
    same = for i <- 1..10, do: {1.0 + (i - 5.5) / 2, i - 5.5, 0.5}
    assert_in_delta Permutation.z(same), z_of(1 / 1024), 0.05
  end

  test "large sums and many units do not overflow" do
    units =
      for i <- 1..5000,
          do: if(rem(i, 9) == 0, do: {1.0e6, 1.0e6, 1.0}, else: {0.0, -125_000.0, 0.0})

    z = Permutation.z(units)
    assert z > 8 and z < 200
    assert Permutation.one_deal(3) == 0.0
    assert Permutation.one_deal(60) > Permutation.one_deal(16)
    assert_in_delta Permutation.one_deal(16), z_of(1 / 12870), 0.02
  end
end
