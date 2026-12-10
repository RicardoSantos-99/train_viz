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
