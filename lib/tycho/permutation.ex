defmodule Tycho.Permutation do
  @moduledoc false
  # Does a slice stand out when its rows come in groups that go together (games,
  # patients: the units)? The question of a permutation test: if the units were dealt
  # to the slice at random, how often would it hold this much error above the average?
  #
  # A unit can be in the slice whole, in part or not at all, so two things are drawn:
  #
  #   * which unit has which share of its rows in the slice (the shares are dealt again
  #     among the units, the sum of them fixed): what is bad about whole units;
  #   * the sign of what the unit's rows in the slice have beyond its own average: what is
  #     bad about the slice inside each unit.
  #
  # One game that went wrong is in the slice by chance as often as any other: it proves
  # nothing alone, which a test that only counts signs, or a cluster-robust standard
  # error, gets wrong.
  #
  # No draws are made: they would have to be millions for the probabilities asked here
  # (1 in 10,000 and less, with hundreds of slices tried). The tail comes from the double
  # saddlepoint approximation (Skovgaard 1987; Davison and Hinkley, Bootstrap Methods,
  # 9.5), which agrees with the exact test to a few hundredths of a z (see the tests).

  @bins 12

  @doc """
  The z of a normal with the same probability above it as the slice has of being this
  bad by chance (0 when it is no worse than the average). `units` has a tuple per unit:
  the sum of the errors of its rows in the slice, less the average of all, the same over
  all its rows, and the share of its rows in the slice. `step`: the distance between two
  values the sum can take (1 for a count of errors, 0 for any number). Below `exact` the z
  of the normal approximation is given as it is, at a tenth of the cost: it decides
  nothing there.
  """
  def z(units, step \\ 0.0, exact \\ 0.0) do
    {shares, values} = shares(units)
    totals = Enum.map(units, &elem(&1, 1))
    within = Enum.map(units, fn {inside, total, share} -> inside - share * total end)

    x = dot(shares, totals) + Enum.sum(within) - step / 2

    if x <= 0 do
      0.0
    else
      largest = totals |> Enum.map(&abs/1) |> Enum.max()
      sizes = for w <- within, abs(w) > 1.0e-9 * largest, do: abs(w)
      upper(x, Enum.sum(shares), {totals, values, sizes}, exact)
    end
  end

  @doc """
  The same when each row is a unit of its own: the z of `count` of them adding up to `sum`
  (their errors less the average of all). `values` is what `values/1` makes of the errors of
  all the rows, less their average.

  The mean of a slice is close to a normal only when many of its rows weigh in: where 1 row
  in 50 is wrong, 5 wrong in a slice of 51 are 4.1 standard errors above the average, but
  chance does that one time in 450 (a z of 2.85).
  """
  def rows_z(sum, count, {n, values}, step \\ 0.0) do
    x = sum - step / 2
    if x <= 0 or count >= n, do: 0.0, else: upper(x, count, {:rows, values, count / n}, 0.0)
  end

  @rows 2000

  @doc """
  The values of the rows and how many have each. Beyond some thousands they are put together
  with their neighbors, the far ones kept as they are: those are what the tail is made of.
  """
  def values(list) do
    n = length(list)
    distinct = list |> Enum.frequencies() |> Enum.sort()
    k = length(distinct)

    if k <= @rows do
      {n, distinct}
    else
      far = div(@rows, 4)
      {low, rest} = Enum.split(distinct, far)
      {middle, high} = Enum.split(rest, k - 2 * far)

      near =
        for chunk <- Enum.chunk_every(middle, ceil(length(middle) / (2 * far))) do
          count = chunk |> Enum.map(&elem(&1, 1)) |> Enum.sum()
          {(chunk |> Enum.map(fn {v, c} -> v * c end) |> Enum.sum()) / count, count}
        end

      {n, low ++ near ++ high}
    end
  end

  # Each unit's share, and the values dealt with the log of how often each is. Beyond a
  # dozen of them they are rounded to a dozen of equal count: the sum must be made of the
  # same values that are dealt, or it may be one that no deal reaches.
  defp shares(units) do
    shares = Enum.map(units, &elem(&1, 2))
    n = length(shares)
    distinct = shares |> Enum.frequencies() |> Enum.sort()

    if length(distinct) <= @bins do
      {shares, Enum.map(distinct, fn {v, c} -> {v, :math.log(c / n)} end)}
    else
      bins =
        shares
        |> Enum.with_index()
        |> Enum.sort()
        |> Enum.with_index(fn {v, unit}, rank -> {div(rank * @bins, n), v, unit} end)
        |> Enum.chunk_by(&elem(&1, 0))
        |> Enum.map(fn bin ->
          mean = Enum.sum(Enum.map(bin, &elem(&1, 1))) / length(bin)
          {mean, length(bin), Enum.map(bin, &elem(&1, 2))}
        end)

      of = for {v, _, members} <- bins, unit <- members, into: %{}, do: {unit, v}

      {Enum.map(0..(n - 1), &of[&1]), Enum.map(bins, fn {v, c, _} -> {v, :math.log(c / n)} end)}
    end
  end

  # The probability of a sum of x or more, given the sum q of the shares.
  defp upper(x, q, model, exact) do
    at0 = cumulants(0.0, 0.0, model)
    # Every unit with the same share: there is nothing to deal, only the signs are drawn.
    dealt? = at0.ss > 1.0e-9 * at0.n
    variance = if dealt?, do: at0.tt - at0.ts * at0.ts / at0.ss, else: at0.tt

    cond do
      variance <= 1.0e-12 * x * x ->
        0.0

      x < exact * :math.sqrt(variance) ->
        x / :math.sqrt(variance)

      true ->
        goal = fn c, t, s -> t * x + s * q - c.k end

        {t, gain, c} =
          climb(%{t: 0.0, s: 0.0, c: at0, gain: 0.0}, x, q, dealt?, at0, model, goal, 0)

        w = :math.sqrt(max(0.0, 2 * gain))

        if w < 0.01 or t <= 0,
          do: x / :math.sqrt(variance),
          else: max(root(w, t, c, dealt?, at0), edge(gain, dealt?, at0))
    end
  end

  # r*, the z of the tail (Barndorff-Nielsen's form of Lugannani and Rice).
  defp root(w, t, c, dealt?, at0) do
    det = if dealt?, do: (c.tt * c.ss - c.ts * c.ts) / at0.ss, else: c.tt
    u = t * :math.sqrt(max(0.0, det))
    if u > 0, do: w + :math.log(u / w) / w, else: 0.0
  end

  # At the largest sum there is (the worst units in the slice, the others out) the
  # correction above fails, but the probability is that of one deal: the exponent, less
  # the chance of the shares adding up to q. Anywhere else this z is the smaller one.
  defp edge(gain, dealt?, at0) do
    fixed = if dealt?, do: max(0.0, 0.5 * :math.log(2 * :math.pi() * at0.ss)), else: 0.0
    normal_quantile(max(gain - fixed, :math.log(2)))
  end

  # Newton's steps to the saddlepoint, the maximum of a concave function, halved when one
  # goes past it. A gain of 60 is a z above 10: enough.
  defp climb(at, x, q, dealt?, at0, model, goal, steps) do
    %{t: t, s: s, c: c, gain: gain} = at
    gt = x - c.t
    gs = if dealt?, do: q - c.s, else: 0.0

    step =
      cond do
        steps == 60 or gain > 60 ->
          nil

        dealt? ->
          det = c.tt * c.ss - c.ts * c.ts

          if det > 1.0e-14 * at0.tt * at0.ss,
            do: {(c.ss * gt - c.ts * gs) / det, (c.tt * gs - c.ts * gt) / det}

        c.tt > 1.0e-14 * at0.tt ->
          {gt / c.tt, 0.0}

        true ->
          nil
      end

    with {dt, ds} <- step,
         %{} = next <- shorten(1.0, t, s, dt, ds, gain, model, goal) do
      if next.gain - gain < 1.0e-9,
        do: {next.t, next.gain, next.c},
        else: climb(next, x, q, dealt?, at0, model, goal, steps + 1)
    else
      nil -> {t, gain, c}
    end
  end

  defp shorten(a, _t, _s, _dt, _ds, _gain, _model, _goal) when a < 1.0e-6, do: nil

  defp shorten(a, t, s, dt, ds, gain, model, goal) do
    {t1, s1} = {t + a * dt, s + a * ds}
    c = cumulants(t1, s1, model)
    g = goal.(c, t1, s1)

    if g >= gain,
      do: farthest(a, %{t: t1, s: s1, c: c, gain: g}, t, s, dt, ds, model, goal),
      else: shorten(a / 2, t, s, dt, ds, gain, model, goal)
  end

  # A step that gains can still go far past the top, where the function is nearly flat and
  # the next steps barely move: when all the wrong rows can be in the slice, the first step
  # lands where the gain is 0.4 instead of 13, and the z was 0. Halved while that gains more.
  defp farthest(a, at, _t, _s, _dt, _ds, _model, _goal) when a < 1.0e-6, do: at

  defp farthest(a, at, t, s, dt, ds, model, goal) do
    {t1, s1} = {t + a / 2 * dt, s + a / 2 * ds}
    c = cumulants(t1, s1, model)
    g = goal.(c, t1, s1)

    if g > at.gain,
      do: farthest(a / 2, %{t: t1, s: s1, c: c, gain: g}, t, s, dt, ds, model, goal),
      else: at
  end

  # The joint cumulant function of the sum and of the shares' sum, when each unit draws a
  # share on its own, and its derivatives: per unit the log of the mean of
  # exp((t total + s) share), and log(cosh(t size)) for a term of either sign.
  defp cumulants(t, s, {:rows, values, share}) do
    # A share of 0 or 1 only, and many rows with the same value.
    {out, inside} = {1 - share, :math.log(share)}

    {n, k, kt, ks, tt, ts, ss} =
      Enum.reduce(values, {0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, fn {v, c},
                                                                {n, k, kt, ks, tt, ts, ss} ->
        slope = t * v + s + inside
        # The log of (1 - share) + share exp(t v + s), and the share of the second part.
        {log, p} =
          if slope > 0 do
            rest = out * :math.exp(max(-slope, -700.0))
            {slope + :math.log(1 + rest), 1 / (1 + rest)}
          else
            e = :math.exp(max(slope, -700.0))
            {:math.log(out + e), e / (out + e)}
          end

        var = c * p * (1 - p)

        {n + c, k + c * log, kt + c * p * v, ks + c * p, tt + var * v * v, ts + var * v, ss + var}
      end)

    %{n: n, k: k, t: kt, s: ks, tt: tt, ts: ts, ss: ss}
  end

  defp cumulants(t, s, {totals, values, sizes}) do
    zero = %{n: length(totals), k: 0.0, t: 0.0, s: 0.0, tt: 0.0, ts: 0.0, ss: 0.0}

    dealt =
      Enum.reduce(totals, zero, fn total, acc ->
        slope = t * total + s
        logs = for {v, lp} <- values, do: {v, slope * v + lp}
        top = logs |> Enum.map(&elem(&1, 1)) |> Enum.max()

        {p, pv, pvv} =
          Enum.reduce(logs, {0.0, 0.0, 0.0}, fn {v, l}, {p, pv, pvv} ->
            e = :math.exp(max(l - top, -700.0))
            {p + e, pv + e * v, pvv + e * v * v}
          end)

        mean = pv / p
        var = max(0.0, pvv / p - mean * mean)

        %{
          n: acc.n,
          k: acc.k + top + :math.log(p),
          t: acc.t + total * mean,
          s: acc.s + mean,
          tt: acc.tt + total * total * var,
          ts: acc.ts + total * var,
          ss: acc.ss + var
        }
      end)

    Enum.reduce(sizes, dealt, fn w, acc ->
      y = t * w
      th = :math.tanh(y)
      log_cosh = abs(y) + :math.log(1 + :math.exp(max(-2 * abs(y), -700.0))) - :math.log(2)
      %{acc | k: acc.k + log_cosh, t: acc.t + w * th, tt: acc.tt + w * w * (1 - th * th)}
    end)
  end

  defp dot(a, b), do: a |> Enum.zip_with(b, &(&1 * &2)) |> Enum.sum()

  @doc """
  The z of the rarest slice `n` units can make: the worst half of them, one deal of all.
  """
  def one_deal(n) when n < 4, do: 0.0

  def one_deal(n),
    do: normal_quantile(n * :math.log(2) - 0.5 * :math.log(:math.pi() * n / 2))

  @doc """
  The z above which a share p of a standard normal lies, given -log(p) (Abramowitz and
  Stegun 26.2.23, within 4.5e-4; p up to a half).
  """
  def normal_quantile(minus_log_p) do
    t = :math.sqrt(2 * minus_log_p)

    t -
      (2.515517 + 0.802853 * t + 0.010328 * t * t) /
        (1 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)
  end
end
