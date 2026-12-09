defmodule Tycho.Sharpness do
  @moduledoc """
  How sharp a minimum is: the loss when the weights are pushed away from it, in random
  directions, at growing distances.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      profile = Tycho.Sharpness.profile(params, model: model, data: {x, y}, loss: :categorical_cross_entropy)
      profile.reach       # how far the weights can move before the loss rises by 0.1

  A flat minimum keeps a low loss in a wide neighborhood: small changes to the weights
  (and, the usual argument goes, the shift from training data to new data) cost little.
  A sharp one is a narrow valley: a step aside and the loss climbs. Training with large
  batches tends to end in sharper minima than with small ones (Keskar et al., 2017).

  Each of `:directions` random directions is filter-normalized as in
  `Tycho.Landscape` (every neuron or filter moves in proportion to its own weights,
  so networks of any scale compare), and the loss is evaluated at `radii` along it: a
  radius of 0.1 moves every filter by a tenth of its norm. Each direction is a slice of
  the landscape through the minimum; together they are a Monte Carlo sample of its
  neighborhood, summarized per radius by the median and the 10th and 90th percentiles.

  `reach` is the radius at which the median loss has risen by `:rise` (default 0.1)
  above the loss at the minimum (interpolated on a log scale), `nil` if it stays below
  within the largest radius. Compare it between runs of the same model on the same
  data: a larger value is a flatter minimum. A fixed rise rather than a ratio, because
  training losses end near zero: on MNIST a run with a loss of 0.0001 "doubled" it a
  step away from the minimum while being the sharper of two runs.

  ## Options

    * `:model`, `:data` (`{x, y}`) and `:loss`, or `:evaluate`, as in
      `Tycho.Landscape.compute/2`; `:samples` rows of the data (default 512);
    * `:radii` — default #{inspect([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])};
    * `:directions` — how many random directions (default 24);
    * `:rise` — the rise in loss that defines `reach` (default 0.1);
    * `:seed` — for the directions (default 0), the same for every run so their
      profiles compare;
    * `:on_progress` — `fn done, total -> ... end`, after each direction.

  ## Result

  `%{base, radii, median, low, high, reach, rise, directions}`: `base` is the loss at the
  given weights, `median`, `low` and `high` one value per radius, and `directions` one
  list of losses (one per radius) per direction, `nil` where the loss is not finite.
  """

  alias Tycho.Landscape

  @radii [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
  @directions 24

  @doc "The profile of the loss around `params` (see the moduledoc)."
  def profile(params, opts) do
    evaluate = Landscape.evaluator(opts)
    params = Landscape.data(params)
    spec = Landscape.spec(params)
    origin = Landscape.flatten(params, spec)
    radii = Keyword.get(opts, :radii, @radii)
    count = Keyword.get(opts, :directions, @directions)
    progress = Keyword.get(opts, :on_progress)
    base = finite(evaluate.(params))

    {directions, _} =
      Enum.map_reduce(1..count, Nx.Random.key(Keyword.get(opts, :seed, 0)), fn i, key ->
        {d, key} = Landscape.direction(params, spec, key)

        losses =
          Enum.map(radii, fn r ->
            origin
            |> Nx.add(Nx.multiply(r, d))
            |> Landscape.unflatten(spec, params)
            |> evaluate.()
            |> finite()
          end)

        if progress, do: progress.(i, count)
        {losses, key}
      end)

    by_radius = directions |> Enum.zip() |> Enum.map(&Tuple.to_list/1)
    median = Enum.map(by_radius, &quantile(&1, 0.5))

    %{
      base: base,
      radii: radii,
      median: median,
      low: Enum.map(by_radius, &quantile(&1, 0.1)),
      high: Enum.map(by_radius, &quantile(&1, 0.9)),
      reach: reach(base, Keyword.get(opts, :rise, 0.1), radii, median),
      rise: Keyword.get(opts, :rise, 0.1),
      directions: directions
    }
  end

  # A quantile with non-finite losses counted as the largest.
  defp quantile(values, q) do
    sorted = Enum.sort_by(values, &if(&1, do: {0, &1}, else: {1, 0}))
    position = q * (length(sorted) - 1)
    lo = Enum.at(sorted, floor(position))
    hi = Enum.at(sorted, ceil(position))

    cond do
      lo == nil or hi == nil -> nil
      true -> lo + (hi - lo) * (position - floor(position))
    end
  end

  @doc false
  # The radius where `curve` first reaches `base + rise`, interpolated on log radii (on
  # the radius itself from the origin to the first one).
  def reach(base, rise, radii, curve) when is_number(base) do
    target = base + rise

    [{0.0, base} | Enum.zip(radii, curve)]
    |> Enum.chunk_every(2, 1, :discard)
    |> Enum.find_value(fn [{r0, l0}, {r1, l1}] ->
      cond do
        l1 == nil ->
          r1

        l1 >= target ->
          t = if l1 == l0, do: 1.0, else: (target - l0) / (l1 - l0)

          if r0 == 0.0,
            do: r1 * t,
            else: :math.exp(:math.log(r0) + t * (:math.log(r1) - :math.log(r0)))

        true ->
          nil
      end
    end)
  end

  def reach(_, _, _, _), do: nil

  defp finite(n) when is_float(n) or is_integer(n), do: n * 1.0
  defp finite(_), do: nil
end
