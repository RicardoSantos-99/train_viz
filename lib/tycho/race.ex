defmodule Tycho.Race do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {Tycho.Topology, :named_nodes, 1},
              {Tycho.Topology, :from_axon, 1}
            ]}

  @moduledoc """
  An optimizer race: several optimizers start from the same point of a 2D function and
  each one walks downhill, step by step. Where each one ends tells how it behaves: which
  reaches the minimum first, which gets stuck in a local minimum or at a saddle, which
  diverges.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      race = Tycho.Race.run(:rosenbrock, [sgd: 1.0e-3, momentum: 1.0e-3, adam: 0.05])
      for r <- race.runs, do: {r.name, r.status, r.at}

  The gradients come from `Nx.Defn.value_and_grad` and the optimizers are Polaris's, the
  same as in a real training. `Tycho.Kino.Race` draws the race.

  ## Functions

  Built in, each with its known minima and a classic starting point:

    * `:rosenbrock` — a long, narrow, curved valley; the minimum is at its end, (1, 1);
    * `:himmelblau` — four minima of the same depth;
    * `:rastrigin` — a bowl covered in local minima; the global one is at (0, 0);
    * `:beale` — flat plateaus and steep walls; the minimum is at (3, 0.5);
    * `:saddle` — `x² + y⁴/4 − y²/2`: a saddle at the origin between two minima at
      (0, ±1). Starting near the saddle, a plain gradient barely moves at first.

  Or your own, with `function/2`.

  ## Optimizers

  A list of `{name, learning_rate}` with a known name — `:sgd`, `:momentum` (SGD with
  momentum 0.9), `:nesterov`, `:adagrad`, `:rmsprop`, `:adam`, `:adamw`, `:adabelief`,
  `:yogi`, `:radam`, `:lamb` — or of `{name, {fun, opts}}` with any Polaris optimizer:
  `{"adam β1 0.5", {&Polaris.Optimizers.adam/1, learning_rate: 0.05, b1: 0.5}}`.

  ## Options

    * `:start` — `{x, y}` (default: the function's);
    * `:steps` — how many steps (default 500);
    * `:tolerance` — a run has reached a minimum when it is within this fraction of the
      map's diagonal from it (default 0.01).

  ## Result

  `%{function: %{name, x, y, minima, log}, start, steps, runs}`. Each run is
  `%{name, learning_rate, points, status, at, kind, final}`: `points` is
  `[[x, y, f(x, y)], ...]` from the start, and `status` is

    * `:reached` — within the tolerance of a minimum, first at step `at`;
    * `:stuck` — settled from step `at` on away from any minimum; `kind` says
      `:local_minimum` or `:saddle` (from the curvature there);
    * `:diverged` — the value stopped being finite or the point flew far off the map, at
      step `at` (the points stop before it);
    * `:moving` — none of these by the last step.
  """

  defmodule Function do
    @moduledoc false
    defstruct [:name, :fun, :x, :y, :start, minima: [], log: false]
  end

  @optimizers %{
    sgd: {&Polaris.Optimizers.sgd/1, []},
    momentum: {&Polaris.Optimizers.sgd/1, [momentum: 0.9]},
    nesterov: {&Polaris.Optimizers.sgd/1, [momentum: 0.9, nesterov: true]},
    adagrad: {&Polaris.Optimizers.adagrad/1, []},
    rmsprop: {&Polaris.Optimizers.rmsprop/1, []},
    adam: {&Polaris.Optimizers.adam/1, []},
    adamw: {&Polaris.Optimizers.adamw/1, []},
    adabelief: {&Polaris.Optimizers.adabelief/1, []},
    yogi: {&Polaris.Optimizers.yogi/1, []},
    radam: {&Polaris.Optimizers.radam/1, []},
    lamb: {&Polaris.Optimizers.lamb/1, []}
  }

  @doc "The names of the built-in functions."
  def functions, do: [:rosenbrock, :himmelblau, :rastrigin, :beale, :saddle]

  @doc """
  A function of your own: `fun` takes two tensors, `x` and `y`, and returns `f(x, y)`
  with Nx operations (it is called with scalars for the gradient and with a grid for the
  map, so it must broadcast).

      Tycho.Race.function(
        fn x, y -> Nx.add(Nx.pow(x, 2), Nx.multiply(10, Nx.pow(y, 2))) end,
        x: {-2, 2}, y: {-2, 2}, minima: [{0, 0}], start: {-1.8, 1.5}, name: "elongated bowl"
      )

  Options: `:x` and `:y` (the map's ranges, required), `:minima` (known minima, used to
  decide whether a run reached one), `:start` (default: a corner of the map), `:name`,
  `:log` (draw the height on a log scale, for functions with steep walls).
  """
  def function(fun, opts) when is_function(fun, 2) do
    Tycho.Args.options!(opts, ~w(x y minima start name log)a, "Tycho.Race.function/2")
    {x0, x1} = range!(opts, :x)
    {y0, y1} = range!(opts, :y)

    %Function{
      name: to_string(Keyword.get(opts, :name, "f(x, y)")),
      fun: fun,
      x: {x0, x1},
      y: {y0, y1},
      minima: Enum.map(Keyword.get(opts, :minima, []), &point/1),
      start: point(Keyword.get(opts, :start, {x0 + 0.1 * (x1 - x0), y1 - 0.1 * (y1 - y0)})),
      log: Keyword.get(opts, :log, false)
    }
  end

  defp range!(opts, key) do
    case Keyword.fetch(opts, key) do
      {:ok, {lo, hi}} when is_number(lo) and is_number(hi) and hi > lo -> {lo * 1.0, hi * 1.0}
      _ -> raise ArgumentError, "#{key}: must be a range {lo, hi}"
    end
  end

  defp point({x, y}), do: {x * 1.0, y * 1.0}

  @doc false
  def resolve(%Function{} = f), do: f

  def resolve(:rosenbrock) do
    function(
      fn x, y ->
        Nx.add(
          Nx.pow(Nx.subtract(1, x), 2),
          Nx.multiply(100, Nx.pow(Nx.subtract(y, Nx.pow(x, 2)), 2))
        )
      end,
      name: "Rosenbrock",
      x: {-2.0, 2.0},
      y: {-1.0, 3.0},
      minima: [{1.0, 1.0}],
      start: {-1.5, 2.5},
      log: true
    )
  end

  def resolve(:himmelblau) do
    function(
      fn x, y ->
        Nx.add(
          Nx.pow(Nx.subtract(Nx.add(Nx.pow(x, 2), y), 11), 2),
          Nx.pow(Nx.subtract(Nx.add(x, Nx.pow(y, 2)), 7), 2)
        )
      end,
      name: "Himmelblau",
      x: {-5.0, 5.0},
      y: {-5.0, 5.0},
      minima: [{3.0, 2.0}, {-2.805118, 3.131312}, {-3.779310, -3.283186}, {3.584428, -1.848126}],
      start: {-0.3, -0.9},
      log: true
    )
  end

  def resolve(:rastrigin) do
    wave = fn t ->
      Nx.subtract(Nx.pow(t, 2), Nx.multiply(10, Nx.cos(Nx.multiply(2 * :math.pi(), t))))
    end

    function(fn x, y -> Nx.add(20, Nx.add(wave.(x), wave.(y))) end,
      name: "Rastrigin",
      x: {-5.12, 5.12},
      y: {-5.12, 5.12},
      minima: [{0.0, 0.0}],
      start: {3.7, 3.3}
    )
  end

  def resolve(:beale) do
    term = fn c, x, y, k -> Nx.pow(Nx.add(Nx.subtract(c, x), Nx.multiply(x, Nx.pow(y, k))), 2) end

    function(
      fn x, y ->
        Nx.add(term.(1.5, x, y, 1), Nx.add(term.(2.25, x, y, 2), term.(2.625, x, y, 3)))
      end,
      name: "Beale",
      x: {-4.5, 4.5},
      y: {-4.5, 4.5},
      minima: [{3.0, 0.5}],
      start: {1.0, 1.5},
      log: true
    )
  end

  def resolve(:saddle) do
    function(
      fn x, y ->
        Nx.add(Nx.pow(x, 2), Nx.subtract(Nx.divide(Nx.pow(y, 4), 4), Nx.divide(Nx.pow(y, 2), 2)))
      end,
      name: "Saddle",
      x: {-2.0, 2.0},
      y: {-2.0, 2.0},
      minima: [{0.0, 1.0}, {0.0, -1.0}],
      start: {1.8, 1.0e-3}
    )
  end

  def resolve(other) do
    raise ArgumentError,
          "unknown function #{inspect(other)}; use one of #{inspect(functions())} or Tycho.Race.function/2"
  end

  @doc false
  def optimizers(list) do
    for {name, spec} <- list do
      case spec do
        lr when is_number(lr) ->
          case Map.fetch(@optimizers, name) do
            {:ok, {fun, opts}} ->
              %{name: to_string(name), learning_rate: lr * 1.0, fun: fun, opts: opts}

            :error ->
              raise ArgumentError,
                    "unknown optimizer #{inspect(name)}; known: #{inspect(Map.keys(@optimizers) |> Enum.sort())}, or give {fun, opts}"
          end

        {fun, opts} when is_function(fun, 1) and is_list(opts) ->
          lr = Keyword.get(opts, :learning_rate, 1.0e-3)

          %{
            name: to_string(name),
            learning_rate: lr * 1.0,
            fun: fun,
            opts: Keyword.delete(opts, :learning_rate)
          }
      end
    end
  end

  @doc "Runs the race (see the moduledoc)."
  def run(function, optimizers, opts \\ []) do
    Tycho.Args.options!(opts, ~w(start steps tolerance)a, "Tycho.Race.run/3")
    f = resolve(function)
    start = point(Keyword.get(opts, :start, f.start))
    steps = Keyword.get(opts, :steps, 500)
    tolerance = Keyword.get(opts, :tolerance, 0.01)

    runs =
      optimizers
      |> optimizers()
      |> Enum.map(&race(f, &1, start, steps, tolerance))

    %{function: describe(f), start: start, steps: steps, runs: runs}
  end

  @doc false
  def race(%Function{} = f, optimizer, start, steps, tolerance) do
    {init, update} = optimizer.fun.([{:learning_rate, optimizer.learning_rate} | optimizer.opts])
    loss = loss_fun(f)

    step =
      Nx.Defn.jit(fn p, state ->
        {value, grad} = Nx.Defn.value_and_grad(p, loss)
        {updates, state} = update.(grad, state, p)
        {Nx.add(p, updates), state, value}
      end)

    p0 = Nx.tensor(Tuple.to_list(start), type: :f32)
    {points, diverged} = walk(step, p0, init.(p0), steps, f)
    verdict(f, optimizer, points, diverged, tolerance)
  end

  defp loss_fun(f), do: fn p -> f.fun.(p[0], p[1]) end

  # [[x, y, f], ...] from the start; stops at the first step that diverges.
  defp walk(step, p0, state, steps, f) do
    {x0, x1} = f.x
    {y0, y1} = f.y
    sx = x1 - x0
    sy = y1 - y0
    far? = fn x, y -> x < x0 - 2 * sx or x > x1 + 2 * sx or y < y0 - 2 * sy or y > y1 + 2 * sy end

    Enum.reduce_while(0..steps//1, {[], p0, state}, fn k, {acc, p, state} ->
      {next, state, value} = step.(p, state)
      [x, y] = Nx.to_flat_list(p)
      v = Nx.to_number(value)

      cond do
        not (finite?(x) and finite?(y) and finite?(v)) or far?.(x, y) ->
          {:halt, {acc, k}}

        k == steps ->
          {:halt, {[[x, y, v] | acc], nil}}

        true ->
          {:cont, {[[x, y, v] | acc], next, state}}
      end
    end)
    |> case do
      {acc, at} when is_list(acc) -> {Enum.reverse(acc), at}
      {acc, _p, _state} -> {Enum.reverse(acc), nil}
    end
  end

  defp finite?(v), do: is_float(v) or is_integer(v)

  defp verdict(f, optimizer, points, diverged, tolerance) do
    tol = tolerance * diagonal(f)

    near? = fn [x, y, _] ->
      Enum.any?(f.minima, fn {mx, my} -> hypot(x - mx, y - my) <= tol end)
    end

    reached = Enum.find_index(points, near?)
    final = List.last(points)

    base = %{
      name: optimizer.name,
      learning_rate: optimizer.learning_rate,
      points: points,
      final: final && Enum.at(final, 2),
      kind: nil
    }

    cond do
      reached != nil ->
        Map.merge(base, %{status: :reached, at: reached})

      diverged != nil ->
        Map.merge(base, %{status: :diverged, at: diverged})

      true ->
        # Settled: the last fifth of the run, at least, within a tenth of the tolerance.
        # A run crawling along a flat valley moves more than that; a run in a minimum
        # does not move at all.
        settled = settled_at(points, tol / 10)

        if settled != nil and settled <= 0.8 * (length(points) - 1) do
          [x, y, _] = final
          Map.merge(base, %{status: :stuck, at: settled, kind: kind(f, x, y)})
        else
          Map.merge(base, %{status: :moving, at: nil})
        end
    end
  end

  # The first step from which every point stays within `tol` of the last one.
  defp settled_at(points, tol) do
    [lx, ly, _] = List.last(points)

    points
    |> Enum.with_index()
    |> Enum.reverse()
    |> Enum.reduce_while(nil, fn {[x, y, _], k}, acc ->
      if hypot(x - lx, y - ly) <= tol, do: {:cont, k}, else: {:halt, acc}
    end)
  end

  defp diagonal(%{x: {x0, x1}, y: {y0, y1}}), do: hypot(x1 - x0, y1 - y0)

  defp hypot(a, b), do: :math.sqrt(a * a + b * b)

  @doc false
  # The curvature at a point, from the Hessian by finite differences of the gradient: a
  # saddle has curvatures of opposite signs.
  def kind(f, x, y) do
    grad = Nx.Defn.jit(fn p -> Nx.Defn.grad(p, loss_fun(f)) end)
    h = 1.0e-3 * diagonal(f)

    column = fn dx, dy ->
      plus = grad.(Nx.tensor([x + dx, y + dy], type: :f32))
      minus = grad.(Nx.tensor([x - dx, y - dy], type: :f32))
      plus |> Nx.subtract(minus) |> Nx.divide(2 * h) |> Nx.to_flat_list()
    end

    [a, c] = column.(h, 0.0)
    [b, d] = column.(0.0, h)
    det = a * d - (b + c) / 2 * ((b + c) / 2)
    if det < 0, do: :saddle, else: :local_minimum
  end

  @doc """
  The function over a grid, for drawing: `%{xs, ys, zs}`, with `zs` as rows (one per `y`).
  """
  def surface(function, resolution \\ 61) do
    f = resolve(function)
    {x0, x1} = f.x
    {y0, y1} = f.y
    xs = Nx.linspace(x0, x1, n: resolution, type: :f32)
    ys = Nx.linspace(y0, y1, n: resolution, type: :f32)
    gx = Nx.broadcast(Nx.new_axis(xs, 0), {resolution, resolution})
    gy = Nx.broadcast(Nx.new_axis(ys, 1), {resolution, resolution})
    zs = f.fun.(gx, gy)

    %{
      xs: Nx.to_flat_list(xs),
      ys: Nx.to_flat_list(ys),
      zs: zs |> Nx.to_list() |> Enum.map(fn row -> Enum.map(row, &clean/1) end)
    }
  end

  defp clean(v) when is_float(v), do: v
  defp clean(v) when is_integer(v), do: v * 1.0
  defp clean(_), do: nil

  @doc false
  def describe(%Function{} = f) do
    %{
      name: f.name,
      x: f.x,
      y: f.y,
      minima: f.minima,
      start: f.start,
      log: f.log
    }
  end
end
