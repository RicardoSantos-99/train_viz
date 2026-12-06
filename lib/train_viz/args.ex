defmodule TrainViz.Args do
  @moduledoc false
  # Checks shared by the public functions: options, tensors, rows. Errors name the
  # function and say what was expected, so a typo does not go unnoticed.

  @doc """
  Raises on an option that `where` does not know, suggesting the closest known one.
  Returns `opts`.
  """
  def options!(opts, known, where) do
    unless Keyword.keyword?(opts) do
      raise ArgumentError, "#{where}: options must be a keyword list, got: #{inspect(opts)}"
    end

    case Enum.uniq(Keyword.keys(opts) -- known) do
      [] ->
        opts

      unknown ->
        hints = Enum.map(unknown, &hint(&1, known))

        raise ArgumentError,
              "#{where}: unknown option#{if length(unknown) > 1, do: "s"} " <>
                Enum.join(hints, ", ") <>
                ". Known options: " <> (known |> Enum.sort() |> Enum.map_join(", ", &inspect/1))
    end
  end

  defp hint(key, known) do
    name = Atom.to_string(key)

    case Enum.max_by(known, &String.jaro_distance(name, Atom.to_string(&1)), fn -> nil end) do
      nil ->
        inspect(key)

      best ->
        if String.jaro_distance(name, Atom.to_string(best)) > 0.8,
          do: "#{inspect(key)} (did you mean #{inspect(best)}?)",
          else: inspect(key)
    end
  end

  @doc "A tensor from a tensor, a number or a (nested) list of numbers."
  def tensor!(%Nx.Tensor{} = t, _name), do: t
  def tensor!(n, _name) when is_number(n), do: Nx.tensor(n)

  def tensor!(list, name) when is_list(list) do
    Nx.tensor(list)
  rescue
    _ -> raise ArgumentError, "#{name} must be a tensor or a list of numbers"
  end

  def tensor!(other, name),
    do: raise(ArgumentError, "#{name} must be a tensor, got: #{inspect(other, limit: 5)}")

  @doc "Raises unless `x` and `y` have as many rows."
  def same_rows!(x, y, names \\ {"x", "y"})
  def same_rows!(_x, nil, _names), do: :ok

  def same_rows!(x, y, {xn, yn}) do
    {a, b} = {rows(x), rows(y)}

    if a != b,
      do: raise(ArgumentError, "#{xn} has #{a} rows but #{yn} has #{b}: they must match")

    :ok
  end

  defp rows(%Nx.Tensor{shape: {}}), do: 1
  defp rows(t), do: Nx.axis_size(t, 0)

  @doc "`count` row indices evenly spaced over `n` rows (all of them when `n <= count`)."
  def evenly(n, count) when n <= count, do: Enum.to_list(0..(n - 1)//1)
  def evenly(_n, count) when count <= 1, do: [0]
  def evenly(n, count), do: for(i <- 0..(count - 1), do: round(i * (n - 1) / (count - 1)))

  @doc """
  The same evenly spaced rows of each tensor (`nil` stays `nil`), and their indices:
  `{[x, y], indices}`. Sorted data (by class, by time) keeps every part.
  """
  def sample([first | _] = tensors, count) do
    n = Nx.axis_size(first, 0)
    idx = evenly(n, count)

    taken =
      if length(idx) == n,
        do: tensors,
        else: Enum.map(tensors, &(&1 && Nx.take(&1, Nx.tensor(idx))))

    {taken, idx}
  end
end
