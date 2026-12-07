defmodule TrainViz.JSON do
  @moduledoc false
  # JSON for the report: the widgets' payloads, written into <script> tags. A small
  # encoder of its own, so that TrainViz needs no JSON library on Elixir < 1.18.
  # "<", ">" and "&" are escaped too, so no string can close the <script> it is in.

  @doc "Encodes `term` as iodata."
  def encode(nil), do: "null"
  def encode(true), do: "true"
  def encode(false), do: "false"
  def encode(atom) when is_atom(atom), do: string(Atom.to_string(atom))
  def encode(n) when is_integer(n), do: Integer.to_string(n)
  def encode(f) when is_float(f), do: Float.to_string(f)

  def encode(s) when is_binary(s) do
    if String.valid?(s), do: string(s), else: string(Base.encode64(s))
  end

  def encode(list) when is_list(list), do: [?[, Enum.map_intersperse(list, ?,, &encode/1), ?]]
  def encode(tuple) when is_tuple(tuple), do: tuple |> Tuple.to_list() |> encode()

  def encode(%DateTime{} = d), do: string(DateTime.to_iso8601(d))
  def encode(%NaiveDateTime{} = d), do: string(NaiveDateTime.to_iso8601(d))
  def encode(%Date{} = d), do: string(Date.to_iso8601(d))
  def encode(%MapSet{} = set), do: set |> MapSet.to_list() |> encode()
  def encode(%_{} = struct), do: struct |> Map.from_struct() |> encode()

  def encode(%{} = map) do
    [
      ?{,
      Enum.map_intersperse(map, ?,, fn {k, v} -> [string(key(k)), ?:, encode(v)] end),
      ?}
    ]
  end

  defp key(k) when is_binary(k), do: k
  defp key(k) when is_atom(k), do: Atom.to_string(k)
  defp key(k) when is_number(k), do: to_string(k)
  defp key(k), do: inspect(k)

  defp string(s),
    do: [?", Regex.replace(~r/["\\\x00-\x1f<>&\x{2028}\x{2029}]/u, s, &escape/1), ?"]

  defp escape("\""), do: "\\\""
  defp escape("\\"), do: "\\\\"
  defp escape("\n"), do: "\\n"
  defp escape("\r"), do: "\\r"
  defp escape("\t"), do: "\\t"

  defp escape(<<c::utf8>>) do
    hex = c |> Integer.to_string(16) |> String.downcase() |> String.pad_leading(4, "0")
    "\\u" <> hex
  end
end
