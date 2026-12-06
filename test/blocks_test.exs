defmodule TrainViz.BlocksTest do
  use ExUnit.Case, async: true
  alias TrainViz.Blocks

  defp bert(blocks) do
    ["embedder.token_embedding"] ++
      for(
        i <- 0..(blocks - 1),
        part <- ~w(self_attention.query self_attention.value ffn.intermediate ffn.output),
        do: "encoder.blocks.#{i}.#{part}"
      ) ++ ["pooler.output"]
  end

  test "few layers stay one per group" do
    assert Blocks.group(["dense_0", "dense_1"]) == [
             {"dense_0", ["dense_0"]},
             {"dense_1", ["dense_1"]}
           ]

    assert Blocks.group(bert(12), false) |> length() == 50
  end

  test "dotted names are grouped by the path up to the first number" do
    groups = Blocks.group(bert(12))

    assert Enum.map(groups, &elem(&1, 0)) ==
             ["embedder.token_embedding"] ++
               Enum.map(0..11, &"encoder.blocks.#{&1}") ++ ["pooler.output"]

    assert {"encoder.blocks.3", members} = Enum.at(groups, 4)
    assert length(members) == 4
  end

  test "more groups than the maximum are merged into runs, in order" do
    names = for i <- 0..39, do: "dense_#{i}"
    groups = Blocks.group(names)

    assert length(groups) <= 16
    assert hd(groups) == {"dense_0 … dense_2", ["dense_0", "dense_1", "dense_2"]}
    assert Enum.flat_map(groups, &elem(&1, 1)) == names
    assert length(Blocks.group(bert(24), :auto, max: 8)) <= 8
  end

  test "a function names the groups" do
    groups = Blocks.group(bert(2), &(&1 |> String.split(".") |> hd()))
    assert Enum.map(groups, &elem(&1, 0)) == ["embedder", "encoder", "pooler"]
  end

  test "describe names whole groups once and stops after the limit" do
    names = bert(12)
    groups = Blocks.group(names)
    block = for p <- names, String.starts_with?(p, "encoder.blocks.3."), do: p

    assert Blocks.describe(block, groups) == "encoder.blocks.3 (4 layers)"

    assert Blocks.describe(["encoder.blocks.3.ffn.output"], groups) ==
             "encoder.blocks.3.ffn.output"

    assert Blocks.describe(names, groups) =~
             ~r/^embedder.token_embedding, encoder.blocks.0 \(4 layers\), .* and 8 more$/
  end
end
