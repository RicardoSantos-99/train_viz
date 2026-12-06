defmodule TrainViz.AssetsTest do
  use ExUnit.Case, async: true

  # Every widget serves main.js and every file its JavaScript imports, so nothing is
  # missing in the browser.
  test "each widget serves the files its JavaScript imports" do
    {:ok, modules} = :application.get_key(:train_viz, :modules)

    widgets =
      Enum.filter(
        modules,
        &(Code.ensure_loaded?(&1) and function_exported?(&1, :__assets_info__, 0))
      )

    assert length(widgets) >= 20

    for module <- widgets do
      %{archive_path: path} = module.__assets_info__()
      {:ok, files} = :erl_tar.extract(String.to_charlist(path), [:memory, :compressed])
      files = Map.new(files, fn {name, content} -> {to_string(name), content} end)
      assert Map.has_key?(files, "main.js"), "#{inspect(module)} has no main.js"

      for {name, content} <- files,
          [_, import] <- Regex.scan(~r/from\s+"\.\/([a-z0-9_]+\.js)"/, content) do
        assert Map.has_key?(files, import),
               "#{inspect(module)}: #{name} imports #{import}, which is not served"
      end
    end
  end
end
