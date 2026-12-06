defmodule TrainViz.Kino.Assets do
  @moduledoc false
  # Registers a widget's JavaScript with Kino.JS: `use TrainViz.Kino.Assets, "x.js"`
  # serves lib/train_viz/kino/x.js as main.js, and every file it imports ("./y.js",
  # followed through their own imports) under its own name. Each is read at compile
  # time and recompiles the widget when it changes.

  @dir __DIR__

  defmacro __using__(main) do
    quote bind_quoted: [main: main] do
      for {name, path} <- TrainViz.Kino.Assets.files(main) do
        Module.put_attribute(__MODULE__, :external_resource, path)
        Module.put_attribute(__MODULE__, :inline_assets, {name, File.read!(path)})
      end
    end
  end

  @doc "`{served name, path}` of `main` (as main.js) and of everything it imports."
  def files(main) do
    [
      {"main.js", Path.join(@dir, main)}
      | for(f <- imports([main], []), do: {f, Path.join(@dir, f)})
    ]
  end

  defp imports([], seen), do: Enum.reverse(seen)

  defp imports([file | rest], seen) do
    found =
      Regex.scan(~r/from\s+"\.\/([a-z0-9_]+\.js)"/, File.read!(Path.join(@dir, file)),
        capture: :all_but_first
      )
      |> List.flatten()
      |> Enum.reject(&(&1 in seen))
      |> Enum.uniq()

    imports(rest ++ found, Enum.reverse(found, seen))
  end
end
