# The browser tests (test/browser_test.exs) need Chrome or Chromium: CHROME=path, or one
# found on the PATH or in its usual place. Without it they are skipped, unless
# REQUIRE_BROWSER is set (CI sets it, so that they cannot be skipped there).
chrome =
  System.get_env("CHROME") ||
    Enum.find_value(
      ~w(google-chrome google-chrome-stable chromium chromium-browser chrome),
      &System.find_executable/1
    ) ||
    Enum.find(
      ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"],
      &File.exists?/1
    )

browser =
  cond do
    chrome ->
      Application.put_env(:train_viz, :chrome, chrome)
      []

    System.get_env("REQUIRE_BROWSER") ->
      raise "REQUIRE_BROWSER is set, but no Chrome or Chromium was found (set CHROME=path)"

    true ->
      IO.puts("No Chrome or Chromium found: skipping the browser tests (set CHROME=path).")
      [:browser]
  end

# The tests of TrainViz.Remote with another node (test/remote_test.exs) need this node
# distributed, which needs epmd. Without it they are skipped, but not on CI.
distributed =
  with epmd when is_binary(epmd) <- System.find_executable("epmd"),
       {_, 0} <- System.cmd(epmd, ["-daemon"]),
       {:ok, _} <- :net_kernel.start(:"train_viz_test@127.0.0.1", %{name_domain: :longnames}) do
    []
  else
    reason ->
      if System.get_env("CI"),
        do: raise("could not make the test node distributed: #{inspect(reason)}")

      IO.puts("Could not start distribution (epmd?): skipping the tests with another node.")
      [:distributed]
  end

# The tests of the Python bridge (test/python_test.exs) run Python 3.9 or later: PYTHON=path,
# or python3 on the PATH. Without it they are skipped, but not on CI.
python =
  with exe when is_binary(exe) <- System.get_env("PYTHON") || System.find_executable("python3"),
       {_, 0} <- System.cmd(exe, ["-c", "import sys; assert sys.version_info >= (3, 9)"]) do
    Application.put_env(:train_viz, :python, exe)
    []
  else
    _ ->
      if System.get_env("CI"), do: raise("no Python 3.9 or later (set PYTHON=path)")
      IO.puts("No Python 3.9 or later found: skipping the tests of the Python bridge.")
      [:python]
  end

ExUnit.start(exclude: browser ++ distributed ++ python)
