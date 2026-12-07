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

cond do
  chrome ->
    Application.put_env(:train_viz, :chrome, chrome)
    ExUnit.start()

  System.get_env("REQUIRE_BROWSER") ->
    raise "REQUIRE_BROWSER is set, but no Chrome or Chromium was found (set CHROME=path)"

  true ->
    IO.puts("No Chrome or Chromium found: skipping the browser tests (set CHROME=path).")
    ExUnit.start(exclude: [:browser])
end
