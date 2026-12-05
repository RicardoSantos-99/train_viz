defmodule TrainViz.MixProject do
  use Mix.Project

  def project do
    [
      app: :train_viz,
      version: "0.1.0",
      elixir: "~> 1.15",
      start_permanent: Mix.env() == :prod,
      deps: deps(),
      description: "Live visualization of neural network training in Elixir (Nx, Axon, Kino)."
    ]
  end

  def application, do: [extra_applications: [:logger]]

  defp deps do
    [
      {:telemetry, "~> 1.2"},
      {:nx, "~> 0.9"},
      # Optional adapters: code that only emits events does not need them.
      {:axon, "~> 0.7", optional: true},
      {:kino_vega_lite, "~> 0.1", optional: true}
    ]
  end
end
