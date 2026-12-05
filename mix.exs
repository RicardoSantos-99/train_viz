defmodule TreinoViz.MixProject do
  use Mix.Project

  def project do
    [
      app: :treino_viz,
      version: "0.1.0",
      elixir: "~> 1.15",
      start_permanent: Mix.env() == :prod,
      deps: deps(),
      description: "Visualização de treino de redes neurais em Elixir (Nx, Axon, Kino)."
    ]
  end

  def application, do: [extra_applications: [:logger]]

  defp deps do
    [
      {:telemetry, "~> 1.2"},
      {:nx, "~> 0.9"},
      # Adaptadores opcionais: quem usar só o emissor não precisa deles.
      {:axon, "~> 0.7", optional: true},
      {:kino_vega_lite, "~> 0.1", optional: true}
    ]
  end
end
