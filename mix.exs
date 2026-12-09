defmodule Tycho.MixProject do
  use Mix.Project

  @source_url "https://github.com/RicardoSantos-99/tycho"

  def project do
    [
      app: :tycho,
      version: "0.1.0",
      elixir: "~> 1.15",
      start_permanent: Mix.env() == :prod,
      deps: deps(),
      description: "Live visualization of neural network training in Elixir (Nx, Axon, Kino).",
      name: "Tycho",
      source_url: @source_url,
      package: package(),
      docs: docs()
    ]
  end

  defp package do
    [
      licenses: ["Apache-2.0"],
      links: %{"GitHub" => @source_url}
    ]
  end

  def application, do: [extra_applications: [:logger]]

  defp deps do
    [
      {:telemetry, "~> 1.2"},
      {:nx, "~> 0.9 or ~> 1.0"},
      # Optional adapters: code that only emits events does not need them.
      {:axon, "~> 0.7", optional: true},
      {:kino_vega_lite, "~> 0.1", optional: true},
      {:ex_doc, "~> 0.40", only: :dev, runtime: false}
    ]
  end

  @guides ~w(getting_started before_training is_it_learning generalizing something_broken
             is_it_fast_enough learning_rate_and_optimizers how_is_it_learning hyperparameters
             is_the_difference_real what_if what_is_it_getting_wrong for_whom_does_it_fail
             can_its_confidence_be_trusted
             when_the_target_is_a_number
             convolutions why_this_prediction
             record_and_replay training_elsewhere from_python outside_livebook without_axon)

  defp docs do
    [
      main: "getting_started",
      extras: Enum.map(@guides, &"guides/#{&1}.md"),
      groups_for_extras: [Guides: ~r{guides/}],
      groups_for_modules: [
        Widgets: [~r/^Tycho\.Kino/, Tycho.Selection],
        Training: [
          Tycho.Axon,
          Tycho.Control,
          Tycho.Checkpoint,
          Tycho.Fork,
          Tycho.WhatIf,
          Tycho.Genetic,
          Tycho.Topology
        ],
        Analysis: [
          Tycho.Attention,
          Tycho.Attribution,
          Tycho.Blocks,
          Tycho.Calibration,
          Tycho.Conv,
          Tycho.Data,
          Tycho.Diagnosis,
          Tycho.Embeddings,
          Tycho.Examples,
          Tycho.Flight,
          Tycho.Health,
          Tycho.Image,
          Tycho.Landscape,
          Tycho.LRFinder,
          Tycho.Manifold,
          Tycho.Performance,
          Tycho.Race,
          Tycho.Regression,
          Tycho.Search,
          Tycho.Seeds,
          Tycho.Sharpness,
          Tycho.Slices
        ],
        Runs: [Tycho.Run, Tycho.Runs, Tycho.Recorder, Tycho.Remote, Tycho.Python],
        "Outside Livebook": [Tycho.Report, Tycho.Terminal]
      ]
    ]
  end
end
