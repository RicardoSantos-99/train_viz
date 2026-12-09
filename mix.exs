defmodule TrainViz.MixProject do
  use Mix.Project

  def project do
    [
      app: :train_viz,
      version: "0.1.0",
      elixir: "~> 1.15",
      start_permanent: Mix.env() == :prod,
      deps: deps(),
      description: "Live visualization of neural network training in Elixir (Nx, Axon, Kino).",
      name: "TrainViz",
      docs: docs()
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
        Widgets: [~r/^TrainViz\.Kino/, TrainViz.Selection],
        Training: [
          TrainViz.Axon,
          TrainViz.Control,
          TrainViz.Checkpoint,
          TrainViz.Fork,
          TrainViz.WhatIf,
          TrainViz.Genetic,
          TrainViz.Topology
        ],
        Analysis: [
          TrainViz.Attention,
          TrainViz.Attribution,
          TrainViz.Blocks,
          TrainViz.Calibration,
          TrainViz.Conv,
          TrainViz.Data,
          TrainViz.Diagnosis,
          TrainViz.Embeddings,
          TrainViz.Examples,
          TrainViz.Flight,
          TrainViz.Health,
          TrainViz.Image,
          TrainViz.Landscape,
          TrainViz.LRFinder,
          TrainViz.Manifold,
          TrainViz.Performance,
          TrainViz.Race,
          TrainViz.Regression,
          TrainViz.Search,
          TrainViz.Seeds,
          TrainViz.Sharpness,
          TrainViz.Slices
        ],
        Runs: [TrainViz.Run, TrainViz.Runs, TrainViz.Recorder, TrainViz.Remote, TrainViz.Python],
        "Outside Livebook": [TrainViz.Report, TrainViz.Terminal]
      ]
    ]
  end
end
