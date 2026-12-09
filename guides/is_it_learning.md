# Is it learning?

The first question of every training. Four widgets answer it from different distances.

## Curves

```elixir
TrainViz.Kino.curves()
```

Every metric of the step events, by step: the loss and the training metrics. The loss
is the mean of the last `every:` steps, not Axon's running average since the start of
training, which lags far behind late in a run. With `validation:` in
`TrainViz.Axon.attach/2`, a second chart per metric draws train against validation by
epoch (see [Is it generalizing?](generalizing.md)).

## Progress

```elixir
TrainViz.Kino.Progress.new()
```

Epoch out of total, steps per second, elapsed time, the time left, the latest metrics,
and **Pause** / **Stop** buttons. Stop ends the loop as halted and returns the current
state, so nothing trained so far is lost.

## Comparing runs

```elixir
TrainViz.Kino.Compare.new(metrics: ["loss", "accuracy"])
```

Then train several times, each with its own `run:` and `hyperparams:`:

```elixir
for lr <- [0.001, 0.01, 0.1] do
  model
  |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.adam(learning_rate: lr), log: 0)
  |> TrainViz.Axon.attach(run: "adam #{lr}", hyperparams: [lr: lr])
  |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 30)
end
```

One color per run, smoothed like TensorBoard (`smoothing:`, raw curve faint behind),
validation dashed when there is one, and a table with each run's last and best values.

## The network as a graph

```elixir
TrainViz.Kino.Graph.new(model, samples: x, labels: y)
```

Two views of the same network, redrawn every epoch.

**Neurons**, for dense networks: each unit a node, the strongest connections as edges
(blue positive, red negative, wider when larger). Pick a sample, or jump to the next
one the network gets wrong, and see the signal go through it with the weights of the
epoch shown. Layers wider than two dozen units become grids of cells; an image input
(`{nil, 28, 28, 1}` flattened by the model, or `image: {28, 28}`) is drawn as the
image, and you can draw on it to see what the network makes of your own digit. Hover
a unit of the first hidden layer for the pattern its weights look for.
`heatmaps: true` paints each neuron with how much it activates over the input plane
(two inputs): the shapes the network builds its answer from.

**Map**, for any Axon model, and the only view for convolutions, residual connections
or attention: one block per layer with its output shape and parameters. Dotted names
(`encoder.blocks.0.attention.query`) become nested boxes you open and close. Each layer
is colored by how much its weights moved in the last epoch, relative to their size: a
layer far below the others barely learns, one far above may be unstable. Click one for
its numbers over the epochs and the histogram of its weights.

```elixir
TrainViz.Kino.Graph.new(conv_model, view: :map)
```

## The decision map

```elixir
TrainViz.Kino.Decision.new(model, x, y, classes: ["no", "yes"])
```

For two inputs (or two chosen with `axes:`, the others on sliders): the class the network
picks at every point of the plane, stronger where it is sure, with the samples on top
and the ones it gets wrong outlined. An epoch slider goes back in time. For a single
perceptron, `TrainViz.Kino.boundary/3` draws just its line.

Notebooks: `milestone1_perceptron.livemd`, `network_as_graph.livemd`,
`game_agent.livemd`, `compare_runs.livemd`.
