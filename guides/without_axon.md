# Without Axon

The widgets listen to events, not to Axon. Anything that emits them can be drawn.

## Events

```elixir
TrainViz.emit(%{"loss" => 0.31, "accuracy" => 0.9}, %{type: :step, step: 120, run: "mine"})
```

Measurements are a map of numbers; the metadata says what happened:

  * `%{type: :start, epochs: n}` when a training starts;
  * `%{type: :step, step: n}` every few steps, with the loss and metrics;
  * `%{type: :epoch, epoch: n, params: params}` at the end of an epoch, with the weights
    as `%{"dense_0" => %{"kernel" => t, "bias" => t}, ...}` (Axon's names), and
    `"validation_<metric>"` measurements when there is a held-out set;
  * `%{type: :done, status: :completed | :halted}` at the end.

Add `run:` to every event to keep trainings apart. A hand-written loop can honor the
**Pause** and **Stop** buttons of `TrainViz.Kino.Progress` by calling
`TrainViz.Control.check/1` once per step: it waits while paused and returns `:stop`
when asked to stop.

## A network without Axon

Widgets that draw the network (`Graph`, `Decision`, `Confusion`, `Histograms`) take an
Axon model or a description of a dense chain:

```elixir
topology = TrainViz.Topology.new(2, [{6, :tanh}, {1, :sigmoid}])
TrainViz.Kino.Graph.new(topology)
```

When the inputs are the pixels of an image, say so and the graph draws the input as
the image, which you can draw on:

```elixir
topology = TrainViz.Topology.new(784, [{64, :relu}, {10, :softmax}])
TrainViz.Kino.Graph.new(topology, image: {28, 28}, samples: images, labels: digits)
```

Both views of the graph work from a topology: the neurons, and the map with one block
per layer.

## Genetic algorithms and neuroevolution

```elixir
TrainViz.Kino.Generations.new()
```

```elixir
TrainViz.Genetic.generation(g, fitness, population: population, topology: topology, run: "xor")
```

The algorithm is yours; once per generation, `TrainViz.Genetic.generation/3` emits the
fitness of every individual (for `TrainViz.Kino.Generations`: every individual, the
quartiles, best, mean and worst, the record and the diversity of the genes), the best,
mean and worst as a step event (for the curves and `Compare`) and the best individual's
weights as an epoch event (for `Graph` and `Decision`). `TrainViz.Genetic.size/1`,
`to_params/2` and `predict/3` treat a genome as a network's weights.

## Your own widget

A widget is a listener:

```elixir
TrainViz.listen(:my_widget, fn measurements, meta ->
  if meta.type == :epoch, do: IO.inspect(measurements, label: "epoch #{meta.epoch}")
end, run: "mine")
```

`TrainViz.stop(:my_widget)` detaches it. The listener runs in the training process, so
keep it short: the widgets of TrainViz only forward the event to their own process
(`Kino.JS.Live.cast/2`) and do the work there.

Notebook: `neuroevolution.livemd` (XOR without gradients, and a runner that learns to
jump over obstacles).
