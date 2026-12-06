# Getting started

TrainViz draws a neural network's training while it happens, in Livebook. Training
*emits* events; widgets *listen* to them. The two sides only meet through
`:telemetry`, so the same widgets work for an `Axon.Loop`, a hand-written loop or a
genetic algorithm.

## Install

In a Livebook notebook:

```elixir
Mix.install([
  {:train_viz, path: "/path/to/train_viz"},
  {:axon, "~> 0.8"},
  {:kino_vega_lite, "~> 0.1"}
])
```

`:axon` and `:kino_vega_lite` are optional dependencies of TrainViz: code that only
emits events needs neither. It is tested with Nx 0.13 and Axon 0.8, and with Nx 1.1
and Axon 0.9.

## The two cells

Widgets only see the events that come after they are rendered, so a widget goes in a
cell **before** the cell that trains:

```elixir
TrainViz.Kino.curves()
```

```elixir
model
|> Axon.Loop.trainer(:binary_cross_entropy, :adam, log: 0)
|> Axon.Loop.metric(:accuracy)
|> TrainViz.Axon.attach()
|> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 50)
```

`TrainViz.Axon.attach/2` adds handlers to the loop. Every 10 iterations (`every:`) it
emits a step event with the loss and metrics; at the end of each epoch an epoch event
with the metrics and the weights; and a start and a done event around the training.
Most widgets need nothing else.

## Validation

Pass a held-out set to get validation metrics every epoch. The curves then show train
against validation, with a marker on the best epoch:

```elixir
|> TrainViz.Axon.attach(model: model, loss: :binary_cross_entropy, validation: {x_val, y_val})
```

## Several trainings in one notebook

Give each training a name with `run:`. Widgets created with the same `run:` only listen
to that training; `TrainViz.Kino.Compare` listens to all of them and overlays their
curves:

```elixir
|> TrainViz.Axon.attach(run: "adam 0.01", hyperparams: [lr: 0.01])
```

## Pausing and stopping

`TrainViz.Kino.Progress` shows where the training is, with **Pause** and **Stop**
buttons. They go through `TrainViz.Control`, which the adapter checks on every
iteration.

## Large data and GPUs

The widgets compute their summaries on the server with Nx, outside the training
process, and send the browser a fixed-size summary: a model with millions of weights
does not mean megabytes per epoch. Widgets that predict on a sample (decision map,
confusion matrix, examples, projections) take a `:samples` or `:max_samples` option.

The weights in the events are copied to `Nx.BinaryBackend`, so a listener never holds
GPU memory. Convolutional networks are slow on the default backend: use EXLA
(`Nx.global_default_backend(EXLA.Backend)`), as in
[the convolutions guide](convolutions.md).

## Axon 0.9

Axon 0.9 changed `Axon.Loop.run/4`: it returns the loop state instead of the model
state, and fires no event when the loop returns. TrainViz still sends its `:done` event
after the last epoch and when `TrainViz.Control` stops the run. If something else halts
the loop, such as `Axon.Loop.early_stop/3`, run it with `TrainViz.Axon.run/4` instead
of `Axon.Loop.run/4` to get the event.

## Next

Each guide answers one question you ask while training:

  * [Is it learning?](is_it_learning.md): curves, progress, comparing runs, the network
    as a graph, the decision map.
  * [Is it generalizing?](generalizing.md): validation, overfitting, early stopping,
    the confusion matrix.
  * [Is something broken?](something_broken.md): the health panel and histograms.
  * [Which learning rate, which optimizer?](learning_rate_and_optimizers.md): the LR
    finder and the optimizer race.
  * [How is it learning?](how_is_it_learning.md): the loss landscape and what each layer
    does with the data.
  * [Which hyperparameters?](hyperparameters.md): the search, in 3D.
  * [What is it getting wrong?](what_is_it_getting_wrong.md): hard and mislabeled
    examples.
  * [Inside a convolutional network](convolutions.md): filters, feature maps and
    images.
  * [Record and replay](record_and_replay.md): look at a training again tomorrow.
  * [Without Axon](without_axon.md): your own loop, a genetic algorithm, your own
    widget.
