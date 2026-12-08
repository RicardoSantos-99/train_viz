# Is something broken?

Some trainings fail quietly: the loss goes flat, a layer stops changing, half the ReLUs
die. Two widgets look for the signs.

## The health panel

```elixir
TrainViz.Kino.Health.new(model: model, samples: x, halt_on: [:nan, :diverging])
```

A list of problems as they appear, each with when it started, what was seen and what to
try: NaN, divergence, spikes, a noisy loss, a plateau, overfitting, exploding or
vanishing gradients, dead ReLUs, updates too big for the weights, layers that stopped
changing. `halt_on:` stops the training (through `TrainViz.Control`) as soon as one of
those alerts appears, so a broken run does not waste the afternoon.

Some checks need more from the adapter:

```elixir
|> TrainViz.Axon.attach(
  model: model,
  loss: :binary_cross_entropy,
  validation: {x_val, y_val},   # overfitting
  gradients: {x_sample, y_sample} # exploding and vanishing gradients
)
```

`gradients:` computes the loss gradients on that fixed sample at the end of every
epoch: keep it to a few hundred rows. The rules themselves are in `TrainViz.Health`.

## Gradient flow

```elixir
TrainViz.Kino.GradientFlow.new(model)
```

One row per layer, the input side at the top, one column per epoch, colored by the
size of the gradient on a log scale. It needs `gradients:` in the adapter. Vanishing
gradients are rows that go dark toward the input; exploding ones, rows that get
brighter epoch after epoch, then crossed cells when the values stop being finite; dead
networks, columns that turn black. Health raises the alert; this shows where and since
when. Health counts a layer as vanishing when its gradient is practically zero or over
10,000 times below the layer that gets the most.

The second view, the *update ratio*, is how much each layer's weights changed in the
epoch relative to their size: what the optimizer did with the gradients. Adaptive
optimizers such as Adam rescale every step, so a layer can keep moving on a gradient
10⁵ times smaller than the others; with plain SGD the two views agree.

## Histograms

```elixir
TrainViz.Kino.Histograms.new(model, samples: x)
```

Per layer, TensorBoard style: the histogram of the weights at the epoch shown against
the first epoch, percentile bands over time, the update/weight ratio (how much the layer
still changes), the gradients when the adapter emits them, and, for dense chains, the
activations on the samples with the count of dead and saturated neurons. Only a
fixed-size summary per layer reaches the browser, whatever the size of the model.

## Many layers

Beyond 16 layers, a panel or an alert per kernel says nothing. Histograms then draws
one panel per block of layers, their kernels summarized together, and Health names a
block once (`encoder.blocks.3 (4 layers)`) when all its layers have the problem. Layers
named like Bumblebee's (`encoder.blocks.3.ffn.output`) are grouped by the path up to the
first number; other names, such as Axon's `dense_0`, `dense_1`..., in consecutive runs.
`group: false` keeps one per layer; `group: fun` takes a function from a layer name to
its group:

```elixir
TrainViz.Kino.Histograms.new(group: &(&1 |> String.split(".") |> Enum.take(2) |> Enum.join(".")))
```

The grouping is in `TrainViz.Blocks`.

## Everything in one place

Health is one analysis among several that find problems: the timing
(`TrainViz.Performance`), calibration, slices, the data check. `TrainViz.Kino.Diagnosis`
lists all of their findings together, most serious first, with where each comes from:

```elixir
TrainViz.Kino.Diagnosis.new(run: "adam")
```

and `TrainViz.diagnose("runs/adam.tvr")` reads the same from a recording. See
`guides/for_whom_does_it_fail.md`.

Notebooks: `diagnostics.livemd` (a healthy training, a learning rate that is too high,
and a broken run stopped automatically) and `gradient_flow.livemd` (the same ten-layer
network with sigmoids and with ReLUs).
