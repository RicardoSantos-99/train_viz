# What is it getting wrong?

The curves average over every example. To see *which* examples the network gets wrong,
and why, follow each one through the training.

## Hard and mislabeled examples

```elixir
TrainViz.Kino.Examples.new(model, x, y, classes: ["arm 1", "arm 2", "arm 3"])
```

At the end of every epoch, for a sample of the training set (`samples:`, 1000 by
default), the widget records the probability the network gives to each example's label
and sorts the examples into categories:

  * **probably mislabeled**: the network keeps preferring another class (a negative
    *area under the margin*, Pleiss et al., 2020), confidently;
  * **never learned**: never right, without being sure of another class: border cases,
    or a network too small for them;
  * **forgotten**: right at some epoch, wrong at the end;
  * **unstable**: right at the end, but forgotten at least once on the way (a
    *forgetting event*, Toneva et al., 2019);
  * **easy**: right from the first epochs and never forgotten;
  * **learned**: the ordinary case.

The data map places each example by the mean probability of its label (up) and how much
it varied (right), as in Swayamdipta et al. (2020): easy examples at the top left,
ambiguous ones to the right, hard and mislabeled ones at the bottom left. Click an
example for its curve and the class predicted at each epoch. When the inputs are images,
the list and the details show them.

Without Kino, the same analysis:

```elixir
tracker = TrainViz.Examples.track(model, x, y, run: "noisy")
# ... train with TrainViz.Axon.attach(run: "noisy") ...
result = TrainViz.Examples.result(tracker)
TrainViz.Examples.indices(result, :mislabeled)   # rows of x, most suspicious first
```

The usual next step is to look at the suspects, fix or drop them, and train again.

## Which classes

The [confusion matrix](generalizing.md) says which classes are mixed up, and shows the
examples of each cell.

## What it produces

For a model that writes, answers or draws, look at its output, epoch after epoch:

```elixir
TrainViz.Kino.Samples.new(fn state ->
  answers = Axon.predict(model, state, x_problems) |> decode()
  Enum.zip_with(problems, answers, fn p, a -> {p.question, a, p.answer} end)
end)
```

The function gets the weights as `Axon.predict/4` takes them and runs at the start and
after every epoch, in the background (an epoch that ends while it runs is skipped). It
returns text, `{input, output}` or `{input, output, expected}` tuples (each output marked
right or wrong, the epoch scored), or a tensor of images. One epoch at a time with a
slider, or all of them as a timeline: one row per epoch, so each answer can be followed
as it forms, and changes stand out.

Notebooks: `samples.livemd` (a network learning two-digit addition, the units right
long before the tens, and an autoencoder's reconstructions sharpening),
`hard_examples.livemd` (spirals with 10% of the labels flipped: the widget
finds most of them, and training without them improves the validation loss),
`convolutions.livemd` (on MNIST it finds digits whose label is plainly wrong).
