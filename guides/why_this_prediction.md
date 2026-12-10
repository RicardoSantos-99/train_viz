# Why this prediction?

The other widgets look at the whole training. These two look at one input at a time:
which parts of it the network used.

## Which inputs pushed it

```elixir
Tycho.Kino.Attribution.new(model, x_test, y: y_test, classes: Enum.map(0..9, &to_string/1))
```

![The pixels that pushed a digit toward its class, in blue, and away from it, in red](images/attribution.png)

Pick one of a few examples (`examples:`, 12 by default) and a method. Images get a map
over the picture, blue where the input pushed toward the class and red where it pushed
away; other inputs get one signed bar per feature (name them with `features:`). The
prediction is beside it: click a class to explain that one instead, for instance the
runner-up of a mistake. A slider goes back through the epochs.

The three methods, all computed with `Nx.Defn.grad` on the model's score for the class
(before the final softmax or sigmoid, whose gradient vanishes where it saturates):

* **Integrated gradients** (default): the gradient averaged along the straight path
  from a baseline to the example, times the difference. The attributions add up to how
  much the score changed from the baseline to the example, and the widget checks it. The
  baseline should be an example with nothing to say: for an image a black one, for a table
  the mean of each feature (nobody has an age and an income of 0). An input equal to the
  baseline gets nothing, so a black pixel is never blamed or credited: with `baseline:`
  another reference can be given.
* **Gradient × input**: the first-order version of the same idea, cheaper and rougher.
* **Gradient**: the classic saliency map, how much the score would move if one input
  changed a little. Noisy, but it covers every input, including the black background.

`Tycho.Attribution.explainer/2` is the computation, without Kino: it works with
Axon models (dense, convolutional, anything `Nx.Defn.grad` goes through) and
`Tycho.Topology`. Its baseline is zeros unless you give another.

The words of a text are ids looked up in an embedding, and there is no gradient by an id:
the widget says so. To see which words a prediction depends on, replace them by the padding
one at a time, all the copies in one batch:

```elixir
# x: {1, words}, 0 is the padding
each_out = Nx.select(Nx.eye(Nx.axis_size(x, 1)), 0, x)
Nx.subtract(Axon.predict(model, params, x), Axon.predict(model, params, each_out))
# row i: how much of each class the word i brought
```

## Where a transformer looked

```elixir
# Weights you already have, e.g. from Bumblebee
inputs = Bumblebee.apply_tokenizer(tokenizer, ["the cat sat on the mat", "hello"])
outputs = Axon.predict(model, params, inputs, global_layer_options: [output_attentions: true])
Tycho.Kino.Attention.new(outputs, tokens: Tycho.Attention.tokens(tokenizer, inputs))

# Live, while training: a model whose output is its attention weights
attention_model = Axon.container({attention_1, attention_2})
Tycho.Kino.Attention.new(attention_model, x_sample, tokens: token_lists)
```

![Attention maps per layer and head of a network that reverses sequences](images/attention.png)

A grid with one small map per head, one row per layer, plus the mean of each layer's
heads and the *rollout* through the layers. Rows of a map are the queries (the position
that is looking), columns the keys (the positions it looks at). Click a map to see it
large, as a matrix with the tokens on its axes or as lines from each token to the ones
it attends to. Each map can be colored against its own maximum or on the absolute
0 to 1 scale. In the live form, an epoch slider shows the patterns forming.

For the live form, build the model whose output is the attention weights from the same
layers as the model you train (`Axon.container/1` of the attention layers), so it uses
the same parameters; a Bumblebee model can be given as it is (`model_info.model`, with
its inputs map). `Tycho.Attention.normalize/2` accepts the usual layouts (one
tensor per layer, with or without a batch axis; Bumblebee's outputs), and
`Tycho.Attention.rollout/1` is the rollout, usable without Kino.

Attention weights say where a head read from, not why, nor what it did with it: the
values and the layers after it decide that. They are one of the few places a
transformer's working can be read directly, not an explanation of the output.

Notebooks: [`convolutions.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/convolutions.livemd) (attributions on MNIST digits) and
[`attention.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/attention.livemd) (a two-layer transformer learning to reverse a sequence).
