# Is it generalizing?

A network can learn its training set by heart. The only way to know is to measure it on
examples it does not train on.

## Validation

```elixir
TrainViz.Kino.curves()
```

```elixir
model
|> Axon.Loop.trainer(:binary_cross_entropy, :adam, log: 0)
|> Axon.Loop.metric(:accuracy)
|> TrainViz.Axon.attach(model: model, loss: :binary_cross_entropy, validation: {x_val, y_val})
|> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 200)
```

At the end of every epoch the model is evaluated on `{x_val, y_val}` in inference mode
(no dropout), and the epoch event gets `"validation_loss"` and one
`"validation_<metric>"` per training metric. The curves draw both, with a dashed rule on
the epoch of the best validation value and how many epochs it has not improved: when
the training curve keeps falling and that number keeps growing, the network is
memorizing.

## Early stopping

The validation metrics also go into the loop state, as `Axon.Loop.validate/4` does, so
Axon's own handlers attached **after** the adapter can use them:

```elixir
|> TrainViz.Axon.attach(model: model, loss: :binary_cross_entropy, validation: {x_val, y_val})
|> Axon.Loop.early_stop("validation_loss", patience: 15)
|> TrainViz.Axon.run(data, Axon.ModelState.empty(), epochs: 500)
```

(`TrainViz.Axon.run/4` is `Axon.Loop.run/4` plus the `:done` event Axon 0.9 does not
give when a handler halts the loop.)

## The confusion matrix

```elixir
TrainViz.Kino.Confusion.new(model, x_val, y_val, classes: ["cat", "dog", "bird"])
```

Every epoch, over `x_val`: rows are the true class, columns what the network said,
with precision, recall and F1 per class. Click a cell to see its examples, the most
confident errors first; when the inputs are images, as a gallery of pictures. Give it
the validation set: on the training set it only tells how well the network memorized.

Notebook: `overfitting.livemd` (a network memorizing noisy data, dropout and a smaller
network compared, early stopping).
