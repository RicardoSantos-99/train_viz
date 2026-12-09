# Which hyperparameters?

```elixir
Tycho.Kino.Search.new()
```

![Thirty trials in three dimensions, the best ones darker, and which hyperparameter mattered](images/search.png)

```elixir
space = %{
  lr: {:log, 1.0e-4, 0.3},
  units: {:log_int, 4, 64},
  optimizer: [:adam, :sgd]
}

result =
  Tycho.Search.run(
    space,
    fn config, run ->
      model(config.units)
      |> Axon.Loop.trainer(:categorical_cross_entropy, optimizer(config), log: 0)
      |> Tycho.Axon.attach(
        run: run,
        hyperparams: config,
        model: model(config.units),
        loss: :categorical_cross_entropy,
        validation: {x_val, y_val}
      )
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 30)
    end,
    trials: 30,
    prune: :median
  )

result.best.config
```

`Tycho.Search.run/3` samples configurations from the space, trains each one under a
run name of its own and keeps the best value of the metric (`"validation_loss"` when the
trials report it). The samplers are `:random` (Monte Carlo, the default), `:latin`
(Latin hypercube) and `:halton`; the last two cover the space more evenly with few
trials. `prune: :median` stops a trial that is worse than the median of the others at
the same epoch, so bad configurations cost a fraction of a training.

The widget draws every trial as a point as it trains: in 3D with one hyperparameter per
axis (log ranges on log axes), as parallel coordinates for more than three, or as one
slice per hyperparameter. The best trials are dark blue, the worst pale, pruned ones fade:
the good region shows up as a cluster. Click a trial for its configuration and curve;
under the chart, how much each hyperparameter seems to matter.

Notebook: [`hyperparameter_search.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/hyperparameter_search.livemd) (30 trials on the spirals, half pruned, and the
best configuration against a default).
