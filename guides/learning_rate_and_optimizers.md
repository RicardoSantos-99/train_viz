# Which learning rate, which optimizer?

## The learning-rate finder

```elixir
Tycho.Kino.LRFinder.new()
```

![The range test: the loss by learning rate, with the suggested one marked](images/lr_finder.png)

```elixir
result = Tycho.LRFinder.run(model, data, loss: :binary_cross_entropy, optimizer: :adam)
result.suggestion
```

The range test of Leslie Smith (the "LR finder" of fastai): a short training, a hundred
steps by default, with the learning rate growing exponentially from `1.0e-6` to `10`,
drawn live on a log axis. Too small and nothing happens, too large and the loss
explodes; the good rates are where it falls fast. The suggestion is a tenth of the rate
of the lowest loss. The model starts from fresh weights and nothing is kept: it only
measures. `optimizer:` takes a Polaris name or
`&Polaris.Optimizers.sgd(learning_rate: &1, momentum: 0.9)`.

On a problem that takes many steps to be learned, a hundred may not be enough for the loss
to fall by more than the noise from batch to batch. The chart then says "no clear fall", and
`result.clear` is `false`: the suggestion is chance, and the same test with `steps: 300`
tells more.

## The optimizer race

```elixir
Tycho.Kino.Race.new(:rosenbrock, sgd: 1.0e-3, momentum: 1.0e-3, adam: 0.05)
```

![Five optimizers racing on the Rosenbrock function](images/race.png)

Why does Adam behave differently from SGD with momentum? Watch them on a function you can
see. One ball per optimizer rolls down a 2D function, on a map with contour lines or in
3D, and a scoreboard judges each run: reached a minimum (and at which step), stuck in a
local minimum or at a saddle (from the curvature where it stopped), diverged, or still
moving. Click the map to start everyone from another point; slide each learning rate;
switch the function.

The built-in functions each show one difficulty: `:rosenbrock` (a long curved valley),
`:rastrigin` (a field of local minima), `:saddle` (a pass between two minima),
`:himmelblau` (four minima: which one each optimizer finds), `:beale` (flat plateaus and
steep walls). Your own function works too, with `Tycho.Race.function/2`. Without
Kino, `Tycho.Race.run/3` returns the paths and verdicts.

## The landscape of a real training

The race uses functions of two variables. For a real network, see
[the loss landscape](how_is_it_learning.md): the same comparison on the surface around
your own training.

Notebooks: [`learning_rate.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/learning_rate.livemd) (the suggestion against ten times less and ten times
more), [`optimizers.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/optimizers.livemd) (five optimizers on five functions).
