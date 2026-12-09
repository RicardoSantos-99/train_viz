# Is the difference real?

One run per configuration says which one won this time, not whether it wins. Training
is random (initial weights, order of the batches, dropout), and the spread between two
runs of the same configuration is often as large as the difference being looked for.
`Tycho.Seeds` trains each configuration over several seeds and compares them as
distributions; `Tycho.Kino.Seeds` draws it.

```elixir
Tycho.Kino.Seeds.new()
```

![Three configurations over twenty seeds, with the verdict of each comparison](images/seeds.png)

```elixir
optimizers = [
  sgd: Polaris.Optimizers.sgd(learning_rate: 0.1, momentum: 0.9),
  adam: Polaris.Optimizers.adam(learning_rate: 0.02)
]

result =
  Tycho.Seeds.run(
    optimizers,
    fn optimizer, seed, run ->
      model
      |> Axon.Loop.trainer(:categorical_cross_entropy, optimizer, seed: seed, log: 0)
      |> Tycho.Axon.attach(run: run, validation: {x_val, y_val})
      |> Axon.Loop.run(batches(seed), Axon.ModelState.empty(), epochs: 20)
    end,
    seeds: 20,
    max_concurrency: 4
  )

Tycho.Seeds.verdict(result)
```

[`seeds.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/seeds.livemd) is this, complete, with the spirals.

## The seed decides everything random

The function receives the seed, and must use it for everything random: `seed:` of
`Axon.Loop.trainer/4` for the initial weights, and the shuffling of the batches
(`Nx.Random.shuffle(Nx.Random.key(seed), ...)`). Then the configurations trained with
one seed start from the same weights and see the same batches, and are compared seed
by seed (**paired**): the luck they share cancels out, and smaller differences show with
fewer seeds. Runs are started seed by seed, so with `max_concurrency` every
configuration shares the machine alike, and their times compare.

## The verdict

Each configuration is compared with the first (or `baseline:`), on the last epoch's
value of the metric (`value: :best` for the best epoch):

* "adam 0.04 is better than sgd in 20 of 20 seeds, by 0.131 to 0.185 of
  validation_loss (95% interval of the mean gain)": the interval of the mean gain
  excludes zero;
* "The difference between sgd and adam is within the seeds' noise: adam is better in 15
  of 20 seeds, and the mean gain is between −0.013 and 0.081": it does not. When the
  count of wins is lopsided anyway, the verdict adds what the sign test sees;
* "Too few seeds to compare...": fewer than three seeds with a value in both.

It also says which runs diverged or failed (left out of the numbers), when the mean
rests on a few seeds against the others, and when one configuration takes noticeably
longer. Accuracies are told in points.

## The numbers

* each configuration: mean, standard deviation, median, quartiles, a bootstrap interval
  of the mean, best and worst seed, time per run, and the curve (mean and spread per
  epoch);
* each comparison: wins, losses and ties seed by seed, the mean gain and its interval,
  the sign test's p, the share of pairs of runs won (when the seeds are not shared:
  runs from elsewhere), the ratio of times.

The intervals are bootstrap-t: the runs resampled 2000 times (`resamples:`) from a fixed
seed, and the interval drawn from how far the resampled means fall, in standard errors.
No assumption about the shape of the distribution, and wider than the plain percentile
interval with few seeds, as it should be. Below five seeds there are too few distinct
resamples for that (three values give ten), and the interval is Student's t (Welch's
when the seeds are not shared): with three pairs that differ by chance alone, the
bootstrap left out 0 about one time in six, where a 95% interval should do it one time
in twenty.

## The widget

The verdicts on top; the curves as each configuration's mean with a band of one
standard deviation, every seed faint behind; the final values (one dot per seed, the box
from the first to the third quartile, the mean with its interval); the gain of each seed,
sorted, with the interval of the mean gain (green bars for seeds where the other
configuration is better, red where it is worse); the tables. Clicking a seed anywhere
picks it out in every chart: a seed where one configuration stalled shows as a flat
curve, a far dot and a tall bar.

Rendered before `Tycho.Seeds.run/3`, it fills in as runs finish; given a result, it
draws it: `Tycho.Kino.Seeds.new(result)`.

## Runs already recorded

Trained with `record:` and a seed among the hyperparameters, runs can be compared
afterwards without training again:

```elixir
"runs"
|> Tycho.Runs.list(tag: "optimizers")
|> Tycho.Seeds.from_runs(group: :optimizer, seed: :seed)
|> Tycho.Kino.Seeds.new()
```

Runs of two groups with the same seed are paired; without seeds in common, the two
distributions are compared.

## The limits

The verdict holds for these runs: this data, model, budget and these hyperparameters.
The seeds cover what the function lets them cover (weights and batches, not the split
between training and validation). An optimizer tuned against one left at its default
measures the tuning. And the interval narrows only with the square root of the number of
seeds: four times the seeds for half the width.
