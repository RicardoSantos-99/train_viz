# Changelog

## Unreleased

* **`Tycho.Versus` counts the luck of the seed**: several runs of each, `[old: [run_1, run_2,
  run_3], new: [...]]` in `models/4` and `compare/2`, compare two ways of training and not two
  trained models. The margin is over the examples and over the runs, `paired: true` says that
  they share their seeds, and the result tells apart what holds for the training from what
  holds for these runs only ("new does better in these runs, but another seed could change
  it"), also in the groups and the slices, with about how many runs it would take. A model as
  it is can be compared with the runs of a training. `Tycho.Kino.Versus` draws each run.
* With one model of each, `Tycho.Versus` now says that the result is about those two models
  and not about how they were trained, in its text, in its docs and in the widget. The same
  training repeated with another seed was "better" in up to 74% of the pairs, the more
  examples the more often, and only the end of a guide warned of it.
* `Tycho.Versus` is faster: 20 thousand examples took 1.5 s and take 0.2.
* Fixed: the first and last labels of the axis of `Tycho.Kino.Versus` could be cut.

## 0.2.0 (2026-12-10)

Nothing was removed, and recordings made by 0.1 still open. A few numbers can look different
on the same training: *Changed* and *Fixed* below say which, and why.

**New**

* **Two models on the same examples**: `Tycho.Versus` compares their errors one by one. It
  says which one errs less, by how much and how sure that is (`group:` counts the rows that
  go together as one), and searches where each beats the other, which two averages hide.
  `models/4` takes the models, `compare/2` errors you already have, and `Tycho.Kino.Versus`
  draws the result.
* **What if, for a training written by hand**: `Tycho.Loop` takes the function that trains one
  epoch and the state it starts from, and `Tycho.Fork.start/2`, `Tycho.WhatIf` and their
  widgets work on it as on a loop of Axon, also where Axon is not installed. The two branches
  of a pair draw the same luck (`:rand`, or `Tycho.Loop.key/1`), a change of a setting the
  training does not have is refused, and it is paused, stopped, checkpointed and trained on
  from a checkpoint as well.
* **Which way a metric is better can be said**: `modes: [regret: :min]` in
  `Tycho.Axon.attach/2` (`modes={"regret": "min"}` in Python). It goes with the run's events
  and recordings, so the best checkpoint, the curves, the comparisons, the runs table, the
  reports, the forks, the searches and the experiments all agree. `Tycho.Kino.Curves` and
  `Tycho.Kino.Compare` take `modes:` too, `Tycho.Runs.annotate/2` says it for a run already
  recorded, and `Tycho.WhatIf` takes `mode:` next to `metric:`.
* **Rows that go together** in `Tycho.Slices` and `Tycho.Kino.Slices`: `group: {"game", ids}`
  says which rows are of the same game, patient or video. Their errors are alike, so taken
  one by one chance looks like a finding. With it each slice gets a permutation test over
  the groups, the uncertainty of the bars is over them, and the findings say how many they
  come from. Without it, a slice found among errors that look like that says so.
* **Any error in `Tycho.Slices`**, the larger the worse, negative too:
  `Tycho.Slices.from_errors/3` takes one per row, as it is, and `error: fn prediction, truth
  -> ... end` measures it in `find/4`, `track/4` and the widget, live. `metric:` names it.
* **`confirm: 0.5`** keeps part of the rows aside and measures there each slice found: the
  finding says both errors and whether it held. The rows of a `group:` stay on one side.
* **A function in place of the model** in every widget and analysis that predicts: `fn params,
  x -> output end`, or `fn params, x, rows -> output end` with the index of each row, for what
  is not in the network, such as the moves a game allows (see *When the model is not the
  whole prediction* in Getting started).
* **Dead neurons**: `Tycho.Health` and `Tycho.Kino.Health` say it from a quarter of a ReLU
  layer (`some_dead`, a note), not only from half (`dead`, a warning), and `dead: 0.3` moves
  the limit. The counts say on how many rows they are, as on more of them there are fewer.
* `Tycho.Kino.Histograms` takes `samples:` (a number, or `:all`).

**Changed**

* More metrics are known to be better when lower: `regret`, `cost`, `distance`, `divergence`,
  `cross_entropy`, `nll`, `wer`, `brier`... Only `loss`, `error`, `mse`, `mae` and
  `perplexity` were. The best epoch and the best checkpoint of such a metric are now its
  lowest.
* A metric whose name says nothing is still taken as better when higher, but no longer in
  silence: what shows it says "highest" instead of "best", and a checkpoint or a fork that
  decides by it logs a warning.
* `Tycho.Kino.Histograms`, `Tycho.Landscape` and `Tycho.Sharpness` take their `samples:`
  evenly spaced, as everything else does. They used the first rows, which in sorted data are
  all alike.

**Fixed**

* Without `group:`, `Tycho.Slices` told slices from chance as if the errors were normal. When
  few rows are wrong, or a few are wrong by far more than the rest, chance alone passed: up to
  25% of the searches found a slice in errors that depended on nothing, where the docs promise
  5%. The test now takes the errors as they are, and stays under it. Some of the slices
  that 0.1 found may be gone.
* The linear probe of `Tycho.Embeddings.linear/2` (the line under `Tycho.Kino.Embeddings`)
  was judged on the rows it was fitted on, so a wide layer of noise looked separable: 62%
  right with 10 classes drawn at random. Each row is now judged by the fit without it. The
  numbers are lower than before, most of all in wide layers.
* A loss that became NaN raised nothing in a training that reports epochs and no steps.
* The branches of a `Tycho.Fork` trained on the default Nx backend and compiler, not on those
  set in the process of the training they came from.
* A checkpoint kept the tensors of a struct that is not an `Nx.Container` where they were, so
  one on an accelerator could not be read back from a recording.
* A training stopped by `Tycho.Control` (a button, the pruning of `Tycho.Search`) and written
  by hand stopped again at its first check when run again, and the trials of a new search
  with it, as their names repeat. A `:start` event now clears what was asked before it, and so
  do `Tycho.Search` and `Tycho.Seeds` before each training. The docs said that `prune:` needs
  `Tycho.Axon.attach/2`: `Tycho.Control.check/1` is enough.
* `Tycho.Terminal.start(health: false)` stopped at the first event.

## 0.1.1 (2026-12-09)

* Fixed: with `donate_state?: true` (an option of `Axon.Loop.run/4` in Axon 0.9) and EXLA, the
  first loss spike found by `flight: true` stopped the training. The spike is now recorded
  with the reason it cannot be taken apart, and the training goes on.
* A widget whose place is taken by another one of its kind now says that it no longer
  follows the training, and how to keep both. `Tycho.listen/3` takes `replaced:`, a function
  called when that happens.
* The neuron view of `Tycho.Kino.Graph` fits narrow pages: the names and values of the
  outputs are no longer cut at the right.

## 0.1.0 (2026-12-09)

First release.
