# Changelog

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
