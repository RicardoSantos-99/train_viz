# Record and replay

```elixir
rec = TrainViz.record("runs/adam.tvr", run: "adam", model: model)
# ... train with TrainViz.Axon.attach(run: "adam") ...
```

The recorder is a listener like any widget: it saves every event of the run (steps,
epochs with their weights and gradients, generations) with its time, and stops by
itself at the run's `:done` event (`until: :stop` waits for `TrainViz.Recorder.stop/1`
instead). `params: false` keeps only the metrics, for much smaller files. Recording to
an existing file appends to it.

Another day, in another notebook:

```elixir
TrainViz.Kino.Compare.new()
```

```elixir
TrainViz.replay("runs/*.tvr")
```

The widgets redraw as if the training were happening: curves, comparisons, the loss
landscape, the graph. `speed: 1` reproduces the original pace (`speed: 10`, ten times
faster); the default is everything at once. `as: "adam (yesterday)"` replays under
another name, to set it next to today's run. `TrainViz.Recorder.read/1` gives the events
for your own analysis.

On Axon 0.9, a run halted by `Axon.Loop.early_stop/3` only ends with a `:done` event
when it is run with `TrainViz.Axon.run/4`: use it, or `until: :stop`.

Notebook: `compare_runs.livemd` (five configurations of the same XOR, saved to disk and
replayed).
