# Is it fast enough?

A slow training may need all that computation, or spend most of its time waiting: for
the next batch, for a validation pass, for copies nobody looks at. From outside both
look the same.

```elixir
Tycho.Kino.Performance.new(batch_size: 64)

loop |> Tycho.Axon.attach(every: 10) |> Axon.Loop.run(data, init, epochs: 10)
```

![97% of each step spent waiting for the next batch](images/performance.png)

`Tycho.Axon.attach/2` times every step from Axon's own events (`timing: false` turns
it off); the widget shows:

* steps and samples per second, the time of a step, the first step (which compiles the
  model) and the memory of the BEAM;
* where the time goes, as one bar: the steps themselves (**compute**), the gaps between
  them (**data**: getting the next batch, and any other handler), Tycho's own events,
  and the work after each epoch: **validation**, **gradients**, **copying the weights**;
* what is slowing the training down, and what to try;
* the time per step through the run (spikes, a pipeline slowing down), and a table per
  epoch.

| What dominates | What it means | What to try |
|---|---|---|
| compute | nothing around the steps is in the way | EXLA, larger batches, a smaller model, a GPU |
| data (above 30%) | the next batch is slow to arrive | build batches before training; decode and augment in a compiled `defn` |
| after each epoch (above 25%) | validation, gradients or weight copies | a smaller validation set or `gradients:` sample, `params: false` |
| Tycho (above 10%) | step events too frequent | a larger `every:` |

The steps of a small network take a tenth of a millisecond, and most of the time is then
around them. That is worth a note, not a warning: each finding says how much time it took in
all, and it is a warning from 5 seconds on.

`Tycho.Performance` is the same without Kino: feed it the events' `meta` and ask for
`summary/1`.

The first step is kept apart: it compiles the model. Epoch 0's validation and gradients
also include compiling them. On a GPU a step can return before its computation ends,
so part of the compute may show up between steps. The memory is the BEAM's: tensors on
a device are not in it.

Notebook: [`performance.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/performance.livemd) (augmentation in the data stream, uncompiled and then
compiled; a validation set too large for short epochs; batch sizes).
