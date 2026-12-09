"""TrainViz for trainings written in Python.

A training in PyTorch (or with Lightning, or the Hugging Face Trainer) sends the events
that TrainViz's widgets draw: to a recording that a notebook follows
(`TrainViz.Remote.tail/2`), or, inside Livebook, straight to Elixir through Pythonx
(`TrainViz.Python.listen/1`). Pause, Stop and a new learning rate come back.

    import train_viz

    run = train_viz.Run("mlp", path="runs/mlp.tvr", hyperparams={"lr": 1e-3})
    run.start(epochs=5, steps_per_epoch=len(loader), optimizer=optimizer)
    ...
    run.step(loss=loss)
    run.epoch(validation_loss=val_loss)
    run.done()

`train_viz.lightning.TrainVizCallback` and `train_viz.hf.TrainVizCallback` do the same
for Lightning and the Hugging Face Trainer.
"""

from .etf import Atom
from .run import Run, metric_name
from .state import State, seed_all

__all__ = ["Run", "State", "Atom", "metric_name", "seed_all"]
__version__ = "0.1.0"
