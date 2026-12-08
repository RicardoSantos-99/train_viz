"""TrainViz for Lightning: a callback.

    from train_viz.lightning import TrainVizCallback

    trainer = L.Trainer(max_epochs=10, callbacks=[TrainVizCallback("mlp", path="runs/mlp.tvr")])

The loss of each step (what `training_step` returns), the metrics logged at the end of
each epoch (`self.log("val_loss", ...)` becomes `validation_loss`), the hyperparameters
saved with `save_hyperparameters()`. Stop ends the fit; Pause waits; the learning rate
of the first optimizer can be changed. The options are those of `train_viz.Run`.
"""

import math

try:
    from lightning.pytorch.callbacks import Callback
except ImportError:  # the older package name
    from pytorch_lightning.callbacks import Callback

from .run import Run

__all__ = ["TrainVizCallback"]


class TrainVizCallback(Callback):
    def __init__(self, name, **options):
        super().__init__()
        self.run = Run(name, **options)

    def on_train_start(self, trainer, pl_module):
        hparams = dict(getattr(pl_module, "hparams", None) or {})
        optimizers = getattr(trainer, "optimizers", None) or []
        schedulers = [c.scheduler for c in getattr(trainer, "lr_scheduler_configs", None) or []]
        steps = trainer.num_training_batches  # inf for an iterable without a length
        epochs = trainer.max_epochs  # -1 without a limit
        self.run.start(
            epochs=epochs - trainer.current_epoch if epochs and epochs > 0 else None,
            steps_per_epoch=steps if math.isfinite(steps) else None,
            optimizer=optimizers[0] if optimizers else None,
            scheduler=schedulers,
            hyperparams=hparams,
            epoch=trainer.current_epoch,
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if not self.run.step(loss=loss):
            trainer.should_stop = True

    def on_train_epoch_end(self, trainer, pl_module):
        # Validation has run by now: its metrics are among the callback metrics.
        metrics = {}
        for k, v in trainer.callback_metrics.items():
            if k.endswith("_step"):
                continue
            if k.endswith("_epoch"):
                k = k[: -len("_epoch")]
            metrics[k] = v
        if not self.run.epoch(**metrics):
            trainer.should_stop = True

    def on_train_end(self, trainer, pl_module):
        self.run.done()

    def on_exception(self, trainer, pl_module, exception):
        self.run.done("halted" if isinstance(exception, KeyboardInterrupt) else "failed")
