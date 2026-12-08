"""TrainViz for the Hugging Face Trainer: a callback.

    from train_viz.hf import TrainVizCallback

    trainer = Trainer(model=model, args=args, ..., callbacks=[TrainVizCallback("bert", path="runs/bert.tvr")])

The training loss as the Trainer logs it (every `logging_steps`), the evaluation
metrics at the end of each epoch (`eval_loss` becomes `validation_loss`), the main
arguments as hyperparameters. Stop ends the training; Pause waits; the learning rate can
be changed (the scheduler goes on from the new one). The options are those of
`train_viz.Run`.
"""

import math

from transformers import TrainerCallback

from .run import Run

__all__ = ["TrainVizCallback"]

_SKIP = ("runtime", "samples_per_second", "steps_per_second", "epoch")


class TrainVizCallback(TrainerCallback):
    def __init__(self, name, **options):
        self.run = Run(name, **options)
        self._epoch_ended = False

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        epochs = math.ceil(args.num_train_epochs) if args.num_train_epochs else None
        steps = state.max_steps // epochs if epochs and state.max_steps and state.max_steps > 0 else None
        self.run.start(
            epochs=epochs,
            steps_per_epoch=steps,
            optimizer=optimizer,
            scheduler=lr_scheduler,
            hyperparams={
                "learning_rate": args.learning_rate,
                "batch_size": args.per_device_train_batch_size,
                "epochs": args.num_train_epochs,
                "weight_decay": args.weight_decay,
                "optimizer": str(getattr(args.optim, "value", args.optim)),
                "scheduler": str(getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type)),
                "seed": args.seed,
            },
        )

    def on_step_end(self, args, state, control, **kwargs):
        if not self.run.step():
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        # The training loss of the last logging_steps (not the final summary, train_loss).
        if "loss" in logs:
            self.run.log(loss=logs["loss"])

    def on_epoch_end(self, args, state, control, **kwargs):
        # Its evaluation, if any, comes after this: the epoch goes out with it.
        self._epoch_ended = True

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        metrics = {k: v for k, v in (metrics or {}).items() if not k.endswith(_SKIP)}
        if self._epoch_ended:
            self._end_epoch(metrics)
        else:
            self.run.log(**metrics)

    def on_epoch_begin(self, args, state, control, **kwargs):
        if self._epoch_ended:
            self._end_epoch({})

    def on_train_end(self, args, state, control, **kwargs):
        if self._epoch_ended:
            self._end_epoch({})
        self.run.done()

    def _end_epoch(self, metrics):
        # Stopped here, the next on_step_end stops the Trainer.
        self._epoch_ended = False
        self.run.epoch(**metrics)
