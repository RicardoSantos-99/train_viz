"""The callbacks for Lightning and the Hugging Face Trainer, with the real libraries
(skipped where they are not installed)."""

import os
import sys

# The package next to this folder, from wherever the tests are run.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util
import tempfile
import time
import unittest

from train_viz import Atom
from train_viz.etf import decode, frame, read_frames

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_LIGHTNING = HAS_TORCH and (
    importlib.util.find_spec("lightning") is not None
    or importlib.util.find_spec("pytorch_lightning") is not None
)
HAS_HF = HAS_TORCH and all(
    importlib.util.find_spec(m) is not None for m in ("transformers", "accelerate")
)


def events(path, kind=None):
    frames, _ = read_frames(path, 0)
    evs = [decode(f) for f in frames][1:]
    return [(m, meta) for (_, m, meta) in evs if kind is None or meta["type"] == kind]


def data(n=64):
    import torch

    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 4, generator=g)
    return x, x.sum(1, keepdim=True)


@unittest.skipUnless(HAS_LIGHTNING, "Lightning is not installed")
class LightningTest(unittest.TestCase):
    def test_callback(self):
        import torch

        try:
            import lightning as L
        except ImportError:
            import pytorch_lightning as L
        from train_viz.lightning import TrainVizCallback

        class Model(L.LightningModule):
            def __init__(self, lr=0.05):
                super().__init__()
                self.save_hyperparameters()
                self.net = torch.nn.Linear(4, 1)

            def training_step(self, batch, _):
                x, y = batch
                loss = torch.nn.functional.mse_loss(self.net(x), y)
                self.log("train_loss", loss, on_step=True, on_epoch=True)
                return loss

            def validation_step(self, batch, _):
                x, y = batch
                self.log("val_loss", torch.nn.functional.mse_loss(self.net(x), y))

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=self.hparams.lr)

        class StopAfterFirstEpoch(L.Callback):
            def __init__(self, path):
                self.path = path

            def on_train_epoch_end(self, trainer, module):
                if trainer.current_epoch == 0:
                    with open(self.path + ".control", "ab") as f:
                        f.write(frame((Atom("train_viz_control"), "pl", Atom("stop"))))
                    time.sleep(0.3)

        x, y = data()
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=8)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pl.tvr")
            trainer = L.Trainer(
                max_epochs=5, logger=False, enable_checkpointing=False,
                enable_progress_bar=False, enable_model_summary=False,
                callbacks=[TrainVizCallback("pl", path=path, every=2, git=False),
                           StopAfterFirstEpoch(path)],
            )
            trainer.fit(Model(), loader, loader)

            (_, start), = events(path, "start")
            self.assertEqual((start["epochs"], start["iterations"]), (5, 8))
            self.assertEqual(start["learning_rate"], 0.05)
            self.assertEqual(start["hyperparams"]["lr"], 0.05)
            self.assertTrue(events(path, "step"))
            epochs = events(path, "epoch")
            self.assertEqual([meta["epoch"] for _, meta in epochs], [0, 1])
            m = epochs[0][0]
            self.assertIn("validation_loss", m)
            self.assertIn("loss", m)
            self.assertNotIn("loss_step", m)
            (_, done), = events(path, "done")
            self.assertEqual(done["status"], "halted")


@unittest.skipUnless(HAS_HF, "transformers is not installed")
class HuggingFaceTest(unittest.TestCase):
    def test_callback(self):
        import torch
        from transformers import Trainer, TrainerCallback, TrainingArguments

        from train_viz.hf import TrainVizCallback

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(4, 1)

            def forward(self, x, labels=None):
                out = self.net(x)
                loss = torch.nn.functional.mse_loss(out, labels) if labels is not None else None
                return {"loss": loss, "logits": out}

        class HalveAfterFirstEpoch(TrainerCallback):
            def on_epoch_end(self, args, state, control, **kwargs):
                if round(state.epoch) == 1:
                    change = (Atom("change"), b"id", (Atom("learning_rate_by"), 0.5))
                    with open(path + ".control", "ab") as f:
                        f.write(frame((Atom("train_viz_control"), "hf", change)))
                    time.sleep(0.3)

        x, y = data()
        rows = [{"x": x[i], "labels": y[i]} for i in range(len(x))]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "hf.tvr")
            args = TrainingArguments(
                output_dir=d, num_train_epochs=3, per_device_train_batch_size=8,
                learning_rate=0.05, logging_steps=2, eval_strategy="epoch",
                save_strategy="no", report_to=[], use_cpu=True, disable_tqdm=True,
            )
            trainer = Trainer(model=Model(), args=args, train_dataset=rows, eval_dataset=rows,
                              callbacks=[TrainVizCallback("hf", path=path, git=False),
                                         HalveAfterFirstEpoch()])
            trainer.train()

            (_, start), = events(path, "start")
            self.assertEqual((start["epochs"], start["iterations"]), (3, 8))
            self.assertAlmostEqual(start["learning_rate"], 0.05)
            self.assertEqual(start["hyperparams"]["batch_size"], 8)
            steps = events(path, "step")
            self.assertEqual(len(steps), 12)
            self.assertTrue(all("loss" in m for m, _ in steps))
            epochs = events(path, "epoch")
            self.assertEqual([meta["epoch"] for _, meta in epochs], [0, 1, 2])
            self.assertTrue(all("validation_loss" in m and "loss" in m for m, _ in epochs))
            (_, done), = events(path, "done")
            self.assertEqual((done["status"], done["step"]), ("completed", 24))

            # Halved after the first epoch: the linear schedule goes on from half.
            (_, change), = events(path, "change")
            self.assertAlmostEqual(change["value"], change["previous"] / 2)
            self.assertAlmostEqual(trainer.lr_scheduler.base_lrs[0], 0.025)


if __name__ == "__main__":
    unittest.main()
