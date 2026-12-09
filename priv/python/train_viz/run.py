"""A training in Python, as TrainViz sees it: the events of `TrainViz.Axon.attach/2`
(start, steps, epochs, done), written to a recording or sent to Elixir through
Pythonx, and the requests that come back (pause, stop, a learning rate)."""

import datetime
import math
import os
import platform
import subprocess
import sys
import time

from .etf import Atom, decode, encode, frame, read_frames

__all__ = ["Run", "metric_name"]

_A = Atom
_FORMAT = 2
_CONTROL_POLL = 0.25
_STATUSES = ("completed", "halted", "failed")


class Run:
    """One training run.

        run = train_viz.Run("resnet", path="runs/resnet.tvr", hyperparams={"lr": 1e-3})
        run.start(epochs=10, steps_per_epoch=len(loader), optimizer=optimizer)
        for epoch in range(10):
            for x, y in loader:
                ...
                if not run.step(loss=loss):   # False once Stop is pressed
                    break
            run.epoch(validation_loss=val_loss, validation_accuracy=val_acc)
        run.done()

    `path` writes TrainViz's recording format: a notebook follows it with
    `TrainViz.Remote.tail/2`, and its Pause / Stop / learning rate come back through
    `<path>.control`. `pid` (the pid of `TrainViz.Python.listen/1`, inside Livebook)
    sends the events to Elixir through Pythonx. Both can be given.

    Options: `hyperparams` (a dict), `every` (a step event every this many steps,
    default 10), `note`, `tags`, `git` (save the commit of the current folder, default
    True), `on_checkpoint` (a function of the reason, called when a checkpoint is asked:
    the bridge keeps none itself).
    """

    def __init__(
        self,
        name,
        path=None,
        pid=None,
        hyperparams=None,
        every=10,
        note=None,
        tags=None,
        git=True,
        on_checkpoint=None,
    ):
        if path is None and pid is None:
            raise ValueError(
                "give path= (a recording to write) or pid= (TrainViz.Python.listen/1, in Livebook)"
            )
        self.name = str(name)
        self.every = max(1, int(every))
        self.hyperparams = _plain(hyperparams or {})
        self.on_checkpoint = on_checkpoint
        self.status = "run"
        self.stopped = False
        self.steps = 0
        self.current_epoch = 0
        self.optimizer = None
        self.schedulers = []
        self._started = None
        self._done = False
        self._interval = []
        self._epoch_losses = []
        self._extra = {}
        self._sinks = []
        if path is not None:
            self._sinks.append(_File(path, note, tags, git))
        if pid is not None:
            self._sinks.append(_Pythonx(pid, self.name))

    # Lifecycle

    def start(self, epochs=None, steps_per_epoch=None, optimizer=None, scheduler=None,
              hyperparams=None, epoch=0):
        """The start of the training: how many epochs and steps per epoch (for the
        progress and the time left), the optimizer (its learning rate shows, and can be
        changed while it trains; a scheduler's base learning rates follow the change)."""
        if hyperparams:
            self.hyperparams.update(_plain(hyperparams))
        self.current_epoch = int(epoch)
        self.optimizer = optimizer
        self.schedulers = [s for s in _as_list(scheduler) if s is not None]
        self._started = time.monotonic()
        self._done = False
        self.status, self.stopped = "run", False
        for sink in self._sinks:
            sink.start(self)

        meta = self._meta("start")
        meta[_A("epochs")] = self.current_epoch + int(epochs) if epochs else None
        meta[_A("iterations")] = int(steps_per_epoch) if steps_per_epoch else None
        lr = self.learning_rate()
        if lr is not None:
            meta[_A("learning_rate")] = lr
        self._emit({}, meta)
        return self

    def step(self, loss=None, **metrics):
        """One training step. Every `every` steps, a step event with the mean loss of
        those steps. Waits while the run is paused; returns False once it is stopped."""
        if self._started is None:
            self.start()
        self.steps += 1
        value = _number(loss)
        if value is not None:
            self._interval.append(value)
            self._epoch_losses.append(value)
        for k, v in metrics.items():
            v = _number(v)
            if v is not None:
                self._extra[metric_name(k)] = v
        if self.steps % self.every == 0 and (self._interval or self._extra):
            m = dict(self._extra)
            if self._interval:
                m["loss"] = _mean(self._interval)
            self._interval, self._extra = [], {}
            self._emit(m, self._meta("step"))
        return self.check()

    def log(self, **metrics):
        """A step event now, with these metrics (already averaged, as a trainer logs
        them): for trainers that log every few steps."""
        if self._started is None:
            self.start()
        m = _metrics(metrics)
        if "loss" in m:
            self._epoch_losses.append(m["loss"])
        if m:
            self._emit(m, self._meta("step"))

    def epoch(self, **metrics):
        """The end of an epoch, with its metrics (`loss`, `validation_loss`,
        `accuracy`...; `val_` and `eval_` names become `validation_`). Without `loss`,
        the mean of the epoch's steps. Returns False once the run is stopped."""
        if self._started is None:
            self.start()
        m = _metrics(metrics)
        if "loss" not in m and self._epoch_losses:
            m["loss"] = _mean(self._epoch_losses)
        self._emit(m, self._meta("epoch"))
        self.current_epoch += 1
        self._epoch_losses = []
        return self.check()

    def examples(self, labels, probs=None, logits=None, index=None):
        """How the model sees some examples at this epoch, for `TrainViz.Kino.Examples`
        without a model: probably mislabeled, never learned, forgotten, easy... Give
        their class labels (indices, or one-hot rows) and the model's probabilities
        (`probs`, rows that sum to 1) or its `logits`, as lists, NumPy arrays or tensors,
        and `index`, their rows in the data (default 0 to n - 1). Call it before
        `epoch()`, with the same examples every epoch: a fixed sample of the training
        data, a few thousand at most.

        Four numbers per example are sent: the probability of its label, the margin (the
        log-probability of its label minus the largest other one), the class predicted,
        and its probability.

        >>> import tempfile, os
        >>> d = tempfile.mkdtemp()
        >>> run = Run("doc", path=os.path.join(d, "doc.tvr"), git=False)
        >>> ex = run.examples([0, 1], probs=[[0.9, 0.1], [0.8, 0.2]])
        >>> ex["predicted"], [round(m, 3) for m in ex["margin"]]
        ([0, 0], [2.197, -1.386])
        >>> run.done()
        """
        if self._started is None:
            self.start()
        if (probs is None) == (logits is None):
            raise ValueError("give probs= or logits=")
        rows = [[float(v) for v in r] for r in _rows(probs if probs is not None else logits)]
        if logits is not None:
            rows = [_softmax(r) for r in rows]
        labels = [_label(v) for v in _rows(labels)]
        if len(rows) != len(labels):
            raise ValueError("%d rows of probabilities for %d labels" % (len(rows), len(labels)))
        index = list(range(len(labels))) if index is None else [int(i) for i in _rows(index)]
        if len(index) != len(labels):
            raise ValueError("index: %d rows for %d examples" % (len(index), len(labels)))

        ex = {"index": index, "label": labels, "p": [], "margin": [], "predicted": [],
              "confidence": []}
        for row, label in zip(rows, labels):
            if len(row) < 2 or not 0 <= label < len(row):
                raise ValueError("label %d out of the %d classes of a row" % (label, len(row)))
            own = row[label]
            other = max(v for j, v in enumerate(row) if j != label)
            top = max(range(len(row)), key=row.__getitem__)
            ex["p"].append(own)
            # As TrainViz.Examples.observe/2: probabilities below 1e-7 count as 1e-7.
            ex["margin"].append(math.log(max(own, 1e-7)) - math.log(max(other, 1e-7)))
            ex["predicted"].append(top)
            ex["confidence"].append(row[top])

        meta = self._meta("examples")
        meta[_A("examples")] = {_A(k): v for k, v in ex.items()}
        self._emit({}, meta)
        return ex

    def done(self, status=None):
        """The end of the training: `"completed"`, `"halted"` (the default once stopped)
        or `"failed"`."""
        if status is None:
            status = "halted" if self.stopped else "completed"
        if status not in _STATUSES:
            raise ValueError("status must be one of %s, got: %r" % (", ".join(_STATUSES), status))
        if self._done or self._started is None:
            return
        self._done = True
        meta = self._meta("done")
        meta[_A("status")] = _A(status)
        meta[_A("epoch")] = max(self.current_epoch - 1, 0)
        self._emit({}, meta)
        for sink in self._sinks:
            sink.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is None:
            self.done()
        else:
            self.done("halted" if issubclass(kind, KeyboardInterrupt) else "failed")
        return False

    # Control

    def check(self):
        """Applies the requests that came: waits while paused, applies a change. Returns
        False once the run is stopped."""
        self._poll()
        while self.status == "pause":
            time.sleep(0.1)
            self._poll(force=True)
        return not self.stopped

    def learning_rate(self):
        """The learning rate of the optimizer given to `start` (its first group)."""
        groups = getattr(self.optimizer, "param_groups", None)
        return _number(groups[0].get("lr")) if groups else None

    def _poll(self, force=False):
        for sink in self._sinks:
            status, changes = sink.poll(force)
            if status is not None:
                self.status = status
                if status == "stop":
                    self.stopped = True
            for change in changes:
                self._apply(change)

    def _apply(self, change):
        kind = change if isinstance(change, str) else change[0]
        arg = None if isinstance(change, str) else (change[1] if len(change) > 1 else None)
        if kind in ("learning_rate", "learning_rate_by"):
            self._change_learning_rate(kind, arg)
        elif kind == "checkpoint":
            reason = arg if arg is not None else "requested"
            extra = {_A("change"): _A("checkpoint"), _A("reason"): _reason(reason)}
            if self.on_checkpoint is None:
                extra[_A("error")] = (
                    "the Python bridge keeps no checkpoints: give on_checkpoint= to the Run"
                )
            else:
                self.on_checkpoint(_reason(reason))
            self._change(extra)

    def _change_learning_rate(self, kind, x):
        previous = self.learning_rate()
        if not previous:
            self._change({
                _A("change"): _A("learning_rate"),
                _A("error"): "the learning rate cannot change: no optimizer with param_groups "
                "was given to start()",
            })
            return
        new = float(x) if kind == "learning_rate" else previous * float(x)
        ratio = new / previous
        # The first group takes the new rate; the others keep their proportion to it (a
        # lower rate for a pretrained backbone stays lower).
        for group in self.optimizer.param_groups:
            group["lr"] = group["lr"] * ratio
        # A scheduler computes the next rate from its base rates: they follow.
        for s in self.schedulers:
            if hasattr(s, "base_lrs"):
                s.base_lrs = [b * ratio for b in s.base_lrs]
        self._change({_A("change"): _A("learning_rate"), _A("value"): new,
                      _A("previous"): previous})

    def _change(self, extra):
        meta = self._meta("change")
        meta.update(extra)
        self._emit({}, meta)

    # Events

    def _meta(self, kind):
        return {
            _A("type"): _A(kind),
            _A("run"): self.name,
            _A("epoch"): self.current_epoch,
            _A("step"): self.steps,
            _A("hyperparams"): self.hyperparams,
        }

    def _emit(self, measurements, meta):
        t = int((time.monotonic() - (self._started or time.monotonic())) * 1000)
        event = (t, measurements, meta)
        for sink in self._sinks:
            sink.emit(event)


# Where the events go

class _File:
    """A recording: its header, then a frame per event; requests from `<path>.control`."""

    def __init__(self, path, note, tags, git):
        self.path = os.path.abspath(os.path.expanduser(str(path)))
        self.note = note
        self.tags = [str(t) for t in _as_list(tags)]
        self.git = git
        self.file = None
        self.control = self.path + ".control"
        self.offset = 0
        self.polled = 0.0
        self.run = None
        self.seen = set()

    def start(self, run):
        self.run = run.name
        if self.file is None:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            self.file = open(self.path, "ab")
        header = {
            _A("id"): os.urandom(8).hex(),
            _A("started_at"): _datetime(datetime.datetime.now(datetime.timezone.utc)),
            _A("run"): run.name,
            _A("topology"): None,
            _A("hyperparams"): run.hyperparams,
            _A("note"): self.note,
            _A("tags"): self.tags,
            _A("data"): None,
            _A("backend"): _backend(),
            _A("compiler"): None,
            _A("versions"): _versions(),
            _A("git"): _git() if self.git else None,
        }
        self.file.write(frame((_A("train_viz_recording"), _FORMAT, header)))
        self.file.flush()
        # Requests written before this run started are not for it.
        try:
            self.offset = os.path.getsize(self.control)
        except OSError:
            self.offset = 0

    def emit(self, event):
        if self.file is not None:
            self.file.write(frame(event))
            self.file.flush()

    def poll(self, force):
        now = time.monotonic()
        if not force and now - self.polled < _CONTROL_POLL:
            return None, []
        self.polled = now
        frames, self.offset = read_frames(self.control, self.offset)
        status, changes = None, []
        for data in frames:
            try:
                term = decode(data)
            except Exception:
                continue
            if not (isinstance(term, tuple) and len(term) == 3
                    and term[0] == "train_viz_control" and term[1] == self.run):
                continue
            action = term[2]
            if action in ("pause", "resume", "stop"):
                status = "run" if action == "resume" else str(action)
            elif isinstance(action, tuple) and len(action) == 3 and action[0] == "change":
                if action[1] not in self.seen:
                    self.seen.add(action[1])
                    changes.append(action[2])
        return status, changes

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


class _Box:
    """What Elixir writes into while the training runs (TrainViz.Python pushes the
    requests of the run here)."""

    def __init__(self, run):
        self.run = run
        self.status = "run"
        self.changes = []

    def push(self, status, changes):
        self.status = str(status)
        self.changes.extend(changes)


class _Pythonx:
    """Events sent to an Elixir process (`TrainViz.Python.listen/1`) through Pythonx."""

    def __init__(self, pid, run):
        import pythonx  # only inside Pythonx (Livebook's Python cells)

        self.pythonx = pythonx
        self.pid = pid
        self.box = _Box(run)
        self.last = "run"

    def start(self, run):
        self.box = _Box(run.name)
        self.last = "run"
        self.pythonx.send_tagged_object(self.pid, "train_viz_control", self.box)

    def emit(self, event):
        self.pythonx.send_tagged_object(self.pid, "train_viz", encode(event))

    def poll(self, force):
        box = self.box
        status = None
        if box.status != self.last:
            status = self.last = box.status
        # Swapped for an empty list: a push that comes during the swap extends the list
        # taken here, so nothing is lost.
        changes, box.changes = box.changes, []
        return status, changes

    def close(self):
        pass


# Helpers

def metric_name(name):
    """TrainViz's name for a metric: `val_loss`, `eval_loss`, `val/loss` are
    `validation_loss`; `train_` is dropped; `acc` is `accuracy`.

    >>> metric_name("val/acc")
    'validation_accuracy'
    >>> metric_name("train_loss")
    'loss'
    """
    k = str(name)
    for p in ("validation/", "val/", "valid/", "eval/", "val_", "valid_", "eval_"):
        if k.startswith(p):
            k = "validation_" + k[len(p):]
            break
    for p in ("train/", "train_"):
        if k.startswith(p):
            k = k[len(p):]
            break
    if k == "acc" or k.endswith("_acc"):
        k = k[: -len("acc")] + "accuracy"
    return k


def _metrics(metrics):
    out = {}
    for k, v in metrics.items():
        v = _number(v)
        if v is not None:
            out[metric_name(k)] = v
    return out


def _number(v):
    """A float from a number, a NumPy scalar or a one-element tensor; None otherwise."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        if hasattr(v, "detach"):
            v = v.detach()
        if hasattr(v, "item"):
            return float(v.item())
        return float(v)
    except (TypeError, ValueError, RuntimeError):
        return None


def _mean(xs):
    finite = [x for x in xs if not math.isnan(x)]
    return sum(finite) / len(finite) if len(finite) == len(xs) else float("nan")


def _plain(d):
    """Hyperparameters as Elixir reads them: str keys, plain values."""
    out = {}
    for k, v in dict(d).items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[str(k)] = v
        else:
            n = _number(v)
            out[str(k)] = n if n is not None else str(v)
    return out


def _reason(r):
    if isinstance(r, (bytes, bytearray)):
        return bytes(r).decode("utf-8", "replace")
    return r if isinstance(r, str) else str(r)


def _rows(x):
    """A list from a list, a NumPy array or a tensor (to the CPU first)."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "tolist"):
        x = x.tolist()
    return list(x)


def _label(v):
    """A class index from an index or a one-hot row."""
    if isinstance(v, (list, tuple)):
        return max(range(len(v)), key=lambda j: v[j])
    return int(v)


def _softmax(row):
    top = max(row)
    e = [math.exp(v - top) for v in row]
    s = sum(e)
    return [v / s for v in e]


def _as_list(x):
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _datetime(dt):
    """An Elixir DateTime (UTC)."""
    return {
        _A("__struct__"): _A("Elixir.DateTime"),
        _A("calendar"): _A("Elixir.Calendar.ISO"),
        _A("year"): dt.year,
        _A("month"): dt.month,
        _A("day"): dt.day,
        _A("hour"): dt.hour,
        _A("minute"): dt.minute,
        _A("second"): dt.second,
        _A("microsecond"): (dt.microsecond, 6),
        _A("time_zone"): "Etc/UTC",
        _A("zone_abbr"): "UTC",
        _A("utc_offset"): 0,
        _A("std_offset"): 0,
    }


def _versions():
    v = {"python": platform.python_version()}
    for name in ("torch", "lightning", "pytorch_lightning", "transformers"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "__version__"):
            v[name] = str(module.__version__)
    return v


def _backend():
    torch = sys.modules.get("torch")
    if torch is None:
        return "python"
    try:
        if torch.cuda.is_available():
            return "torch (cuda)"
        if torch.backends.mps.is_available():
            return "torch (mps)"
    except Exception:
        pass
    return "torch (cpu)"


def _git():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5)
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if sha.returncode != 0 or status.returncode != 0:
        return None
    return {_A("commit"): sha.stdout.strip(), _A("dirty"): status.stdout.strip() != ""}
